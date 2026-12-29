"""Central Coordination Agent.

Orchestrates candidate plan generation from specialist agent reports and
Knowledge Base policies. Optionally invokes an LLM provider to select among
bounded legal candidate plans, falling back deterministically on any failure
or mid-flight state change. Never accesses TraCI directly.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.messages import (
    AgentReport,
    ControlProposal,
    ControlStrategy,
    EmergencyRequest,
    RationaleCode,
    RequestStatus,
    SignalAction,
    StateSnapshot,
)
from agents.route_agent import RouteAgent
from control.fixed_time_controller import FixedTimeController
from control.rule_based_controller import RuleBasedController
from knowledge_base.repository import KnowledgeBaseRepository
from llm.provider_interface import LLMCallResult, LLMProvider
from llm.response_parser import LLMResponseParseError, parse_llm_selection

PROMPT_TEMPLATE_PATH = (
    Path(__file__).resolve().parents[1] / "llm" / "prompt_templates" / "coordinator_v1.txt"
)
PROMPT_VERSION = "coordinator_v1"


@dataclass(frozen=True)
class CandidatePlan:
    candidate_id: str
    description: str
    selected_request_id: str | None
    actions: tuple[SignalAction, ...]
    rationale_codes: tuple[RationaleCode, ...]


@dataclass(frozen=True)
class CoordinatorDecision:
    proposal: ControlProposal
    llm_call_result: LLMCallResult | None = None
    candidate_count: int = 0


class CentralCoordinatorAgent:
    """Central multi-agent coordinator supporting fixed_time, rule_based, and llm_assisted modes."""

    def __init__(
        self,
        kb: KnowledgeBaseRepository,
        route_agent: RouteAgent,
        strategy: ControlStrategy = ControlStrategy.RULE_BASED,
        llm_provider: LLMProvider | None = None,
        llm_timeout_s: float = 5.0,
    ) -> None:
        self._kb = kb
        self._route_agent = route_agent
        self._strategy = strategy
        self._llm_provider = llm_provider
        self._llm_timeout_s = llm_timeout_s
        self._fixed_ctrl = FixedTimeController()
        self._rule_ctrl = RuleBasedController(kb)
        self._prompt_template = PROMPT_TEMPLATE_PATH.read_text(encoding="utf-8")

    @property
    def strategy(self) -> ControlStrategy:
        return self._strategy

    def _filter_eligible_requests(
        self,
        snapshot: StateSnapshot,
        requests: list[EmergencyRequest],
    ) -> list[EmergencyRequest]:
        eligible: list[EmergencyRequest] = []
        seen_ids: set[str] = set()
        for req in requests:
            if req.request_id in seen_ids:
                continue
            seen_ids.add(req.request_id)
            if req.status not in (RequestStatus.ACTIVE, RequestStatus.SERVED):
                continue
            if req.vehicle_id not in snapshot.vehicles:
                continue
            # Check route feasibility from current edge to destination
            curr_edge = snapshot.vehicles[req.vehicle_id].edge_id
            if curr_edge and self._kb.get_edge_info(curr_edge) is not None:
                routes = self._route_agent.find_routes(curr_edge, req.destination_edge, snapshot)
                if not routes or not routes[0].feasible:
                    continue
            eligible.append(req)
        return eligible

    def _build_candidate_plans(
        self,
        snapshot: StateSnapshot,
        eligible_requests: list[EmergencyRequest],
    ) -> list[CandidatePlan]:
        """Generate a bounded list of legal candidate control plans (never invented by LLM)."""
        ranked = self._rule_ctrl.rank_requests(snapshot, eligible_requests)
        candidates: list[CandidatePlan] = []

        # Candidate 0: Standard deterministic rule-based plan (handles disjoint intersections)
        rule_prop = self._rule_ctrl.propose(snapshot, eligible_requests)
        candidates.append(
            CandidatePlan(
                candidate_id="cand_0_rule_based",
                description="Deterministic priority-ranked preemption respecting clearance and spillback.",
                selected_request_id=rule_prop.selected_request_id,
                actions=rule_prop.actions,
                rationale_codes=rule_prop.rationale_codes,
            )
        )

        # Candidate 1: If >= 2 ranked requests, offer prioritizing the runner-up first
        if len(ranked) >= 2:
            alt_action = self._rule_ctrl.build_action_for_request(ranked[1], snapshot)
            if alt_action is not None:
                alt_actions = [alt_action]
                claimed = {alt_action.tls_id}
                for item in ranked:
                    if item.request.request_id == ranked[1].request.request_id:
                        continue
                    if item.target_tls_id and item.target_tls_id not in claimed:
                        a = self._rule_ctrl.build_action_for_request(item, snapshot)
                        if a is not None:
                            alt_actions.append(a)
                            claimed.add(a.tls_id)
                if tuple(alt_actions) != rule_prop.actions:
                    candidates.append(
                        CandidatePlan(
                            candidate_id="cand_1_alternate_priority",
                            description=(
                                f"Prioritize competing request {ranked[1].request.request_id} "
                                f"({ranked[1].request.vehicle_id}) first."
                            ),
                            selected_request_id=ranked[1].request.request_id,
                            actions=tuple(alt_actions),
                            rationale_codes=(RationaleCode.LLM_SELECTED_CANDIDATE,),
                        )
                    )

        # Candidate 2: Conservative plan (no override, protect ordinary cross-street queues)
        if rule_prop.actions:
            candidates.append(
                CandidatePlan(
                    candidate_id="cand_2_conservative_keep",
                    description="Keep current signal phases to minimize ordinary-traffic disruption.",
                    selected_request_id=None,
                    actions=(),
                    rationale_codes=(RationaleCode.SAFE_FALLBACK_KEEP_PHASE,),
                )
            )

        return candidates

    def decide(
        self,
        snapshot: StateSnapshot,
        requests: list[EmergencyRequest],
        monitor_report: AgentReport | None = None,
        intersection_reports: list[AgentReport] | None = None,
        current_snapshot_id_fn: Callable[[], str] | None = None,
    ) -> CoordinatorDecision:
        """Produce a bounded ControlProposal for the current decision cycle."""
        # Fixed-time baseline: never overrides signals
        if self._strategy == ControlStrategy.FIXED_TIME:
            return CoordinatorDecision(
                proposal=self._fixed_ctrl.propose(snapshot, requests),
                candidate_count=0,
            )

        # Reject stale monitor report early
        if monitor_report is not None and monitor_report.is_stale:
            return CoordinatorDecision(
                proposal=ControlProposal(
                    proposal_id=f"coord_stale_{uuid.uuid4().hex[:8]}",
                    snapshot_id=snapshot.snapshot_id,
                    strategy=self._strategy,
                    actions=(),
                    rationale_codes=(RationaleCode.SAFE_FALLBACK_KEEP_PHASE,),
                    evidence={"reason": "stale_monitor_report"},
                    created_at_sim_time_s=snapshot.simulation_time_s,
                ),
                candidate_count=0,
            )

        eligible = self._filter_eligible_requests(snapshot, requests)
        if not eligible:
            return CoordinatorDecision(
                proposal=ControlProposal(
                    proposal_id=f"coord_idle_{uuid.uuid4().hex[:8]}",
                    snapshot_id=snapshot.snapshot_id,
                    strategy=self._strategy,
                    actions=(),
                    rationale_codes=(RationaleCode.NO_ACTIVE_EMERGENCY,),
                    created_at_sim_time_s=snapshot.simulation_time_s,
                ),
                candidate_count=0,
            )

        # Rule-based mode: deterministic offline control
        if self._strategy == ControlStrategy.RULE_BASED:
            return CoordinatorDecision(
                proposal=self._rule_ctrl.propose(snapshot, eligible),
                candidate_count=1,
            )

        # LLM-assisted mode: build bounded candidates; only invoke LLM if >1 meaningful choice
        candidates = self._build_candidate_plans(snapshot, eligible)
        cand_by_id = {c.candidate_id: c for c in candidates}
        fallback_plan = candidates[0]

        if len(candidates) <= 1:
            return CoordinatorDecision(
                proposal=ControlProposal(
                    proposal_id=f"coord_single_{uuid.uuid4().hex[:8]}",
                    snapshot_id=snapshot.snapshot_id,
                    strategy=self._strategy,
                    selected_request_id=fallback_plan.selected_request_id,
                    actions=fallback_plan.actions,
                    rationale_codes=fallback_plan.rationale_codes,
                    evidence={"reason": "single_candidate_no_llm_needed"},
                    created_at_sim_time_s=snapshot.simulation_time_s,
                    llm_used=False,
                ),
                candidate_count=len(candidates),
            )

        if self._llm_provider is None:
            return self._fallback_decision(
                snapshot, fallback_plan, "llm_provider_not_configured", len(candidates)
            )

        # Build compact, sanitized JSON decision context
        decision_ctx: dict[str, Any] = {
            "snapshot_id": snapshot.snapshot_id,
            "simulation_time_s": snapshot.simulation_time_s,
            "active_requests": [
                {
                    "request_id": r.request_id,
                    "vehicle_id": r.vehicle_id,
                    "vehicle_type": r.vehicle_type.value,
                    "severity": int(r.severity),
                    "waiting_time_s": r.waiting_time_s,
                    "current_edge": r.current_edge,
                    "destination_edge": r.destination_edge,
                }
                for r in eligible
            ],
            "traffic_summary": {
                "total_halting_vehicles": monitor_report.payload.get("total_halting_vehicles")
                if monitor_report
                else None,
                "congested_edges": monitor_report.payload.get("congested_edges", [])
                if monitor_report
                else [],
            },
            "candidate_plans": [
                {
                    "candidate_id": c.candidate_id,
                    "description": c.description,
                    "selected_request_id": c.selected_request_id,
                    "actions": [a.model_dump(mode="json") for a in c.actions],
                }
                for c in candidates
            ],
        }
        prompt = (
            self._prompt_template.replace(
                "{policy_context}",
                json.dumps(self._kb.get_policy_summary_for_llm(), indent=2),
            ).replace(
                "{decision_context}",
                json.dumps(decision_ctx, indent=2),
            )
        )

        llm_res = self._llm_provider.complete_json(
            prompt=prompt,
            prompt_version=PROMPT_VERSION,
            timeout_s=self._llm_timeout_s,
        )

        # Check if simulation state changed while LLM call was in flight
        if current_snapshot_id_fn is not None and current_snapshot_id_fn() != snapshot.snapshot_id:
            return self._fallback_decision(
                snapshot,
                fallback_plan,
                "state_changed_during_llm_call",
                len(candidates),
                llm_res=llm_res,
            )

        if not llm_res.succeeded:
            return self._fallback_decision(
                snapshot,
                fallback_plan,
                f"llm_error:{llm_res.error}",
                len(candidates),
                llm_res=llm_res,
            )

        try:
            selection = parse_llm_selection(
                raw_text=llm_res.raw_text,
                expected_snapshot_id=snapshot.snapshot_id,
                allowed_candidate_ids=set(cand_by_id.keys()),
            )
        except LLMResponseParseError as exc:
            return self._fallback_decision(
                snapshot,
                fallback_plan,
                f"llm_parse_error:{exc}",
                len(candidates),
                llm_res=llm_res,
            )

        chosen = cand_by_id[selection.selected_candidate_id]
        proposal = ControlProposal(
            proposal_id=f"llm_{uuid.uuid4().hex[:8]}",
            snapshot_id=snapshot.snapshot_id,
            strategy=ControlStrategy.LLM_ASSISTED,
            selected_request_id=chosen.selected_request_id,
            actions=chosen.actions,
            rationale_codes=(RationaleCode.LLM_SELECTED_CANDIDATE,),
            evidence={
                "selected_candidate_id": chosen.candidate_id,
                "llm_brief_reason": selection.brief_reason,
                "provider": llm_res.provider_name,
                "model": llm_res.model_name,
                "prompt_version": llm_res.prompt_version,
                "latency_s": round(llm_res.latency_s, 4),
            },
            created_at_sim_time_s=snapshot.simulation_time_s,
            llm_used=True,
        )
        return CoordinatorDecision(
            proposal=proposal,
            llm_call_result=llm_res,
            candidate_count=len(candidates),
        )

    def _fallback_decision(
        self,
        snapshot: StateSnapshot,
        fallback_plan: CandidatePlan,
        reason: str,
        candidate_count: int,
        llm_res: LLMCallResult | None = None,
    ) -> CoordinatorDecision:
        proposal = ControlProposal(
            proposal_id=f"llm_fb_{uuid.uuid4().hex[:8]}",
            snapshot_id=snapshot.snapshot_id,
            strategy=ControlStrategy.LLM_ASSISTED,
            selected_request_id=fallback_plan.selected_request_id,
            actions=fallback_plan.actions,
            rationale_codes=(RationaleCode.LLM_FALLBACK_RULE_BASED,),
            evidence={"fallback_reason": reason, "fallback_candidate": fallback_plan.candidate_id},
            created_at_sim_time_s=snapshot.simulation_time_s,
            llm_used=False,
            llm_fallback_reason=reason,
        )
        return CoordinatorDecision(
            proposal=proposal,
            llm_call_result=llm_res,
            candidate_count=candidate_count,
        )
