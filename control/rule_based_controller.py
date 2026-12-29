"""Deterministic rule-based emergency priority controller.

Ranks competing emergency requests using severity, waiting-time aging,
starvation protection, ETA, downstream spillback avoidance, and deterministic
tie-breaking. Never bypasses yellow/all-red clearance or safety validation.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from agents.messages import (
    ControlProposal,
    ControlStrategy,
    EmergencyRequest,
    RationaleCode,
    RequestStatus,
    SignalAction,
    SignalActionType,
    StateSnapshot,
)
from knowledge_base.repository import KnowledgeBaseRepository


@dataclass(frozen=True)
class RankedRequest:
    request: EmergencyRequest
    score: float
    target_tls_id: str | None
    approach_edge: str | None
    required_green_phase: int | None
    eta_to_tls_s: float | None
    starvation_triggered: bool


class RuleBasedController:
    """Deterministic emergency prioritization baseline backed by Knowledge Base policies."""

    def __init__(self, kb: KnowledgeBaseRepository) -> None:
        self._kb = kb
        self._consecutive_preemptions: dict[str, int] = {}

    def _find_approaching_tls(
        self,
        req: EmergencyRequest,
        snapshot: StateSnapshot,
    ) -> tuple[str | None, str | None, int | None, float | None]:
        """Locate the immediate downstream signalized intersection for an active EV."""
        veh = snapshot.vehicles.get(req.vehicle_id)
        if veh is None or not veh.edge_id:
            return None, None, None, None

        edge_id = veh.edge_id
        edge_info = self._kb.get_edge_info(edge_id)
        if edge_info is None:
            return None, None, None, None

        to_junc = edge_info["to_junction"]
        if self._kb.get_tls_info(to_junc) is None:
            return None, None, None, None

        req_green = self._kb.get_green_phase_for_approach(to_junc, edge_id)
        if req_green is None:
            return None, None, None, None

        remaining_m = max(
            0.0, float(edge_info["length_m"]) - float(veh.lane_position_m or 0.0)
        )
        speed = max(float(veh.speed_mps or 0.0), 4.0)
        eta_s = remaining_m / speed
        return to_junc, edge_id, req_green, eta_s

    def rank_requests(
        self,
        snapshot: StateSnapshot,
        active_requests: list[EmergencyRequest],
    ) -> list[RankedRequest]:
        """Deterministically score and rank active emergency requests."""
        policy = self._kb.priority_policies
        weights = policy.arbitration_weights
        fairness = policy.fairness

        ranked: list[RankedRequest] = []
        for req in active_requests:
            if req.status not in (RequestStatus.ACTIVE, RequestStatus.SERVED):
                continue
            if req.vehicle_id not in snapshot.vehicles:
                continue

            sev_entry = policy.severity_scale.get(str(int(req.severity)))
            base_weight = sev_entry.base_weight if sev_entry else float(int(req.severity)) * 20.0
            wait_s = max(0.0, float(req.waiting_time_s or 0.0))
            age_s = max(0.0, snapshot.simulation_time_s - req.request_time_s)
            effective_wait = max(wait_s, age_s * 0.25)

            tls_id, approach_edge, req_green, eta_s = self._find_approaching_tls(req, snapshot)

            eta_bonus = 0.0
            if eta_s is not None and eta_s <= weights.eta_horizon_s:
                eta_bonus = weights.eta_bonus_max * (1.0 - eta_s / weights.eta_horizon_s)

            starvation_triggered = wait_s >= fairness.starvation_max_wait_s
            starvation_boost = fairness.starvation_boost if starvation_triggered else 0.0
            recently_served_pen = (
                weights.recently_served_penalty if req.status == RequestStatus.SERVED else 0.0
            )

            score = (
                base_weight * weights.severity_multiplier
                + effective_wait * weights.aging_points_per_second
                + eta_bonus
                + starvation_boost
                - recently_served_pen
            )
            ranked.append(
                RankedRequest(
                    request=req,
                    score=round(score, 3),
                    target_tls_id=tls_id,
                    approach_edge=approach_edge,
                    required_green_phase=req_green,
                    eta_to_tls_s=round(eta_s, 2) if eta_s is not None else None,
                    starvation_triggered=starvation_triggered,
                )
            )

        # Deterministic tie-breaking: score desc, severity desc, request_time asc, request_id asc
        ranked.sort(
            key=lambda r: (
                -r.score,
                -int(r.request.severity),
                r.request.request_time_s,
                r.request.request_id,
            )
        )
        return ranked

    def _has_downstream_spillback(
        self, tls_id: str, approach_edge: str, snapshot: StateSnapshot
    ) -> bool:
        constraints = self._kb.traffic_rules.global_constraints
        downstream = self._kb.get_downstream_edges(tls_id, approach_edge)
        if not downstream:
            return False
        blocked_count = 0
        for eid in downstream:
            es = snapshot.edges.get(eid)
            if es is None:
                continue
            if (
                es.is_blocked
                or (
                    es.occupancy_pct is not None
                    and es.occupancy_pct >= constraints.downstream_spillback_occupancy_pct
                )
                or (
                    es.halting_count is not None
                    and es.halting_count >= constraints.downstream_spillback_halting_threshold
                )
            ):
                blocked_count += 1
        return blocked_count == len(downstream)

    def build_action_for_request(
        self,
        ranked_req: RankedRequest,
        snapshot: StateSnapshot,
    ) -> SignalAction | None:
        """Build a single clearance-respecting SignalAction for a ranked request, if needed."""
        tls_id = ranked_req.target_tls_id
        approach_edge = ranked_req.approach_edge
        req_green = ranked_req.required_green_phase
        if tls_id is None or approach_edge is None or req_green is None:
            return None

        tls_snap = snapshot.traffic_lights.get(tls_id)
        if tls_snap is None:
            return None

        constraints = self._kb.traffic_rules.global_constraints
        if self._has_downstream_spillback(tls_id, approach_edge, snapshot):
            return None

        curr_phase = tls_snap.current_phase_index
        # Never interrupt clearance phases
        if curr_phase in self._kb.traffic_rules.clearance_phases:
            return None

        # Already green for this approach -> extend if remaining is short and under max_green
        if curr_phase == req_green:
            headroom = constraints.max_green_s - tls_snap.elapsed_in_phase_s
            if tls_snap.remaining_in_phase_s < 10.0 and headroom >= constraints.min_action_duration_s:
                ext_dur = min(12.0, headroom, constraints.max_preemption_duration_s)
                return SignalAction(
                    tls_id=tls_id,
                    action_type=SignalActionType.EXTEND_PHASE,
                    target_phase_index=curr_phase,
                    duration_s=round(ext_dur, 1),
                    target_vehicle_id=ranked_req.request.vehicle_id,
                    target_edge_id=approach_edge,
                )
            return None

        # Opposing green phase -> initiate legal yellow transition if min_green met
        if tls_snap.elapsed_in_phase_s >= constraints.min_green_s:
            legal_next = self._kb.get_legal_transitions(curr_phase)
            yellow_targets = [p for p in legal_next if p != curr_phase]
            if yellow_targets:
                return SignalAction(
                    tls_id=tls_id,
                    action_type=SignalActionType.SET_PHASE,
                    target_phase_index=yellow_targets[0],
                    duration_s=constraints.yellow_clearance_s,
                    target_vehicle_id=ranked_req.request.vehicle_id,
                    target_edge_id=approach_edge,
                )
        return None

    def propose(
        self,
        snapshot: StateSnapshot,
        active_requests: list[EmergencyRequest],
    ) -> ControlProposal:
        ranked = self.rank_requests(snapshot, active_requests)
        if not ranked:
            return ControlProposal(
                proposal_id=f"rule_{uuid.uuid4().hex[:8]}",
                snapshot_id=snapshot.snapshot_id,
                strategy=ControlStrategy.RULE_BASED,
                selected_request_id=None,
                actions=(),
                rationale_codes=(RationaleCode.NO_ACTIVE_EMERGENCY,),
                created_at_sim_time_s=snapshot.simulation_time_s,
            )

        actions: list[SignalAction] = []
        claimed_tls: set[str] = set()
        selected_req_id: str | None = None
        rationales: list[RationaleCode] = []

        for item in ranked:
            if item.target_tls_id is None or item.target_tls_id in claimed_tls:
                continue
            action = self.build_action_for_request(item, snapshot)
            if action is not None:
                actions.append(action)
                claimed_tls.add(item.target_tls_id)
                if selected_req_id is None:
                    selected_req_id = item.request.request_id
                if item.starvation_triggered:
                    rationales.append(RationaleCode.AGING_STARVATION_PREVENTION)
                else:
                    rationales.append(RationaleCode.HIGHEST_SEVERITY)

        if not rationales:
            rationales.append(RationaleCode.NO_ACTIVE_EMERGENCY)

        return ControlProposal(
            proposal_id=f"rule_{uuid.uuid4().hex[:8]}",
            snapshot_id=snapshot.snapshot_id,
            strategy=ControlStrategy.RULE_BASED,
            selected_request_id=selected_req_id or ranked[0].request.request_id,
            actions=tuple(actions),
            rationale_codes=tuple(dict.fromkeys(rationales)),
            evidence={
                "ranked_requests": [
                    {
                        "request_id": r.request.request_id,
                        "vehicle_id": r.request.vehicle_id,
                        "score": r.score,
                        "tls_id": r.target_tls_id,
                        "eta_s": r.eta_to_tls_s,
                    }
                    for r in ranked
                ]
            },
            created_at_sim_time_s=snapshot.simulation_time_s,
        )
