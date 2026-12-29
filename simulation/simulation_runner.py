"""Complete end-to-end simulation runtime loop.

Connects SumoAdapter, KnowledgeBaseRepository, specialist agents,
CentralCoordinatorAgent, SafetyRuleValidator, ActionExecutor, EventLogger,
and MetricsCollector. Always cleans up SUMO in `finally`.
"""

from __future__ import annotations

import platform
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.coordinator_agent import CentralCoordinatorAgent
from agents.emergency_vehicle_agent import EmergencyFleetManager
from agents.intersection_agent import IntersectionAgent
from agents.messages import ControlStrategy, ValidationStatus
from agents.route_agent import RouteAgent
from agents.traffic_monitor_agent import TrafficMonitorAgent
from control.action_executor import ActionExecutor
from evaluation.event_logger import EventLogger
from evaluation.metrics import MetricsCollector
from knowledge_base.repository import KnowledgeBaseRepository, ScenarioEntry
from llm.provider_interface import LLMProvider
from safety.rule_validator import SafetyRuleValidator
from simulation.sumo_adapter import SumoAdapter, SumoRunConfig


@dataclass(frozen=True)
class SimulationRunResult:
    run_id: str
    scenario_id: str
    strategy: ControlStrategy
    seed: int
    kb_version: str
    horizon_s: float
    final_sim_time_s: float
    wall_duration_s: float
    status: str  # "completed" | "failed"
    error: str | None
    metrics: dict[str, Any]
    event_log_path: str | None
    metadata: dict[str, Any]


class SimulationRunner:
    """Executes one reproducible simulation run under a chosen control strategy."""

    def __init__(self, kb: KnowledgeBaseRepository | None = None) -> None:
        self._kb = kb or KnowledgeBaseRepository()

    def run(
        self,
        scenario: ScenarioEntry,
        sumocfg_path: Path,
        strategy: ControlStrategy,
        seed: int = 42,
        step_length_s: float = 1.0,
        decision_interval_s: float = 5.0,
        horizon_s: float | None = None,
        use_gui: bool = False,
        llm_provider: LLMProvider | None = None,
        output_dir: Path | None = None,
    ) -> SimulationRunResult:
        run_id = f"{scenario.scenario_id}_{strategy.value}_s{seed}_{uuid.uuid4().hex[:6]}"
        effective_horizon = float(horizon_s if horizon_s is not None else scenario.horizon_s)
        event_log_path = (output_dir / run_id / "events.jsonl") if output_dir else None
        event_logger = EventLogger(run_id=run_id, output_file=event_log_path)

        fleet = EmergencyFleetManager.from_scenario_vehicles(scenario.emergency_vehicles)
        monitor = TrafficMonitorAgent(self._kb)
        intersections = {
            tls_id: IntersectionAgent(tls_id, self._kb) for tls_id in self._kb.get_tls_ids()
        }
        route_agent = RouteAgent(self._kb)
        coordinator = CentralCoordinatorAgent(
            kb=self._kb,
            route_agent=route_agent,
            strategy=strategy,
            llm_provider=llm_provider,
        )
        validator = SafetyRuleValidator(self._kb)
        metrics = MetricsCollector(
            emergency_vehicle_ids={ev.vehicle_id for ev in scenario.emergency_vehicles}
        )

        run_cfg = SumoRunConfig(
            sumocfg_path=sumocfg_path,
            use_gui=use_gui,
            step_length_s=step_length_s,
            decision_interval_s=decision_interval_s,
            seed=seed,
        )
        adapter = SumoAdapter(run_cfg)
        executor = ActionExecutor(adapter=adapter, validator=validator)

        t_wall_start = time.perf_counter()
        final_sim_t = 0.0
        status = "completed"
        error_msg: str | None = None

        event_logger.log(
            "run_start",
            0.0,
            {
                "scenario_id": scenario.scenario_id,
                "strategy": strategy.value,
                "seed": seed,
                "kb_version": self._kb.kb_version,
                "horizon_s": effective_horizon,
            },
        )

        steps_per_decision = max(1, round(decision_interval_s / step_length_s))
        try:
            adapter.start()
            if scenario.blocked_edges:
                adapter.set_blocked_edges(set(scenario.blocked_edges))

            while True:
                sim_t = adapter.get_simulation_time()
                final_sim_t = sim_t
                if sim_t >= effective_horizon:
                    break

                remaining_steps = max(
                    1,
                    min(
                        steps_per_decision,
                        round((effective_horizon - sim_t) / step_length_s),
                    ),
                )
                adapter.step(remaining_steps)
                snap = adapter.get_snapshot()
                final_sim_t = snap.simulation_time_s
                fleet.observe_all(snap)
                metrics.record_snapshot(snap, fleet.get_all_requests())

                # Dynamic rerouting if scenario has blocked edges on an active EV's remaining route
                if scenario.blocked_edges:
                    blocked_set = set(scenario.blocked_edges)
                    for req in fleet.get_active_requests():
                        veh_snap = snap.vehicles.get(req.vehicle_id)
                        if veh_snap is None or not veh_snap.edge_id or veh_snap.edge_id.startswith(":"):
                            continue
                        rem_route = (
                            veh_snap.route_edges[veh_snap.route_index :]
                            if veh_snap.route_index is not None
                            else veh_snap.route_edges
                        )
                        if any(e in blocked_set for e in rem_route[1:]):
                            candidates = route_agent.find_routes(
                                veh_snap.edge_id,
                                req.destination_edge,
                                snapshot=snap,
                                blocked_edges=blocked_set,
                            )
                            ev_agent = fleet.get_agent(req.vehicle_id)
                            if candidates and candidates[0].feasible:
                                new_edges = candidates[0].edges
                                applied = adapter.apply_validated_reroute(
                                    req.vehicle_id,
                                    new_edges,
                                    reason=f"avoid_blocked:{','.join(sorted(blocked_set))}",
                                )
                                if applied and ev_agent is not None:
                                    ev_agent.update_route(
                                        new_edges, candidates[0].estimated_travel_time_s
                                    )
                                    event_logger.log(
                                        "dynamic_reroute",
                                        snap.simulation_time_s,
                                        {
                                            "vehicle_id": req.vehicle_id,
                                            "blocked_edges": sorted(blocked_set),
                                            "old_route": list(rem_route),
                                            "new_route": list(new_edges),
                                            "estimated_travel_time_s": candidates[0].estimated_travel_time_s,
                                        },
                                    )
                            elif ev_agent is not None:
                                ev_agent.mark_infeasible(
                                    candidates[0].infeasible_reason or "no_detour_available"
                                )

                t_dec_0 = time.perf_counter()
                monitor_rep = monitor.observe(snap)
                inter_reps = [agent.observe(snap) for agent in intersections.values()]
                all_reqs = fleet.get_all_requests()

                decision = coordinator.decide(
                    snapshot=snap,
                    requests=all_reqs,
                    monitor_report=monitor_rep,
                    intersection_reports=inter_reps,
                    current_snapshot_id_fn=lambda sid=snap.snapshot_id: sid,
                )
                outcome = executor.execute_proposal(
                    proposal=decision.proposal,
                    current_snapshot=snap,
                    active_requests=all_reqs,
                )
                dec_wall_s = time.perf_counter() - t_dec_0

                if outcome.validation.status == ValidationStatus.ACCEPTED:
                    for act in outcome.proposal.actions:
                        if act.target_vehicle_id:
                            ev_agent = fleet.get_agent(act.target_vehicle_id)
                            if ev_agent is not None:
                                ev_agent.mark_served(snap.simulation_time_s)

                metrics.record_decision(
                    proposal=decision.proposal,
                    validation=outcome.validation,
                    executed_actions_count=outcome.executed_actions_count,
                    decision_wall_s=dec_wall_s,
                    llm_result=decision.llm_call_result,
                )
                event_logger.log(
                    "decision_cycle",
                    snap.simulation_time_s,
                    {
                        "snapshot_id": snap.snapshot_id,
                        "proposal_id": decision.proposal.proposal_id,
                        "selected_request_id": decision.proposal.selected_request_id,
                        "proposed_actions": len(decision.proposal.actions),
                        "validation_status": outcome.validation.status.value,
                        "validation_reasons": [
                            r.value for r in outcome.validation.reason_codes
                        ],
                        "executed_actions": outcome.executed_actions_count,
                        "used_fallback": outcome.used_fallback,
                        "llm_used": decision.proposal.llm_used,
                        "llm_fallback_reason": decision.proposal.llm_fallback_reason,
                        "selected_candidate_id": decision.proposal.evidence.get(
                            "selected_candidate_id"
                        ),
                        "llm_brief_reason": decision.proposal.evidence.get("llm_brief_reason"),
                        "llm_latency_s": decision.proposal.evidence.get("latency_s"),
                    },
                )

                if snap.min_expected_vehicles <= 0 and final_sim_t > 60.0:
                    break
        except Exception as exc:
            status = "failed"
            error_msg = str(exc)
            event_logger.log("run_error", final_sim_t, {"error": error_msg})
        finally:
            adapter.close()

        wall_duration_s = round(time.perf_counter() - t_wall_start, 3)
        summary_metrics = metrics.summarize()
        event_logger.log(
            "run_end",
            final_sim_t,
            {
                "status": status,
                "wall_duration_s": wall_duration_s,
                "metrics": summary_metrics,
            },
        )

        return SimulationRunResult(
            run_id=run_id,
            scenario_id=scenario.scenario_id,
            strategy=strategy,
            seed=seed,
            kb_version=self._kb.kb_version,
            horizon_s=effective_horizon,
            final_sim_time_s=final_sim_t,
            wall_duration_s=wall_duration_s,
            status=status,
            error=error_msg,
            metrics=summary_metrics,
            event_log_path=str(event_log_path) if event_log_path else None,
            metadata={
                "python_version": platform.python_version(),
                "provider": llm_provider.provider_name if llm_provider else None,
                "model": llm_provider.model_name if llm_provider else None,
                "step_length_s": step_length_s,
                "decision_interval_s": decision_interval_s,
            },
        )
