"""Metrics collection separating SUMO simulation time from wall-clock time.

Missing or zero-vehicle metrics are reported as None (never misleading 0.0).
"""

from __future__ import annotations

import statistics
from typing import Any

from agents.messages import (
    ControlProposal,
    EmergencyRequest,
    StateSnapshot,
    ValidationResult,
    ValidationStatus,
)
from llm.provider_interface import LLMCallResult


class MetricsCollector:
    """Accumulates per-step vehicle, queue, validator, and LLM metrics for one run."""

    def __init__(self, emergency_vehicle_ids: set[str]) -> None:
        self._ev_ids = set(emergency_vehicle_ids)
        self._depart_sim_s: dict[str, float] = {}
        self._arrive_sim_s: dict[str, float] = {}
        self._last_waiting_s: dict[str, float] = {}
        self._request_time_s: dict[str, float] = {}
        self._first_served_sim_s: dict[str, float] = {}
        self._teleported_ids: set[str] = set()
        self._seen_vehicle_ids: set[str] = set()

        self._total_queue_samples: list[int] = []
        self._max_edge_queue_samples: list[int] = []

        self._validator_checks = 0
        self._validator_rejections = 0
        self._actions_executed = 0

        self._llm_calls = 0
        self._llm_failures = 0
        self._llm_fallbacks = 0
        self._llm_latencies_wall_s: list[float] = []
        self._decision_latencies_wall_s: list[float] = []

    def record_snapshot(
        self,
        snapshot: StateSnapshot,
        requests: list[EmergencyRequest],
    ) -> None:
        sim_t = snapshot.simulation_time_s
        for req in requests:
            self._request_time_s.setdefault(req.vehicle_id, req.request_time_s)
            if req.served_at_s is not None and req.vehicle_id not in self._first_served_sim_s:
                self._first_served_sim_s[req.vehicle_id] = req.served_at_s

        for vid in snapshot.departed_vehicle_ids:
            self._depart_sim_s.setdefault(vid, sim_t)
            self._seen_vehicle_ids.add(vid)

        for vid, veh in snapshot.vehicles.items():
            self._depart_sim_s.setdefault(vid, sim_t)
            self._seen_vehicle_ids.add(vid)
            if veh.accumulated_waiting_time_s is not None:
                self._last_waiting_s[vid] = veh.accumulated_waiting_time_s

        for vid in snapshot.arrived_vehicle_ids:
            self._arrive_sim_s.setdefault(vid, sim_t)
            self._seen_vehicle_ids.add(vid)

        for vid in snapshot.teleported_vehicle_ids:
            self._teleported_ids.add(vid)

        known_queues = [
            e.halting_count for e in snapshot.edges.values() if e.halting_count is not None
        ]
        if known_queues:
            self._total_queue_samples.append(sum(known_queues))
            self._max_edge_queue_samples.append(max(known_queues))

    def record_decision(
        self,
        proposal: ControlProposal,
        validation: ValidationResult,
        executed_actions_count: int,
        decision_wall_s: float,
        llm_result: LLMCallResult | None = None,
    ) -> None:
        self._decision_latencies_wall_s.append(decision_wall_s)
        self._validator_checks += 1
        if validation.status == ValidationStatus.REJECTED:
            self._validator_rejections += 1
        self._actions_executed += executed_actions_count

        if llm_result is not None:
            self._llm_calls += 1
            self._llm_latencies_wall_s.append(llm_result.latency_s)
            if not llm_result.succeeded:
                self._llm_failures += 1
        if proposal.llm_fallback_reason is not None:
            self._llm_fallbacks += 1

    @staticmethod
    def _safe_mean(values: list[float]) -> float | None:
        return round(statistics.fmean(values), 3) if values else None

    def summarize(self) -> dict[str, Any]:
        ev_travel: list[float] = []
        ev_wait: list[float] = []
        ev_priority_latency: list[float] = []
        normal_travel: list[float] = []
        normal_wait: list[float] = []

        for vid in self._seen_vehicle_ids:
            is_ev = vid in self._ev_ids
            if vid in self._arrive_sim_s and vid in self._depart_sim_s:
                tt = max(0.0, self._arrive_sim_s[vid] - self._depart_sim_s[vid])
                if is_ev:
                    ev_travel.append(tt)
                else:
                    normal_travel.append(tt)
            if vid in self._last_waiting_s:
                if is_ev:
                    ev_wait.append(self._last_waiting_s[vid])
                else:
                    normal_wait.append(self._last_waiting_s[vid])
            if is_ev and vid in self._first_served_sim_s and vid in self._request_time_s:
                ev_priority_latency.append(
                    max(0.0, self._first_served_sim_s[vid] - self._request_time_s[vid])
                )

        normal_seen = [v for v in self._seen_vehicle_ids if v not in self._ev_ids]
        normal_completed = [v for v in normal_seen if v in self._arrive_sim_s]
        ev_completed = [v for v in self._ev_ids if v in self._arrive_sim_s]

        return {
            "ev_total_count": len(self._ev_ids),
            "ev_completed_count": len(ev_completed),
            "ev_mean_travel_time_sim_s": self._safe_mean(ev_travel),
            "ev_mean_waiting_time_sim_s": self._safe_mean(ev_wait),
            "ev_mean_request_to_priority_latency_sim_s": self._safe_mean(ev_priority_latency),
            "normal_seen_count": len(normal_seen),
            "normal_completed_count": len(normal_completed),
            "normal_unfinished_count": len(normal_seen) - len(normal_completed),
            "normal_mean_travel_time_sim_s": self._safe_mean(normal_travel),
            "normal_mean_waiting_time_sim_s": self._safe_mean(normal_wait),
            "throughput_vehicles": len(self._arrive_sim_s),
            "avg_total_queue_vehicles": self._safe_mean([float(q) for q in self._total_queue_samples]),
            "max_edge_queue_vehicles": max(self._max_edge_queue_samples)
            if self._max_edge_queue_samples
            else None,
            "teleport_count": len(self._teleported_ids),
            "validator_checks": self._validator_checks,
            "validator_rejected_count": self._validator_rejections,
            "validator_rejection_rate": round(
                self._validator_rejections / self._validator_checks, 4
            )
            if self._validator_checks
            else None,
            "actions_executed_count": self._actions_executed,
            "mean_decision_latency_wall_s": self._safe_mean(self._decision_latencies_wall_s),
            "llm_calls_count": self._llm_calls,
            "llm_failure_count": self._llm_failures,
            "llm_fallback_count": self._llm_fallbacks,
            "llm_mean_latency_wall_s": self._safe_mean(self._llm_latencies_wall_s),
        }
