"""Traffic Monitoring Agent.

Produces timestamped traffic-state reports from read-only StateSnapshots.
Unavailable values remain None (never silently zero) and stale snapshots are flagged.
"""

from __future__ import annotations

from typing import Any

from agents.base import BaseAgent
from agents.messages import AgentReport, StateSnapshot
from knowledge_base.repository import KnowledgeBaseRepository


class TrafficMonitorAgent(BaseAgent):
    """Monitors edge queues, speeds, occupancy, blocked roads, and spillback risk."""

    def __init__(self, kb: KnowledgeBaseRepository, agent_id: str = "traffic_monitor") -> None:
        super().__init__(agent_id=agent_id, agent_type="traffic_monitor")
        self._kb = kb

    def observe(
        self,
        snapshot: StateSnapshot,
        current_sim_time_s: float | None = None,
    ) -> AgentReport:
        now_t = snapshot.simulation_time_s if current_sim_time_s is None else current_sim_time_s
        age_s = now_t - snapshot.simulation_time_s
        is_stale = age_s > snapshot.freshness_limit_seconds or age_s < 0.0

        constraints = self._kb.traffic_rules.global_constraints
        occ_limit = constraints.downstream_spillback_occupancy_pct
        halt_limit = constraints.downstream_spillback_halting_threshold

        missing_fields: list[str] = []
        edge_reports: dict[str, dict[str, Any]] = {}
        congested_edges: list[str] = []
        blocked_edges: list[str] = []

        expected_edges = self._kb.get_edge_ids()
        for eid in expected_edges:
            edge = snapshot.edges.get(eid)
            if edge is None:
                missing_fields.append(f"edge:{eid}")
                edge_reports[eid] = {
                    "vehicle_count": None,
                    "halting_count": None,
                    "mean_speed_mps": None,
                    "occupancy_pct": None,
                    "is_blocked": None,
                    "spillback_risk": None,
                }
                continue

            if edge.halting_count is None:
                missing_fields.append(f"edge:{eid}.halting_count")
            if edge.occupancy_pct is None:
                missing_fields.append(f"edge:{eid}.occupancy_pct")
            if edge.mean_speed_mps is None:
                missing_fields.append(f"edge:{eid}.mean_speed_mps")

            spillback_risk = bool(
                edge.is_blocked
                or (edge.occupancy_pct is not None and edge.occupancy_pct >= occ_limit)
                or (edge.halting_count is not None and edge.halting_count >= halt_limit)
            )
            if spillback_risk:
                congested_edges.append(eid)
            if edge.is_blocked:
                blocked_edges.append(eid)

            edge_reports[eid] = {
                "vehicle_count": edge.vehicle_count,
                "halting_count": edge.halting_count,
                "mean_speed_mps": edge.mean_speed_mps,
                "occupancy_pct": edge.occupancy_pct,
                "is_blocked": edge.is_blocked,
                "spillback_risk": spillback_risk,
            }

        known_queues = [
            e.halting_count for e in snapshot.edges.values() if e.halting_count is not None
        ]
        total_halting = sum(known_queues) if known_queues else None
        max_queue = max(known_queues) if known_queues else None

        return AgentReport(
            agent_id=self.agent_id,
            agent_type=self.agent_type,
            snapshot_id=snapshot.snapshot_id,
            simulation_time_s=snapshot.simulation_time_s,
            is_stale=is_stale,
            missing_data_fields=tuple(missing_fields),
            payload={
                "edge_count_observed": len(snapshot.edges),
                "total_halting_vehicles": total_halting,
                "max_edge_queue": max_queue,
                "congested_edges": sorted(congested_edges),
                "blocked_edges": sorted(blocked_edges),
                "edges": edge_reports,
            },
        )
