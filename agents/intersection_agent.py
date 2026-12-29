"""Intersection Agent (one instance per controlled traffic light).

Reads signal constraints and legal phase transitions from the Knowledge Base.
Reports structured IntersectionState and local candidate options; never changes signals.
"""

from __future__ import annotations

from agents.base import BaseAgent
from agents.messages import (
    AgentReport,
    IntersectionState,
    SignalAction,
    SignalActionType,
    StateSnapshot,
)
from knowledge_base.repository import KnowledgeBaseRepository


class IntersectionAgent(BaseAgent):
    """Logical agent for a single signalized intersection."""

    def __init__(self, tls_id: str, kb: KnowledgeBaseRepository) -> None:
        super().__init__(agent_id=f"intersection_{tls_id}", agent_type="intersection")
        if kb.get_tls_info(tls_id) is None:
            raise ValueError(f"Unknown traffic light ID '{tls_id}' in Knowledge Base.")
        self._tls_id = tls_id
        self._kb = kb

    @property
    def tls_id(self) -> str:
        return self._tls_id

    def build_intersection_state(self, snapshot: StateSnapshot) -> tuple[IntersectionState | None, list[str]]:
        missing: list[str] = []
        tls_snap = snapshot.traffic_lights.get(self._tls_id)
        if tls_snap is None:
            missing.append(f"tls:{self._tls_id}")
            return None, missing

        constraints = self._kb.traffic_rules.global_constraints
        tls_info = self._kb.get_tls_info(self._tls_id)
        assert tls_info is not None

        incoming_edges = sorted({link["from_edge"] for link in tls_info["controlled_links"]})
        outgoing_edges = sorted({link["to_edge"] for link in tls_info["controlled_links"]})

        approach_queues: dict[str, int | None] = {}
        for eid in incoming_edges:
            edge = snapshot.edges.get(eid)
            if edge is None or edge.halting_count is None:
                missing.append(f"approach_queue:{eid}")
                approach_queues[eid] = None
            else:
                approach_queues[eid] = edge.halting_count

        downstream_occ: dict[str, float | None] = {}
        spillback_edges: list[str] = []
        for eid in outgoing_edges:
            edge = snapshot.edges.get(eid)
            if edge is None:
                missing.append(f"downstream:{eid}")
                downstream_occ[eid] = None
                continue
            downstream_occ[eid] = edge.occupancy_pct
            if (
                edge.is_blocked
                or (
                    edge.occupancy_pct is not None
                    and edge.occupancy_pct >= constraints.downstream_spillback_occupancy_pct
                )
                or (
                    edge.halting_count is not None
                    and edge.halting_count >= constraints.downstream_spillback_halting_threshold
                )
            ):
                spillback_edges.append(eid)

        legal_next = self._kb.get_legal_transitions(tls_snap.current_phase_index)

        state = IntersectionState(
            tls_id=self._tls_id,
            snapshot_id=snapshot.snapshot_id,
            simulation_time_s=snapshot.simulation_time_s,
            current_phase_index=tls_snap.current_phase_index,
            current_phase_state=tls_snap.current_phase_state,
            elapsed_in_phase_s=tls_snap.elapsed_in_phase_s,
            remaining_in_phase_s=tls_snap.remaining_in_phase_s,
            min_green_s=constraints.min_green_s,
            max_green_s=constraints.max_green_s,
            yellow_clearance_s=constraints.yellow_clearance_s,
            all_red_clearance_s=constraints.all_red_clearance_s,
            approach_queues=approach_queues,
            downstream_occupancy_pct=downstream_occ,
            spillback_edges=tuple(sorted(spillback_edges)),
            legal_next_phases=legal_next,
            raw_tls=tls_snap,
        )
        return state, missing

    def propose_local_options(self, state: IntersectionState) -> list[SignalAction]:
        """Generate bounded legal local phase options (read-only proposals)."""
        constraints = self._kb.traffic_rules.global_constraints
        options: list[SignalAction] = [
            SignalAction(
                tls_id=self._tls_id,
                action_type=SignalActionType.KEEP_PHASE,
                target_phase_index=state.current_phase_index,
                duration_s=max(constraints.min_action_duration_s, min(state.remaining_in_phase_s or 5.0, constraints.max_action_duration_s)),
            )
        ]

        # If currently in a clearance phase, never interrupt clearance
        if state.current_phase_index in self._kb.traffic_rules.clearance_phases:
            return options

        # If currently in a green phase:
        # 1. Can extend green if elapsed < max_green_s
        if state.elapsed_in_phase_s < constraints.max_green_s:
            ext_dur = min(15.0, constraints.max_green_s - state.elapsed_in_phase_s)
            if ext_dur >= constraints.min_action_duration_s:
                options.append(
                    SignalAction(
                        tls_id=self._tls_id,
                        action_type=SignalActionType.EXTEND_PHASE,
                        target_phase_index=state.current_phase_index,
                        duration_s=ext_dur,
                    )
                )

        # 2. Can initiate legal yellow transition if min_green_s has been met
        if state.elapsed_in_phase_s >= constraints.min_green_s:
            for nxt in state.legal_next_phases:
                if nxt != state.current_phase_index:
                    options.append(
                        SignalAction(
                            tls_id=self._tls_id,
                            action_type=SignalActionType.SET_PHASE,
                            target_phase_index=nxt,
                            duration_s=constraints.yellow_clearance_s,
                        )
                    )
        return options

    def observe(
        self,
        snapshot: StateSnapshot,
        current_sim_time_s: float | None = None,
    ) -> AgentReport:
        now_t = snapshot.simulation_time_s if current_sim_time_s is None else current_sim_time_s
        age_s = now_t - snapshot.simulation_time_s
        is_stale = age_s > snapshot.freshness_limit_seconds or age_s < 0.0

        state, missing = self.build_intersection_state(snapshot)
        options = self.propose_local_options(state) if state is not None else []

        return AgentReport(
            agent_id=self.agent_id,
            agent_type=self.agent_type,
            snapshot_id=snapshot.snapshot_id,
            simulation_time_s=snapshot.simulation_time_s,
            is_stale=is_stale,
            missing_data_fields=tuple(missing),
            payload={
                "intersection_state": state.model_dump(mode="json") if state else None,
                "local_options": [opt.model_dump(mode="json") for opt in options],
            },
        )
