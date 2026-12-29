"""Fixed-time baseline controller (genuine non-preemptive baseline)."""

from __future__ import annotations

import uuid

from agents.messages import (
    ControlProposal,
    ControlStrategy,
    EmergencyRequest,
    RationaleCode,
    StateSnapshot,
)


class FixedTimeController:
    """Respects SUMO's built-in fixed-time signal program without any preemption."""

    def propose(
        self,
        snapshot: StateSnapshot,
        active_requests: list[EmergencyRequest] | None = None,
    ) -> ControlProposal:
        return ControlProposal(
            proposal_id=f"fixed_{uuid.uuid4().hex[:8]}",
            snapshot_id=snapshot.snapshot_id,
            strategy=ControlStrategy.FIXED_TIME,
            selected_request_id=None,
            actions=(),
            rationale_codes=(RationaleCode.FIXED_TIME_BASELINE,),
            evidence={"active_request_count": len(active_requests or ())},
            created_at_sim_time_s=snapshot.simulation_time_s,
        )
