"""Safe fallback controller invoked whenever a proposal is rejected."""

from __future__ import annotations

import uuid

from agents.messages import (
    ControlProposal,
    ControlStrategy,
    RationaleCode,
    StateSnapshot,
)


class FallbackController:
    """Produces a guaranteed-safe no-override proposal leaving SUMO phases intact."""

    def build_safe_fallback(
        self,
        snapshot: StateSnapshot,
        reason: str = "validator_rejected_proposal",
    ) -> ControlProposal:
        return ControlProposal(
            proposal_id=f"fallback_{uuid.uuid4().hex[:8]}",
            snapshot_id=snapshot.snapshot_id,
            strategy=ControlStrategy.RULE_BASED,
            selected_request_id=None,
            actions=(),
            rationale_codes=(RationaleCode.SAFE_FALLBACK_KEEP_PHASE,),
            evidence={"fallback_reason": reason},
            created_at_sim_time_s=snapshot.simulation_time_s,
            llm_used=False,
            llm_fallback_reason=reason,
        )
