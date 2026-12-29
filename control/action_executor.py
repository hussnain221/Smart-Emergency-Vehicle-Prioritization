"""Action Executor enforcing mandatory Safety Validator gate."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from agents.messages import (
    ControlProposal,
    EmergencyRequest,
    StateSnapshot,
    ValidationResult,
    ValidationStatus,
)
from safety.fallback_controller import FallbackController
from safety.rule_validator import SafetyRuleValidator
from simulation.state_snapshot import ValidatedSignalCommand
from simulation.sumo_adapter import SumoAdapter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExecutionOutcome:
    proposal: ControlProposal
    validation: ValidationResult
    executed_actions_count: int
    used_fallback: bool


class ActionExecutor:
    """Only path to execute signal proposals: validate first, fallback on reject."""

    def __init__(
        self,
        adapter: SumoAdapter,
        validator: SafetyRuleValidator,
        fallback: FallbackController | None = None,
    ) -> None:
        self._adapter = adapter
        self._validator = validator
        self._fallback = fallback or FallbackController()

    def execute_proposal(
        self,
        proposal: ControlProposal,
        current_snapshot: StateSnapshot,
        current_sim_time_s: float | None = None,
        active_requests: list[EmergencyRequest] | None = None,
    ) -> ExecutionOutcome:
        result = self._validator.validate(
            proposal=proposal,
            current_snapshot=current_snapshot,
            current_sim_time_s=current_sim_time_s,
            active_requests=active_requests,
        )

        if result.status != ValidationStatus.ACCEPTED:
            logger.warning(
                "Proposal %s REJECTED reasons=%s; applying safe fallback.",
                proposal.proposal_id,
                [r.value for r in result.reason_codes],
            )
            fallback_prop = self._fallback.build_safe_fallback(
                current_snapshot,
                reason=",".join(r.value for r in result.reason_codes),
            )
            return ExecutionOutcome(
                proposal=fallback_prop,
                validation=result,
                executed_actions_count=0,
                used_fallback=True,
            )

        executed = 0
        for action in proposal.actions:
            cmd = ValidatedSignalCommand(
                tls_id=action.tls_id,
                target_phase_index=action.target_phase_index,
                duration_s=action.duration_s,
                action_type=action.action_type.value,
                validated=True,
                validation_id=result.validation_id,
            )
            self._adapter.apply_validated_command(cmd)
            executed += 1

        return ExecutionOutcome(
            proposal=proposal,
            validation=result,
            executed_actions_count=executed,
            used_fallback=False,
        )
