"""Independent deterministic Safety / Rule Validator.

Every ControlProposal must pass through this validator before any command
can reach SumoAdapter. Never trusts LLM output or skips SUMO clearance phases.
"""

from __future__ import annotations

import uuid

from agents.messages import (
    ControlProposal,
    ControlStrategy,
    EmergencyRequest,
    RequestStatus,
    SignalActionType,
    StateSnapshot,
    ValidationReasonCode,
    ValidationResult,
    ValidationStatus,
)
from knowledge_base.repository import KnowledgeBaseRepository

ALLOWED_STRATEGIES = {
    ControlStrategy.FIXED_TIME,
    ControlStrategy.RULE_BASED,
    ControlStrategy.LLM_ASSISTED,
}


class SafetyRuleValidator:
    """Mandatory deterministic safety gate between proposals and TraCI execution."""

    def __init__(self, kb: KnowledgeBaseRepository) -> None:
        self._kb = kb

    def validate(
        self,
        proposal: ControlProposal,
        current_snapshot: StateSnapshot,
        current_sim_time_s: float | None = None,
        active_requests: list[EmergencyRequest] | None = None,
    ) -> ValidationResult:
        now_t = (
            current_snapshot.simulation_time_s
            if current_sim_time_s is None
            else current_sim_time_s
        )
        reasons: list[ValidationReasonCode] = []
        details: list[str] = []

        # 1. Strategy check
        if proposal.strategy not in ALLOWED_STRATEGIES:
            reasons.append(ValidationReasonCode.DISALLOWED_STRATEGY)
            details.append(f"Disallowed strategy: {proposal.strategy}")

        # 2. Snapshot ID match and freshness
        if proposal.snapshot_id != current_snapshot.snapshot_id:
            reasons.append(ValidationReasonCode.SNAPSHOT_MISMATCH)
            details.append(
                f"Proposal snapshot '{proposal.snapshot_id}' != current '{current_snapshot.snapshot_id}'."
            )

        age_s = now_t - current_snapshot.simulation_time_s
        freshness_limit = min(
            current_snapshot.freshness_limit_seconds,
            self._kb.traffic_rules.global_constraints.snapshot_freshness_limit_s,
        )
        if age_s > freshness_limit or age_s < 0.0:
            reasons.append(ValidationReasonCode.STALE_SNAPSHOT)
            details.append(f"Snapshot age {age_s:.2f}s exceeds freshness limit {freshness_limit:.2f}s.")

        # 3. Validate each action
        constraints = self._kb.traffic_rules.global_constraints
        clearance_phases = set(self._kb.traffic_rules.clearance_phases)
        seen_tls: set[str] = set()
        active_req_by_veh = {
            r.vehicle_id: r
            for r in (active_requests or [])
            if r.status in (RequestStatus.ACTIVE, RequestStatus.SERVED)
        }

        for action in proposal.actions:
            # Conflicting simultaneous actions on the same TLS
            if action.tls_id in seen_tls:
                reasons.append(ValidationReasonCode.CONFLICTING_SIMULTANEOUS_GREEN)
                details.append(f"Multiple actions target same TLS '{action.tls_id}'.")
                continue
            seen_tls.add(action.tls_id)

            # TLS ID must exist in KB and live snapshot
            tls_rule = self._kb.traffic_rules.intersections.get(action.tls_id)
            tls_snap = current_snapshot.traffic_lights.get(action.tls_id)
            if tls_rule is None or tls_snap is None:
                reasons.append(ValidationReasonCode.UNKNOWN_TLS_ID)
                details.append(f"Unknown or unobservable TLS ID '{action.tls_id}'.")
                continue

            # Target phase must exist
            if not (0 <= action.target_phase_index < tls_rule.phase_count):
                reasons.append(ValidationReasonCode.UNKNOWN_PHASE_INDEX)
                details.append(
                    f"Phase {action.target_phase_index} out of range [0, {tls_rule.phase_count}) for '{action.tls_id}'."
                )
                continue

            # Duration bounds check
            if not (
                constraints.min_action_duration_s
                <= action.duration_s
                <= constraints.max_action_duration_s
            ):
                reasons.append(ValidationReasonCode.DURATION_OUT_OF_BOUNDS)
                details.append(
                    f"Action duration {action.duration_s}s outside "
                    f"[{constraints.min_action_duration_s}, {constraints.max_action_duration_s}]s."
                )

            # Target vehicle must still be active in simulation (not completed/missing)
            if action.target_vehicle_id is not None:
                veh_in_snap = action.target_vehicle_id in current_snapshot.vehicles
                req_inactive = (
                    active_requests is not None
                    and action.target_vehicle_id not in active_req_by_veh
                )
                if not veh_in_snap or req_inactive:
                    reasons.append(ValidationReasonCode.INACTIVE_OR_MISSING_VEHICLE)
                    details.append(
                        f"Target vehicle '{action.target_vehicle_id}' is missing or no longer active."
                    )

            if action.action_type == SignalActionType.KEEP_PHASE:
                continue

            curr_phase = tls_snap.current_phase_index

            # Never interrupt yellow or all-red clearance phases
            if curr_phase in clearance_phases:
                reasons.append(ValidationReasonCode.CLEARANCE_VIOLATION)
                details.append(
                    f"Cannot interrupt clearance phase {curr_phase} at TLS '{action.tls_id}'."
                )
                continue

            # Legal phase transition check (prevents skipping yellow/all-red)
            legal_next = self._kb.get_legal_transitions(curr_phase)
            if action.target_phase_index not in legal_next:
                reasons.append(ValidationReasonCode.ILLEGAL_PHASE_TRANSITION)
                details.append(
                    f"Illegal transition {curr_phase} -> {action.target_phase_index} at '{action.tls_id}' "
                    f"(allowed: {legal_next})."
                )
                continue

            # Minimum green check before leaving current green phase
            if (
                action.target_phase_index != curr_phase
                and tls_snap.elapsed_in_phase_s < constraints.min_green_s
            ):
                reasons.append(ValidationReasonCode.MIN_GREEN_VIOLATION)
                details.append(
                    f"TLS '{action.tls_id}' elapsed green {tls_snap.elapsed_in_phase_s:.1f}s "
                    f"< min_green {constraints.min_green_s:.1f}s."
                )

            # Maximum green check when extending
            if (
                action.action_type == SignalActionType.EXTEND_PHASE
                and tls_snap.elapsed_in_phase_s + action.duration_s > constraints.max_green_s
            ):
                reasons.append(ValidationReasonCode.DURATION_OUT_OF_BOUNDS)
                details.append(
                    f"Extending TLS '{action.tls_id}' would exceed max_green {constraints.max_green_s:.1f}s."
                )

            # Movement permission & downstream spillback check if target_edge_id provided
            if action.target_edge_id is not None:
                expected_green = self._kb.get_green_phase_for_approach(
                    action.tls_id, action.target_edge_id
                )
                if expected_green is None:
                    reasons.append(ValidationReasonCode.MOVEMENT_NOT_PERMITTED)
                    details.append(
                        f"Approach edge '{action.target_edge_id}' is not controlled by TLS '{action.tls_id}'."
                    )
                else:
                    downstream_edges = self._kb.get_downstream_edges(
                        action.tls_id, action.target_edge_id
                    )
                    if downstream_edges:
                        blocked_or_full = 0
                        for ds_eid in downstream_edges:
                            ds_snap = current_snapshot.edges.get(ds_eid)
                            if ds_snap is None:
                                continue
                            if (
                                ds_snap.is_blocked
                                or (
                                    ds_snap.occupancy_pct is not None
                                    and ds_snap.occupancy_pct
                                    >= constraints.downstream_spillback_occupancy_pct
                                )
                                or (
                                    ds_snap.halting_count is not None
                                    and ds_snap.halting_count
                                    >= constraints.downstream_spillback_halting_threshold
                                )
                            ):
                                blocked_or_full += 1
                        if blocked_or_full == len(downstream_edges):
                            reasons.append(ValidationReasonCode.DOWNSTREAM_SPILLBACK_RISK)
                            details.append(
                                f"All downstream edges {downstream_edges} from '{action.target_edge_id}' "
                                f"at '{action.tls_id}' are congested or blocked."
                            )

        # Deduplicate reason codes preserving order
        unique_reasons = tuple(dict.fromkeys(reasons))
        if unique_reasons:
            return ValidationResult(
                validation_id=f"val_{uuid.uuid4().hex[:8]}",
                proposal_id=proposal.proposal_id,
                status=ValidationStatus.REJECTED,
                reason_codes=unique_reasons,
                details=tuple(details),
                checked_snapshot_id=current_snapshot.snapshot_id,
                validated_at_sim_time_s=now_t,
            )

        return ValidationResult(
            validation_id=f"val_{uuid.uuid4().hex[:8]}",
            proposal_id=proposal.proposal_id,
            status=ValidationStatus.ACCEPTED,
            reason_codes=(ValidationReasonCode.OK,),
            details=(),
            checked_snapshot_id=current_snapshot.snapshot_id,
            validated_at_sim_time_s=now_t,
        )
