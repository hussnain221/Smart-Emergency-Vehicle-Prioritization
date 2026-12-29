"""unit and regression tests for SafetyRuleValidator and ActionExecutor."""

from __future__ import annotations

from unittest.mock import MagicMock

from agents.messages import (
    ControlProposal,
    ControlStrategy,
    EmergencyRequest,
    RequestStatus,
    SeverityLevel,
    SignalAction,
    SignalActionType,
    ValidationReasonCode,
    ValidationStatus,
    VehicleType,
)
from control.action_executor import ActionExecutor
from knowledge_base.repository import KnowledgeBaseRepository
from safety.rule_validator import SafetyRuleValidator
from simulation.state_snapshot import (
    EdgeSnapshot,
    SimulationSnapshot,
    TrafficLightSnapshot,
    VehicleSnapshot,
)


def _base_snapshot(
    sim_t: float = 40.0,
    phase_idx: int = 0,
    elapsed_s: float = 12.0,
    downstream_blocked: bool = False,
) -> SimulationSnapshot:
    return SimulationSnapshot(
        snapshot_id="snap_40",
        simulation_time_s=sim_t,
        captured_at_step=int(sim_t),
        freshness_limit_seconds=5.0,
        active_vehicle_ids=("amb_1",),
        vehicles={
            "amb_1": VehicleSnapshot(
                vehicle_id="amb_1",
                vehicle_type="ambulance",
                vclass="emergency",
                edge_id="left0A0",
                speed_mps=10.0,
            )
        },
        edges={
            "A0B0": EdgeSnapshot(edge_id="A0B0", occupancy_pct=95.0 if downstream_blocked else 20.0, halting_count=15 if downstream_blocked else 1, is_blocked=downstream_blocked),
            "A0A1": EdgeSnapshot(edge_id="A0A1", occupancy_pct=95.0 if downstream_blocked else 20.0, halting_count=15 if downstream_blocked else 1, is_blocked=downstream_blocked),
            "A0bottom0": EdgeSnapshot(edge_id="A0bottom0", occupancy_pct=95.0 if downstream_blocked else 10.0, halting_count=15 if downstream_blocked else 0, is_blocked=downstream_blocked),
        },
        traffic_lights={
            "A0": TrafficLightSnapshot(
                tls_id="A0",
                program_id="0",
                current_phase_index=phase_idx,
                current_phase_state="GGGgrrrrGGGgrrrr",
                phase_duration_s=25.0,
                elapsed_in_phase_s=elapsed_s,
                remaining_in_phase_s=max(0.0, 25.0 - elapsed_s),
            )
        },
    )


def _active_req() -> list[EmergencyRequest]:
    return [
        EmergencyRequest(
            request_id="req_1",
            vehicle_id="amb_1",
            vehicle_type=VehicleType.AMBULANCE,
            severity=SeverityLevel.CRITICAL,
            request_time_s=30.0,
            origin_edge="left0A0",
            destination_edge="C1right1",
            status=RequestStatus.ACTIVE,
        )
    ]


def test_validator_accepts_legal_yellow_transition() -> None:
    kb = KnowledgeBaseRepository()
    validator = SafetyRuleValidator(kb)
    snap = _base_snapshot(phase_idx=0, elapsed_s=12.0)

    proposal = ControlProposal(
        proposal_id="p_ok",
        snapshot_id="snap_40",
        strategy=ControlStrategy.RULE_BASED,
        actions=(
            SignalAction(
                tls_id="A0",
                action_type=SignalActionType.SET_PHASE,
                target_phase_index=1,  # legal NS green -> NS yellow
                duration_s=3.0,
                target_vehicle_id="amb_1",
                target_edge_id="left0A0",
            ),
        ),
        created_at_sim_time_s=40.0,
    )
    res = validator.validate(proposal, snap, active_requests=_active_req())
    assert res.status == ValidationStatus.ACCEPTED
    assert res.reason_codes == (ValidationReasonCode.OK,)


def test_validator_rejects_every_safety_violation() -> None:
    kb = KnowledgeBaseRepository()
    validator = SafetyRuleValidator(kb)
    snap = _base_snapshot(phase_idx=0, elapsed_s=12.0)

    # 1. Stale snapshot & mismatch
    p_stale = ControlProposal(
        proposal_id="p_stale",
        snapshot_id="snap_old",
        strategy=ControlStrategy.LLM_ASSISTED,
        created_at_sim_time_s=30.0,
    )
    res_stale = validator.validate(p_stale, snap, current_sim_time_s=50.0)
    assert res_stale.status == ValidationStatus.REJECTED
    assert ValidationReasonCode.SNAPSHOT_MISMATCH in res_stale.reason_codes
    assert ValidationReasonCode.STALE_SNAPSHOT in res_stale.reason_codes

    # 2. Illegal direct green-to-green jump (0 -> 3 skipping yellow/all-red)
    p_jump = ControlProposal(
        proposal_id="p_jump",
        snapshot_id="snap_40",
        strategy=ControlStrategy.LLM_ASSISTED,
        actions=(
            SignalAction(
                tls_id="A0",
                action_type=SignalActionType.SET_PHASE,
                target_phase_index=3,
                duration_s=15.0,
            ),
        ),
        created_at_sim_time_s=40.0,
    )
    res_jump = validator.validate(p_jump, snap)
    assert ValidationReasonCode.ILLEGAL_PHASE_TRANSITION in res_jump.reason_codes

    # 3. Minimum green violation (elapsed=3s < 8s)
    snap_short = _base_snapshot(phase_idx=0, elapsed_s=3.0)
    p_min = ControlProposal(
        proposal_id="p_min",
        snapshot_id="snap_40",
        strategy=ControlStrategy.RULE_BASED,
        actions=(
            SignalAction(
                tls_id="A0",
                action_type=SignalActionType.SET_PHASE,
                target_phase_index=1,
                duration_s=3.0,
            ),
        ),
        created_at_sim_time_s=40.0,
    )
    assert ValidationReasonCode.MIN_GREEN_VIOLATION in validator.validate(p_min, snap_short).reason_codes

    # 4. Clearance interruption (currently in yellow phase 1)
    snap_yellow = _base_snapshot(phase_idx=1, elapsed_s=1.0)
    p_clr = ControlProposal(
        proposal_id="p_clr",
        snapshot_id="snap_40",
        strategy=ControlStrategy.LLM_ASSISTED,
        actions=(
            SignalAction(
                tls_id="A0",
                action_type=SignalActionType.SET_PHASE,
                target_phase_index=3,
                duration_s=10.0,
            ),
        ),
        created_at_sim_time_s=40.0,
    )
    assert ValidationReasonCode.CLEARANCE_VIOLATION in validator.validate(p_clr, snap_yellow).reason_codes

    # 5. Unknown TLS ID and unknown phase index
    p_unk = ControlProposal(
        proposal_id="p_unk",
        snapshot_id="snap_40",
        strategy=ControlStrategy.LLM_ASSISTED,
        actions=(
            SignalAction(
                tls_id="FAKE_TLS",
                action_type=SignalActionType.SET_PHASE,
                target_phase_index=1,
                duration_s=5.0,
            ),
            SignalAction(
                tls_id="A0",
                action_type=SignalActionType.SET_PHASE,
                target_phase_index=99,
                duration_s=5.0,
            ),
        ),
        created_at_sim_time_s=40.0,
    )
    res_unk = validator.validate(p_unk, snap)
    assert ValidationReasonCode.UNKNOWN_TLS_ID in res_unk.reason_codes
    assert ValidationReasonCode.UNKNOWN_PHASE_INDEX in res_unk.reason_codes

    # 6. Missing/completed vehicle
    p_veh = ControlProposal(
        proposal_id="p_veh",
        snapshot_id="snap_40",
        strategy=ControlStrategy.RULE_BASED,
        actions=(
            SignalAction(
                tls_id="A0",
                action_type=SignalActionType.SET_PHASE,
                target_phase_index=1,
                duration_s=3.0,
                target_vehicle_id="completed_amb",
            ),
        ),
        created_at_sim_time_s=40.0,
    )
    assert (
        ValidationReasonCode.INACTIVE_OR_MISSING_VEHICLE
        in validator.validate(p_veh, snap, active_requests=_active_req()).reason_codes
    )

    # 7. Downstream spillback
    snap_full = _base_snapshot(phase_idx=0, elapsed_s=12.0, downstream_blocked=True)
    p_spill = ControlProposal(
        proposal_id="p_spill",
        snapshot_id="snap_40",
        strategy=ControlStrategy.RULE_BASED,
        actions=(
            SignalAction(
                tls_id="A0",
                action_type=SignalActionType.SET_PHASE,
                target_phase_index=1,
                duration_s=3.0,
                target_vehicle_id="amb_1",
                target_edge_id="left0A0",
            ),
        ),
        created_at_sim_time_s=40.0,
    )
    assert (
        ValidationReasonCode.DOWNSTREAM_SPILLBACK_RISK
        in validator.validate(p_spill, snap_full, active_requests=_active_req()).reason_codes
    )

    # 8. Conflicting simultaneous actions on same TLS
    p_conf = ControlProposal(
        proposal_id="p_conf",
        snapshot_id="snap_40",
        strategy=ControlStrategy.LLM_ASSISTED,
        actions=(
            SignalAction(tls_id="A0", action_type=SignalActionType.SET_PHASE, target_phase_index=1, duration_s=3.0),
            SignalAction(tls_id="A0", action_type=SignalActionType.EXTEND_PHASE, target_phase_index=0, duration_s=10.0),
        ),
        created_at_sim_time_s=40.0,
    )
    assert ValidationReasonCode.CONFLICTING_SIMULTANEOUS_GREEN in validator.validate(p_conf, snap).reason_codes


def test_regression_invalid_proposal_never_reaches_adapter() -> None:
    """Regression test proving invalid proposals cannot reach SumoAdapter.apply_validated_command."""
    kb = KnowledgeBaseRepository()
    validator = SafetyRuleValidator(kb)
    mock_adapter = MagicMock()
    executor = ActionExecutor(adapter=mock_adapter, validator=validator)

    snap = _base_snapshot(phase_idx=0, elapsed_s=12.0)
    illegal = ControlProposal(
        proposal_id="p_illegal",
        snapshot_id="snap_40",
        strategy=ControlStrategy.LLM_ASSISTED,
        actions=(
            SignalAction(
                tls_id="A0",
                action_type=SignalActionType.SET_PHASE,
                target_phase_index=3,  # illegal jump skipping yellow
                duration_s=15.0,
            ),
        ),
        created_at_sim_time_s=40.0,
    )
    outcome = executor.execute_proposal(illegal, snap)
    assert outcome.used_fallback is True
    assert outcome.executed_actions_count == 0
    mock_adapter.apply_validated_command.assert_not_called()
