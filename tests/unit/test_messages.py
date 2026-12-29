"""unit tests for typed inter-agent message contracts."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agents.messages import (
    AgentReport,
    ControlProposal,
    ControlStrategy,
    EmergencyRequest,
    IntersectionState,
    RationaleCode,
    RequestStatus,
    RouteCandidate,
    SeverityLevel,
    SignalAction,
    SignalActionType,
    ValidationReasonCode,
    ValidationResult,
    ValidationStatus,
    VehicleType,
)


def test_emergency_request_valid_and_roundtrip() -> None:
    req = EmergencyRequest(
        request_id="req_1",
        vehicle_id="amb_1",
        vehicle_type=VehicleType.AMBULANCE,
        severity=SeverityLevel.CRITICAL,
        request_time_s=30.0,
        origin_edge="left0A0",
        destination_edge="C1right1",
        route_edges=("left0A0", "A0B0", "B0C0", "C0C1", "C1right1"),
        status=RequestStatus.ACTIVE,
    )
    raw = req.model_dump_json()
    restored = EmergencyRequest.model_validate_json(raw)
    assert restored == req


def test_emergency_request_rejects_extra_fields_and_bad_severity() -> None:
    with pytest.raises(ValidationError):
        EmergencyRequest(
            request_id="req_1",
            vehicle_id="amb_1",
            vehicle_type=VehicleType.AMBULANCE,
            severity=99,  # type: ignore[arg-type]
            request_time_s=10.0,
            origin_edge="left0A0",
            destination_edge="C1right1",
        )

    with pytest.raises(ValidationError):
        EmergencyRequest.model_validate(
            {
                "request_id": "req_1",
                "vehicle_id": "amb_1",
                "vehicle_type": "ambulance",
                "severity": 5,
                "request_time_s": 10.0,
                "origin_edge": "left0A0",
                "destination_edge": "C1right1",
                "hallucinated_llm_field": "drop_tables",
            }
        )


def test_control_proposal_and_signal_action_validation() -> None:
    action = SignalAction(
        tls_id="A0",
        action_type=SignalActionType.SET_PHASE,
        target_phase_index=0,
        duration_s=20.0,
        target_vehicle_id="amb_1",
    )
    proposal = ControlProposal(
        proposal_id="prop_1",
        snapshot_id="snap_10_abc",
        strategy=ControlStrategy.RULE_BASED,
        selected_request_id="req_1",
        actions=(action,),
        rationale_codes=(RationaleCode.HIGHEST_SEVERITY,),
        created_at_sim_time_s=35.0,
    )
    assert proposal.model_validate_json(proposal.model_dump_json()) == proposal

    # Out-of-bounds duration rejected
    with pytest.raises(ValidationError):
        SignalAction(
            tls_id="A0",
            action_type=SignalActionType.SET_PHASE,
            target_phase_index=0,
            duration_s=999.0,
        )

    # Empty snapshot_id rejected
    with pytest.raises(ValidationError):
        ControlProposal(
            proposal_id="prop_2",
            snapshot_id="   ",
            strategy=ControlStrategy.RULE_BASED,
            created_at_sim_time_s=10.0,
        )


def test_validation_result_and_route_candidate_contracts() -> None:
    res = ValidationResult(
        validation_id="val_1",
        proposal_id="prop_1",
        status=ValidationStatus.REJECTED,
        reason_codes=(ValidationReasonCode.STALE_SNAPSHOT,),
        details=("Snapshot age 8.0s exceeds limit 5.0s",),
        checked_snapshot_id="snap_10_abc",
        validated_at_sim_time_s=43.0,
    )
    assert res.status == ValidationStatus.REJECTED

    infeasible = RouteCandidate(
        route_id="r_none",
        origin_edge="left0A0",
        destination_edge="C1right1",
        edges=(),
        feasible=False,
        infeasible_reason="Road closed",
    )
    assert not infeasible.feasible
    assert infeasible.estimated_travel_time_s is None

    istate = IntersectionState(
        tls_id="A0",
        snapshot_id="snap_1",
        simulation_time_s=5.0,
        current_phase_index=0,
        current_phase_state="GGGrrrGGGrrr",
        elapsed_in_phase_s=5.0,
        remaining_in_phase_s=20.0,
        min_green_s=8.0,
        max_green_s=60.0,
        yellow_clearance_s=3.0,
        all_red_clearance_s=2.0,
    )
    assert istate.tls_id == "A0"

    report = AgentReport(
        agent_id="monitor_1",
        agent_type="traffic_monitor",
        snapshot_id="snap_1",
        simulation_time_s=5.0,
    )
    assert not report.is_stale
