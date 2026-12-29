"""unit tests for FixedTimeController and RuleBasedController."""

from __future__ import annotations

from agents.messages import (
    ControlStrategy,
    EmergencyRequest,
    RequestStatus,
    SeverityLevel,
    SignalActionType,
    ValidationStatus,
    VehicleType,
)
from control.fixed_time_controller import FixedTimeController
from control.rule_based_controller import RuleBasedController
from knowledge_base.repository import KnowledgeBaseRepository
from safety.rule_validator import SafetyRuleValidator
from simulation.state_snapshot import (
    SimulationSnapshot,
    TrafficLightSnapshot,
    VehicleSnapshot,
)


def test_fixed_time_controller_emits_no_overrides() -> None:
    ctrl = FixedTimeController()
    snap = SimulationSnapshot(snapshot_id="snap_1", simulation_time_s=10.0, captured_at_step=10)
    prop = ctrl.propose(snap, [])
    assert prop.strategy == ControlStrategy.FIXED_TIME
    assert prop.actions == ()


def test_rule_based_controller_ranks_fairly_and_passes_validator() -> None:
    kb = KnowledgeBaseRepository()
    ctrl = RuleBasedController(kb)
    validator = SafetyRuleValidator(kb)

    # Two competing EVs at A0: amb_starved (severity 2, waiting 50s -> starvation boost!) vs amb_fresh (severity 4, waiting 2s)
    req_starved = EmergencyRequest(
        request_id="req_low_starved",
        vehicle_id="amb_starved",
        vehicle_type=VehicleType.AMBULANCE,
        severity=SeverityLevel.MODERATE,
        request_time_s=10.0,
        origin_edge="left0A0",
        destination_edge="C0right0",
        status=RequestStatus.ACTIVE,
        waiting_time_s=50.0,
    )
    req_fresh = EmergencyRequest(
        request_id="req_high_fresh",
        vehicle_id="amb_fresh",
        vehicle_type=VehicleType.AMBULANCE,
        severity=SeverityLevel.URGENT,
        request_time_s=58.0,
        origin_edge="bottom0A0",
        destination_edge="A1top0",
        status=RequestStatus.ACTIVE,
        waiting_time_s=2.0,
    )
    snap = SimulationSnapshot(
        snapshot_id="snap_60",
        simulation_time_s=60.0,
        captured_at_step=60,
        active_vehicle_ids=("amb_starved", "amb_fresh"),
        vehicles={
            "amb_starved": VehicleSnapshot(
                vehicle_id="amb_starved",
                vehicle_type="ambulance",
                vclass="emergency",
                edge_id="left0A0",
                lane_position_m=120.0,
                speed_mps=2.0,
            ),
            "amb_fresh": VehicleSnapshot(
                vehicle_id="amb_fresh",
                vehicle_type="ambulance",
                vclass="emergency",
                edge_id="bottom0A0",
                lane_position_m=20.0,
                speed_mps=12.0,
            ),
        },
        traffic_lights={
            "A0": TrafficLightSnapshot(
                tls_id="A0",
                program_id="0",
                current_phase_index=0,  # NS green -> amb_starved on left0A0 needs EW green (phase 3)
                current_phase_state="GGGgrrrrGGGgrrrr",
                phase_duration_s=25.0,
                elapsed_in_phase_s=15.0,
                remaining_in_phase_s=10.0,
            )
        },
    )

    prop = ctrl.propose(snap, [req_fresh, req_starved])
    assert prop.selected_request_id == "req_low_starved"
    assert len(prop.actions) == 1
    # Must transition to yellow (phase 1), NOT jump directly to phase 3
    assert prop.actions[0].action_type == SignalActionType.SET_PHASE
    assert prop.actions[0].target_phase_index == 1

    # Must pass SafetyRuleValidator cleanly
    val = validator.validate(prop, snap, active_requests=[req_fresh, req_starved])
    assert val.status == ValidationStatus.ACCEPTED
