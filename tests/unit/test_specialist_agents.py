"""Unit tests for Phases 7-9 specialist agents (EV, Monitor, Intersection, Route)."""

from __future__ import annotations

from agents.emergency_vehicle_agent import EmergencyFleetManager
from agents.intersection_agent import IntersectionAgent
from agents.messages import (
    EmergencyRequest,
    RequestStatus,
    SeverityLevel,
    VehicleType,
)
from agents.route_agent import RouteAgent
from agents.traffic_monitor_agent import TrafficMonitorAgent
from knowledge_base.repository import KnowledgeBaseRepository
from simulation.state_snapshot import (
    EdgeSnapshot,
    SimulationSnapshot,
    TrafficLightSnapshot,
    VehicleSnapshot,
)


def _make_snapshot(
    sim_t: float = 35.0,
    vehicles: dict[str, VehicleSnapshot] | None = None,
    arrived: tuple[str, ...] = (),
    edges: dict[str, EdgeSnapshot] | None = None,
    tls: dict[str, TrafficLightSnapshot] | None = None,
) -> SimulationSnapshot:
    return SimulationSnapshot(
        snapshot_id=f"snap_{int(sim_t)}",
        simulation_time_s=sim_t,
        captured_at_step=int(sim_t),
        freshness_limit_seconds=5.0,
        active_vehicle_ids=tuple((vehicles or {}).keys()),
        arrived_vehicle_ids=arrived,
        vehicles=vehicles or {},
        edges=edges or {},
        traffic_lights=tls or {},
    )


def test_emergency_vehicle_lifecycle_and_edge_cases() -> None:
    mgr = EmergencyFleetManager(expiration_timeout_s=60.0)
    req = EmergencyRequest(
        request_id="req_1",
        vehicle_id="amb_1",
        vehicle_type=VehicleType.AMBULANCE,
        severity=SeverityLevel.CRITICAL,
        request_time_s=10.0,
        origin_edge="left0A0",
        destination_edge="C1right1",
    )
    assert mgr.register_request(req) is True
    # Duplicate request rejected
    assert mgr.register_request(req) is False

    # Before insertion: remains PENDING, does not fabricate state
    snap_pending = _make_snapshot(sim_t=20.0)
    reports = mgr.observe_all(snap_pending)
    assert reports[0].missing_data_fields == ("vehicle_state",)
    assert mgr.get_agent("amb_1").request.status == RequestStatus.PENDING  # type: ignore[union-attr]

    # Active in simulation
    veh = VehicleSnapshot(
        vehicle_id="amb_1",
        vehicle_type="ambulance",
        vclass="emergency",
        edge_id="left0A0",
        speed_mps=12.0,
        accumulated_waiting_time_s=2.0,
        route_edges=("left0A0", "A0B0"),
    )
    snap_active = _make_snapshot(sim_t=35.0, vehicles={"amb_1": veh})
    mgr.observe_all(snap_active)
    assert mgr.get_agent("amb_1").request.status == RequestStatus.ACTIVE  # type: ignore[union-attr]

    # Arrived -> COMPLETED
    snap_done = _make_snapshot(sim_t=90.0, arrived=("amb_1",))
    mgr.observe_all(snap_done)
    assert mgr.get_agent("amb_1").request.status == RequestStatus.COMPLETED  # type: ignore[union-attr]


def test_emergency_vehicle_expiration_and_disappearance() -> None:
    mgr = EmergencyFleetManager(expiration_timeout_s=30.0)
    req_exp = EmergencyRequest(
        request_id="req_exp",
        vehicle_id="amb_never",
        vehicle_type=VehicleType.AMBULANCE,
        severity=SeverityLevel.HIGH,
        request_time_s=10.0,
        origin_edge="left0A0",
        destination_edge="C1right1",
    )
    mgr.register_request(req_exp)
    mgr.observe_all(_make_snapshot(sim_t=50.0))
    assert mgr.get_agent("amb_never").request.status == RequestStatus.CANCELLED  # type: ignore[union-attr]

    # Vehicle inserted then disappears without arriving
    req_vanish = EmergencyRequest(
        request_id="req_vanish",
        vehicle_id="fire_vanish",
        vehicle_type=VehicleType.FIRE_TRUCK,
        severity=SeverityLevel.CRITICAL,
        request_time_s=10.0,
        origin_edge="bottom0A0",
        destination_edge="C1top2",
    )
    mgr.register_request(req_vanish)
    veh = VehicleSnapshot(vehicle_id="fire_vanish", vehicle_type="fire_truck", vclass="emergency")
    mgr.observe_all(_make_snapshot(sim_t=15.0, vehicles={"fire_vanish": veh}))
    mgr.observe_all(_make_snapshot(sim_t=20.0, vehicles={}))
    assert mgr.get_agent("fire_vanish").request.status == RequestStatus.CANCELLED  # type: ignore[union-attr]


def test_traffic_monitor_unknown_values_and_staleness() -> None:
    kb = KnowledgeBaseRepository()
    monitor = TrafficMonitorAgent(kb)

    # Empty snapshot -> missing edges reported as None, not 0
    snap = _make_snapshot(sim_t=10.0, edges={})
    report = monitor.observe(snap, current_sim_time_s=20.0)
    assert report.is_stale is True
    assert report.payload["total_halting_vehicles"] is None
    assert len(report.missing_data_fields) == 34

    # Congested edge detected
    snap2 = _make_snapshot(
        sim_t=20.0,
        edges={
            "A0B0": EdgeSnapshot(
                edge_id="A0B0",
                vehicle_count=15,
                halting_count=14,
                mean_speed_mps=0.5,
                occupancy_pct=90.0,
                is_blocked=False,
            )
        },
    )
    report2 = monitor.observe(snap2, current_sim_time_s=21.0)
    assert report2.is_stale is False
    assert "A0B0" in report2.payload["congested_edges"]


def test_intersection_agent_options_respect_clearance_and_min_green() -> None:
    kb = KnowledgeBaseRepository()
    agent = IntersectionAgent("A0", kb)

    # Phase 0 (green) with elapsed=10s (>= min_green 8s) -> can keep, extend, or transition to yellow (1)
    snap_green = _make_snapshot(
        sim_t=10.0,
        tls={
            "A0": TrafficLightSnapshot(
                tls_id="A0",
                program_id="0",
                current_phase_index=0,
                current_phase_state="GGGgrrrrGGGgrrrr",
                phase_duration_s=25.0,
                elapsed_in_phase_s=10.0,
                remaining_in_phase_s=15.0,
            )
        },
    )
    rep = agent.observe(snap_green)
    opts = rep.payload["local_options"]
    assert any(o["action_type"] == "set_phase" and o["target_phase_index"] == 1 for o in opts)

    # Phase 1 (yellow clearance) -> must ONLY offer keep_phase
    snap_yellow = _make_snapshot(
        sim_t=26.0,
        tls={
            "A0": TrafficLightSnapshot(
                tls_id="A0",
                program_id="0",
                current_phase_index=1,
                current_phase_state="yyyyrrrryyyyrrrr",
                phase_duration_s=3.0,
                elapsed_in_phase_s=1.0,
                remaining_in_phase_s=2.0,
            )
        },
    )
    rep_y = agent.observe(snap_yellow)
    assert len(rep_y.payload["local_options"]) == 1
    assert rep_y.payload["local_options"][0]["action_type"] == "keep_phase"


def test_route_agent_feasible_blocked_and_infeasible() -> None:
    kb = KnowledgeBaseRepository()
    router = RouteAgent(kb)

    routes = router.find_routes("left0A0", "C1right1")
    assert len(routes) >= 1
    assert routes[0].feasible is True
    assert routes[0].edges[0] == "left0A0"
    assert routes[0].edges[-1] == "C1right1"

    # Blocking A0B0 forces detour via A0A1 -> A1B1 -> B1C1 -> C1right1
    detour = router.find_routes("left0A0", "C1right1", blocked_edges={"A0B0"})
    assert detour[0].feasible is True
    assert "A0B0" not in detour[0].edges

    # Blocking both outgoing interior edges from A0 makes C1right1 unreachable
    no_route = router.find_routes("left0A0", "C1right1", blocked_edges={"A0B0", "A0A1"})
    assert len(no_route) == 1
    assert no_route[0].feasible is False
    assert no_route[0].edges == ()

    # Unknown edge returns structured infeasible
    bad = router.find_routes("UNKNOWN_EDGE", "C1right1")
    assert bad[0].feasible is False
