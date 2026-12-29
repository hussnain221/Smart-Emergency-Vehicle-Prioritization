"""Single TraCI adapter owning all SUMO lifecycle and state-access operations.

No agent or controller outside this module may import or call `traci`.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from scripts.generate_network import resolve_sumo_binary
from simulation.state_snapshot import (
    EdgeSnapshot,
    SimulationSnapshot,
    TrafficLightSnapshot,
    ValidatedSignalCommand,
    VehicleSnapshot,
)

logger = logging.getLogger(__name__)


class SumoAdapterError(RuntimeError):
    """Base exception for SUMO / TraCI adapter failures."""


class UnvalidatedCommandError(SumoAdapterError):
    """Raised if caller attempts to execute a signal command without validation."""


@dataclass(frozen=True)
class SumoRunConfig:
    sumocfg_path: Path
    use_gui: bool = False
    step_length_s: float = 1.0
    decision_interval_s: float = 5.0
    freshness_limit_s: float = 5.0
    seed: int | None = None
    additional_args: tuple[str, ...] = ()
    label: str | None = None


class SumoAdapter:
    """Owns all TraCI calls: start, step, snapshot, validated execution, and cleanup."""

    def __init__(
        self,
        config: SumoRunConfig,
        traci_module: Any | None = None,
    ) -> None:
        self._config = config
        self._traci_override = traci_module
        self._conn: Any | None = None
        self._label: str = config.label or f"sumo_{uuid.uuid4().hex[:8]}"
        self._running: bool = False
        self._step_count: int = 0
        self._phase_entered_at: dict[str, tuple[int, float]] = {}
        self._blocked_edges: set[str] = set()
        self._all_edge_ids: tuple[str, ...] = ()
        self._all_tls_ids: tuple[str, ...] = ()
        self._edge_lane_ids: dict[str, tuple[str, ...]] = {}
        self._tls_controlled_lanes: dict[str, tuple[str, ...]] = {}
        self._pending_departed: list[str] = []
        self._pending_arrived: list[str] = []
        self._pending_teleported: list[str] = []

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def config(self) -> SumoRunConfig:
        return self._config

    def _get_traci(self) -> Any:
        if self._traci_override is not None:
            return self._traci_override
        try:
            import traci  # type: ignore[import-untyped]
        except ImportError as exc:
            raise SumoAdapterError("traci package is not installed.") from exc
        return traci

    def start(self) -> None:
        """Start SUMO or SUMO-GUI and establish a TraCI connection."""
        if self._running:
            raise SumoAdapterError("SUMO simulation is already running.")

        cfg_path = Path(self._config.sumocfg_path)
        if not cfg_path.is_file():
            raise SumoAdapterError(f"SUMO config file not found: {cfg_path}")

        if self._config.step_length_s <= 0:
            raise SumoAdapterError("step_length_s must be positive.")
        if self._config.decision_interval_s < self._config.step_length_s:
            raise SumoAdapterError("decision_interval_s must be >= step_length_s.")

        traci = self._get_traci()
        binary_name = "sumo-gui" if self._config.use_gui else "sumo"
        binary = resolve_sumo_binary(binary_name) if self._traci_override is None else binary_name

        cmd = [
            binary,
            "-c",
            str(cfg_path),
            "--step-length",
            str(self._config.step_length_s),
            "--no-step-log",
            "true",
            "--no-warnings",
            "false",
        ]
        if self._config.seed is not None:
            cmd.extend(["--seed", str(self._config.seed)])
        cmd.extend(self._config.additional_args)

        try:
            traci.start(cmd, label=self._label)
            self._conn = traci.getConnection(self._label)
            self._running = True
            self._step_count = 0
            self._phase_entered_at.clear()
            raw_edges = self._conn.edge.getIDList()
            # Filter out internal junction edges starting with ':'
            self._all_edge_ids = tuple(sorted(e for e in raw_edges if not e.startswith(":")))
            self._all_tls_ids = tuple(sorted(self._conn.trafficlight.getIDList()))
            self._edge_lane_ids = {
                eid: tuple(f"{eid}_{idx}" for idx in range(int(self._conn.edge.getLaneNumber(eid))))
                for eid in self._all_edge_ids
            }
            self._tls_controlled_lanes = {
                tls_id: tuple(self._conn.trafficlight.getControlledLanes(tls_id))
                for tls_id in self._all_tls_ids
            }
            self._pending_departed.clear()
            self._pending_arrived.clear()
            self._pending_teleported.clear()
            sim_t = float(self._conn.simulation.getTime())
            for tls_id in self._all_tls_ids:
                phase_idx = int(self._conn.trafficlight.getPhase(tls_id))
                self._phase_entered_at[tls_id] = (phase_idx, sim_t)
            logger.info(
                "Started SUMO session label=%s gui=%s edges=%d tls=%d",
                self._label,
                self._config.use_gui,
                len(self._all_edge_ids),
                len(self._all_tls_ids),
            )
        except Exception as exc:
            self._running = False
            self._conn = None
            raise SumoAdapterError(f"Failed to start SUMO ({binary}): {exc}") from exc

    def _require_conn(self) -> Any:
        if not self._running or self._conn is None:
            raise SumoAdapterError("SUMO simulation is not running.")
        return self._conn

    def get_simulation_time(self) -> float:
        conn = self._require_conn()
        try:
            return float(conn.simulation.getTime())
        except Exception as exc:
            self._running = False
            raise SumoAdapterError(f"TraCI connection lost reading simulation time: {exc}") from exc

    def step(self, num_steps: int = 1) -> float:
        """Advance SUMO by `num_steps` simulation steps and return current simulation time."""
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1.")
        conn = self._require_conn()
        try:
            for _ in range(num_steps):
                conn.simulationStep()
                self._step_count += 1
                sim_t = float(conn.simulation.getTime())
                self._pending_departed.extend(conn.simulation.getDepartedIDList())
                self._pending_arrived.extend(conn.simulation.getArrivedIDList())
                self._pending_teleported.extend(conn.simulation.getStartingTeleportIDList())
                for tls_id in self._all_tls_ids:
                    phase_idx = int(conn.trafficlight.getPhase(tls_id))
                    prev = self._phase_entered_at.get(tls_id)
                    if prev is None or prev[0] != phase_idx:
                        self._phase_entered_at[tls_id] = (phase_idx, sim_t)
            return float(conn.simulation.getTime())
        except Exception as exc:
            self._running = False
            raise SumoAdapterError(f"SUMO exited or TraCI disconnected during step: {exc}") from exc

    def step_decision_interval(self) -> float:
        """Advance SUMO by one configured decision interval."""
        steps = max(1, round(self._config.decision_interval_s / self._config.step_length_s))
        return self.step(steps)

    def has_vehicle(self, vehicle_id: str) -> bool:
        conn = self._require_conn()
        return vehicle_id in conn.vehicle.getIDList()

    def get_vehicle_route(self, vehicle_id: str) -> list[str] | None:
        conn = self._require_conn()
        if vehicle_id not in conn.vehicle.getIDList():
            return None
        return list(conn.vehicle.getRoute(vehicle_id))

    def set_blocked_edges(self, edge_ids: set[str]) -> None:
        """Mark simulated blocked edges for snapshot reporting (no real-world effect)."""
        self._blocked_edges = set(edge_ids)

    def get_snapshot(self) -> SimulationSnapshot:
        """Capture an immutable, read-only snapshot of vehicles, edges, and traffic lights."""
        conn = self._require_conn()
        try:
            sim_t = float(conn.simulation.getTime())
            active_ids = tuple(sorted(conn.vehicle.getIDList()))
            departed_ids = tuple(
                sorted(set(self._pending_departed) | set(conn.simulation.getDepartedIDList()))
            )
            arrived_ids = tuple(
                sorted(set(self._pending_arrived) | set(conn.simulation.getArrivedIDList()))
            )
            teleported_ids = tuple(
                sorted(
                    set(self._pending_teleported) | set(conn.simulation.getStartingTeleportIDList())
                )
            )
            self._pending_departed.clear()
            self._pending_arrived.clear()
            self._pending_teleported.clear()
            min_expected = int(conn.simulation.getMinExpectedNumber())

            vehicles: dict[str, VehicleSnapshot] = {}
            for vid in active_ids:
                edge_id = conn.vehicle.getRoadID(vid) or None
                lane_id = conn.vehicle.getLaneID(vid) or None
                vehicles[vid] = VehicleSnapshot(
                    vehicle_id=vid,
                    vehicle_type=str(conn.vehicle.getTypeID(vid)),
                    vclass=str(conn.vehicle.getVehicleClass(vid)),
                    edge_id=edge_id,
                    lane_id=lane_id,
                    lane_position_m=float(conn.vehicle.getLanePosition(vid)),
                    speed_mps=float(conn.vehicle.getSpeed(vid)),
                    waiting_time_s=float(conn.vehicle.getWaitingTime(vid)),
                    accumulated_waiting_time_s=float(conn.vehicle.getAccumulatedWaitingTime(vid)),
                    route_edges=tuple(conn.vehicle.getRoute(vid)),
                    route_index=int(conn.vehicle.getRouteIndex(vid)),
                )

            edges: dict[str, EdgeSnapshot] = {}
            for eid in self._all_edge_ids:
                veh_count = int(conn.edge.getLastStepVehicleNumber(eid))
                halting = int(conn.edge.getLastStepHaltingNumber(eid))
                mean_speed = float(conn.edge.getLastStepMeanSpeed(eid))
                occupancy = float(conn.edge.getLastStepOccupancy(eid))
                travel_time = float(conn.edge.getTraveltime(eid))
                lane_ids = self._edge_lane_ids.get(eid, ())
                edges[eid] = EdgeSnapshot(
                    edge_id=eid,
                    vehicle_count=veh_count,
                    halting_count=halting,
                    mean_speed_mps=mean_speed,
                    occupancy_pct=occupancy * 100.0 if occupancy <= 1.0 else occupancy,
                    travel_time_s=travel_time if travel_time >= 0 else None,
                    lane_ids=lane_ids,
                    is_blocked=eid in self._blocked_edges,
                )

            tls_map: dict[str, TrafficLightSnapshot] = {}
            for tls_id in self._all_tls_ids:
                phase_idx = int(conn.trafficlight.getPhase(tls_id))
                phase_state = str(conn.trafficlight.getRedYellowGreenState(tls_id))
                program_id = str(conn.trafficlight.getProgram(tls_id))
                phase_dur = float(conn.trafficlight.getPhaseDuration(tls_id))
                next_switch = float(conn.trafficlight.getNextSwitch(tls_id))
                remaining = max(0.0, next_switch - sim_t)
                entered_phase, entered_t = self._phase_entered_at.get(tls_id, (phase_idx, sim_t))
                if entered_phase != phase_idx:
                    entered_t = sim_t
                    self._phase_entered_at[tls_id] = (phase_idx, sim_t)
                elapsed = max(0.0, sim_t - entered_t)
                controlled_lanes = self._tls_controlled_lanes.get(tls_id, ())
                tls_map[tls_id] = TrafficLightSnapshot(
                    tls_id=tls_id,
                    program_id=program_id,
                    current_phase_index=phase_idx,
                    current_phase_state=phase_state,
                    phase_duration_s=phase_dur,
                    elapsed_in_phase_s=elapsed,
                    remaining_in_phase_s=remaining,
                    controlled_lanes=controlled_lanes,
                )

            return SimulationSnapshot(
                snapshot_id=f"snap_{self._step_count}_{uuid.uuid4().hex[:6]}",
                simulation_time_s=sim_t,
                captured_at_step=self._step_count,
                freshness_limit_seconds=self._config.freshness_limit_s,
                active_vehicle_ids=active_ids,
                departed_vehicle_ids=departed_ids,
                arrived_vehicle_ids=arrived_ids,
                teleported_vehicle_ids=teleported_ids,
                vehicles=vehicles,
                edges=edges,
                traffic_lights=tls_map,
                min_expected_vehicles=min_expected,
            )
        except Exception as exc:
            self._running = False
            raise SumoAdapterError(f"Failed to capture snapshot: {exc}") from exc

    def apply_validated_command(self, command: ValidatedSignalCommand) -> None:
        """Execute a signal command ONLY if explicitly marked validated."""
        if not command.validated or not command.validation_id:
            raise UnvalidatedCommandError(
                "Refusing to execute unvalidated signal command; must pass Safety Validator first."
            )
        conn = self._require_conn()
        if command.tls_id not in self._all_tls_ids:
            raise SumoAdapterError(f"Unknown traffic light ID: '{command.tls_id}'")

        if command.action_type == "keep_phase":
            return

        try:
            current_phase = int(conn.trafficlight.getPhase(command.tls_id))
            if command.action_type == "set_phase" and command.target_phase_index != current_phase:
                conn.trafficlight.setPhase(command.tls_id, command.target_phase_index)
                sim_t = float(conn.simulation.getTime())
                self._phase_entered_at[command.tls_id] = (command.target_phase_index, sim_t)
            conn.trafficlight.setPhaseDuration(command.tls_id, float(command.duration_s))
            logger.info(
                "Applied validated command validation_id=%s tls=%s type=%s phase=%d dur=%.1f",
                command.validation_id,
                command.tls_id,
                command.action_type,
                command.target_phase_index,
                command.duration_s,
            )
        except Exception as exc:
            self._running = False
            raise SumoAdapterError(f"Failed to apply validated command: {exc}") from exc

    def apply_validated_reroute(
        self,
        vehicle_id: str,
        new_route_edges: tuple[str, ...],
        reason: str = "blocked_edge_detour",
    ) -> bool:
        """Dynamically reroute an active vehicle along a RouteAgent-validated edge sequence."""
        if not new_route_edges:
            return False
        conn = self._require_conn()
        if vehicle_id not in conn.vehicle.getIDList():
            return False
        curr_edge = conn.vehicle.getRoadID(vehicle_id)
        if not curr_edge or new_route_edges[0] != curr_edge:
            return False
        try:
            conn.vehicle.setRoute(vehicle_id, list(new_route_edges))
            logger.info(
                "Applied dynamic reroute vehicle=%s edges=%s reason=%s",
                vehicle_id,
                "->".join(new_route_edges),
                reason,
            )
            return True
        except Exception as exc:
            logger.warning("Failed to reroute vehicle=%s: %s", vehicle_id, exc)
            return False

    def close(self) -> None:
        """Close the TraCI session safely; idempotent and safe in finally blocks."""
        if self._conn is not None:
            try:
                self._conn.close()
            except (OSError, RuntimeError) as exc:
                logger.warning("Error closing TraCI connection label=%s: %s", self._label, exc)
            finally:
                self._conn = None
                self._running = False
                logger.info("Closed SUMO session label=%s", self._label)
        else:
            self._running = False

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
