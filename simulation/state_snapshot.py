"""Immutable read-only state snapshot models produced by the SUMO adapter.

Uses Pydantic v2 with frozen models so agents cannot mutate adapter state.
Unavailable measurements are represented explicitly as None (never silently 0).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class VehicleSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    vehicle_id: str
    vehicle_type: str
    vclass: str
    edge_id: str | None = None
    lane_id: str | None = None
    lane_position_m: float | None = None
    speed_mps: float | None = None
    waiting_time_s: float | None = None
    accumulated_waiting_time_s: float | None = None
    route_edges: tuple[str, ...] = ()
    route_index: int | None = None


class EdgeSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    edge_id: str
    vehicle_count: int | None = None
    halting_count: int | None = None
    mean_speed_mps: float | None = None
    occupancy_pct: float | None = None
    travel_time_s: float | None = None
    lane_ids: tuple[str, ...] = ()
    is_blocked: bool = False


class TrafficLightSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tls_id: str
    program_id: str
    current_phase_index: int
    current_phase_state: str
    phase_duration_s: float
    elapsed_in_phase_s: float
    remaining_in_phase_s: float
    controlled_lanes: tuple[str, ...] = ()


class ValidatedSignalCommand(BaseModel):
    """Bounded signal command that may only be executed after safety validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tls_id: str
    target_phase_index: int = Field(ge=0)
    duration_s: float = Field(gt=0.0, le=120.0)
    action_type: Literal["set_phase", "extend_phase", "keep_phase"] = "set_phase"
    validated: bool = False
    validation_id: str | None = None


class SimulationSnapshot(BaseModel):
    """Time-stamped immutable snapshot of the entire SUMO simulation state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot_id: str
    simulation_time_s: float = Field(ge=0.0)
    captured_at_step: int = Field(ge=0)
    freshness_limit_seconds: float = Field(gt=0.0, default=5.0)
    active_vehicle_ids: tuple[str, ...] = ()
    departed_vehicle_ids: tuple[str, ...] = ()
    arrived_vehicle_ids: tuple[str, ...] = ()
    teleported_vehicle_ids: tuple[str, ...] = ()
    vehicles: dict[str, VehicleSnapshot] = Field(default_factory=dict)
    edges: dict[str, EdgeSnapshot] = Field(default_factory=dict)
    traffic_lights: dict[str, TrafficLightSnapshot] = Field(default_factory=dict)
    min_expected_vehicles: int = 0
