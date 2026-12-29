"""Typed, immutable inter-agent message contracts.

Every model uses `extra="forbid"` and `frozen=True` so unexpected fields
(e.g., hallucinated LLM keys) are rejected immediately with clear errors.
Unavailable measurements are represented explicitly as None, never silently 0.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from simulation.state_snapshot import (
    EdgeSnapshot,
    SimulationSnapshot,
    TrafficLightSnapshot,
    VehicleSnapshot,
)

# Re-export snapshot types under the Architecture contract names
VehicleState = VehicleSnapshot
EdgeState = EdgeSnapshot
StateSnapshot = SimulationSnapshot


class VehicleType(StrEnum):
    AMBULANCE = "ambulance"
    FIRE_TRUCK = "fire_truck"
    OTHER = "other"


class SeverityLevel(IntEnum):
    LOW = 1
    MODERATE = 2
    HIGH = 3
    URGENT = 4
    CRITICAL = 5


class RequestStatus(StrEnum):
    PENDING = "pending"
    ACTIVE = "active"
    SERVED = "served"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    INFEASIBLE = "infeasible"


class ControlStrategy(StrEnum):
    FIXED_TIME = "fixed_time"
    RULE_BASED = "rule_based"
    LLM_ASSISTED = "llm_assisted"


class SignalActionType(StrEnum):
    SET_PHASE = "set_phase"
    EXTEND_PHASE = "extend_phase"
    KEEP_PHASE = "keep_phase"


class ValidationStatus(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class ValidationReasonCode(StrEnum):
    OK = "OK"
    INVALID_SCHEMA = "INVALID_SCHEMA"
    DISALLOWED_STRATEGY = "DISALLOWED_STRATEGY"
    STALE_SNAPSHOT = "STALE_SNAPSHOT"
    SNAPSHOT_MISMATCH = "SNAPSHOT_MISMATCH"
    INACTIVE_OR_MISSING_VEHICLE = "INACTIVE_OR_MISSING_VEHICLE"
    UNKNOWN_TLS_ID = "UNKNOWN_TLS_ID"
    UNKNOWN_PHASE_INDEX = "UNKNOWN_PHASE_INDEX"
    ILLEGAL_PHASE_TRANSITION = "ILLEGAL_PHASE_TRANSITION"
    MIN_GREEN_VIOLATION = "MIN_GREEN_VIOLATION"
    CLEARANCE_VIOLATION = "CLEARANCE_VIOLATION"
    DURATION_OUT_OF_BOUNDS = "DURATION_OUT_OF_BOUNDS"
    DOWNSTREAM_SPILLBACK_RISK = "DOWNSTREAM_SPILLBACK_RISK"
    CONFLICTING_SIMULTANEOUS_GREEN = "CONFLICTING_SIMULTANEOUS_GREEN"
    MOVEMENT_NOT_PERMITTED = "MOVEMENT_NOT_PERMITTED"


class RationaleCode(StrEnum):
    NO_ACTIVE_EMERGENCY = "NO_ACTIVE_EMERGENCY"
    FIXED_TIME_BASELINE = "FIXED_TIME_BASELINE"
    HIGHEST_SEVERITY = "HIGHEST_SEVERITY"
    AGING_STARVATION_PREVENTION = "AGING_STARVATION_PREVENTION"
    SHORTEST_ETA = "SHORTEST_ETA"
    DETERMINISTIC_TIE_BREAK = "DETERMINISTIC_TIE_BREAK"
    LLM_SELECTED_CANDIDATE = "LLM_SELECTED_CANDIDATE"
    LLM_FALLBACK_RULE_BASED = "LLM_FALLBACK_RULE_BASED"
    SPILLBACK_AVOIDED = "SPILLBACK_AVOIDED"
    SAFE_FALLBACK_KEEP_PHASE = "SAFE_FALLBACK_KEEP_PHASE"


def _require_non_empty(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-empty string")
    return stripped


class EmergencyRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str
    vehicle_id: str
    vehicle_type: VehicleType
    severity: SeverityLevel
    request_time_s: float = Field(ge=0.0)
    origin_edge: str
    destination_edge: str
    current_edge: str | None = None
    route_edges: tuple[str, ...] = ()
    estimated_arrival_time_s: float | None = Field(default=None, ge=0.0)
    status: RequestStatus = RequestStatus.PENDING
    waiting_time_s: float | None = Field(default=None, ge=0.0)
    served_at_s: float | None = Field(default=None, ge=0.0)
    completed_at_s: float | None = Field(default=None, ge=0.0)
    infeasible_reason: str | None = None

    @field_validator("request_id", "vehicle_id", "origin_edge", "destination_edge")
    @classmethod
    def _validate_ids(cls, v: str, info: Any) -> str:
        return _require_non_empty(v, info.field_name)


class IntersectionState(BaseModel):
    """Enriched intersection state produced by an IntersectionAgent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tls_id: str
    snapshot_id: str
    simulation_time_s: float = Field(ge=0.0)
    current_phase_index: int = Field(ge=0)
    current_phase_state: str
    elapsed_in_phase_s: float = Field(ge=0.0)
    remaining_in_phase_s: float = Field(ge=0.0)
    min_green_s: float = Field(ge=0.0)
    max_green_s: float = Field(gt=0.0)
    yellow_clearance_s: float = Field(ge=0.0)
    all_red_clearance_s: float = Field(ge=0.0)
    approach_queues: dict[str, int | None] = Field(default_factory=dict)
    downstream_occupancy_pct: dict[str, float | None] = Field(default_factory=dict)
    spillback_edges: tuple[str, ...] = ()
    legal_next_phases: tuple[int, ...] = ()
    raw_tls: TrafficLightSnapshot | None = None

    @field_validator("tls_id", "snapshot_id", "current_phase_state")
    @classmethod
    def _validate_ids(cls, v: str, info: Any) -> str:
        return _require_non_empty(v, info.field_name)


class RouteCandidate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    route_id: str
    origin_edge: str
    destination_edge: str
    edges: tuple[str, ...] = ()
    estimated_travel_time_s: float | None = Field(default=None, ge=0.0)
    total_length_m: float | None = Field(default=None, ge=0.0)
    congestion_score: float | None = Field(default=None, ge=0.0)
    feasible: bool = True
    infeasible_reason: str | None = None
    cost_assumptions: str = "edge_length / max(mean_speed, 1.0) with congestion penalty"

    @field_validator("route_id", "origin_edge", "destination_edge")
    @classmethod
    def _validate_ids(cls, v: str, info: Any) -> str:
        return _require_non_empty(v, info.field_name)


class AgentReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    agent_id: str
    agent_type: str
    snapshot_id: str
    simulation_time_s: float = Field(ge=0.0)
    is_stale: bool = False
    missing_data_fields: tuple[str, ...] = ()
    payload: dict[str, Any] = Field(default_factory=dict)

    @field_validator("agent_id", "agent_type", "snapshot_id")
    @classmethod
    def _validate_ids(cls, v: str, info: Any) -> str:
        return _require_non_empty(v, info.field_name)


class SignalAction(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tls_id: str
    action_type: SignalActionType
    target_phase_index: int = Field(ge=0)
    duration_s: float = Field(gt=0.0, le=120.0)
    target_vehicle_id: str | None = None
    target_edge_id: str | None = None

    @field_validator("tls_id")
    @classmethod
    def _validate_tls(cls, v: str) -> str:
        return _require_non_empty(v, "tls_id")


class ControlProposal(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    proposal_id: str
    snapshot_id: str
    strategy: ControlStrategy
    selected_request_id: str | None = None
    actions: tuple[SignalAction, ...] = ()
    rationale_codes: tuple[RationaleCode, ...] = (RationaleCode.NO_ACTIVE_EMERGENCY,)
    evidence: dict[str, Any] = Field(default_factory=dict)
    created_at_sim_time_s: float = Field(ge=0.0)
    llm_used: bool = False
    llm_fallback_reason: str | None = None

    @field_validator("proposal_id", "snapshot_id")
    @classmethod
    def _validate_ids(cls, v: str, info: Any) -> str:
        return _require_non_empty(v, info.field_name)


class ValidationResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    validation_id: str
    proposal_id: str
    status: ValidationStatus
    reason_codes: tuple[ValidationReasonCode, ...]
    details: tuple[str, ...] = ()
    checked_snapshot_id: str
    validated_at_sim_time_s: float = Field(ge=0.0)

    @field_validator("validation_id", "proposal_id", "checked_snapshot_id")
    @classmethod
    def _validate_ids(cls, v: str, info: Any) -> str:
        return _require_non_empty(v, info.field_name)
