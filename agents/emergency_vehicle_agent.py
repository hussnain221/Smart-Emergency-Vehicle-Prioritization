"""Emergency Vehicle Agent and Fleet Manager.

Tracks the full lifecycle of each emergency request (pending, active, served,
completed, cancelled, infeasible) purely from read-only StateSnapshots.
Never calls TraCI and never fabricates vehicle state for missing vehicles.
"""

from __future__ import annotations

from agents.base import BaseAgent
from agents.messages import (
    AgentReport,
    EmergencyRequest,
    RequestStatus,
    SeverityLevel,
    StateSnapshot,
    VehicleType,
)
from knowledge_base.repository import ScenarioEmergencyVehicle

TERMINAL_STATUSES = {
    RequestStatus.COMPLETED,
    RequestStatus.CANCELLED,
    RequestStatus.INFEASIBLE,
}


class EmergencyVehicleAgent(BaseAgent):
    """Logical agent managing a single emergency vehicle request lifecycle."""

    def __init__(
        self,
        request: EmergencyRequest,
        expiration_timeout_s: float = 300.0,
    ) -> None:
        super().__init__(agent_id=f"ev_agent_{request.vehicle_id}", agent_type="emergency_vehicle")
        self._request: EmergencyRequest = request
        self._expiration_timeout_s = expiration_timeout_s
        self._was_ever_inserted: bool = False

    @property
    def request(self) -> EmergencyRequest:
        return self._request

    def mark_served(self, sim_time_s: float) -> EmergencyRequest:
        if self._request.status in (RequestStatus.ACTIVE, RequestStatus.PENDING):
            self._request = self._request.model_copy(
                update={
                    "status": RequestStatus.SERVED,
                    "served_at_s": self._request.served_at_s
                    if self._request.served_at_s is not None
                    else sim_time_s,
                }
            )
        return self._request

    def mark_infeasible(self, reason: str) -> EmergencyRequest:
        if self._request.status not in TERMINAL_STATUSES:
            self._request = self._request.model_copy(
                update={
                    "status": RequestStatus.INFEASIBLE,
                    "infeasible_reason": reason,
                }
            )
        return self._request

    def cancel(self, reason: str = "cancelled_by_policy") -> EmergencyRequest:
        if self._request.status not in TERMINAL_STATUSES:
            self._request = self._request.model_copy(
                update={
                    "status": RequestStatus.CANCELLED,
                    "infeasible_reason": reason,
                }
            )
        return self._request

    def update_route(self, route_edges: tuple[str, ...], eta_s: float | None = None) -> EmergencyRequest:
        if self._request.status not in TERMINAL_STATUSES:
            self._request = self._request.model_copy(
                update={
                    "route_edges": route_edges,
                    "estimated_arrival_time_s": eta_s,
                }
            )
        return self._request

    def observe(self, snapshot: StateSnapshot) -> AgentReport:
        """Update request status from snapshot without fabricating missing vehicle state."""
        vid = self._request.vehicle_id
        sim_t = snapshot.simulation_time_s
        missing_fields: list[str] = []

        if self._request.status not in TERMINAL_STATUSES:
            if vid in snapshot.arrived_vehicle_ids:
                self._request = self._request.model_copy(
                    update={
                        "status": RequestStatus.COMPLETED,
                        "completed_at_s": sim_t,
                    }
                )
            elif vid in snapshot.vehicles:
                veh = snapshot.vehicles[vid]
                self._was_ever_inserted = True
                next_status = (
                    RequestStatus.SERVED
                    if self._request.status == RequestStatus.SERVED
                    else RequestStatus.ACTIVE
                )
                self._request = self._request.model_copy(
                    update={
                        "status": next_status,
                        "current_edge": veh.edge_id,
                        "route_edges": veh.route_edges or self._request.route_edges,
                        "waiting_time_s": veh.accumulated_waiting_time_s,
                    }
                )
            else:
                # Vehicle is not currently in snapshot.vehicles
                missing_fields.append("vehicle_state")
                if self._was_ever_inserted:
                    # Disappeared without appearing in arrived_vehicle_ids
                    self._request = self._request.model_copy(
                        update={
                            "status": RequestStatus.CANCELLED,
                            "infeasible_reason": "vehicle_disappeared_from_simulation",
                        }
                    )
                elif sim_t - self._request.request_time_s > self._expiration_timeout_s:
                    # Never inserted before expiration timeout
                    self._request = self._request.model_copy(
                        update={
                            "status": RequestStatus.CANCELLED,
                            "infeasible_reason": "request_expired_before_insertion",
                        }
                    )
                # Otherwise remain PENDING; do not fabricate edge/speed/waiting_time

        return AgentReport(
            agent_id=self.agent_id,
            agent_type=self.agent_type,
            snapshot_id=snapshot.snapshot_id,
            simulation_time_s=sim_t,
            missing_data_fields=tuple(missing_fields),
            payload={"request": self._request.model_dump(mode="json")},
        )


class EmergencyFleetManager:
    """Deterministic registry of EmergencyVehicleAgents with deduplication."""

    def __init__(self, expiration_timeout_s: float = 300.0) -> None:
        self._expiration_timeout_s = expiration_timeout_s
        self._agents_by_vehicle: dict[str, EmergencyVehicleAgent] = {}
        self._request_ids: set[str] = set()

    @classmethod
    def from_scenario_vehicles(
        cls,
        vehicles: list[ScenarioEmergencyVehicle],
        expiration_timeout_s: float = 300.0,
    ) -> EmergencyFleetManager:
        manager = cls(expiration_timeout_s=expiration_timeout_s)
        for idx, ev in enumerate(sorted(vehicles, key=lambda v: (v.depart_s, v.vehicle_id))):
            vtype = (
                VehicleType(ev.vtype_id)
                if ev.vtype_id in {t.value for t in VehicleType}
                else VehicleType.OTHER
            )
            req = EmergencyRequest(
                request_id=f"req_{idx + 1}_{ev.vehicle_id}",
                vehicle_id=ev.vehicle_id,
                vehicle_type=vtype,
                severity=SeverityLevel(ev.severity),
                request_time_s=ev.depart_s,
                origin_edge=ev.origin_edge,
                destination_edge=ev.destination_edge,
                status=RequestStatus.PENDING,
            )
            manager.register_request(req)
        return manager

    def register_request(self, request: EmergencyRequest) -> bool:
        """Register a new request; returns False if deduplicated by request_id or vehicle_id."""
        if request.request_id in self._request_ids or request.vehicle_id in self._agents_by_vehicle:
            return False
        self._request_ids.add(request.request_id)
        self._agents_by_vehicle[request.vehicle_id] = EmergencyVehicleAgent(
            request=request,
            expiration_timeout_s=self._expiration_timeout_s,
        )
        return True

    def get_agent(self, vehicle_id: str) -> EmergencyVehicleAgent | None:
        return self._agents_by_vehicle.get(vehicle_id)

    def observe_all(self, snapshot: StateSnapshot) -> list[AgentReport]:
        return [
            agent.observe(snapshot)
            for _vid, agent in sorted(self._agents_by_vehicle.items())
        ]

    def get_all_requests(self) -> list[EmergencyRequest]:
        return [
            agent.request
            for _vid, agent in sorted(self._agents_by_vehicle.items())
        ]

    def get_active_requests(self) -> list[EmergencyRequest]:
        return [
            agent.request
            for _vid, agent in sorted(self._agents_by_vehicle.items())
            if agent.request.status in (RequestStatus.ACTIVE, RequestStatus.SERVED)
        ]
