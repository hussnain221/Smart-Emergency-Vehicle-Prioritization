"""Unit tests for SumoAdapter using a mock TraCI backend (no SUMO process required)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from simulation.state_snapshot import ValidatedSignalCommand
from simulation.sumo_adapter import (
    SumoAdapter,
    SumoAdapterError,
    SumoRunConfig,
    UnvalidatedCommandError,
)


class _FakeSimulation:
    def __init__(self) -> None:
        self.t = 0.0

    def getTime(self) -> float:
        return self.t

    def getDepartedIDList(self) -> list[str]:
        return ["amb_1"] if self.t == 1.0 else []

    def getArrivedIDList(self) -> list[str]:
        return []

    def getStartingTeleportIDList(self) -> list[str]:
        return []

    def getMinExpectedNumber(self) -> int:
        return 1


class _FakeVehicle:
    def getIDList(self) -> list[str]:
        return ["amb_1"]

    def getTypeID(self, vid: str) -> str:
        return "ambulance"

    def getVehicleClass(self, vid: str) -> str:
        return "emergency"

    def getRoadID(self, vid: str) -> str:
        return "left0A0"

    def getLaneID(self, vid: str) -> str:
        return "left0A0_0"

    def getLanePosition(self, vid: str) -> float:
        return 42.5

    def getSpeed(self, vid: str) -> float:
        return 12.0

    def getWaitingTime(self, vid: str) -> float:
        return 0.0

    def getAccumulatedWaitingTime(self, vid: str) -> float:
        return 3.0

    def getRoute(self, vid: str) -> list[str]:
        return ["left0A0", "A0B0"]

    def getRouteIndex(self, vid: str) -> int:
        return 0


class _FakeEdge:
    def getIDList(self) -> list[str]:
        return ["left0A0", ":A0_0"]

    def getLastStepVehicleNumber(self, eid: str) -> int:
        return 2

    def getLastStepHaltingNumber(self, eid: str) -> int:
        return 1

    def getLastStepMeanSpeed(self, eid: str) -> float:
        return 8.5

    def getLastStepOccupancy(self, eid: str) -> float:
        return 0.25

    def getTraveltime(self, eid: str) -> float:
        return 18.0

    def getLaneNumber(self, eid: str) -> int:
        return 2


class _FakeTLS:
    def __init__(self) -> None:
        self.phase = 0
        self.duration = 25.0
        self.applied: list[tuple[str, int, float]] = []

    def getIDList(self) -> list[str]:
        return ["A0"]

    def getPhase(self, tls_id: str) -> int:
        return self.phase

    def getRedYellowGreenState(self, tls_id: str) -> str:
        return "GGGrrrGGGrrr"

    def getProgram(self, tls_id: str) -> str:
        return "0"

    def getPhaseDuration(self, tls_id: str) -> float:
        return self.duration

    def getNextSwitch(self, tls_id: str) -> float:
        return 25.0

    def getControlledLanes(self, tls_id: str) -> list[str]:
        return ["left0A0_0", "left0A0_1"]

    def setPhase(self, tls_id: str, idx: int) -> None:
        self.phase = idx

    def setPhaseDuration(self, tls_id: str, dur: float) -> None:
        self.duration = dur
        self.applied.append((tls_id, self.phase, dur))


class _FakeConn:
    def __init__(self) -> None:
        self.simulation = _FakeSimulation()
        self.vehicle = _FakeVehicle()
        self.edge = _FakeEdge()
        self.trafficlight = _FakeTLS()
        self.closed = False

    def simulationStep(self) -> None:
        self.simulation.t += 1.0

    def close(self) -> None:
        self.closed = True


class _FakeTraci:
    def __init__(self) -> None:
        self.conn = _FakeConn()
        self.started_cmd: list[str] | None = None

    def start(self, cmd: list[str], label: str = "default") -> None:
        self.started_cmd = cmd

    def getConnection(self, label: str) -> Any:
        return self.conn


def test_adapter_lifecycle_and_snapshot(tmp_path: Path) -> None:
    cfg_file = tmp_path / "dummy.sumocfg"
    cfg_file.write_text("<configuration/>", encoding="utf-8")
    fake = _FakeTraci()

    with SumoAdapter(SumoRunConfig(sumocfg_path=cfg_file), traci_module=fake) as adapter:
        assert adapter.is_running
        t = adapter.step(2)
        assert t == 2.0
        snap = adapter.get_snapshot()
        assert snap.simulation_time_s == 2.0
        assert "amb_1" in snap.vehicles
        assert "left0A0" in snap.edges
        assert ":A0_0" not in snap.edges  # internal edges excluded
        assert "A0" in snap.traffic_lights
        assert adapter.has_vehicle("amb_1") is True
        assert adapter.has_vehicle("missing_veh") is False
        assert adapter.get_vehicle_route("missing_veh") is None

    assert fake.conn.closed is True
    assert adapter.is_running is False


def test_adapter_blocks_unvalidated_command(tmp_path: Path) -> None:
    cfg_file = tmp_path / "dummy.sumocfg"
    cfg_file.write_text("<configuration/>", encoding="utf-8")
    fake = _FakeTraci()

    with SumoAdapter(SumoRunConfig(sumocfg_path=cfg_file), traci_module=fake) as adapter:
        unvalidated = ValidatedSignalCommand(
            tls_id="A0", target_phase_index=2, duration_s=15.0, validated=False
        )
        with pytest.raises(UnvalidatedCommandError):
            adapter.apply_validated_command(unvalidated)

        validated = ValidatedSignalCommand(
            tls_id="A0",
            target_phase_index=2,
            duration_s=15.0,
            validated=True,
            validation_id="val_001",
        )
        adapter.apply_validated_command(validated)
        assert fake.conn.trafficlight.phase == 2
        assert fake.conn.trafficlight.duration == 15.0


def test_adapter_rejects_missing_config(tmp_path: Path) -> None:
    adapter = SumoAdapter(SumoRunConfig(sumocfg_path=tmp_path / "missing.sumocfg"))
    with pytest.raises(SumoAdapterError, match="not found"):
        adapter.start()
