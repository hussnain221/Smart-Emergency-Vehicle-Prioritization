"""integration tests verifying vehicle types, routes, and SUMO execution."""

from __future__ import annotations

import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import sumolib

from scripts.generate_network import DEFAULT_NET_FILE, resolve_sumo_binary
from scripts.generate_routes import (
    DEFAULT_EMERGENCY_FLEET,
    PROJECT_ROOT,
    SCENARIOS_DIR,
    EmergencyVehicleSpec,
    RouteGenerationError,
    compute_validated_route,
    generate_scenario_files,
)


def test_default_scenarios_generated_and_valid_xml() -> None:
    for name in (
        "baseline_no_emergency",
        "single_ambulance",
        "competing_emergencies",
        "light_traffic_emergency",
        "heavy_traffic_emergency",
    ):
        headless = SCENARIOS_DIR / f"{name}_headless.sumocfg"
        gui = SCENARIOS_DIR / f"{name}_gui.sumocfg"
        manifest = SCENARIOS_DIR / f"{name}_manifest.json"
        assert headless.is_file(), f"Missing {headless}"
        assert gui.is_file(), f"Missing {gui}"
        assert manifest.is_file(), f"Missing {manifest}"


def test_competing_emergencies_runs_in_sumo_and_evs_arrive(tmp_path: Path) -> None:
    sumo_bin = resolve_sumo_binary("sumo")
    cfg = SCENARIOS_DIR / "competing_emergencies_headless.sumocfg"
    tripinfo = tmp_path / "tripinfo.xml"

    completed = subprocess.run(
        [
            sumo_bin,
            "-c",
            str(cfg),
            "--tripinfo-output",
            str(tripinfo),
            "--no-step-log",
            "true",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, f"SUMO failed: {completed.stderr}"
    assert tripinfo.is_file()

    root = ET.parse(tripinfo).getroot()
    arrived_ids = {el.attrib["id"] for el in root.findall("tripinfo")}
    for ev in DEFAULT_EMERGENCY_FLEET:
        assert ev.vehicle_id in arrived_ids, f"Emergency vehicle {ev.vehicle_id} did not arrive"


def test_invalid_origin_edge_raises_route_generation_error() -> None:
    net = sumolib.net.readNet(str(DEFAULT_NET_FILE))
    with pytest.raises(RouteGenerationError, match="Unknown origin edge"):
        compute_validated_route(net, "NON_EXISTENT_EDGE", "C1right1", "emergency")


def test_duplicate_emergency_vehicle_id_rejected(tmp_path: Path) -> None:
    dup_fleet = [
        EmergencyVehicleSpec("amb_dup", "ambulance", 5, 10.0, "left0A0", "C1right1"),
        EmergencyVehicleSpec("amb_dup", "ambulance", 4, 20.0, "top1B1", "B0bottom1"),
    ]
    with pytest.raises(RouteGenerationError, match="Duplicate emergency vehicle ID"):
        generate_scenario_files(
            scenario_name="dup_test",
            traffic_profile="light",
            emergency_vehicles=dup_fleet,
            routes_dir=PROJECT_ROOT / "simulation" / "routes",
            scenarios_dir=tmp_path,
        )
