"""Reproducibly generate SUMO vehicle types, routes, traffic profiles, and configs.

Produces deterministic passenger demand (light, medium, heavy) plus emergency
vehicles (ambulances and fire trucks) with validated shortest-path routes,
headless .sumocfg files, and GUI .sumocfg + gui-settings.xml files.
"""

from __future__ import annotations

import json
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sumolib

from scripts.generate_network import DEFAULT_NET_FILE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROUTES_DIR = PROJECT_ROOT / "simulation" / "routes"
SCENARIOS_DIR = PROJECT_ROOT / "simulation" / "scenarios"


class RouteGenerationError(RuntimeError):
    """Raised when a requested origin-destination route cannot be generated."""


@dataclass(frozen=True)
class EmergencyVehicleSpec:
    vehicle_id: str
    vtype_id: str  # "ambulance" | "fire_truck"
    severity: int  # 1 (lowest) .. 5 (highest)
    depart_s: float
    origin_edge: str
    destination_edge: str


TRAFFIC_PROFILES: dict[str, dict[str, Any]] = {
    "light": {"vehicles_per_hour": 360, "description": "Light urban flow (~60 vehicles / 600s)"},
    "medium": {"vehicles_per_hour": 1080, "description": "Medium urban flow (~180 vehicles / 600s)"},
    "heavy": {"vehicles_per_hour": 2160, "description": "Heavy urban flow (~360 vehicles / 600s)"},
}

DEFAULT_EMERGENCY_FLEET: list[EmergencyVehicleSpec] = [
    EmergencyVehicleSpec(
        vehicle_id="amb_1",
        vtype_id="ambulance",
        severity=5,
        depart_s=30.0,
        origin_edge="left0A0",
        destination_edge="C1right1",
    ),
    EmergencyVehicleSpec(
        vehicle_id="amb_2",
        vtype_id="ambulance",
        severity=4,
        depart_s=45.0,
        origin_edge="top1B1",
        destination_edge="B0bottom1",
    ),
    EmergencyVehicleSpec(
        vehicle_id="fire_1",
        vtype_id="fire_truck",
        severity=5,
        depart_s=50.0,
        origin_edge="bottom0A0",
        destination_edge="C1top2",
    ),
]

DEFAULT_SCENARIOS: dict[str, dict[str, Any]] = {
    "baseline_no_emergency": {
        "description": "Medium passenger traffic with zero emergency vehicles.",
        "traffic_profile": "medium",
        "horizon_s": 600.0,
        "seed": 42,
        "emergency_vehicles": [],
    },
    "single_ambulance": {
        "description": "Medium passenger traffic with one high-severity ambulance.",
        "traffic_profile": "medium",
        "horizon_s": 600.0,
        "seed": 42,
        "emergency_vehicles": [DEFAULT_EMERGENCY_FLEET[0]],
    },
    "competing_emergencies": {
        "description": "Medium passenger traffic with 2 ambulances and 1 fire truck competing across the grid.",
        "traffic_profile": "medium",
        "horizon_s": 600.0,
        "seed": 42,
        "emergency_vehicles": list(DEFAULT_EMERGENCY_FLEET),
    },
    "light_traffic_emergency": {
        "description": "Light passenger traffic with 2 ambulances and 1 fire truck.",
        "traffic_profile": "light",
        "horizon_s": 600.0,
        "seed": 42,
        "emergency_vehicles": list(DEFAULT_EMERGENCY_FLEET),
    },
    "heavy_traffic_emergency": {
        "description": "Heavy passenger traffic with 2 ambulances and 1 fire truck.",
        "traffic_profile": "heavy",
        "horizon_s": 600.0,
        "seed": 42,
        "emergency_vehicles": list(DEFAULT_EMERGENCY_FLEET),
    },
}


def compute_validated_route(
    net: sumolib.net.Net,
    origin_edge_id: str,
    destination_edge_id: str,
    vclass: str = "passenger",
) -> list[str]:
    """Find and validate a connected route honoring vehicle class permissions."""
    if not net.hasEdge(origin_edge_id):
        raise RouteGenerationError(f"Unknown origin edge: '{origin_edge_id}'")
    if not net.hasEdge(destination_edge_id):
        raise RouteGenerationError(f"Unknown destination edge: '{destination_edge_id}'")

    origin_edge = net.getEdge(origin_edge_id)
    dest_edge = net.getEdge(destination_edge_id)

    if not origin_edge.allows(vclass):
        raise RouteGenerationError(
            f"Origin edge '{origin_edge_id}' does not permit vClass '{vclass}'."
        )
    if not dest_edge.allows(vclass):
        raise RouteGenerationError(
            f"Destination edge '{destination_edge_id}' does not permit vClass '{vclass}'."
        )

    path, _cost = net.getShortestPath(origin_edge, dest_edge, vClass=vclass)
    if not path:
        raise RouteGenerationError(
            f"No feasible route from '{origin_edge_id}' to '{destination_edge_id}' "
            f"for vClass '{vclass}'."
        )

    edge_ids = [edge.getID() for edge in path]
    # Verify contiguous edge-to-edge connectivity
    for idx in range(len(path) - 1):
        curr_edge = path[idx]
        next_edge = path[idx + 1]
        if next_edge not in curr_edge.getOutgoing():
            raise RouteGenerationError(
                f"Non-contiguous route segment: '{curr_edge.getID()}' -> '{next_edge.getID()}'"
            )
    return edge_ids


def _get_fringe_od_pairs(net: sumolib.net.Net) -> list[tuple[str, str]]:
    """Return all valid (fringe_entry, fringe_exit) pairs that have a feasible route."""
    entry_edges: list[str] = []
    exit_edges: list[str] = []
    for edge in sorted(net.getEdges(), key=lambda e: e.getID()):
        if edge.getFromNode().getType() == "dead_end":
            entry_edges.append(edge.getID())
        if edge.getToNode().getType() == "dead_end":
            exit_edges.append(edge.getID())

    pairs: list[tuple[str, str]] = []
    for orig in entry_edges:
        for dest in exit_edges:
            if orig == dest:
                continue
            # Avoid immediate U-turn to same dead-end node
            if net.getEdge(orig).getFromNode().getID() == net.getEdge(dest).getToNode().getID():
                continue
            path, _ = net.getShortestPath(net.getEdge(orig), net.getEdge(dest), vClass="passenger")
            if path and len(path) >= 2:
                pairs.append((orig, dest))
    if not pairs:
        raise RouteGenerationError("No valid fringe origin-destination pairs found in network.")
    return pairs


def _write_gui_settings(output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        """<viewsettings>
    <scheme name="real world"/>
    <delay value="50"/>
    <viewport zoom="100"/>
</viewsettings>
""",
        encoding="utf-8",
    )
    return output_path


def _write_sumocfg(
    cfg_path: Path,
    net_file: Path,
    route_file: Path,
    horizon_s: float,
    seed: int,
    gui_settings_file: Path | None = None,
) -> Path:
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    rel_net = Path("..") / "network" / "generated" / net_file.name
    rel_route = Path("..") / "routes" / route_file.name

    gui_block = ""
    if gui_settings_file is not None:
        gui_block = f"""    <gui_only>
        <gui-settings-file value="{gui_settings_file.name}"/>
        <start value="false"/>
    </gui_only>
"""

    content = f"""<configuration>
    <input>
        <net-file value="{rel_net.as_posix()}"/>
        <route-files value="{rel_route.as_posix()}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{int(horizon_s)}"/>
        <step-length value="1.0"/>
    </time>
    <processing>
        <time-to-teleport value="300"/>
    </processing>
    <random_number>
        <seed value="{seed}"/>
    </random_number>
{gui_block}</configuration>
"""
    cfg_path.write_text(content, encoding="utf-8")
    return cfg_path


def generate_scenario_files(
    scenario_name: str,
    traffic_profile: str,
    emergency_vehicles: list[EmergencyVehicleSpec],
    horizon_s: float = 600.0,
    seed: int = 42,
    net_file: Path = DEFAULT_NET_FILE,
    routes_dir: Path = ROUTES_DIR,
    scenarios_dir: Path = SCENARIOS_DIR,
) -> dict[str, Any]:
    """Generate validated .rou.xml, headless .sumocfg, GUI .sumocfg, and manifest."""
    if traffic_profile not in TRAFFIC_PROFILES:
        raise ValueError(
            f"Unknown traffic_profile '{traffic_profile}'. "
            f"Choose from: {sorted(TRAFFIC_PROFILES.keys())}"
        )

    net = sumolib.net.readNet(str(net_file))
    od_pairs = _get_fringe_od_pairs(net)
    rng = random.Random(seed)

    vph = TRAFFIC_PROFILES[traffic_profile]["vehicles_per_hour"]
    # Stop spawning normal vehicles 60s before horizon so most complete their trip
    spawn_window = max(60.0, horizon_s - 60.0)
    num_normal = max(1, round(vph * (spawn_window / 3600.0)))

    vehicles: list[dict[str, Any]] = []
    # Precompute shortest path cache for OD pairs
    od_route_cache: dict[tuple[str, str], list[str]] = {}
    for i in range(num_normal):
        depart = round(rng.uniform(0.0, spawn_window), 2)
        orig, dest = rng.choice(od_pairs)
        if (orig, dest) not in od_route_cache:
            od_route_cache[(orig, dest)] = compute_validated_route(net, orig, dest, "passenger")
        vehicles.append(
            {
                "id": f"veh_{i:04d}",
                "type": "passenger_car",
                "depart": depart,
                "edges": od_route_cache[(orig, dest)],
                "departLane": "best",
                "departSpeed": "max",
            }
        )

    # Validate emergency vehicles and check for duplicate IDs or identical (edge, depart) collisions
    seen_ev_ids: set[str] = set()
    seen_ev_starts: set[tuple[str, float]] = set()
    ev_manifest: list[dict[str, Any]] = []
    for ev in emergency_vehicles:
        if ev.vehicle_id in seen_ev_ids:
            raise RouteGenerationError(f"Duplicate emergency vehicle ID: '{ev.vehicle_id}'")
        seen_ev_ids.add(ev.vehicle_id)

        start_key = (ev.origin_edge, round(ev.depart_s, 1))
        if start_key in seen_ev_starts:
            raise RouteGenerationError(
                f"Two emergency vehicles share identical origin and departure: {start_key}"
            )
        seen_ev_starts.add(start_key)

        edges = compute_validated_route(net, ev.origin_edge, ev.destination_edge, "emergency")
        vehicles.append(
            {
                "id": ev.vehicle_id,
                "type": ev.vtype_id,
                "depart": round(ev.depart_s, 2),
                "edges": edges,
                "departLane": "best",
                "departSpeed": "max",
            }
        )
        ev_manifest.append(
            {
                "vehicle_id": ev.vehicle_id,
                "vehicle_type": ev.vtype_id,
                "severity": ev.severity,
                "depart_s": ev.depart_s,
                "origin_edge": ev.origin_edge,
                "destination_edge": ev.destination_edge,
                "route_edges": edges,
            }
        )

    # SUMO requires vehicles in .rou.xml to be sorted by ascending depart time
    vehicles.sort(key=lambda v: (v["depart"], v["id"]))

    root = ET.Element("routes")
    ET.SubElement(
        root,
        "vType",
        {
            "id": "passenger_car",
            "vClass": "passenger",
            "accel": "2.6",
            "decel": "4.5",
            "sigma": "0.5",
            "length": "5.0",
            "minGap": "2.5",
            "maxSpeed": "13.89",
            "guiShape": "passenger",
            "color": "0.2,0.55,0.9",
        },
    )
    ET.SubElement(
        root,
        "vType",
        {
            "id": "ambulance",
            "vClass": "emergency",
            "accel": "3.2",
            "decel": "5.0",
            "sigma": "0.2",
            "length": "6.5",
            "minGap": "2.0",
            "maxSpeed": "19.44",
            "speedFactor": "1.2",
            "guiShape": "emergency",
            "color": "1,0.1,0.1",
        },
    )
    ET.SubElement(
        root,
        "vType",
        {
            "id": "fire_truck",
            "vClass": "emergency",
            "accel": "2.4",
            "decel": "4.2",
            "sigma": "0.2",
            "length": "9.5",
            "minGap": "2.5",
            "maxSpeed": "16.67",
            "speedFactor": "1.1",
            "guiShape": "firebrigade",
            "color": "1,0.45,0",
        },
    )

    for veh in vehicles:
        veh_el = ET.SubElement(
            root,
            "vehicle",
            {
                "id": veh["id"],
                "type": veh["type"],
                "depart": f"{veh['depart']:.2f}",
                "departLane": veh["departLane"],
                "departSpeed": veh["departSpeed"],
            },
        )
        ET.SubElement(veh_el, "route", {"edges": " ".join(veh["edges"])})

    routes_dir.mkdir(parents=True, exist_ok=True)
    scenarios_dir.mkdir(parents=True, exist_ok=True)

    route_file = routes_dir / f"{scenario_name}_seed{seed}.rou.xml"
    ET.indent(root, space="    ")
    ET.ElementTree(root).write(route_file, encoding="utf-8", xml_declaration=True)

    gui_settings = _write_gui_settings(scenarios_dir / "gui-settings.xml")
    headless_cfg = _write_sumocfg(
        scenarios_dir / f"{scenario_name}_headless.sumocfg",
        net_file=net_file,
        route_file=route_file,
        horizon_s=horizon_s,
        seed=seed,
        gui_settings_file=None,
    )
    gui_cfg = _write_sumocfg(
        scenarios_dir / f"{scenario_name}_gui.sumocfg",
        net_file=net_file,
        route_file=route_file,
        horizon_s=horizon_s,
        seed=seed,
        gui_settings_file=gui_settings,
    )

    def _display_path(p: Path) -> str:
        try:
            return str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
        except ValueError:
            return str(p).replace("\\", "/")

    manifest = {
        "scenario_name": scenario_name,
        "traffic_profile": traffic_profile,
        "seed": seed,
        "horizon_s": horizon_s,
        "normal_vehicle_count": num_normal,
        "emergency_vehicle_count": len(ev_manifest),
        "emergency_vehicles": ev_manifest,
        "route_file": _display_path(route_file),
        "headless_sumocfg": _display_path(headless_cfg),
        "gui_sumocfg": _display_path(gui_cfg),
    }
    manifest_path = scenarios_dir / f"{scenario_name}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def generate_all_default_scenarios() -> list[dict[str, Any]]:
    manifests: list[dict[str, Any]] = []
    for name, cfg in DEFAULT_SCENARIOS.items():
        manifest = generate_scenario_files(
            scenario_name=name,
            traffic_profile=cfg["traffic_profile"],
            emergency_vehicles=cfg["emergency_vehicles"],
            horizon_s=cfg["horizon_s"],
            seed=cfg["seed"],
        )
        manifests.append(manifest)
    return manifests


def main() -> int:
    manifests = generate_all_default_scenarios()
    for m in manifests:
        print(
            f"[OK] {m['scenario_name']}: profile={m['traffic_profile']}, "
            f"normal={m['normal_vehicle_count']}, emergency={m['emergency_vehicle_count']}, "
            f"cfg={m['headless_sumocfg']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
