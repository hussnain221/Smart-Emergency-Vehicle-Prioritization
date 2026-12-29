"""Reproducibly generate the compact 2x3 urban SUMO road network (6 signalized junctions).

Uses SUMO's `netgenerate` binary (never hand-written invalid XML) and extracts
actual junction, edge, lane, speed-limit, and traffic-light metadata into
`knowledge_base/road_network.json`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import sumolib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "simulation" / "network" / "source"
GENERATED_DIR = PROJECT_ROOT / "simulation" / "network" / "generated"
KB_ROAD_NETWORK_PATH = PROJECT_ROOT / "knowledge_base" / "road_network.json"

NETWORK_NAME = "urban_grid_2x3"
DEFAULT_NET_FILE = GENERATED_DIR / f"{NETWORK_NAME}.net.xml"
SOURCE_CONFIG_FILE = SOURCE_DIR / f"{NETWORK_NAME}.json"

DEFAULT_NETWORK_SPEC: dict[str, Any] = {
    "network_id": NETWORK_NAME,
    "description": "Compact 2x3 urban grid with 6 four-way signalized intersections and 150m fringe approaches.",
    "grid_x_number": 3,
    "grid_y_number": 2,
    "grid_length_meters": 250.0,
    "attach_length_meters": 150.0,
    "default_lane_number": 2,
    "default_speed_mps": 13.89,
    "tls_cycle_time_seconds": 60,
    "tls_yellow_time_seconds": 3,
    "tls_allred_time_seconds": 2,
    "seed": 42,
}


def resolve_sumo_binary(name: str) -> str:
    """Locate a SUMO binary via PATH, SUMO_HOME, or the eclipse-sumo package."""
    found = shutil.which(name)
    if found:
        return found

    candidates: list[Path] = []
    env_home = os.environ.get("SUMO_HOME")
    if env_home:
        candidates.append(Path(env_home) / "bin")
    try:
        import sumo  # type: ignore[import-not-found]

        pkg_home = getattr(sumo, "SUMO_HOME", None)
        if pkg_home:
            candidates.append(Path(pkg_home) / "bin")
    except ImportError:
        pass

    for bin_dir in candidates:
        for suffix in (".exe", ""):
            exe = bin_dir / f"{name}{suffix}"
            if exe.exists():
                return str(exe)

    raise FileNotFoundError(
        f"SUMO binary '{name}' not found. Install eclipse-sumo or set SUMO_HOME."
    )


def generate_network(
    spec: dict[str, Any] | None = None,
    output_net: Path = DEFAULT_NET_FILE,
) -> Path:
    """Generate the SUMO .net.xml file using netgenerate."""
    cfg = dict(DEFAULT_NETWORK_SPEC)
    if spec:
        cfg.update(spec)

    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    output_net.parent.mkdir(parents=True, exist_ok=True)
    SOURCE_CONFIG_FILE.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    netgenerate = resolve_sumo_binary("netgenerate")
    cmd = [
        netgenerate,
        "--grid",
        f"--grid.x-number={cfg['grid_x_number']}",
        f"--grid.y-number={cfg['grid_y_number']}",
        f"--grid.length={cfg['grid_length_meters']}",
        f"--grid.attach-length={cfg['attach_length_meters']}",
        f"--default.lanenumber={cfg['default_lane_number']}",
        f"--default.speed={cfg['default_speed_mps']}",
        "--default-junction-type=traffic_light",
        "--tls.guess=true",
        "--tls.default-type=static",
        f"--tls.cycle.time={cfg['tls_cycle_time_seconds']}",
        f"--tls.yellow.time={cfg['tls_yellow_time_seconds']}",
        f"--tls.allred.time={cfg['tls_allred_time_seconds']}",
        "--no-turnarounds=true",
        f"--seed={cfg['seed']}",
        f"--output-file={output_net}",
    ]

    completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"netgenerate failed (exit {completed.returncode}):\n"
            f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )

    if not output_net.is_file():
        raise RuntimeError(f"Expected generated network file not found: {output_net}")

    return output_net


def extract_network_metadata(net_file: Path) -> dict[str, Any]:
    """Read actual IDs, lanes, speed limits, and TLS programs from a .net.xml file."""
    net = sumolib.net.readNet(str(net_file), withPrograms=True)

    junctions: list[dict[str, Any]] = []
    for node in sorted(net.getNodes(), key=lambda n: n.getID()):
        x, y = node.getCoord()
        junctions.append(
            {
                "id": node.getID(),
                "type": node.getType(),
                "x": round(float(x), 2),
                "y": round(float(y), 2),
                "incoming_edges": sorted(e.getID() for e in node.getIncoming()),
                "outgoing_edges": sorted(e.getID() for e in node.getOutgoing()),
            }
        )

    edges: list[dict[str, Any]] = []
    for edge in sorted(net.getEdges(), key=lambda e: e.getID()):
        lanes = [
            {
                "id": lane.getID(),
                "index": lane.getIndex(),
                "length_m": round(float(lane.getLength()), 2),
                "speed_mps": round(float(lane.getSpeed()), 2),
            }
            for lane in edge.getLanes()
        ]
        edges.append(
            {
                "id": edge.getID(),
                "from_junction": edge.getFromNode().getID(),
                "to_junction": edge.getToNode().getID(),
                "lane_count": len(lanes),
                "length_m": round(float(edge.getLength()), 2),
                "speed_limit_mps": round(float(edge.getSpeed()), 2),
                "lanes": lanes,
            }
        )

    traffic_lights: list[dict[str, Any]] = []
    for tls in sorted(net.getTrafficLights(), key=lambda t: t.getID()):
        programs_out: dict[str, list[dict[str, Any]]] = {}
        for prog_id, prog in sorted(tls.getPrograms().items()):
            phases_out = []
            for idx, phase in enumerate(prog.getPhases()):
                phases_out.append(
                    {
                        "index": idx,
                        "duration_s": float(phase.duration),
                        "state": str(phase.state),
                    }
                )
            programs_out[str(prog_id)] = phases_out

        # Extract controlled incoming/outgoing edge pairs per link index
        connections = tls.getConnections()
        controlled_links = []
        for conn in connections:
            in_lane, out_lane, link_idx = conn
            controlled_links.append(
                {
                    "link_index": int(link_idx),
                    "from_lane": in_lane.getID(),
                    "from_edge": in_lane.getEdge().getID(),
                    "to_lane": out_lane.getID(),
                    "to_edge": out_lane.getEdge().getID(),
                }
            )
        controlled_links.sort(key=lambda item: item["link_index"])

        traffic_lights.append(
            {
                "id": tls.getID(),
                "programs": programs_out,
                "controlled_links": controlled_links,
            }
        )

    fringe_entry_edges = sorted(
        e["id"]
        for e in edges
        if any(
            j["id"] == e["from_junction"] and len(j["incoming_edges"]) <= 1
            for j in junctions
        )
    )
    fringe_exit_edges = sorted(
        e["id"]
        for e in edges
        if any(
            j["id"] == e["to_junction"] and len(j["outgoing_edges"]) <= 1
            for j in junctions
        )
    )

    return {
        "schema_version": "1.0.0",
        "kb_version": "0.1.0",
        "network_id": NETWORK_NAME,
        "network_file": str(net_file.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "summary": {
            "junction_count": len(junctions),
            "signalized_junction_count": len(traffic_lights),
            "edge_count": len(edges),
            "fringe_entry_edges": fringe_entry_edges,
            "fringe_exit_edges": fringe_exit_edges,
        },
        "junctions": junctions,
        "edges": edges,
        "traffic_lights": traffic_lights,
    }


def write_road_network_kb(net_file: Path, output_path: Path = KB_ROAD_NETWORK_PATH) -> dict[str, Any]:
    """Extract and persist road_network.json from the actual generated SUMO network."""
    metadata = extract_network_metadata(net_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> int:
    net_file = generate_network()
    metadata = write_road_network_kb(net_file)
    summary = metadata["summary"]
    print(f"Generated SUMO network: {net_file}")
    print(f"Updated Knowledge Base: {KB_ROAD_NETWORK_PATH}")
    print(json.dumps(summary, indent=2))
    print("Traffic light IDs:", [t["id"] for t in metadata["traffic_lights"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
