"""Validate generated SUMO network (and optional routes/configs) using SUMO tools.

Checks XML validity, network connectivity, signalized junction presence,
duplicate IDs, and runs a headless SUMO dry-run to confirm the network loads cleanly.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import sumolib

from scripts.generate_network import DEFAULT_NET_FILE, resolve_sumo_binary

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def validate_network_file(net_file: Path = DEFAULT_NET_FILE) -> dict[str, Any]:
    """Run structural, connectivity, and SUMO headless validation on a .net.xml file."""
    errors: list[str] = []
    warnings: list[str] = []

    if not net_file.is_file():
        return {"valid": False, "errors": [f"Network file not found: {net_file}"], "warnings": []}

    # 1. XML well-formedness & duplicate ID check
    try:
        tree = ET.parse(net_file)
        root = tree.getroot()
    except ET.ParseError as exc:
        return {"valid": False, "errors": [f"Malformed XML: {exc}"], "warnings": []}

    seen_edge_ids: set[str] = set()
    for edge_el in root.findall("edge"):
        eid = edge_el.attrib.get("id", "")
        if eid in seen_edge_ids:
            errors.append(f"Duplicate edge ID: {eid}")
        seen_edge_ids.add(eid)

    seen_junc_ids: set[str] = set()
    for junc_el in root.findall("junction"):
        jid = junc_el.attrib.get("id", "")
        if jid in seen_junc_ids:
            errors.append(f"Duplicate junction ID: {jid}")
        seen_junc_ids.add(jid)

    # 2. sumolib structural checks
    net = sumolib.net.readNet(str(net_file), withPrograms=True)
    edges = net.getEdges()
    tls_list = net.getTrafficLights()

    if len(edges) == 0:
        errors.append("Network has zero edges.")
    if not (4 <= len(tls_list) <= 6):
        errors.append(
            f"Expected 4-6 signalized intersections per spec, found {len(tls_list)}."
        )

    for tls in tls_list:
        programs = tls.getPrograms()
        if not programs:
            errors.append(f"Traffic light {tls.getID()} has no signal programs.")
        for prog_id, prog in programs.items():
            if not prog.getPhases():
                errors.append(f"Traffic light {tls.getID()} program {prog_id} has zero phases.")

    # Check connectivity: every edge arriving at a non-dead_end junction must have outgoing connections
    for edge in edges:
        to_node = edge.getToNode()
        if to_node.getType() != "dead_end" and len(edge.getOutgoing()) == 0:
            errors.append(f"Disconnected edge (no valid outgoing connections): {edge.getID()}")

    # 3. Headless SUMO dry-run validation (0-step load)
    sumo_bin = resolve_sumo_binary("sumo")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = Path(tmpdir) / "validate.sumocfg"
        tmp_cfg.write_text(
            f"""<configuration>
    <input>
        <net-file value="{net_file.resolve()}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="10"/>
    </time>
</configuration>
""",
            encoding="utf-8",
        )
        completed = subprocess.run(
            [sumo_bin, "-c", str(tmp_cfg), "--no-step-log", "true"],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            errors.append(
                f"Headless SUMO validation failed (exit {completed.returncode}): "
                f"{completed.stderr.strip() or completed.stdout.strip()}"
            )
        elif completed.stderr.strip():
            warnings.append(completed.stderr.strip())

    return {
        "valid": len(errors) == 0,
        "network_file": str(net_file),
        "edge_count": len(edges),
        "junction_count": len(net.getNodes()),
        "signalized_junction_count": len(tls_list),
        "traffic_light_ids": sorted(t.getID() for t in tls_list),
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_NET_FILE
    result = validate_network_file(target)
    print(json.dumps(result, indent=2))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
