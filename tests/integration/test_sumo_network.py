"""integration tests verifying generated SUMO network and road_network KB."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.generate_network import DEFAULT_NET_FILE, KB_ROAD_NETWORK_PATH
from scripts.validate_sumo_files import validate_network_file


def test_generated_network_is_valid() -> None:
    result = validate_network_file(DEFAULT_NET_FILE)
    assert result["valid"] is True, f"Validation errors: {result['errors']}"
    assert result["signalized_junction_count"] == 6
    assert result["traffic_light_ids"] == ["A0", "A1", "B0", "B1", "C0", "C1"]
    assert result["edge_count"] == 34


def test_road_network_kb_matches_generated_network() -> None:
    assert KB_ROAD_NETWORK_PATH.is_file()
    data = json.loads(KB_ROAD_NETWORK_PATH.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0.0"
    assert data["summary"]["signalized_junction_count"] == 6
    tls_ids = sorted(t["id"] for t in data["traffic_lights"])
    assert tls_ids == ["A0", "A1", "B0", "B1", "C0", "C1"]
    for tls in data["traffic_lights"]:
        assert tls["programs"], f"TLS {tls['id']} missing programs"
        assert tls["controlled_links"], f"TLS {tls['id']} missing controlled links"


def test_validate_network_rejects_missing_file(tmp_path: Path) -> None:
    result = validate_network_file(tmp_path / "nonexistent.net.xml")
    assert result["valid"] is False
    assert any("not found" in err.lower() for err in result["errors"])


def test_validate_network_rejects_malformed_xml(tmp_path: Path) -> None:
    bad_file = tmp_path / "broken.net.xml"
    bad_file.write_text("<net><edge id='e1'></net>", encoding="utf-8")
    result = validate_network_file(bad_file)
    assert result["valid"] is False
    assert any("malformed xml" in err.lower() for err in result["errors"])
