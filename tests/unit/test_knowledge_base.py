"""unit tests for Knowledge Base validation and failure handling."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from knowledge_base.repository import DEFAULT_KB_DIR, KnowledgeBaseError, KnowledgeBaseRepository


def _copy_kb(tmp_path: Path) -> Path:
    dest = tmp_path / "kb"
    dest.mkdir()
    for name in (
        "road_network.json",
        "traffic_rules.json",
        "priority_policies.json",
        "scenario_catalog.json",
    ):
        shutil.copy(DEFAULT_KB_DIR / name, dest / name)
    return dest


def test_default_knowledge_base_loads_and_validates() -> None:
    kb = KnowledgeBaseRepository()
    assert kb.get_tls_ids() == ("A0", "A1", "B0", "B1", "C0", "C1")
    assert len(kb.get_edge_ids()) == 34
    assert "rules:1.0.0" in kb.kb_version
    assert kb.get_legal_transitions(0) == (0, 1)
    assert kb.get_legal_transitions(1) == (2,)
    # left0A0 is an East-West approach at A0 -> should map to phase 3 (EW green)
    assert kb.get_green_phase_for_approach("A0", "left0A0") == 3
    # bottom0A0 is a North-South approach at A0 -> should map to phase 0 (NS green)
    assert kb.get_green_phase_for_approach("A0", "bottom0A0") == 0


def test_missing_kb_file_raises(tmp_path: Path) -> None:
    kb_dir = _copy_kb(tmp_path)
    (kb_dir / "traffic_rules.json").unlink()
    with pytest.raises(KnowledgeBaseError, match="Missing Knowledge Base file"):
        KnowledgeBaseRepository(kb_dir)


def test_malformed_json_raises(tmp_path: Path) -> None:
    kb_dir = _copy_kb(tmp_path)
    (kb_dir / "priority_policies.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="Malformed JSON"):
        KnowledgeBaseRepository(kb_dir)


def test_unsupported_schema_version_raises(tmp_path: Path) -> None:
    kb_dir = _copy_kb(tmp_path)
    path = kb_dir / "traffic_rules.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["schema_version"] = "9.9.9"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="Unsupported schema_version"):
        KnowledgeBaseRepository(kb_dir)


def test_unknown_tls_id_in_traffic_rules_raises(tmp_path: Path) -> None:
    kb_dir = _copy_kb(tmp_path)
    path = kb_dir / "traffic_rules.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["intersections"]["Z99"] = {"program_id": "0", "phase_count": 6}
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="unknown TLS ID"):
        KnowledgeBaseRepository(kb_dir)


def test_inconsistent_phase_count_raises(tmp_path: Path) -> None:
    kb_dir = _copy_kb(tmp_path)
    path = kb_dir / "traffic_rules.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["intersections"]["A0"]["phase_count"] = 99
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="Phase count mismatch"):
        KnowledgeBaseRepository(kb_dir)
