"""smoke tests verifying repository structure and diagnostic script."""

from __future__ import annotations

from pathlib import Path

from scripts.check_environment import check_environment

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_required_directories_exist() -> None:
    expected = [
        "config",
        "simulation/network/source",
        "simulation/network/generated",
        "simulation/routes",
        "simulation/scenarios",
        "agents",
        "knowledge_base/schemas",
        "llm/prompt_templates",
        "safety",
        "control",
        "evaluation",
        "dashboard",
        "data/runs",
        "data/reports",
        "tests/unit",
        "tests/integration",
        "tests/regression",
        "scripts",
    ]
    for rel in expected:
        assert (PROJECT_ROOT / rel).is_dir(), f"Missing directory: {rel}"


def test_required_root_files_exist() -> None:
    for filename in (
        "README.md",
        "requirements.txt",
        ".env.example",
        ".gitignore",
        "config/settings.yaml",
    ):
        assert (PROJECT_ROOT / filename).is_file(), f"Missing file: {filename}"


def test_environment_report_structure() -> None:
    report = check_environment()
    assert "python_version" in report
    assert "sumo_binaries" in report
    assert set(report["sumo_binaries"].keys()) == {
        "sumo",
        "sumo-gui",
        "netgenerate",
        "netconvert",
    }
