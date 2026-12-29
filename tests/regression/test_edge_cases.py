"""Edge-case audit and architectural invariant regression tests."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from evaluation.metrics import MetricsCollector
from simulation.state_snapshot import SimulationSnapshot
from simulation.sumo_adapter import SumoAdapter, SumoAdapterError, SumoRunConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_only_sumo_adapter_imports_traci() -> None:
    """Architectural invariant: no agent, controller, validator, LLM, or dashboard imports traci."""
    forbidden_dirs = ("agents", "control", "safety", "llm", "knowledge_base", "evaluation", "dashboard")
    violations: list[str] = []
    for folder in forbidden_dirs:
        for py_file in (PROJECT_ROOT / folder).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "traci" or alias.name.startswith("traci."):
                            violations.append(str(py_file))
                elif isinstance(node, ast.ImportFrom) and node.module and (
                    node.module == "traci" or node.module.startswith("traci.")
                ):
                    violations.append(str(py_file))
    assert not violations, f"Modules illegally importing traci: {violations}"


def test_zero_vehicle_metrics_report_none_not_misleading_zero() -> None:
    """Edge case: empty demand / zero vehicles reports None rather than 0.0 travel/waiting time."""
    metrics = MetricsCollector(emergency_vehicle_ids=set())
    empty_snap = SimulationSnapshot(
        snapshot_id="snap_empty",
        simulation_time_s=10.0,
        captured_at_step=10,
    )
    metrics.record_snapshot(empty_snap, [])
    summary = metrics.summarize()
    assert summary["ev_mean_travel_time_sim_s"] is None
    assert summary["ev_mean_waiting_time_sim_s"] is None
    assert summary["normal_mean_travel_time_sim_s"] is None
    assert summary["avg_total_queue_vehicles"] is None
    assert summary["max_edge_queue_vehicles"] is None
    assert summary["throughput_vehicles"] == 0


def test_traci_disconnect_marks_not_running_and_cleans_up(tmp_path: Path) -> None:
    """Edge case: TraCI disconnect during step raises SumoAdapterError and cleans up."""
    cfg_file = tmp_path / "dummy.sumocfg"
    cfg_file.write_text("<configuration/>", encoding="utf-8")

    fake_conn = MagicMock()
    fake_conn.edge.getIDList.return_value = ["left0A0"]
    fake_conn.edge.getLaneNumber.return_value = 2
    fake_conn.trafficlight.getIDList.return_value = ["A0"]
    fake_conn.trafficlight.getPhase.return_value = 0
    fake_conn.trafficlight.getControlledLanes.return_value = ["left0A0_0"]
    fake_conn.simulation.getTime.return_value = 0.0
    fake_conn.simulationStep.side_effect = ConnectionResetError("SUMO process crashed")

    fake_traci = MagicMock()
    fake_traci.getConnection.return_value = fake_conn

    adapter = SumoAdapter(SumoRunConfig(sumocfg_path=cfg_file), traci_module=fake_traci)
    try:
        adapter.start()
        assert adapter.is_running is True
        with pytest.raises(SumoAdapterError, match="disconnected"):
            adapter.step(1)
        assert adapter.is_running is False
    finally:
        adapter.close()
    fake_conn.close.assert_called_once()
