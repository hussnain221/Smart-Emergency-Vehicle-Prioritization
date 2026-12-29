"""integration test running SumoAdapter against a live headless SUMO session."""

from __future__ import annotations

from scripts.generate_routes import SCENARIOS_DIR
from simulation.sumo_adapter import SumoAdapter, SumoRunConfig


def test_sumo_adapter_live_headless_run() -> None:
    cfg_path = SCENARIOS_DIR / "competing_emergencies_headless.sumocfg"
    run_cfg = SumoRunConfig(
        sumocfg_path=cfg_path,
        use_gui=False,
        step_length_s=1.0,
        decision_interval_s=5.0,
        seed=42,
    )
    with SumoAdapter(run_cfg) as adapter:
        assert adapter.is_running
        # Step 40s (8 decision intervals) so amb_1 (depart=30s) enters the network
        for _ in range(8):
            adapter.step_decision_interval()
        snap = adapter.get_snapshot()
        assert snap.simulation_time_s == 40.0
        assert len(snap.traffic_lights) == 6
        assert len(snap.edges) == 34
        assert "amb_1" in snap.vehicles
        assert snap.vehicles["amb_1"].vclass == "emergency"
    assert not adapter.is_running
