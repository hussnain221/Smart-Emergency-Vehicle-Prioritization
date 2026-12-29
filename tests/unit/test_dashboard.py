"""unit tests for read-only dashboard data-loading helpers."""

from __future__ import annotations

import json
from pathlib import Path

from dashboard.app import (
    build_metric_chart_dict,
    compute_improvement_summary,
    list_experiments,
    load_csv_rows,
    load_event_log,
    run_safety_lab_scenario,
)
from knowledge_base.repository import KnowledgeBaseRepository


def test_dashboard_handles_empty_or_missing_directories(tmp_path: Path) -> None:
    assert list_experiments(tmp_path / "missing") == []
    assert load_csv_rows(tmp_path / "missing.csv") == []
    assert load_event_log("nonexistent_run", runs_dir=tmp_path) == []


def test_dashboard_loads_summary_and_events(tmp_path: Path) -> None:
    exp_dir = tmp_path / "reports" / "exp_demo"
    exp_dir.mkdir(parents=True)
    (exp_dir / "summary.csv").write_text(
        "scenario_id,strategy,ev_mean_waiting_time_sim_s_mean\n"
        "competing_emergencies,fixed_time,18.67\n"
        "competing_emergencies,rule_based,0.0\n"
        "baseline_no_emergency,fixed_time,\n",
        encoding="utf-8",
    )

    exps = list_experiments(tmp_path / "reports")
    assert len(exps) == 1
    rows = load_csv_rows(exp_dir / "summary.csv")
    assert len(rows) == 3

    chart = build_metric_chart_dict(rows, "ev_mean_waiting_time_sim_s_mean")
    assert chart == {
        "fixed_time": {"competing_emergencies": 18.67},
        "rule_based": {"competing_emergencies": 0.0},
    }

    run_dir = tmp_path / "runs" / "run_1"
    run_dir.mkdir(parents=True)
    (run_dir / "events.jsonl").write_text(
        json.dumps({"event_type": "run_start", "sim_time_s": 0.0, "payload": {}}) + "\n",
        encoding="utf-8",
    )
    events = load_event_log("run_1", runs_dir=tmp_path / "runs")
    assert len(events) == 1
    assert events[0]["event_type"] == "run_start"


def test_streamlit_dashboard_renders_without_error() -> None:
    """Verify the actual Streamlit app executes cleanly against saved reports."""
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=45)
    assert not at.exception, f"Streamlit raised exception: {at.exception}"
    assert len(at.title) == 1


def test_dashboard_improvement_and_safety_lab() -> None:
    kb = KnowledgeBaseRepository()
    rej = run_safety_lab_scenario("illegal_jump", kb)
    assert rej["status"] == "rejected"
    assert "ILLEGAL_PHASE_TRANSITION" in rej["reason_codes"]

    ok = run_safety_lab_scenario("valid_yellow", kb)
    assert ok["status"] == "accepted"

    imp = compute_improvement_summary(
        [
            {
                "scenario_id": "s1",
                "strategy": "fixed_time",
                "ev_mean_waiting_time_sim_s_mean": "20.0",
                "ev_mean_travel_time_sim_s_mean": "80.0",
                "normal_mean_travel_time_sim_s_mean": "70.0",
            },
            {
                "scenario_id": "s1",
                "strategy": "rule_based",
                "ev_mean_waiting_time_sim_s_mean": "2.0",
                "ev_mean_travel_time_sim_s_mean": "65.0",
                "normal_mean_travel_time_sim_s_mean": "72.0",
            },
        ]
    )
    assert len(imp) == 1
    assert imp[0]["ev_wait_reduction_pct"] == 90.0
    assert imp[0]["ev_travel_time_saved_s"] == 15.0
    assert imp[0]["normal_travel_delta_s"] == 2.0

