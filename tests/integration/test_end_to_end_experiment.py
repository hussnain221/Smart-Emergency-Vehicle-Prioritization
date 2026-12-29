"""integration test running all 3 strategies end-to-end in live SUMO."""

from __future__ import annotations

from pathlib import Path

from agents.messages import ControlStrategy
from evaluation.experiment_runner import ExperimentRunner
from llm.provider_interface import MockLLMProvider


def test_experiment_runner_end_to_end_all_three_strategies(tmp_path: Path) -> None:
    runner = ExperimentRunner()
    res = runner.run_matrix(
        scenario_ids=["competing_emergencies"],
        strategies=[
            ControlStrategy.FIXED_TIME,
            ControlStrategy.RULE_BASED,
            ControlStrategy.LLM_ASSISTED,
        ],
        seeds=[42],
        horizon_s=180.0,
        decision_interval_s=5.0,
        llm_provider=MockLLMProvider(mode="select_first"),
        experiment_name="smoke_exp",
        reports_root=tmp_path / "reports",
        runs_root=tmp_path / "runs",
    )
    assert res["total_runs"] == 3
    assert Path(res["raw_runs_csv"]).is_file()
    assert Path(res["summary_csv"]).is_file()
    assert Path(res["report_md"]).is_file()
    report_text = Path(res["report_md"]).read_text(encoding="utf-8")
    assert "fixed_time" in report_text
    assert "rule_based" in report_text
    assert "llm_assisted" in report_text
