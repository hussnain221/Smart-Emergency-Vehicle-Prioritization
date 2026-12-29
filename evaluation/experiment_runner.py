"""Batch experiment runner comparing strategies across identical scenarios & seeds."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agents.messages import ControlStrategy
from evaluation.report_generator import generate_markdown_report
from knowledge_base.repository import KnowledgeBaseRepository
from llm.provider_interface import LLMProvider, MockLLMProvider
from scripts.generate_routes import EmergencyVehicleSpec, generate_scenario_files
from simulation.simulation_runner import SimulationRunner, SimulationRunResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "data" / "reports"
RUNS_DIR = PROJECT_ROOT / "data" / "runs"

AGGREGATED_METRIC_KEYS = (
    "ev_mean_travel_time_sim_s",
    "ev_mean_waiting_time_sim_s",
    "ev_mean_request_to_priority_latency_sim_s",
    "normal_mean_travel_time_sim_s",
    "normal_mean_waiting_time_sim_s",
    "throughput_vehicles",
    "avg_total_queue_vehicles",
    "max_edge_queue_vehicles",
    "validator_rejected_count",
    "llm_fallback_count",
    "mean_decision_latency_wall_s",
)


class ExperimentRunner:
    """Runs like-for-like scenario x strategy x seed matrices and saves reproducible outputs."""

    def __init__(self, kb: KnowledgeBaseRepository | None = None) -> None:
        self._kb = kb or KnowledgeBaseRepository()
        self._sim_runner = SimulationRunner(self._kb)

    def run_matrix(
        self,
        scenario_ids: list[str],
        strategies: list[ControlStrategy],
        seeds: list[int],
        horizon_s: float | None = None,
        decision_interval_s: float = 5.0,
        llm_provider: LLMProvider | None = None,
        experiment_name: str | None = None,
        reports_root: Path = REPORTS_DIR,
        runs_root: Path = RUNS_DIR,
    ) -> dict[str, Any]:
        exp_id = experiment_name or f"exp_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
        exp_dir = reports_root / exp_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        generated_cfg_dir = exp_dir / "generated_configs"
        generated_routes_dir = exp_dir / "generated_routes"

        raw_results: list[SimulationRunResult] = []

        for scen_id in scenario_ids:
            scenario = self._kb.get_scenario(scen_id)
            if scenario is None:
                raise ValueError(f"Unknown scenario_id '{scen_id}' in Knowledge Base.")

            ev_specs = [
                EmergencyVehicleSpec(
                    vehicle_id=ev.vehicle_id,
                    vtype_id=ev.vtype_id,
                    severity=ev.severity,
                    depart_s=ev.depart_s,
                    origin_edge=ev.origin_edge,
                    destination_edge=ev.destination_edge,
                )
                for ev in scenario.emergency_vehicles
            ]

            for seed in seeds:
                # Generate one shared route/config per (scenario, seed) so all strategies see identical demand
                manifest = generate_scenario_files(
                    scenario_name=f"{scen_id}_s{seed}",
                    traffic_profile=scenario.traffic_profile,
                    emergency_vehicles=ev_specs,
                    horizon_s=horizon_s or scenario.horizon_s,
                    seed=seed,
                    routes_dir=generated_routes_dir,
                    scenarios_dir=generated_cfg_dir,
                )
                # Patch relative paths inside temp sumocfg to absolute paths so it runs from any directory
                cfg_path = generated_cfg_dir / f"{scen_id}_s{seed}_headless.sumocfg"
                route_path = generated_routes_dir / f"{scen_id}_s{seed}_seed{seed}.rou.xml"
                net_abs = (
                    PROJECT_ROOT / "simulation" / "network" / "generated" / "urban_grid_2x3.net.xml"
                ).resolve()
                cfg_path.write_text(
                    f"""<configuration>
    <input>
        <net-file value="{net_abs}"/>
        <route-files value="{route_path.resolve()}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{int(horizon_s or scenario.horizon_s)}"/>
        <step-length value="1.0"/>
    </time>
    <processing>
        <time-to-teleport value="300"/>
    </processing>
    <random_number>
        <seed value="{seed}"/>
    </random_number>
</configuration>
""",
                    encoding="utf-8",
                )
                _ = manifest

                for strategy in strategies:
                    provider = llm_provider
                    if strategy == ControlStrategy.LLM_ASSISTED and provider is None:
                        provider = MockLLMProvider(mode="select_first")
                    res = self._sim_runner.run(
                        scenario=scenario,
                        sumocfg_path=cfg_path,
                        strategy=strategy,
                        seed=seed,
                        decision_interval_s=decision_interval_s,
                        horizon_s=horizon_s or scenario.horizon_s,
                        use_gui=False,
                        llm_provider=provider if strategy == ControlStrategy.LLM_ASSISTED else None,
                        output_dir=runs_root,
                    )
                    raw_results.append(res)

        raw_rows = [self._flatten_result(r) for r in raw_results]
        summary_rows = self._aggregate_rows(raw_rows)

        raw_csv = exp_dir / "raw_runs.csv"
        raw_json = exp_dir / "raw_runs.json"
        summary_csv = exp_dir / "summary.csv"
        report_md = exp_dir / "report.md"

        self._write_csv(raw_csv, raw_rows)
        raw_json.write_text(json.dumps(raw_rows, indent=2) + "\n", encoding="utf-8")
        self._write_csv(summary_csv, summary_rows)
        report_text = generate_markdown_report(
            experiment_id=exp_id,
            kb_version=self._kb.kb_version,
            seeds=seeds,
            summary_rows=summary_rows,
            raw_rows=raw_rows,
        )
        report_md.write_text(report_text, encoding="utf-8")

        return {
            "experiment_id": exp_id,
            "experiment_dir": str(exp_dir),
            "raw_runs_csv": str(raw_csv),
            "summary_csv": str(summary_csv),
            "report_md": str(report_md),
            "total_runs": len(raw_rows),
            "summary_rows": summary_rows,
        }

    @staticmethod
    def _flatten_result(res: SimulationRunResult) -> dict[str, Any]:
        row: dict[str, Any] = {
            "run_id": res.run_id,
            "scenario_id": res.scenario_id,
            "strategy": res.strategy.value,
            "seed": res.seed,
            "status": res.status,
            "error": res.error,
            "kb_version": res.kb_version,
            "horizon_s": res.horizon_s,
            "final_sim_time_s": res.final_sim_time_s,
            "wall_duration_s": res.wall_duration_s,
            "provider": res.metadata.get("provider"),
            "model": res.metadata.get("model"),
            "python_version": res.metadata.get("python_version"),
        }
        row.update(res.metrics)
        return row

    @staticmethod
    def _aggregate_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in raw_rows:
            grouped[(row["scenario_id"], row["strategy"])].append(row)

        summary: list[dict[str, Any]] = []
        for (scen_id, strat), rows in sorted(grouped.items()):
            entry: dict[str, Any] = {
                "scenario_id": scen_id,
                "strategy": strat,
                "sample_count": len(rows),
                "completed_runs": sum(1 for r in rows if r["status"] == "completed"),
            }
            for key in AGGREGATED_METRIC_KEYS:
                vals = [float(r[key]) for r in rows if r.get(key) is not None]
                if vals:
                    entry[f"{key}_mean"] = round(statistics.fmean(vals), 3)
                    entry[f"{key}_std"] = (
                        round(statistics.stdev(vals), 3) if len(vals) >= 2 else 0.0
                    )
                else:
                    entry[f"{key}_mean"] = None
                    entry[f"{key}_std"] = None
            summary.append(entry)
        return summary

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        fieldnames = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
