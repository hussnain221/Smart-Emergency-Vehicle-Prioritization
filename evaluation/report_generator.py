"""Markdown comparison report generator for recorded SUMO experiment runs."""

from __future__ import annotations

from typing import Any


def _fmt(mean: Any, std: Any) -> str:
    if mean is None:
        return "N/A"
    if std is None:
        return f"{mean:.2f}"
    return f"{mean:.2f} ± {std:.2f}"


def generate_markdown_report(
    experiment_id: str,
    kb_version: str,
    seeds: list[int],
    summary_rows: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
) -> str:
    """Render an academic comparison table strictly from actual recorded results."""
    lines = [
        f"# Experiment Report: `{experiment_id}`",
        "",
        "Metrics recorded from Eclipse SUMO simulation runs.",
        "",
        f"- **Knowledge Base Version:** `{kb_version}`",
        f"- **Seeds:** `{seeds}` (`n = {len(seeds)}` per scenario/strategy)",
        f"- **Total Recorded Runs:** `{len(raw_rows)}`",
        "",
        "## Strategy Comparison (Mean ± Std)",
        "",
        "| Scenario | Strategy | n | EV Travel (sim s) | EV Wait (sim s) | Normal Travel (sim s) | Normal Wait (sim s) | Throughput | Avg Queue | Validator Rejects | LLM Fallbacks |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in summary_rows:
        lines.append(
            f"| `{r['scenario_id']}` | `{r['strategy']}` | {r['sample_count']} | "
            f"{_fmt(r.get('ev_mean_travel_time_sim_s_mean'), r.get('ev_mean_travel_time_sim_s_std'))} | "
            f"{_fmt(r.get('ev_mean_waiting_time_sim_s_mean'), r.get('ev_mean_waiting_time_sim_s_std'))} | "
            f"{_fmt(r.get('normal_mean_travel_time_sim_s_mean'), r.get('normal_mean_travel_time_sim_s_std'))} | "
            f"{_fmt(r.get('normal_mean_waiting_time_sim_s_mean'), r.get('normal_mean_waiting_time_sim_s_std'))} | "
            f"{_fmt(r.get('throughput_vehicles_mean'), r.get('throughput_vehicles_std'))} | "
            f"{_fmt(r.get('avg_total_queue_vehicles_mean'), r.get('avg_total_queue_vehicles_std'))} | "
            f"{_fmt(r.get('validator_rejected_count_mean'), r.get('validator_rejected_count_std'))} | "
            f"{_fmt(r.get('llm_fallback_count_mean'), r.get('llm_fallback_count_std'))} |"
        )

    lines.extend(
        [
            "",
            "## Metric Definitions",
            "- **EV / Normal Travel (sim s):** SUMO simulation arrival time minus departure time.",
            "- **EV / Normal Wait (sim s):** SUMO accumulated waiting time (stopped under speed threshold).",
            "- **Throughput:** Total vehicles arriving at their destination within the simulation horizon.",
            "- **Avg Queue:** Mean total halting vehicle count across all 34 network edges.",
            "- **Validator Rejects:** Count of proposals rejected by the deterministic Safety Validator.",
            "",
        ]
    )
    return "\n".join(lines)
