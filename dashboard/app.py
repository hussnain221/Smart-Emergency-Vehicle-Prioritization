r"""Streamlit analytics dashboard for SUMO emergency prioritization experiments.

Reads saved reports from `data/reports/` and event logs from `data/runs/`.
Includes an isolated Safety Validator sandbox and a 2x3 network topology view.

Launch:
    .\.venv\Scripts\streamlit.exe run dashboard/app.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from agents.messages import (
    ControlProposal,
    ControlStrategy,
    SignalAction,
    SignalActionType,
)
from knowledge_base.repository import KnowledgeBaseRepository
from safety.rule_validator import SafetyRuleValidator
from simulation.state_snapshot import (
    EdgeSnapshot,
    SimulationSnapshot,
    TrafficLightSnapshot,
    VehicleSnapshot,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "data" / "reports"
RUNS_DIR = PROJECT_ROOT / "data" / "runs"


def list_experiments(reports_dir: Path = REPORTS_DIR) -> list[Path]:
    if not reports_dir.is_dir():
        return []
    return sorted(
        [p for p in reports_dir.iterdir() if p.is_dir() and (p / "summary.csv").is_file()],
        reverse=True,
    )


def load_csv_rows(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load_event_log(run_id: str, runs_dir: Path = RUNS_DIR) -> list[dict[str, Any]]:
    log_path = runs_dir / run_id / "events.jsonl"
    if not log_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def build_metric_chart_dict(
    summary_rows: list[dict[str, Any]],
    metric_col: str,
) -> dict[str, dict[str, float]]:
    """Pivot summary rows into {strategy: {scenario_id: value}} for Streamlit bar_chart."""
    chart_data: dict[str, dict[str, float]] = {}
    for row in summary_rows:
        raw_val = row.get(metric_col)
        if raw_val in (None, "", "None"):
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        strat = str(row["strategy"])
        scen = str(row["scenario_id"])
        chart_data.setdefault(strat, {})[scen] = val
    return chart_data


def compute_improvement_summary(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute EV wait reduction (%) and normal travel delta (sim s) vs fixed_time per scenario."""
    by_scen: dict[str, dict[str, dict[str, Any]]] = {}
    for row in summary_rows:
        by_scen.setdefault(row["scenario_id"], {})[row["strategy"]] = row

    out: list[dict[str, Any]] = []
    for scen_id, strats in sorted(by_scen.items()):
        base = strats.get("fixed_time")
        if not base:
            continue
        base_ev_wait = _opt_float(base.get("ev_mean_waiting_time_sim_s_mean"))
        base_ev_tt = _opt_float(base.get("ev_mean_travel_time_sim_s_mean"))
        base_norm_tt = _opt_float(base.get("normal_mean_travel_time_sim_s_mean"))

        for strat_name in ("rule_based", "llm_assisted"):
            cand = strats.get(strat_name)
            if not cand:
                continue
            cand_ev_wait = _opt_float(cand.get("ev_mean_waiting_time_sim_s_mean"))
            cand_ev_tt = _opt_float(cand.get("ev_mean_travel_time_sim_s_mean"))
            cand_norm_tt = _opt_float(cand.get("normal_mean_travel_time_sim_s_mean"))

            ev_wait_red_pct = (
                round((base_ev_wait - cand_ev_wait) / base_ev_wait * 100.0, 1)
                if base_ev_wait is not None and base_ev_wait > 0 and cand_ev_wait is not None
                else None
            )
            ev_tt_saved_s = (
                round(base_ev_tt - cand_ev_tt, 2)
                if base_ev_tt is not None and cand_ev_tt is not None
                else None
            )
            norm_delta_s = (
                round(cand_norm_tt - base_norm_tt, 2)
                if base_norm_tt is not None and cand_norm_tt is not None
                else None
            )
            out.append(
                {
                    "scenario_id": scen_id,
                    "strategy": strat_name,
                    "ev_wait_reduction_pct": ev_wait_red_pct,
                    "ev_travel_time_saved_s": ev_tt_saved_s,
                    "normal_travel_delta_s": norm_delta_s,
                }
            )
    return out


def run_safety_lab_scenario(scenario_key: str, kb: KnowledgeBaseRepository) -> dict[str, Any]:
    """Evaluate a synthetic proposal against the real SafetyRuleValidator (zero TraCI)."""
    validator = SafetyRuleValidator(kb)
    base_snap = SimulationSnapshot(
        snapshot_id="snap_lab_40",
        simulation_time_s=40.0,
        captured_at_step=40,
        freshness_limit_seconds=5.0,
        active_vehicle_ids=("amb_1",),
        vehicles={
            "amb_1": VehicleSnapshot(
                vehicle_id="amb_1",
                vehicle_type="ambulance",
                vclass="emergency",
                edge_id="left0A0",
                speed_mps=10.0,
            )
        },
        edges={
            "A0B0": EdgeSnapshot(edge_id="A0B0", occupancy_pct=96.0 if scenario_key == "spillback" else 20.0, halting_count=16 if scenario_key == "spillback" else 1, is_blocked=(scenario_key == "spillback")),
            "A0A1": EdgeSnapshot(edge_id="A0A1", occupancy_pct=96.0 if scenario_key == "spillback" else 20.0, halting_count=16 if scenario_key == "spillback" else 1, is_blocked=(scenario_key == "spillback")),
            "A0bottom0": EdgeSnapshot(edge_id="A0bottom0", occupancy_pct=96.0 if scenario_key == "spillback" else 10.0, halting_count=16 if scenario_key == "spillback" else 0, is_blocked=(scenario_key == "spillback")),
        },
        traffic_lights={
            "A0": TrafficLightSnapshot(
                tls_id="A0",
                program_id="0",
                current_phase_index=0,
                current_phase_state="GGGgrrrrGGGgrrrr",
                phase_duration_s=25.0,
                elapsed_in_phase_s=3.0 if scenario_key == "min_green" else 15.0,
                remaining_in_phase_s=10.0,
            )
        },
    )

    sim_t_now = 55.0 if scenario_key == "stale_snapshot" else 40.0
    if scenario_key == "illegal_jump":
        proposal = ControlProposal(
            proposal_id="lab_illegal_jump",
            snapshot_id="snap_lab_40",
            strategy=ControlStrategy.LLM_ASSISTED,
            actions=(
                SignalAction(
                    tls_id="A0",
                    action_type=SignalActionType.SET_PHASE,
                    target_phase_index=3,
                    duration_s=20.0,
                    target_vehicle_id="amb_1",
                ),
            ),
            created_at_sim_time_s=40.0,
        )
    elif scenario_key == "hallucinated_tls":
        proposal = ControlProposal(
            proposal_id="lab_hallucinated",
            snapshot_id="snap_lab_40",
            strategy=ControlStrategy.LLM_ASSISTED,
            actions=(
                SignalAction(
                    tls_id="TLS_HALLUCINATED_99",
                    action_type=SignalActionType.SET_PHASE,
                    target_phase_index=1,
                    duration_s=5.0,
                ),
            ),
            created_at_sim_time_s=40.0,
        )
    elif scenario_key == "stale_snapshot":
        proposal = ControlProposal(
            proposal_id="lab_stale",
            snapshot_id="snap_lab_old_10",
            strategy=ControlStrategy.LLM_ASSISTED,
            actions=(
                SignalAction(
                    tls_id="A0",
                    action_type=SignalActionType.SET_PHASE,
                    target_phase_index=1,
                    duration_s=3.0,
                ),
            ),
            created_at_sim_time_s=10.0,
        )
    elif scenario_key == "spillback":
        proposal = ControlProposal(
            proposal_id="lab_spillback",
            snapshot_id="snap_lab_40",
            strategy=ControlStrategy.RULE_BASED,
            actions=(
                SignalAction(
                    tls_id="A0",
                    action_type=SignalActionType.SET_PHASE,
                    target_phase_index=1,
                    duration_s=3.0,
                    target_vehicle_id="amb_1",
                    target_edge_id="left0A0",
                ),
            ),
            created_at_sim_time_s=40.0,
        )
    elif scenario_key == "min_green":
        proposal = ControlProposal(
            proposal_id="lab_min_green",
            snapshot_id="snap_lab_40",
            strategy=ControlStrategy.RULE_BASED,
            actions=(
                SignalAction(
                    tls_id="A0",
                    action_type=SignalActionType.SET_PHASE,
                    target_phase_index=1,
                    duration_s=3.0,
                    target_vehicle_id="amb_1",
                ),
            ),
            created_at_sim_time_s=40.0,
        )
    else:  # valid_yellow
        proposal = ControlProposal(
            proposal_id="lab_valid_yellow",
            snapshot_id="snap_lab_40",
            strategy=ControlStrategy.LLM_ASSISTED,
            actions=(
                SignalAction(
                    tls_id="A0",
                    action_type=SignalActionType.SET_PHASE,
                    target_phase_index=1,
                    duration_s=3.0,
                    target_vehicle_id="amb_1",
                    target_edge_id="left0A0",
                ),
            ),
            created_at_sim_time_s=40.0,
        )

    result = validator.validate(proposal, base_snap, current_sim_time_s=sim_t_now)
    return {
        "proposal": proposal.model_dump(mode="json"),
        "status": result.status.value,
        "reason_codes": [r.value for r in result.reason_codes],
        "details": list(result.details),
    }


def _opt_float(value: Any) -> float | None:
    if value in (None, "", "None"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any, default: float = 0.0) -> float:
    val = _opt_float(value)
    return default if val is None else val


def render_dashboard() -> None:
    try:
        import streamlit as st
    except ImportError as exc:
        raise RuntimeError(
            "Streamlit is optional and not installed. Install with: pip install streamlit"
        ) from exc

    st.set_page_config(
        page_title="Emergency Vehicle Signal Prioritization",
        layout="wide",
    )

    st.title("Emergency Vehicle Signal Prioritization")
    st.caption(
        "SUMO traffic simulation analytics for fixed-time, rule-based, and LLM-assisted "
        "signal control under deterministic safety constraints."
    )

    kb = KnowledgeBaseRepository()
    experiments = list_experiments()
    if not experiments:
        st.info(
            "No saved experiment reports found in `data/reports/`. "
            "Run `python -m scripts.demo` or `python -m scripts.run_experiment` first."
        )
        return

    exp_names = [p.name for p in experiments]
    selected_name = st.sidebar.selectbox("Experiment Dataset", exp_names)
    exp_dir = REPORTS_DIR / selected_name

    summary_rows = load_csv_rows(exp_dir / "summary.csv")
    raw_rows = load_csv_rows(exp_dir / "raw_runs.csv")
    report_md = exp_dir / "report.md"

    if not summary_rows:
        st.warning(f"Experiment `{selected_name}` has an empty `summary.csv`.")
        return

    all_scenarios = sorted({r["scenario_id"] for r in summary_rows})
    all_strategies = sorted({r["strategy"] for r in summary_rows})
    selected_scenarios = st.sidebar.multiselect(
        "Filter Scenarios", all_scenarios, default=all_scenarios
    )
    selected_strategies = st.sidebar.multiselect(
        "Filter Strategies", all_strategies, default=all_strategies
    )

    filtered_summary = [
        r
        for r in summary_rows
        if r["scenario_id"] in selected_scenarios and r["strategy"] in selected_strategies
    ]
    filtered_raw = [
        r
        for r in raw_rows
        if r["scenario_id"] in selected_scenarios and r["strategy"] in selected_strategies
    ]

    if not filtered_summary:
        st.warning("No rows match the selected scenario/strategy filters.")
        return

    # KPI Strip including % EV wait reduction vs fixed_time
    improvements = compute_improvement_summary(filtered_summary)
    wait_reds = [
        x["ev_wait_reduction_pct"]
        for x in improvements
        if x["ev_wait_reduction_pct"] is not None
    ]
    norm_deltas = [
        x["normal_travel_delta_s"]
        for x in improvements
        if x["normal_travel_delta_s"] is not None
    ]
    total_runs = len(filtered_raw)
    total_rejects = sum(int(_safe_float(r.get("validator_rejected_count"))) for r in filtered_raw)
    total_fallbacks = sum(int(_safe_float(r.get("llm_fallback_count"))) for r in filtered_raw)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Recorded Runs", total_runs)
    k2.metric(
        "Avg EV Wait Reduction",
        f"{sum(wait_reds) / len(wait_reds):.1f}%" if wait_reds else "N/A",
    )
    k3.metric(
        "Avg Normal Travel Delta",
        f"{sum(norm_deltas) / len(norm_deltas):+.2f} s" if norm_deltas else "N/A",
    )
    k4.metric("Validator Rejections", total_rejects)
    k5.metric("LLM Fallbacks", total_fallbacks)

    tabs = st.tabs(
        [
            "Strategy Comparison",
            "Trade-Off Charts",
            "LLM Reasoning & Event Log",
            "Interactive Safety Validator Lab",
            "2x3 Network Map & Architecture",
            "Raw Data & Report",
        ]
    )

    with tabs[0]:
        st.subheader("Aggregated Strategy Comparison (Mean ± Std)")
        st.dataframe(filtered_summary, width="stretch")
        if improvements:
            st.subheader("Improvement vs. Fixed-Time Baseline")
            st.dataframe(improvements, width="stretch")
        if filtered_raw:
            st.caption(f"Knowledge Base Version: `{filtered_raw[0].get('kb_version', 'unknown')}`")

    with tabs[1]:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Emergency Vehicle Travel Time (sim s)")
            ev_tt = build_metric_chart_dict(filtered_summary, "ev_mean_travel_time_sim_s_mean")
            if ev_tt:
                st.bar_chart(ev_tt)
            else:
                st.info("No emergency vehicle travel time data in selection.")

            st.subheader("Normal Vehicle Travel Time (sim s)")
            norm_tt = build_metric_chart_dict(
                filtered_summary, "normal_mean_travel_time_sim_s_mean"
            )
            if norm_tt:
                st.bar_chart(norm_tt)
            else:
                st.info("No normal vehicle travel time data in selection.")

        with c2:
            st.subheader("Emergency Vehicle Waiting Time (sim s)")
            ev_wt = build_metric_chart_dict(filtered_summary, "ev_mean_waiting_time_sim_s_mean")
            if ev_wt:
                st.bar_chart(ev_wt)
            else:
                st.info("No emergency vehicle waiting time data in selection.")

            st.subheader("Average Network Queue Length (halting vehicles)")
            avg_q = build_metric_chart_dict(filtered_summary, "avg_total_queue_vehicles_mean")
            if avg_q:
                st.bar_chart(avg_q)
            else:
                st.info("No queue length data in selection.")

    with tabs[2]:
        st.subheader("Per-Run LLM Reasoning, Dynamic Rerouting & Validation Timeline")
        run_ids = [r["run_id"] for r in filtered_raw if r.get("run_id")]
        if not run_ids:
            st.info("No individual run IDs found.")
        else:
            chosen_run = st.selectbox("Select Run ID", run_ids)
            events = load_event_log(chosen_run)
            if not events:
                st.info(f"No `events.jsonl` found in `data/runs/{chosen_run}/`.")
            else:
                reroutes = [e for e in events if e.get("event_type") == "dynamic_reroute"]
                if reroutes:
                    st.success(f"Dynamic Rerouting Triggered ({len(reroutes)} event(s)):")
                    st.dataframe(
                        [
                            {
                                "sim_time_s": e.get("sim_time_s"),
                                "vehicle_id": e["payload"].get("vehicle_id"),
                                "blocked_edges": ", ".join(e["payload"].get("blocked_edges", [])),
                                "new_route": " -> ".join(e["payload"].get("new_route", [])),
                            }
                            for e in reroutes
                        ],
                        width="stretch",
                    )

                decision_rows = []
                for ev in events:
                    if ev.get("event_type") == "decision_cycle":
                        p = ev.get("payload", {})
                        decision_rows.append(
                            {
                                "sim_time_s": ev.get("sim_time_s"),
                                "selected_request": p.get("selected_request_id"),
                                "actions_exec": p.get("executed_actions"),
                                "validation": p.get("validation_status"),
                                "llm_used": p.get("llm_used"),
                                "candidate": p.get("selected_candidate_id"),
                                "llm_brief_reason": p.get("llm_brief_reason"),
                                "llm_latency_s": p.get("llm_latency_s"),
                                "fallback_reason": p.get("llm_fallback_reason"),
                            }
                        )
                st.write(f"Total events: **{len(events)}** ({len(decision_rows)} decision cycles)")
                if decision_rows:
                    st.dataframe(decision_rows, width="stretch")

    with tabs[3]:
        st.subheader("Safety Validator Sandbox")
        st.write(
            "Test how `SafetyRuleValidator` evaluates candidate proposals against "
            "signal timing, clearance, and spillback rules."
        )
        lab_options = {
            "Direct Green-to-Green Jump (skips yellow/all-red)": "illegal_jump",
            "Unknown Traffic Light ID": "hallucinated_tls",
            "Stale Snapshot (expired timestamp)": "stale_snapshot",
            "Downstream Spillback / Blocked Exit": "spillback",
            "Minimum Green Violation (3s < 8s)": "min_green",
            "Valid Yellow Transition (Phase 0 -> 1)": "valid_yellow",
        }
        chosen_label = st.selectbox("Choose Test Scenario", list(lab_options.keys()))
        lab_res = run_safety_lab_scenario(lab_options[chosen_label], kb)
        if lab_res["status"] == "accepted":
            st.success(f"VALIDATOR RESULT: ACCEPTED — Reason Codes: {lab_res['reason_codes']}")
        else:
            st.error(f"VALIDATOR RESULT: REJECTED — Reason Codes: {lab_res['reason_codes']}")
            for detail in lab_res["details"]:
                st.warning(detail)
        with st.expander("Inspect Submitted Proposal JSON"):
            st.json(lab_res["proposal"])

    with tabs[4]:
        st.subheader("2x3 Urban Grid Topology (Extracted from `road_network.json`)")
        road_net = json.loads(
            (PROJECT_ROOT / "knowledge_base" / "road_network.json").read_text(encoding="utf-8")
        )
        junc_rows = [
            {
                "junction_id": j["id"],
                "type": j["type"],
                "x_m": j["x"],
                "y_m": j["y"],
                "incoming": len(j["incoming_edges"]),
                "outgoing": len(j["outgoing_edges"]),
            }
            for j in road_net["junctions"]
        ]
        c_map, c_info = st.columns([2, 1])
        with c_map:
            st.scatter_chart(junc_rows, x="x_m", y="y_m", color="type")
        with c_info:
            st.markdown(
                """
                **Signalized Intersections (6):** `A0, A1, B0, B1, C0, C1`
                **Directed Road Edges:** `34` (2 lanes/edge, 50 km/h)
                **6-Phase Signal Logic:**
                - `0`: NS Green (25s)
                - `1`: NS Yellow (3s)
                - `2`: All-Red (2s)
                - `3`: EW Green (25s)
                - `4`: EW Yellow (3s)
                - `5`: All-Red (2s)

                **Runtime Pipeline:**
                `SUMO -> SumoAdapter -> StateSnapshot -> 4 Specialist Agents -> Central Coordinator (Optional Groq LLM) -> Mandatory Safety Validator -> TraCI`
                """
            )

    with tabs[5]:
        if report_md.is_file():
            st.subheader("Generated Markdown Report")
            st.markdown(report_md.read_text(encoding="utf-8"))
        st.subheader("Raw Per-Run CSV")
        st.dataframe(filtered_raw, width="stretch")


if __name__ == "__main__":
    render_dashboard()
