"""Run a comparison of fixed-time, rule-based, and LLM-assisted control in SUMO."""

from __future__ import annotations

import os
from pathlib import Path

from agents.messages import (
    ControlProposal,
    ControlStrategy,
    SignalAction,
    SignalActionType,
)
from evaluation.experiment_runner import ExperimentRunner
from knowledge_base.repository import KnowledgeBaseRepository
from llm.gemini_provider import GeminiProvider
from llm.groq_provider import GroqProvider, load_dotenv_into_environ
from llm.provider_interface import LLMProvider, MockLLMProvider
from safety.rule_validator import SafetyRuleValidator
from simulation.state_snapshot import SimulationSnapshot, TrafficLightSnapshot


def main() -> int:
    kb = KnowledgeBaseRepository()
    print("Emergency Vehicle Signal Prioritization — Simulation Run")
    print(f"  Network            : {len(kb.get_tls_ids())} signalized intersections {kb.get_tls_ids()}, {len(kb.get_edge_ids())} edges")
    print(f"  Knowledge Base     : {kb.kb_version}")

    load_dotenv_into_environ()
    use_live = os.environ.get("USE_LIVE_LLM", "").lower() == "true"
    preferred = os.environ.get("LLM_PROVIDER", "groq").lower()
    groq = GroqProvider()
    gemini = GeminiProvider()

    provider: LLMProvider
    if use_live and preferred == "groq" and groq.is_configured:
        provider = groq
        print(f"  LLM Provider       : Groq ({groq.model_name})")
    elif use_live and preferred == "gemini" and gemini.is_configured:
        provider = gemini
        print(f"  LLM Provider       : Gemini ({gemini.model_name})")
    elif use_live and groq.is_configured:
        provider = groq
        print(f"  LLM Provider       : Groq ({groq.model_name})")
    else:
        provider = MockLLMProvider(mode="select_first")
        print("  LLM Provider       : Offline mock (configure GROQ_API_KEY in .env for live API)")

    runner = ExperimentRunner(kb)
    res = runner.run_matrix(
        scenario_ids=["competing_emergencies"],
        strategies=[
            ControlStrategy.FIXED_TIME,
            ControlStrategy.RULE_BASED,
            ControlStrategy.LLM_ASSISTED,
        ],
        seeds=[42],
        horizon_s=240.0,
        decision_interval_s=5.0,
        llm_provider=provider,
        experiment_name="university_demo",
    )

    print("\nRecorded Comparison:")
    print(Path(res["report_md"]).read_text(encoding="utf-8"))

    # Verify safety validator rejects an illegal direct green-to-green transition
    validator = SafetyRuleValidator(kb)
    sample_snap = SimulationSnapshot(
        snapshot_id="snap_safety_check",
        simulation_time_s=40.0,
        captured_at_step=40,
        traffic_lights={
            "A0": TrafficLightSnapshot(
                tls_id="A0",
                program_id="0",
                current_phase_index=0,
                current_phase_state="GGGgrrrrGGGgrrrr",
                phase_duration_s=25.0,
                elapsed_in_phase_s=15.0,
                remaining_in_phase_s=10.0,
            )
        },
    )
    unsafe_proposal = ControlProposal(
        proposal_id="check_unsafe_jump",
        snapshot_id="snap_safety_check",
        strategy=ControlStrategy.LLM_ASSISTED,
        actions=(
            SignalAction(
                tls_id="A0",
                action_type=SignalActionType.SET_PHASE,
                target_phase_index=3,
                duration_s=20.0,
            ),
        ),
        created_at_sim_time_s=40.0,
    )
    val_result = validator.validate(unsafe_proposal, sample_snap)
    print("Safety Validator Check (A0 phase 0 -> phase 3 skipping clearance):")
    print(f"  Status  : {val_result.status.value.upper()}")
    print(f"  Reasons : {[r.value for r in val_result.reason_codes]}")
    print(f"  Details : {val_result.details}")
    print(f"\nSaved output to: {res['experiment_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
