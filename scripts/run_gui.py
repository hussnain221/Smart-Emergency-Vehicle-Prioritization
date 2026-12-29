"""Launch SUMO-GUI with live Python/TraCI control for any selected strategy.

Usage:
    python -m scripts.run_gui --strategy fixed_time
    python -m scripts.run_gui --strategy rule_based
    python -m scripts.run_gui --strategy llm_assisted
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from agents.messages import ControlStrategy
from knowledge_base.repository import KnowledgeBaseRepository
from llm.gemini_provider import GeminiProvider
from llm.groq_provider import GroqProvider, load_dotenv_into_environ
from llm.provider_interface import LLMProvider, MockLLMProvider
from simulation.simulation_runner import SimulationRunner

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENARIOS_DIR = PROJECT_ROOT / "simulation" / "scenarios"


def _select_llm_provider(provider_override: str | None = None) -> LLMProvider:
    load_dotenv_into_environ()
    if provider_override == "mock":
        return MockLLMProvider(mode="select_first")
    if provider_override == "gemini":
        return GeminiProvider()
    if provider_override == "groq":
        return GroqProvider()

    use_live = os.environ.get("USE_LIVE_LLM", "").lower() == "true"
    preferred = os.environ.get("LLM_PROVIDER", "groq").lower()
    groq = GroqProvider()
    gemini = GeminiProvider()
    if use_live and preferred == "groq" and groq.is_configured:
        return groq
    if use_live and preferred == "gemini" and gemini.is_configured:
        return gemini
    if use_live and groq.is_configured:
        return groq
    return MockLLMProvider(mode="select_first")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a live TraCI-controlled SUMO-GUI session for a chosen strategy."
    )
    parser.add_argument(
        "--strategy",
        choices=["fixed_time", "rule_based", "llm_assisted"],
        default="rule_based",
        help="Control strategy to run live in SUMO-GUI (default: rule_based).",
    )
    parser.add_argument(
        "--scenario",
        default="competing_emergencies",
        help="Scenario ID from knowledge_base/scenario_catalog.json.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=float, default=200.0)
    parser.add_argument(
        "--llm-provider",
        choices=["groq", "gemini", "mock"],
        default=None,
        help="Optional LLM provider override when --strategy llm_assisted.",
    )
    args = parser.parse_args()

    kb = KnowledgeBaseRepository()
    scenario = kb.get_scenario(args.scenario)
    if scenario is None:
        raise SystemExit(f"Unknown scenario '{args.scenario}' in Knowledge Base.")

    gui_cfg = SCENARIOS_DIR / f"{args.scenario}_gui.sumocfg"
    if not gui_cfg.is_file():
        raise SystemExit(
            f"GUI config not found: {gui_cfg}. Run 'python -m scripts.generate_routes' first."
        )

    strategy = ControlStrategy(args.strategy)
    provider = (
        _select_llm_provider(args.llm_provider)
        if strategy == ControlStrategy.LLM_ASSISTED
        else None
    )

    print(f"\nLaunching SUMO-GUI under live '{strategy.value}' control...")
    print(f"  Scenario : {args.scenario} (seed={args.seed}, horizon={args.horizon}s)")
    if provider is not None:
        print(f"  LLM      : {provider.provider_name} ({provider.model_name})")
    print("  Click the Play button in SUMO-GUI to start stepping.\n")

    runner = SimulationRunner(kb)
    result = runner.run(
        scenario=scenario,
        sumocfg_path=gui_cfg,
        strategy=strategy,
        seed=args.seed,
        decision_interval_s=5.0,
        horizon_s=args.horizon,
        use_gui=True,
        llm_provider=provider,
        output_dir=PROJECT_ROOT / "data" / "runs",
    )

    m = result.metrics
    print(f"\nSUMO-GUI session finished ({strategy.value}, status={result.status}):")
    print(f"  EV Mean Travel Time     : {m.get('ev_mean_travel_time_sim_s')} s")
    print(f"  EV Mean Waiting Time    : {m.get('ev_mean_waiting_time_sim_s')} s")
    print(f"  Normal Mean Travel Time : {m.get('normal_mean_travel_time_sim_s')} s")
    print(f"  Actions Executed        : {m.get('actions_executed_count')}")
    print(f"  Validator Rejections    : {m.get('validator_rejected_count')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
