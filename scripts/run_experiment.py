"""CLI entry point to run a single scenario or a full multi-seed experiment matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from agents.messages import ControlStrategy
from evaluation.experiment_runner import ExperimentRunner
from llm.gemini_provider import GeminiProvider
from llm.groq_provider import GroqProvider, load_dotenv_into_environ
from llm.provider_interface import LLMProvider, MockLLMProvider

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXP_CFG = PROJECT_ROOT / "config" / "experiments.yaml"


def _build_provider(provider_arg: str) -> LLMProvider | None:
    load_dotenv_into_environ()
    if provider_arg == "groq":
        return GroqProvider()
    if provider_arg == "gemini":
        return GeminiProvider()
    if provider_arg == "mock":
        return MockLLMProvider(mode="select_first")
    if provider_arg == "mock_timeout":
        return MockLLMProvider(mode="timeout")
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run reproducible SUMO emergency-vehicle prioritization experiments."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_EXP_CFG)
    parser.add_argument("--name", type=str, default=None, help="Override experiment_name")
    parser.add_argument("--scenarios", nargs="+", default=None, help="Override scenario IDs")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Override random seeds")
    parser.add_argument("--horizon", type=float, default=None, help="Override simulation horizon (s)")
    parser.add_argument(
        "--llm-provider",
        choices=["groq", "gemini", "mock", "mock_timeout"],
        default="mock",
        help="LLM provider for llm_assisted strategy (default: offline mock).",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    scenario_ids = args.scenarios or cfg["scenarios"]
    seeds = args.seeds or cfg["seeds"]
    strategies = [ControlStrategy(s) for s in cfg["strategies"]]
    horizon_s = args.horizon if args.horizon is not None else float(cfg.get("horizon_s", 300.0))
    decision_interval_s = float(cfg.get("decision_interval_s", 5.0))
    exp_name = args.name or cfg.get("experiment_name")

    runner = ExperimentRunner()
    result = runner.run_matrix(
        scenario_ids=scenario_ids,
        strategies=strategies,
        seeds=seeds,
        horizon_s=horizon_s,
        decision_interval_s=decision_interval_s,
        llm_provider=_build_provider(args.llm_provider),
        experiment_name=exp_name,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "summary_rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
