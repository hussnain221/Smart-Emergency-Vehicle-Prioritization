r"""Run the simulation demo, open SUMO-GUI, and launch the Streamlit dashboard.

Usage:
  .\present.ps1
  .\present.ps1 --skip-demo       # Open SUMO-GUI and dashboard using saved runs
  .\present.ps1 --no-gui          # Run demo and dashboard without SUMO-GUI
  .\present.ps1 --with-tests      # Optionally run pytest before launching
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_APP = PROJECT_ROOT / "dashboard" / "app.py"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the traffic prioritization demo, SUMO-GUI, and dashboard."
    )
    parser.add_argument(
        "--with-tests", action="store_true", help="Run pytest before starting the demo."
    )
    parser.add_argument("--skip-demo", action="store_true", help="Skip running the SUMO demo.")
    parser.add_argument("--no-gui", action="store_true", help="Do not launch SUMO-GUI.")
    parser.add_argument(
        "--gui-strategy",
        choices=["fixed_time", "rule_based", "llm_assisted"],
        default="rule_based",
        help="Strategy to run live in SUMO-GUI via TraCI (default: rule_based).",
    )
    parser.add_argument(
        "--no-dashboard", action="store_true", help="Do not launch the Streamlit dashboard."
    )
    parser.add_argument(
        "--port", type=int, default=8501, help="Dashboard port (default: 8501)."
    )
    args = parser.parse_args()

    python_exe = sys.executable

    if args.with_tests:
        print("\n--- Running test suite ---")
        res = subprocess.run(
            [python_exe, "-m", "pytest", "tests/unit", "tests/regression", "-q"],
            cwd=PROJECT_ROOT,
            check=False,
        )
        if res.returncode != 0:
            return res.returncode

    if not args.skip_demo:
        print("\n--- Running traffic control comparison in SUMO ---")
        res = subprocess.run(
            [python_exe, "-m", "scripts.demo"],
            cwd=PROJECT_ROOT,
            check=False,
        )
        if res.returncode != 0:
            return res.returncode

    if not args.no_gui:
        print(f"\n--- Launching SUMO-GUI (live TraCI strategy: {args.gui_strategy}) ---")
        gui_proc = subprocess.Popen(
            [python_exe, "-m", "scripts.run_gui", "--strategy", args.gui_strategy],
            cwd=PROJECT_ROOT,
        )
        print(f"SUMO-GUI controller started (PID {gui_proc.pid}) in '{args.gui_strategy}' mode")

    if not args.no_dashboard:
        print(f"\n--- Starting dashboard on http://localhost:{args.port} (Ctrl+C to stop) ---")
        try:
            subprocess.run(
                [
                    python_exe,
                    "-m",
                    "streamlit",
                    "run",
                    str(DASHBOARD_APP),
                    "--server.port",
                    str(args.port),
                ],
                cwd=PROJECT_ROOT,
                check=False,
            )
        except KeyboardInterrupt:
            print("\nDashboard stopped.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
