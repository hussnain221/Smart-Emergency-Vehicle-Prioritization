"""Environment diagnostic script for Smart Emergency Vehicle Prioritization.

Checks OS, Python version, virtual environment status, Git, Eclipse SUMO
binaries, SUMO_HOME, and TraCI import availability without modifying system state.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _run_version(cmd: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        output = (completed.stdout or completed.stderr or "").strip()
        return output.splitlines()[0] if output else None
    except (OSError, subprocess.SubprocessError):
        return None


def _resolve_sumo_home() -> str | None:
    env_home = os.environ.get("SUMO_HOME")
    if env_home and Path(env_home).exists():
        return env_home
    try:
        import sumo  # type: ignore[import-not-found]

        pkg_home = getattr(sumo, "SUMO_HOME", None)
        if pkg_home and Path(pkg_home).exists():
            return str(pkg_home)
    except ImportError:
        pass
    return None


def check_environment() -> dict[str, Any]:
    sumo_binaries = ["sumo", "sumo-gui", "netgenerate", "netconvert"]
    found_binaries: dict[str, str | None] = {}
    sumo_home = _resolve_sumo_home()

    for binary in sumo_binaries:
        path = shutil.which(binary)
        if not path and sumo_home:
            for suffix in (".exe", ""):
                candidate = Path(sumo_home) / "bin" / f"{binary}{suffix}"
                if candidate.exists():
                    path = str(candidate)
                    break
        found_binaries[binary] = path

    traci_spec = importlib.util.find_spec("traci")
    if traci_spec is None and sumo_home:
        tools_dir = Path(sumo_home) / "tools"
        if (tools_dir / "traci").exists():
            traci_available = f"via SUMO_HOME/tools ({tools_dir})"
        else:
            traci_available = None
    elif traci_spec is not None:
        traci_available = traci_spec.origin
    else:
        traci_available = None

    packages = {}
    for pkg in ("yaml", "pytest", "ruff", "pydantic", "traci", "sumolib"):
        spec = importlib.util.find_spec(pkg)
        packages[pkg] = spec is not None

    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "in_venv": sys.prefix != sys.base_prefix,
        "git_version": _run_version(["git", "--version"]),
        "sumo_home": sumo_home or None,
        "sumo_version": _run_version([found_binaries["sumo"], "--version"])
        if found_binaries["sumo"]
        else None,
        "sumo_binaries": found_binaries,
        "traci_available": traci_available,
        "python_packages": packages,
    }


def main() -> int:
    report = check_environment()
    print(json.dumps(report, indent=2))
    missing_sumo = [k for k, v in report["sumo_binaries"].items() if v is None]
    if missing_sumo:
        print(
            f"\n[WARN] Missing SUMO binaries: {', '.join(missing_sumo)}. "
            "Install Eclipse SUMO to run simulations.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
