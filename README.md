# Smart Emergency Vehicle Prioritization

A multi-agent traffic signal prioritization simulator built on **Eclipse SUMO** and Python. The system coordinates competing emergency vehicles (ambulances and fire trucks) at signalized intersections while limiting delay to ordinary traffic under deterministic signal-safety constraints.

## Architecture

- **SUMO Environment (`simulation/`):** 2×3 urban grid (`urban_grid_2x3.net.xml`) with 6 four-way signalized intersections (`A0`–`C1`), 34 directed edges, and configurable `light`, `medium`, and `heavy` traffic profiles alongside `ambulance` and `fire_truck` vehicle types.
- **Simulation Adapter (`simulation/sumo_adapter.py`):** Single module managing all TraCI calls, immutable state snapshots (`simulation/state_snapshot.py`), dynamic rerouting, and process cleanup.
- **Knowledge Base (`knowledge_base/`):** Versioned, schema-validated JSON files storing network topology (`road_network.json`), signal timing and transition rules (`traffic_rules.json`), priority and fairness weights (`priority_policies.json`), and scenarios (`scenario_catalog.json`).
- **Specialist Agents (`agents/`):**
  - `EmergencyVehicleAgent` / `EmergencyFleetManager`: tracks request lifecycles (`pending`, `active`, `served`, `completed`, `cancelled`, `infeasible`).
  - `TrafficMonitorAgent`: aggregates edge queues, speeds, occupancy, and downstream spillback flags.
  - `IntersectionAgent`: reports per-intersection signal state and legal phase transitions.
  - `RouteAgent`: Dijkstra shortest-path routing with congestion weights and blocked-edge avoidance.
- **Control & Coordination (`control/`, `agents/coordinator_agent.py`, `llm/`):**
  - `fixed_time`: baseline SUMO signal program with no preemption.
  - `rule_based`: offline deterministic prioritization using severity, waiting-time aging, starvation protection, and ETA.
  - `llm_assisted`: optional Groq/Gemini advisor selecting from bounded legal candidate plans, with automatic fallback to `rule_based` on errors, timeouts, or rate limits.
- **Safety Validator (`safety/rule_validator.py`):** Independent deterministic check validating snapshot freshness, active vehicle IDs, legal yellow/all-red transitions, minimum/maximum green bounds, and downstream spillback before any command reaches TraCI.

## Setup (Windows PowerShell)

Tested on Windows 11 with Python 3.13 and Eclipse SUMO 1.29.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-dashboard.txt  # optional Streamlit dashboard
```

Copy `.env.example` to `.env` and set `GROQ_API_KEY` (or `GEMINI_API_KEY`) if using live LLM mode. Rule-based and fixed-time modes run offline without an API key.

## Usage

Run the demo, open SUMO-GUI, and launch the analytics dashboard together:
```powershell
.\present.ps1
```

Optional flags:
```powershell
.\present.ps1 --gui-strategy fixed_time    # Open SUMO-GUI under fixed-time baseline
.\present.ps1 --gui-strategy rule_based    # Open SUMO-GUI under live rule-based priority
.\present.ps1 --gui-strategy llm_assisted  # Open SUMO-GUI under live Groq LLM control
.\present.ps1 --skip-demo                  # Open SUMO-GUI and dashboard using saved reports
.\present.ps1 --no-gui                     # Run demo and dashboard without SUMO-GUI
```

Run SUMO-GUI standalone for each strategy one-by-one:
```powershell
.\.venv\Scripts\python.exe -m scripts.run_gui --strategy fixed_time
.\.venv\Scripts\python.exe -m scripts.run_gui --strategy rule_based
.\.venv\Scripts\python.exe -m scripts.run_gui --strategy llm_assisted
```

Individual commands:
```powershell
# Regenerate network and routes
.\.venv\Scripts\python.exe -m scripts.generate_network
.\.venv\Scripts\python.exe -m scripts.generate_routes

# Run a multi-seed batch experiment
.\.venv\Scripts\python.exe -m scripts.run_experiment --scenarios competing_emergencies heavy_traffic_emergency --seeds 42 43 44 --horizon 240

# Launch dashboard only
.\.venv\Scripts\streamlit.exe run dashboard/app.py

# Run test suite and linter
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\ruff.exe check .
```

## Metric Definitions

Simulation time (`sim_s`) is tracked separately from wall-clock execution time (`wall_s`):
- **EV / Normal Travel Time (`sim_s`):** Arrival time minus departure time.
- **EV / Normal Waiting Time (`sim_s`):** Accumulated stopped time under SUMO's halting speed threshold.
- **Queue Length (`vehicles`):** Halting vehicle count per edge.
- **Decision / LLM Latency (`wall_s`):** Wall-clock time spent producing a control proposal.
