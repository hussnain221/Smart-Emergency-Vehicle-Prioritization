# Knowledge Base

This directory stores versioned, **read-only** domain facts and policies loaded at simulation startup. Agents and LLMs may read policy context from the Knowledge Base, but they **must never modify** safety rules or policy files at runtime.

## Files

- `road_network.json`: Auto-generated from `simulation/network/generated/urban_grid_2x3.net.xml` by `scripts/generate_network.py`. Contains actual junction IDs, edge IDs, lane counts, speed limits, and traffic-light programs.
- `traffic_rules.json`: Signal timing bounds (minimum/maximum green, yellow and all-red clearance), legal phase transitions, and downstream spillback thresholds.
- `priority_policies.json`: Controlled severity scale (1–5), aging/starvation weights, deterministic tie-break order, and ordinary-traffic protection rules.
- `scenario_catalog.json`: Reproducible scenario definitions referencing valid network edge IDs.
- `repository.py`: Typed Pydantic v2 loader (`KnowledgeBaseRepository`) that validates schema versions, JSON syntax, and cross-references at startup.

## Update Rules

1. Regenerate `road_network.json` via `python -m scripts.generate_network` whenever the SUMO network changes.
2. Increment `kb_version` when updating policies or rules; every experiment record logs `kb_version`.
3. Never store raw run logs or experiment results inside these static JSON files (use `data/runs/` and `data/reports/`).
