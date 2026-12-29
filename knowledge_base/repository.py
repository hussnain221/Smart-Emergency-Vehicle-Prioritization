"""Read-only, schema-validated Knowledge Base repository."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

SUPPORTED_SCHEMA_VERSION = "1.0.0"
DEFAULT_KB_DIR = Path(__file__).resolve().parent


class KnowledgeBaseError(RuntimeError):
    """Raised when Knowledge Base files are missing, malformed, or inconsistent."""


class GlobalSignalConstraints(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    min_green_s: float = Field(ge=1.0)
    max_green_s: float = Field(gt=1.0)
    yellow_clearance_s: float = Field(ge=1.0)
    all_red_clearance_s: float = Field(ge=0.0)
    max_preemption_duration_s: float = Field(gt=0.0)
    min_action_duration_s: float = Field(gt=0.0)
    max_action_duration_s: float = Field(gt=0.0)
    downstream_spillback_occupancy_pct: float = Field(gt=0.0, le=100.0)
    downstream_spillback_halting_threshold: int = Field(ge=1)
    snapshot_freshness_limit_s: float = Field(gt=0.0)


class IntersectionRuleConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    program_id: str
    phase_count: int = Field(ge=2)


class TrafficRulesKB(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str
    kb_version: str
    description: str
    global_constraints: GlobalSignalConstraints
    phase_roles: dict[str, str]
    legal_transitions: dict[str, list[int]]
    clearance_phases: list[int]
    green_phases: list[int]
    intersections: dict[str, IntersectionRuleConfig]


class SeverityEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    base_weight: float = Field(gt=0.0)
    description: str


class ArbitrationWeights(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    severity_multiplier: float = Field(gt=0.0)
    aging_points_per_second: float = Field(ge=0.0)
    eta_bonus_max: float = Field(ge=0.0)
    eta_horizon_s: float = Field(gt=0.0)
    recently_served_penalty: float = Field(ge=0.0)
    ordinary_queue_penalty_per_vehicle: float = Field(ge=0.0)


class FairnessPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    starvation_max_wait_s: float = Field(gt=0.0)
    starvation_boost: float = Field(ge=0.0)
    tie_break_order: list[str]


class OrdinaryTrafficProtection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_consecutive_preemptions_per_tls: int = Field(ge=1)
    recovery_cooldown_s: float = Field(ge=0.0)
    max_cross_street_queue_before_defer: int = Field(ge=1)


class PriorityPoliciesKB(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str
    kb_version: str
    description: str
    severity_scale: dict[str, SeverityEntry]
    arbitration_weights: ArbitrationWeights
    fairness: FairnessPolicy
    ordinary_traffic_protection: OrdinaryTrafficProtection


class ScenarioEmergencyVehicle(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    vehicle_id: str
    vtype_id: str
    severity: int = Field(ge=1, le=5)
    depart_s: float = Field(ge=0.0)
    origin_edge: str
    destination_edge: str


class ScenarioEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    description: str
    traffic_profile: str
    horizon_s: float = Field(gt=0.0)
    emergency_vehicles: list[ScenarioEmergencyVehicle] = Field(default_factory=list)
    blocked_edges: list[str] = Field(default_factory=list)


class ScenarioCatalogKB(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str
    kb_version: str
    description: str
    scenarios: list[ScenarioEntry]


class KnowledgeBaseRepository:
    """Validated read-only facade over all Knowledge Base JSON files."""

    def __init__(self, kb_dir: Path = DEFAULT_KB_DIR) -> None:
        self._kb_dir = Path(kb_dir)
        self._road_network = self._load_json("road_network.json")
        self._traffic_rules = self._parse_model(
            TrafficRulesKB, self._load_json("traffic_rules.json"), "traffic_rules.json"
        )
        self._priority_policies = self._parse_model(
            PriorityPoliciesKB, self._load_json("priority_policies.json"), "priority_policies.json"
        )
        self._scenario_catalog = self._parse_model(
            ScenarioCatalogKB, self._load_json("scenario_catalog.json"), "scenario_catalog.json"
        )
        self._validate_cross_references()
        self._build_indexes()

    def _load_json(self, filename: str) -> dict[str, Any]:
        path = self._kb_dir / filename
        if not path.is_file():
            raise KnowledgeBaseError(f"Missing Knowledge Base file: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise KnowledgeBaseError(f"Malformed JSON in {filename}: {exc}") from exc
        if not isinstance(data, dict):
            raise KnowledgeBaseError(f"Expected JSON object in {filename}")
        schema_ver = data.get("schema_version")
        if schema_ver != SUPPORTED_SCHEMA_VERSION:
            raise KnowledgeBaseError(
                f"Unsupported schema_version '{schema_ver}' in {filename} "
                f"(expected '{SUPPORTED_SCHEMA_VERSION}')."
            )
        return data

    @staticmethod
    def _parse_model(model_cls: type[BaseModel], data: dict[str, Any], filename: str) -> Any:
        try:
            return model_cls.model_validate(data)
        except ValidationError as exc:
            raise KnowledgeBaseError(f"Schema validation failed for {filename}: {exc}") from exc

    def _validate_cross_references(self) -> None:
        net_edges = {e["id"] for e in self._road_network.get("edges", [])}
        net_tls = {t["id"]: t for t in self._road_network.get("traffic_lights", [])}

        if not net_edges or not net_tls:
            raise KnowledgeBaseError("road_network.json must contain non-empty edges and traffic_lights.")

        # Validate every TLS in traffic_rules exists in road_network and matches phase count
        for tls_id, rule_cfg in self._traffic_rules.intersections.items():
            if tls_id not in net_tls:
                raise KnowledgeBaseError(
                    f"traffic_rules.json references unknown TLS ID '{tls_id}'."
                )
            programs = net_tls[tls_id].get("programs", {})
            if rule_cfg.program_id not in programs:
                raise KnowledgeBaseError(
                    f"traffic_rules.json references missing program '{rule_cfg.program_id}' for TLS '{tls_id}'."
                )
            actual_phases = len(programs[rule_cfg.program_id])
            if actual_phases != rule_cfg.phase_count:
                raise KnowledgeBaseError(
                    f"Phase count mismatch for TLS '{tls_id}': "
                    f"traffic_rules has {rule_cfg.phase_count}, road_network has {actual_phases}."
                )

        # Validate legal_transitions target valid phase indices
        max_phase_count = max(cfg.phase_count for cfg in self._traffic_rules.intersections.values())
        for src_str, targets in self._traffic_rules.legal_transitions.items():
            src = int(src_str)
            if not (0 <= src < max_phase_count):
                raise KnowledgeBaseError(f"Invalid source phase {src} in legal_transitions.")
            for tgt in targets:
                if not (0 <= tgt < max_phase_count):
                    raise KnowledgeBaseError(f"Invalid target phase {tgt} in legal_transitions.")

        # Validate scenario edges exist in road_network
        for scen in self._scenario_catalog.scenarios:
            for blocked in scen.blocked_edges:
                if blocked not in net_edges:
                    raise KnowledgeBaseError(
                        f"Scenario '{scen.scenario_id}' references unknown blocked edge '{blocked}'."
                    )
            for ev in scen.emergency_vehicles:
                if ev.origin_edge not in net_edges:
                    raise KnowledgeBaseError(
                        f"Scenario '{scen.scenario_id}' EV '{ev.vehicle_id}' unknown origin '{ev.origin_edge}'."
                    )
                if ev.destination_edge not in net_edges:
                    raise KnowledgeBaseError(
                        f"Scenario '{scen.scenario_id}' EV '{ev.vehicle_id}' unknown destination '{ev.destination_edge}'."
                    )

    def _build_indexes(self) -> None:
        self._edges_by_id: dict[str, dict[str, Any]] = {
            e["id"]: e for e in self._road_network["edges"]
        }
        self._tls_by_id: dict[str, dict[str, Any]] = {
            t["id"]: t for t in self._road_network["traffic_lights"]
        }
        self._scenarios_by_id: dict[str, ScenarioEntry] = {
            s.scenario_id: s for s in self._scenario_catalog.scenarios
        }

    @property
    def kb_version(self) -> str:
        return (
            f"net:{self._road_network.get('kb_version', '0.0.0')}|"
            f"rules:{self._traffic_rules.kb_version}|"
            f"policy:{self._priority_policies.kb_version}|"
            f"scen:{self._scenario_catalog.kb_version}"
        )

    @property
    def traffic_rules(self) -> TrafficRulesKB:
        return self._traffic_rules

    @property
    def priority_policies(self) -> PriorityPoliciesKB:
        return self._priority_policies

    @property
    def scenario_catalog(self) -> ScenarioCatalogKB:
        return self._scenario_catalog

    def get_tls_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._tls_by_id.keys()))

    def get_edge_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._edges_by_id.keys()))

    def get_edge_info(self, edge_id: str) -> dict[str, Any] | None:
        return self._edges_by_id.get(edge_id)

    def get_tls_info(self, tls_id: str) -> dict[str, Any] | None:
        return self._tls_by_id.get(tls_id)

    def get_scenario(self, scenario_id: str) -> ScenarioEntry | None:
        return self._scenarios_by_id.get(scenario_id)

    def get_legal_transitions(self, phase_index: int) -> tuple[int, ...]:
        return tuple(self._traffic_rules.legal_transitions.get(str(phase_index), []))

    def get_green_phase_for_approach(self, tls_id: str, incoming_edge_id: str) -> int | None:
        """Return the green phase index that serves `incoming_edge_id` at `tls_id`, or None."""
        tls_info = self._tls_by_id.get(tls_id)
        if tls_info is None:
            return None
        prog_id = self._traffic_rules.intersections[tls_id].program_id
        phases = tls_info["programs"][prog_id]
        link_indices = [
            link["link_index"]
            for link in tls_info["controlled_links"]
            if link["from_edge"] == incoming_edge_id
        ]
        if not link_indices:
            return None
        for phase_idx in self._traffic_rules.green_phases:
            state = phases[phase_idx]["state"]
            if any(idx < len(state) and state[idx] in ("G", "g") for idx in link_indices):
                return phase_idx
        return None

    def get_downstream_edges(self, tls_id: str, incoming_edge_id: str) -> tuple[str, ...]:
        tls_info = self._tls_by_id.get(tls_id)
        if tls_info is None:
            return ()
        return tuple(
            sorted(
                {
                    link["to_edge"]
                    for link in tls_info["controlled_links"]
                    if link["from_edge"] == incoming_edge_id
                }
            )
        )

    def get_policy_summary_for_llm(self) -> dict[str, Any]:
        """Return read-only policy context safe to include in bounded LLM prompts."""
        return {
            "kb_version": self.kb_version,
            "severity_scale": {
                k: v.model_dump() for k, v in self._priority_policies.severity_scale.items()
            },
            "fairness": self._priority_policies.fairness.model_dump(),
            "constraints": self._traffic_rules.global_constraints.model_dump(),
        }
