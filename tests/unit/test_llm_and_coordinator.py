"""unit tests for LLM provider, strict parser, and CentralCoordinatorAgent."""

from __future__ import annotations

import pytest

from agents.coordinator_agent import CentralCoordinatorAgent
from agents.messages import (
    ControlStrategy,
    EmergencyRequest,
    RationaleCode,
    RequestStatus,
    SeverityLevel,
    ValidationStatus,
    VehicleType,
)
from agents.route_agent import RouteAgent
from knowledge_base.repository import KnowledgeBaseRepository
from llm.gemini_provider import GeminiProvider
from llm.groq_provider import GroqProvider
from llm.provider_interface import MockLLMProvider
from llm.response_parser import LLMResponseParseError, parse_llm_selection
from safety.rule_validator import SafetyRuleValidator
from simulation.state_snapshot import (
    SimulationSnapshot,
    TrafficLightSnapshot,
    VehicleSnapshot,
)


def _competing_snapshot() -> tuple[SimulationSnapshot, list[EmergencyRequest]]:
    snap = SimulationSnapshot(
        snapshot_id="snap_50",
        simulation_time_s=50.0,
        captured_at_step=50,
        active_vehicle_ids=("amb_1", "fire_1"),
        vehicles={
            "amb_1": VehicleSnapshot(
                vehicle_id="amb_1",
                vehicle_type="ambulance",
                vclass="emergency",
                edge_id="left0A0",
                lane_position_m=100.0,
                speed_mps=10.0,
            ),
            "fire_1": VehicleSnapshot(
                vehicle_id="fire_1",
                vehicle_type="fire_truck",
                vclass="emergency",
                edge_id="bottom0A0",
                lane_position_m=90.0,
                speed_mps=8.0,
            ),
        },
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
    reqs = [
        EmergencyRequest(
            request_id="req_amb_1",
            vehicle_id="amb_1",
            vehicle_type=VehicleType.AMBULANCE,
            severity=SeverityLevel.CRITICAL,
            request_time_s=30.0,
            origin_edge="left0A0",
            destination_edge="C1right1",
            current_edge="left0A0",
            status=RequestStatus.ACTIVE,
            waiting_time_s=5.0,
        ),
        EmergencyRequest(
            request_id="req_fire_1",
            vehicle_id="fire_1",
            vehicle_type=VehicleType.FIRE_TRUCK,
            severity=SeverityLevel.URGENT,
            request_time_s=35.0,
            origin_edge="bottom0A0",
            destination_edge="C1top2",
            current_edge="bottom0A0",
            status=RequestStatus.ACTIVE,
            waiting_time_s=3.0,
        ),
    ]
    return snap, reqs


def test_response_parser_rejects_hallucinations_and_extra_fields() -> None:
    with pytest.raises(LLMResponseParseError, match="hallucinated_candidate_id"):
        parse_llm_selection(
            '{"snapshot_id":"s1","selected_candidate_id":"fake","rationale_code":"LLM_SELECTED_CANDIDATE","brief_reason":"x"}',
            expected_snapshot_id="s1",
            allowed_candidate_ids={"cand_0"},
        )
    with pytest.raises(LLMResponseParseError, match="schema_validation_failed"):
        parse_llm_selection(
            '{"snapshot_id":"s1","selected_candidate_id":"cand_0","rationale_code":"LLM_SELECTED_CANDIDATE","brief_reason":"x","extra":"bad"}',
            expected_snapshot_id="s1",
            allowed_candidate_ids={"cand_0"},
        )
    with pytest.raises(LLMResponseParseError, match="malformed_json"):
        parse_llm_selection("{broken", "s1", {"cand_0"})


def test_gemini_provider_missing_key_returns_safe_error() -> None:
    prov = GeminiProvider(api_key="")
    res = prov.complete_json("test", "coordinator_v1")
    assert not res.succeeded
    assert "GEMINI_API_KEY" in (res.error or "")


def test_groq_provider_missing_key_returns_safe_error() -> None:
    prov = GroqProvider(api_key="")
    res = prov.complete_json("test", "coordinator_v1")
    assert not res.succeeded
    assert "GROQ_API_KEY" in (res.error or "")


def test_coordinator_llm_valid_selection_and_validator_accepts() -> None:
    kb = KnowledgeBaseRepository()
    router = RouteAgent(kb)
    validator = SafetyRuleValidator(kb)
    snap, reqs = _competing_snapshot()

    coord = CentralCoordinatorAgent(
        kb=kb,
        route_agent=router,
        strategy=ControlStrategy.LLM_ASSISTED,
        llm_provider=MockLLMProvider(mode="select_first"),
    )
    decision = coord.decide(snap, reqs)
    assert decision.proposal.llm_used is True
    assert decision.proposal.rationale_codes == (RationaleCode.LLM_SELECTED_CANDIDATE,)
    assert validator.validate(decision.proposal, snap, active_requests=reqs).status == ValidationStatus.ACCEPTED


@pytest.mark.parametrize(
    "failure_mode",
    ["timeout", "provider_error", "malformed_json", "hallucinated_id", "extra_fields", "stale_snapshot", "empty_response"],
)
def test_coordinator_falls_back_deterministically_on_every_llm_failure(failure_mode: str) -> None:
    kb = KnowledgeBaseRepository()
    router = RouteAgent(kb)
    validator = SafetyRuleValidator(kb)
    snap, reqs = _competing_snapshot()

    coord = CentralCoordinatorAgent(
        kb=kb,
        route_agent=router,
        strategy=ControlStrategy.LLM_ASSISTED,
        llm_provider=MockLLMProvider(mode=failure_mode),
    )
    decision = coord.decide(snap, reqs)
    assert decision.proposal.llm_used is False
    assert decision.proposal.llm_fallback_reason is not None
    assert decision.proposal.rationale_codes == (RationaleCode.LLM_FALLBACK_RULE_BASED,)
    assert validator.validate(decision.proposal, snap, active_requests=reqs).status == ValidationStatus.ACCEPTED


def test_coordinator_detects_mid_flight_snapshot_change() -> None:
    kb = KnowledgeBaseRepository()
    router = RouteAgent(kb)
    snap, reqs = _competing_snapshot()

    coord = CentralCoordinatorAgent(
        kb=kb,
        route_agent=router,
        strategy=ControlStrategy.LLM_ASSISTED,
        llm_provider=MockLLMProvider(mode="select_first"),
    )
    decision = coord.decide(
        snap,
        reqs,
        current_snapshot_id_fn=lambda: "snap_55_newer",
    )
    assert decision.proposal.llm_used is False
    assert decision.proposal.llm_fallback_reason == "state_changed_during_llm_call"
