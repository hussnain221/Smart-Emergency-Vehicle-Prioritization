"""Strict parser validating untrusted LLM JSON selections."""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, ValidationError

from agents.messages import RationaleCode


class LLMSelectionResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot_id: str
    selected_candidate_id: str
    rationale_code: RationaleCode
    brief_reason: str


class LLMResponseParseError(ValueError):
    """Raised when LLM output fails JSON, schema, snapshot, or candidate validation."""


def parse_llm_selection(
    raw_text: str | None,
    expected_snapshot_id: str,
    allowed_candidate_ids: set[str],
) -> LLMSelectionResponse:
    """Strictly parse and verify an LLM candidate selection against allowed bounds."""
    if not raw_text or not raw_text.strip():
        raise LLMResponseParseError("empty_llm_response")

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            cleaned = "\n".join(lines[1:-1]).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMResponseParseError(f"malformed_json:{exc.msg}") from exc

    if not isinstance(data, dict):
        raise LLMResponseParseError("json_root_not_object")

    try:
        parsed = LLMSelectionResponse.model_validate(data)
    except ValidationError as exc:
        raise LLMResponseParseError(f"schema_validation_failed:{exc.error_count()}") from exc

    if parsed.snapshot_id != expected_snapshot_id:
        raise LLMResponseParseError(
            f"snapshot_mismatch:expected={expected_snapshot_id},got={parsed.snapshot_id}"
        )

    if parsed.selected_candidate_id not in allowed_candidate_ids:
        raise LLMResponseParseError(
            f"hallucinated_candidate_id:{parsed.selected_candidate_id}"
        )

    return parsed
