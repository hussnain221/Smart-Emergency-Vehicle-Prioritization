"""Vendor-independent LLM provider interface and deterministic mock provider."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LLMCallResult:
    provider_name: str
    model_name: str
    prompt_version: str
    latency_s: float
    raw_text: str | None = None
    error: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None and bool(self.raw_text)


class LLMProvider(ABC):
    """Abstract interface for optional LLM coordination advisors."""

    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    def complete_json(
        self,
        prompt: str,
        prompt_version: str,
        timeout_s: float = 5.0,
    ) -> LLMCallResult:
        """Send prompt and return raw JSON text or structured error (never raises unhandled)."""


class MockLLMProvider(LLMProvider):
    """Offline mock provider for unit tests, regression tests, and failure injection."""

    def __init__(
        self,
        mode: str = "select_first",
        forced_candidate_id: str | None = None,
        forced_snapshot_id: str | None = None,
        artificial_delay_s: float = 0.0,
    ) -> None:
        # modes: select_first | select_last | malformed_json | hallucinated_id |
        #        timeout | provider_error | empty_response | extra_fields | stale_snapshot
        self._mode = mode
        self._forced_candidate_id = forced_candidate_id
        self._forced_snapshot_id = forced_snapshot_id
        self._artificial_delay_s = artificial_delay_s
        self.call_count = 0

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return f"mock-{self._mode}"

    def complete_json(
        self,
        prompt: str,
        prompt_version: str,
        timeout_s: float = 5.0,
    ) -> LLMCallResult:
        t0 = time.perf_counter()
        self.call_count += 1
        if self._artificial_delay_s > 0:
            time.sleep(min(self._artificial_delay_s, timeout_s))

        if self._mode == "timeout":
            return LLMCallResult(
                provider_name=self.provider_name,
                model_name=self.model_name,
                prompt_version=prompt_version,
                latency_s=time.perf_counter() - t0,
                error=f"LLM request timed out after {timeout_s:.1f}s",
            )
        if self._mode == "provider_error":
            return LLMCallResult(
                provider_name=self.provider_name,
                model_name=self.model_name,
                prompt_version=prompt_version,
                latency_s=time.perf_counter() - t0,
                error="HTTP 429 rate_limit_exceeded",
            )
        if self._mode == "empty_response":
            return LLMCallResult(
                provider_name=self.provider_name,
                model_name=self.model_name,
                prompt_version=prompt_version,
                latency_s=time.perf_counter() - t0,
                raw_text="",
                error="Empty response from provider",
            )
        if self._mode == "malformed_json":
            return LLMCallResult(
                provider_name=self.provider_name,
                model_name=self.model_name,
                prompt_version=prompt_version,
                latency_s=time.perf_counter() - t0,
                raw_text="{not valid json",
            )

        # Extract snapshot_id and candidate_ids embedded in prompt JSON context
        snap_id = self._forced_snapshot_id or "unknown"
        cand_ids: list[str] = []
        marker = "Current simulation snapshot and candidate plans:\n"
        if marker in prompt:
            try:
                ctx: dict[str, Any] = json.loads(prompt.split(marker, 1)[1].strip())
                snap_id = self._forced_snapshot_id or str(ctx.get("snapshot_id", "unknown"))
                cand_ids = [str(c["candidate_id"]) for c in ctx.get("candidate_plans", [])]
            except (ValueError, KeyError, TypeError):
                pass

        if self._mode == "stale_snapshot":
            snap_id = "snap_stale_old"

        if self._mode == "hallucinated_id":
            chosen = "cand_999_hallucinated"
        elif self._forced_candidate_id is not None:
            chosen = self._forced_candidate_id
        elif self._mode == "select_last" and cand_ids:
            chosen = cand_ids[-1]
        elif cand_ids:
            chosen = cand_ids[0]
        else:
            chosen = "cand_0"

        payload: dict[str, Any] = {
            "snapshot_id": snap_id,
            "selected_candidate_id": chosen,
            "rationale_code": "LLM_SELECTED_CANDIDATE",
            "brief_reason": f"Selected {chosen} based on priority and queue trade-off.",
        }
        if self._mode == "extra_fields":
            payload["traci_command"] = "setPhase('A0', 3)"

        return LLMCallResult(
            provider_name=self.provider_name,
            model_name=self.model_name,
            prompt_version=prompt_version,
            latency_s=time.perf_counter() - t0,
            raw_text=json.dumps(payload),
            tokens_in=len(prompt) // 4,
            tokens_out=32,
        )
