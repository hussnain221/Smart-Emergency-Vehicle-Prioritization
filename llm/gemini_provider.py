"""Optional Gemini REST provider using Python stdlib only.

Reads GEMINI_API_KEY from environment variables only (never logged).
Enforces bounded timeout, bounded retries, and a circuit breaker on repeated failures.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from llm.provider_interface import LLMCallResult, LLMProvider


class GeminiProvider(LLMProvider):
    """Optional Google Gemini API adapter with bounded timeout and circuit breaker."""

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        api_key: str | None = None,
        max_retries: int = 1,
        temperature: float = 0.0,
        circuit_breaker_threshold: int = 3,
        circuit_breaker_cooldown_s: float = 60.0,
    ) -> None:
        self._model = model
        self._api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()
        self._max_retries = max(0, min(max_retries, 2))
        self._temperature = temperature
        self._cb_threshold = circuit_breaker_threshold
        self._cb_cooldown_s = circuit_breaker_cooldown_s
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    def complete_json(
        self,
        prompt: str,
        prompt_version: str,
        timeout_s: float = 5.0,
    ) -> LLMCallResult:
        t0 = time.perf_counter()
        if not self._api_key:
            return LLMCallResult(
                provider_name=self.provider_name,
                model_name=self.model_name,
                prompt_version=prompt_version,
                latency_s=time.perf_counter() - t0,
                error="GEMINI_API_KEY is not configured in environment.",
            )

        now = time.monotonic()
        if now < self._circuit_open_until:
            return LLMCallResult(
                provider_name=self.provider_name,
                model_name=self.model_name,
                prompt_version=prompt_version,
                latency_s=time.perf_counter() - t0,
                error="circuit_breaker_open",
            )

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._model}:generateContent"
        )
        body = json.dumps(
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": self._temperature,
                    "responseMimeType": "application/json",
                },
            }
        ).encode("utf-8")

        last_err = "unknown_error"
        for _attempt in range(self._max_retries + 1):
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": self._api_key,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
                candidates = data.get("candidates") or []
                if not candidates:
                    last_err = "empty_candidates"
                    continue
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(str(p.get("text", "")) for p in parts).strip()
                usage = data.get("usageMetadata", {})
                self._consecutive_failures = 0
                return LLMCallResult(
                    provider_name=self.provider_name,
                    model_name=self.model_name,
                    prompt_version=prompt_version,
                    latency_s=time.perf_counter() - t0,
                    raw_text=text,
                    tokens_in=usage.get("promptTokenCount"),
                    tokens_out=usage.get("candidatesTokenCount"),
                )
            except urllib.error.HTTPError as exc:
                last_err = f"http_{exc.code}"
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last_err = f"network_or_parse_error:{type(exc).__name__}"

        self._consecutive_failures += 1
        if self._consecutive_failures >= self._cb_threshold:
            self._circuit_open_until = time.monotonic() + self._cb_cooldown_s

        return LLMCallResult(
            provider_name=self.provider_name,
            model_name=self.model_name,
            prompt_version=prompt_version,
            latency_s=time.perf_counter() - t0,
            error=last_err,
        )
