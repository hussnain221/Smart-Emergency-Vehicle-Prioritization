"""Optional Groq LLM provider using Python stdlib only (OpenAI-compatible REST API).

Reads GROQ_API_KEY from environment or project .env (never logged or serialized).
Enforces bounded timeout, bounded retries, and a circuit breaker on repeated failures.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from llm.provider_interface import LLMCallResult, LLMProvider

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_dotenv_into_environ(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env into os.environ without overriding existing env vars."""
    path = env_path or (PROJECT_ROOT / ".env")
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


class GroqProvider(LLMProvider):
    """Optional Groq API adapter with bounded timeout, JSON mode, and circuit breaker."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        max_retries: int = 1,
        temperature: float = 0.0,
        circuit_breaker_threshold: int = 3,
        circuit_breaker_cooldown_s: float = 60.0,
    ) -> None:
        load_dotenv_into_environ()
        self._model = model or os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b").strip()
        self._api_key = (
            api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "").strip()
        )
        self._max_retries = max(0, min(max_retries, 2))
        self._temperature = temperature
        self._cb_threshold = circuit_breaker_threshold
        self._cb_cooldown_s = circuit_breaker_cooldown_s
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

    @property
    def provider_name(self) -> str:
        return "groq"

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
        timeout_s: float = 8.0,
    ) -> LLMCallResult:
        t0 = time.perf_counter()
        if not self._api_key:
            return LLMCallResult(
                provider_name=self.provider_name,
                model_name=self.model_name,
                prompt_version=prompt_version,
                latency_s=time.perf_counter() - t0,
                error="GROQ_API_KEY is not configured in environment.",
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

        url = "https://api.groq.com/openai/v1/chat/completions"
        body = json.dumps(
            {
                "model": self._model,
                "temperature": self._temperature,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a bounded emergency traffic advisor. "
                            "Respond ONLY with valid JSON matching the requested schema."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")

        last_err = "unknown_error"
        for _attempt in range(self._max_retries + 1):
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                    "User-Agent": "smart-emergency-prioritization/1.0",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
                choices = data.get("choices") or []
                if not choices:
                    last_err = "empty_choices"
                    continue
                text = str(choices[0].get("message", {}).get("content", "")).strip()
                usage = data.get("usage", {})
                self._consecutive_failures = 0
                return LLMCallResult(
                    provider_name=self.provider_name,
                    model_name=self.model_name,
                    prompt_version=prompt_version,
                    latency_s=time.perf_counter() - t0,
                    raw_text=text,
                    tokens_in=usage.get("prompt_tokens"),
                    tokens_out=usage.get("completion_tokens"),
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
