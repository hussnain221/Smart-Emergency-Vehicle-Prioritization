"""Structured JSONL event logger for simulation runs."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class EventLogger:
    """Appends structured, ordered simulation events to JSONL and retains them in memory."""

    def __init__(self, run_id: str, output_file: Path | None = None) -> None:
        self._run_id = run_id
        self._output_file = output_file
        self._events: list[dict[str, Any]] = []
        self._seq = 0
        if self._output_file is not None:
            self._output_file.parent.mkdir(parents=True, exist_ok=True)
            self._output_file.write_text("", encoding="utf-8")

    @property
    def events(self) -> list[dict[str, Any]]:
        return list(self._events)

    def log(
        self,
        event_type: str,
        sim_time_s: float,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._seq += 1
        record = {
            "run_id": self._run_id,
            "seq": self._seq,
            "event_type": event_type,
            "sim_time_s": round(float(sim_time_s), 3),
            "wall_time_utc": datetime.now(UTC).isoformat(),
            "payload": payload or {},
        }
        self._events.append(record)
        if self._output_file is not None:
            with self._output_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        return record
