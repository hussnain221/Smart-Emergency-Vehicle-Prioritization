"""Base interface for all deterministic specialist agents."""

from __future__ import annotations

from abc import ABC, abstractmethod

from agents.messages import AgentReport, StateSnapshot


class BaseAgent(ABC):
    """All agents consume read-only snapshots and emit typed AgentReports.

    Agents must never import or call TraCI directly.
    """

    def __init__(self, agent_id: str, agent_type: str) -> None:
        self.agent_id = agent_id
        self.agent_type = agent_type

    @abstractmethod
    def observe(self, snapshot: StateSnapshot) -> AgentReport:
        """Inspect the current simulation snapshot and return a typed report."""
