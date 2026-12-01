"""Pydantic data models for AgentProbe execution traces."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def new_id(prefix: str = "") -> str:
    """Generate a compact unique identifier with an optional prefix."""
    short = uuid4().hex[:12]
    return f"{prefix}_{short}" if prefix else short


class StepType(StrEnum):
    """Types of events recorded inside an agent trace."""

    SYSTEM = "system"
    THOUGHT = "thought"
    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    FINAL_ANSWER = "final_answer"
    ERROR = "error"


class TokenUsage(BaseModel):
    """Token counts associated with an LLM call or aggregated across a trace."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    def add(self, other: TokenUsage) -> TokenUsage:
        """Return a new TokenUsage summing two TokenUsage instances."""
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


class TraceEvent(BaseModel):
    """A single recorded step or event during an agent execution."""

    event_id: str = Field(default_factory=lambda: new_id("evt"))
    run_id: str
    trace_id: str
    step_index: int = Field(ge=0)
    step_type: StepType
    timestamp: datetime = Field(default_factory=utc_now)
    latency_ms: float = Field(default=0.0, ge=0.0)
    thought: str | None = None
    tool_name: str | None = None
    tool_input: Any | None = None
    tool_output: Any | None = None
    tool_valid: bool | None = None
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    error: str | None = None
    error_type: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TraceSummary(BaseModel):
    """Aggregated summary of a complete agent trace."""

    trace_id: str
    run_id: str
    agent_name: str
    task: str | None = None
    status: Literal["running", "completed", "error"] = "running"
    started_at: datetime = Field(default_factory=utc_now)
    ended_at: datetime | None = None
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    total_steps: int = Field(default=0, ge=0)
    tool_calls_count: int = Field(default=0, ge=0)
    error_count: int = Field(default=0, ge=0)
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    final_output: str | None = None
    error: str | None = None
    events: list[TraceEvent] = Field(default_factory=list)
