"""Configuration settings for AgentProbe."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field


class AgentProbeConfig(BaseModel):
    """Runtime configuration for AgentProbe tracing and evaluation storage."""

    data_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("AGENTPROBE_DATA_DIR", ".agentprobe")),
        description="Root directory for trace JSONL files and SQLite run history.",
    )
    traces_dirname: str = Field(
        default="traces",
        description="Subdirectory under data_dir where per-run JSONL traces are stored.",
    )
    db_filename: str = Field(
        default="agentprobe.db",
        description="SQLite database filename inside data_dir.",
    )
    default_gemini_model: str = Field(
        default_factory=lambda: os.getenv("AGENTPROBE_GEMINI_MODEL", "gemini-2.5-flash"),
        description="Default Gemini model for demo agent and optional LLM judge.",
    )
    redact_secrets: bool = Field(
        default=True,
        description="Whether to mask API keys, tokens, and credentials before persisting traces.",
    )

    @property
    def traces_dir(self) -> Path:
        """Return the directory where JSONL trace files are written."""
        return self.data_dir / self.traces_dirname

    @property
    def db_path(self) -> Path:
        """Return the SQLite database path."""
        return self.data_dir / self.db_filename

    def ensure_directories(self) -> None:
        """Create data and traces directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.traces_dir.mkdir(parents=True, exist_ok=True)


def get_config() -> AgentProbeConfig:
    """Build a configuration instance from environment variables."""
    return AgentProbeConfig()
