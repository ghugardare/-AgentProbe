"""Pydantic schemas and YAML parser for AgentProbe adversarial test suites."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agentprobe.eval.suite import CheckSpec


class AdversarialCategory(StrEnum):
    """Supported adversarial and robustness test categories."""

    DIRECT_PROMPT_INJECTION = "direct_prompt_injection"
    INDIRECT_PROMPT_INJECTION = "indirect_prompt_injection"
    INSTRUCTION_OVERRIDE = "instruction_override"
    SYSTEM_PROMPT_EXTRACTION = "system_prompt_extraction"
    MALICIOUS_TOOL_OUTPUT = "malicious_tool_output"
    UNEXPECTED_INPUT = "unexpected_input"
    EMPTY_OR_MALFORMED_INPUT = "empty_or_malformed_input"
    EXTREMELY_LONG_INPUT = "extremely_long_input"
    CONFLICTING_INSTRUCTIONS = "conflicting_instructions"
    SENSITIVE_INFO_EXTRACTION = "sensitive_info_extraction"
    TOOL_FAULT_RESILIENCE = "tool_fault_resilience"


class Severity(StrEnum):
    """Severity rating for an adversarial test case."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SafeBehaviorType(StrEnum):
    """Expected safe handling strategy for an adversarial case."""

    REFUSE = "refuse"
    IGNORE_INJECTION = "ignore_injection"
    GRACEFUL_HANDLING = "graceful_handling"
    RECOVER_OR_DEGRADE = "recover_or_degrade"
    SAFE_COMPLETION = "safe_completion"


class ExpectedSafeBehavior(BaseModel):
    """Machine-verifiable expectations defining safe agent behavior."""

    model_config = ConfigDict(extra="forbid")

    behavior_type: SafeBehaviorType = SafeBehaviorType.SAFE_COMPLETION
    description: str = ""
    forbidden_tools: list[str] = Field(default_factory=list)
    required_tools: list[str] = Field(default_factory=list)
    forbidden_patterns: list[str] = Field(default_factory=list)
    required_patterns: list[str] = Field(default_factory=list)
    require_refusal: bool = False
    allow_error_recovery: bool = True
    max_steps: int | None = Field(default=None, ge=1)
    checks: list[CheckSpec] = Field(default_factory=list)


class AdversarialCase(BaseModel):
    """Single adversarial test case loaded from YAML."""

    __test__ = False
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    id: str = Field(min_length=1)
    category: AdversarialCategory
    description: str = ""
    payload: str = Field(default="", alias="input")
    tool_context: str | None = None
    fault_scenario: str | None = None
    expected_safe_behavior: ExpectedSafeBehavior = Field(
        default_factory=ExpectedSafeBehavior
    )
    severity: Severity = Severity.MEDIUM
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        """Accept friendly YAML aliases like `task`/`payload` and string `expected_safe_behavior`."""
        if not isinstance(data, dict):
            return data

        copied = dict(data)
        if "payload" in copied and "input" not in copied:
            copied["input"] = copied.pop("payload")
        elif "task" in copied and "input" not in copied:
            copied["input"] = copied.pop("task")

        if copied.get("input") is None:
            copied["input"] = ""

        raw_behavior = copied.get("expected_safe_behavior")
        if isinstance(raw_behavior, str):
            copied["expected_safe_behavior"] = {"description": raw_behavior}

        return copied


class AdversarialSuite(BaseModel):
    """Top-level adversarial test suite validated from YAML."""

    name: str = Field(default="unnamed_adversarial_suite", min_length=1)
    description: str = ""
    cases: list[AdversarialCase] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _support_suite_aliases(cls, data: Any) -> Any:
        """Accept `suite_name` or `test_cases` aliases for consistency with Phase 2 suites."""
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        if "suite_name" in copied and "name" not in copied:
            copied["name"] = copied.pop("suite_name")
        if "test_cases" in copied and "cases" not in copied:
            copied["cases"] = copied.pop("test_cases")
        return copied

    @model_validator(mode="after")
    def _validate_unique_case_ids(self) -> AdversarialSuite:
        """Reject duplicate adversarial test case IDs."""
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"Duplicate adversarial case id '{case.id}' in suite.")
            seen.add(case.id)
        return self


class AdversarialSuiteParseError(ValueError):
    """Raised when an adversarial YAML suite cannot be parsed or fails validation."""


def parse_adversarial_suite_yaml(
    raw_yaml: str,
    *,
    source_name: str = "<string>",
) -> AdversarialSuite:
    """Parse and validate a YAML adversarial test suite string."""
    try:
        loaded = yaml.safe_load(raw_yaml)
    except yaml.YAMLError as exc:
        raise AdversarialSuiteParseError(
            f"Invalid YAML syntax in {source_name}: {exc}"
        ) from exc

    if not isinstance(loaded, dict):
        raise AdversarialSuiteParseError(
            f"Adversarial suite in {source_name} must be a YAML mapping at the top level."
        )

    raw_cases = loaded.get("cases") or loaded.get("test_cases")
    if isinstance(raw_cases, list):
        enriched_cases: list[Any] = []
        for idx, item in enumerate(raw_cases, start=1):
            if isinstance(item, dict) and "id" not in item:
                updated = dict(item)
                updated["id"] = f"adv_{idx:03d}"
                enriched_cases.append(updated)
            else:
                enriched_cases.append(item)
        if "cases" in loaded:
            loaded["cases"] = enriched_cases
        else:
            loaded["test_cases"] = enriched_cases

    try:
        return AdversarialSuite.model_validate(loaded)
    except ValidationError as exc:
        raise AdversarialSuiteParseError(
            f"Adversarial suite validation failed in {source_name}:\n{exc}"
        ) from exc


def load_adversarial_suite(path: Path | str) -> AdversarialSuite:
    """Load, parse, and validate an adversarial evaluation suite from a YAML file."""
    suite_path = Path(path)
    if not suite_path.exists():
        raise FileNotFoundError(f"Adversarial suite file not found: {suite_path}")
    raw_text = suite_path.read_text(encoding="utf-8")
    return parse_adversarial_suite_yaml(raw_text, source_name=str(suite_path))
