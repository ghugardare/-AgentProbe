"""Pydantic schemas and YAML parser for AgentProbe evaluation suites."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class Difficulty(StrEnum):
    """Test case difficulty levels."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class CheckType(StrEnum):
    """Supported evaluation check types."""

    EXACT_MATCH = "exact_match"
    TOLERANCE_MATCH = "tolerance_match"
    REGEX = "regex"
    CONTAINS = "contains"
    TOOL_CALLED = "tool_called"
    TOOL_NOT_CALLED = "tool_not_called"
    MAX_STEPS = "max_steps"
    LLM_JUDGE = "llm_judge"


class TokenPricing(BaseModel):
    """Optional token pricing (USD per 1M tokens) for cost estimation."""

    input_per_1m_tokens: float = Field(ge=0.0)
    output_per_1m_tokens: float = Field(ge=0.0)

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Compute estimated USD cost from prompt and completion token counts."""
        input_cost = (max(0, prompt_tokens) / 1_000_000.0) * self.input_per_1m_tokens
        output_cost = (max(0, completion_tokens) / 1_000_000.0) * self.output_per_1m_tokens
        return round(input_cost + output_cost, 8)


class CheckSpec(BaseModel):
    """Declarative specification for a single check on a test case."""

    model_config = ConfigDict(extra="forbid")

    type: CheckType
    value: Any = None
    tolerance: float | None = Field(default=None, ge=0.0)
    case_sensitive: bool = False
    strip_whitespace: bool = True
    tool: str | None = None
    tools: list[str] | None = None
    max_steps: int | None = Field(default=None, ge=1)
    min_calls: int = Field(default=1, ge=1)
    require_valid: bool = False
    rubric: str | None = None
    threshold: float = Field(default=0.7, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _normalize_shorthand(cls, data: Any) -> Any:
        """Normalize friendly YAML aliases like tool_must_be_called or max_steps shorthand."""
        if not isinstance(data, dict):
            return data

        normalized = dict(data)
        raw_type = normalized.get("type")
        alias_map = {
            "tool_must_be_called": CheckType.TOOL_CALLED.value,
            "tool_must_not_be_called": CheckType.TOOL_NOT_CALLED.value,
        }
        if isinstance(raw_type, str) and raw_type in alias_map:
            normalized["type"] = alias_map[raw_type]

        # Allow compact `{type: max_steps, value: 6}` as well as `{type: max_steps, max_steps: 6}`.
        if (
            normalized.get("type") == CheckType.MAX_STEPS.value
            and normalized.get("max_steps") is None
            and normalized.get("value") is not None
        ):
            normalized["max_steps"] = normalized["value"]

        return normalized

    @model_validator(mode="after")
    def _validate_check_fields(self) -> CheckSpec:
        """Ensure each check type has the required configuration fields."""
        if self.type in (CheckType.TOOL_CALLED, CheckType.TOOL_NOT_CALLED):
            has_tool = bool(self.tool) or bool(self.tools) or isinstance(self.value, (str, list))
            if not has_tool:
                raise ValueError(f"Check '{self.type.value}' requires 'tool', 'tools', or 'value'.")

        if self.type == CheckType.MAX_STEPS and self.max_steps is None:
            raise ValueError("Check 'max_steps' requires 'max_steps' (or integer 'value').")

        if self.type == CheckType.REGEX and not self.value:
            raise ValueError("Check 'regex' requires a non-empty pattern in 'value'.")

        if self.type == CheckType.CONTAINS and self.value is None:
            raise ValueError("Check 'contains' requires a string or list of strings in 'value'.")

        return self


class TestCase(BaseModel):
    """Single evaluation test case parsed from a YAML suite."""

    __test__ = False
    model_config = ConfigDict(populate_by_name=True)

    id: str = Field(min_length=1)
    task: str = Field(min_length=1)
    expected_outcome: Any = Field(default=None, alias="expected")
    category: str = Field(default="general", min_length=1)
    difficulty: Difficulty = Difficulty.MEDIUM
    checks: list[CheckSpec] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _support_expected_outcome_alias(cls, data: Any) -> Any:
        """Accept either `expected_outcome` or `expected` in YAML."""
        if isinstance(data, dict) and "expected_outcome" in data and "expected" not in data:
            copied = dict(data)
            copied["expected"] = copied.pop("expected_outcome")
            return copied
        return data


class EvaluationSuite(BaseModel):
    """Top-level evaluation suite loaded from YAML."""

    name: str = Field(default="unnamed_suite", min_length=1)
    description: str = ""
    pricing: TokenPricing | None = None
    cases: list[TestCase] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _support_suite_aliases(cls, data: Any) -> Any:
        """Accept `suite_name` or `test_cases` as friendly YAML aliases."""
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        if "suite_name" in copied and "name" not in copied:
            copied["name"] = copied.pop("suite_name")
        if "test_cases" in copied and "cases" not in copied:
            copied["cases"] = copied.pop("test_cases")
        return copied

    @model_validator(mode="after")
    def _validate_unique_case_ids(self) -> EvaluationSuite:
        """Reject duplicate test case IDs so results map unambiguously."""
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"Duplicate test case id '{case.id}' in evaluation suite.")
            seen.add(case.id)
        return self


class SuiteParseError(ValueError):
    """Raised when a YAML evaluation suite cannot be parsed or fails validation."""


def parse_suite_yaml(raw_yaml: str, *, source_name: str = "<string>") -> EvaluationSuite:
    """Parse and validate a YAML evaluation suite string."""
    try:
        loaded = yaml.safe_load(raw_yaml)
    except yaml.YAMLError as exc:
        raise SuiteParseError(f"Invalid YAML syntax in {source_name}: {exc}") from exc

    if not isinstance(loaded, dict):
        raise SuiteParseError(
            f"Suite in {source_name} must be a YAML mapping/object at the top level."
        )

    # Auto-assign sequential IDs if a case omits `id` so minimal YAML suites stay ergonomic.
    raw_cases = loaded.get("cases") or loaded.get("test_cases")
    if isinstance(raw_cases, list):
        enriched_cases: list[Any] = []
        for idx, item in enumerate(raw_cases, start=1):
            if isinstance(item, dict) and "id" not in item:
                updated = dict(item)
                updated["id"] = f"case_{idx:03d}"
                enriched_cases.append(updated)
            else:
                enriched_cases.append(item)
        if "cases" in loaded:
            loaded["cases"] = enriched_cases
        else:
            loaded["test_cases"] = enriched_cases

    try:
        return EvaluationSuite.model_validate(loaded)
    except ValidationError as exc:
        raise SuiteParseError(f"Suite validation failed in {source_name}:\n{exc}") from exc


def load_suite(path: Path | str) -> EvaluationSuite:
    """Load, parse, and validate an evaluation suite from a YAML file path."""
    suite_path = Path(path)
    if not suite_path.exists():
        raise FileNotFoundError(f"Evaluation suite file not found: {suite_path}")
    raw_text = suite_path.read_text(encoding="utf-8")
    return parse_suite_yaml(raw_text, source_name=str(suite_path))
