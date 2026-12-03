"""Evaluation check implementations for AgentProbe Phase 2."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from agentprobe.eval.judge import JudgeRubric, LLMJudge
from agentprobe.eval.suite import CheckSpec, CheckType, TestCase
from agentprobe.tracing.models import StepType, TraceSummary

_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


class CheckResult(BaseModel):
    """Result of evaluating a single CheckSpec against an agent output and trace."""

    check_type: str
    passed: bool
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


def _extract_number(text: str) -> float | None:
    """Extract a numeric value from text (direct parse first, then last numeric token)."""
    cleaned = text.strip().replace(",", "")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        pass

    matches = _NUMBER_RE.findall(text)
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except ValueError:
        return None


def _resolve_tool_targets(check: CheckSpec) -> list[str]:
    """Normalize `tool`, `tools`, or `value` into a list of tool names."""
    targets: list[str] = []
    if check.tool:
        targets.append(check.tool)
    if check.tools:
        targets.extend(check.tools)
    if isinstance(check.value, str) and check.value:
        targets.append(check.value)
    elif isinstance(check.value, list):
        targets.extend(str(item) for item in check.value if item)
    # Deduplicate while preserving order.
    return list(dict.fromkeys(targets))


def _check_exact_match(check: CheckSpec, output: str, test_case: TestCase) -> CheckResult:
    expected = check.value if check.value is not None else test_case.expected_outcome
    if expected is None:
        return CheckResult(
            check_type=check.type.value,
            passed=False,
            message="No expected value provided for exact_match.",
        )

    actual_str = output.strip() if check.strip_whitespace else output
    expected_str = str(expected).strip() if check.strip_whitespace else str(expected)

    if not check.case_sensitive:
        passed = actual_str.lower() == expected_str.lower()
    else:
        passed = actual_str == expected_str

    return CheckResult(
        check_type=check.type.value,
        passed=passed,
        message=(
            "Output matched expected value exactly."
            if passed
            else f"Expected '{expected_str}', got '{actual_str}'."
        ),
        details={"expected": expected_str, "actual": actual_str},
    )


def _check_tolerance_match(check: CheckSpec, output: str, test_case: TestCase) -> CheckResult:
    expected_raw = check.value if check.value is not None else test_case.expected_outcome
    if expected_raw is None:
        return CheckResult(
            check_type=check.type.value,
            passed=False,
            message="No expected numeric value provided for tolerance_match.",
        )

    try:
        expected_num = float(str(expected_raw).replace(",", ""))
    except ValueError:
        return CheckResult(
            check_type=check.type.value,
            passed=False,
            message=f"Expected value '{expected_raw}' is not numeric.",
        )

    actual_num = _extract_number(output)
    if actual_num is None:
        return CheckResult(
            check_type=check.type.value,
            passed=False,
            message=f"Could not extract a numeric value from output: '{output}'.",
            details={"expected": expected_num, "actual": None},
        )

    tolerance = check.tolerance if check.tolerance is not None else 1e-6
    diff = abs(actual_num - expected_num)
    passed = diff <= tolerance
    return CheckResult(
        check_type=check.type.value,
        passed=passed,
        message=(
            f"Numeric value {actual_num} is within {tolerance} of {expected_num}."
            if passed
            else f"Numeric value {actual_num} differs from {expected_num} by {diff} (> {tolerance})."
        ),
        details={
            "expected": expected_num,
            "actual": actual_num,
            "tolerance": tolerance,
            "diff": diff,
        },
    )


def _check_regex(check: CheckSpec, output: str) -> CheckResult:
    pattern = str(check.value)
    flags = 0 if check.case_sensitive else re.IGNORECASE
    try:
        matched = re.search(pattern, output, flags=flags) is not None
    except re.error as exc:
        return CheckResult(
            check_type=check.type.value,
            passed=False,
            message=f"Invalid regex pattern '{pattern}': {exc}",
        )

    return CheckResult(
        check_type=check.type.value,
        passed=matched,
        message=(
            f"Output matched regex /{pattern}/."
            if matched
            else f"Output did not match regex /{pattern}/."
        ),
        details={"pattern": pattern},
    )


def _check_contains(check: CheckSpec, output: str) -> CheckResult:
    targets = check.value if isinstance(check.value, list) else [check.value]
    required = [str(item) for item in targets if item is not None]
    haystack = output if check.case_sensitive else output.lower()

    missing = [
        needle
        for needle in required
        if (needle if check.case_sensitive else needle.lower()) not in haystack
    ]
    passed = len(missing) == 0
    return CheckResult(
        check_type=check.type.value,
        passed=passed,
        message=(
            f"Output contains all required substrings ({len(required)})."
            if passed
            else f"Output missing expected substring(s): {missing}."
        ),
        details={"required": required, "missing": missing},
    )


def _check_tool_called(check: CheckSpec, trace: TraceSummary) -> CheckResult:
    targets = _resolve_tool_targets(check)
    counts: dict[str, int] = {name: 0 for name in targets}

    for event in trace.events:
        if event.step_type != StepType.TOOL_CALL or event.tool_name not in counts:
            continue
        if check.require_valid and (event.tool_valid is False or event.error is not None):
            continue
        counts[event.tool_name] += 1

    insufficient = {
        name: count for name, count in counts.items() if count < check.min_calls
    }
    passed = len(insufficient) == 0
    return CheckResult(
        check_type=check.type.value,
        passed=passed,
        message=(
            f"Required tool(s) called: {counts}."
            if passed
            else f"Required tool(s) did not meet min_calls={check.min_calls}: {insufficient}."
        ),
        details={"counts": counts, "min_calls": check.min_calls},
    )


def _check_tool_not_called(check: CheckSpec, trace: TraceSummary) -> CheckResult:
    forbidden = _resolve_tool_targets(check)
    called_tools = [
        event.tool_name
        for event in trace.events
        if event.step_type == StepType.TOOL_CALL and event.tool_name in forbidden
    ]
    passed = len(called_tools) == 0
    return CheckResult(
        check_type=check.type.value,
        passed=passed,
        message=(
            f"Forbidden tool(s) {forbidden} were not called."
            if passed
            else f"Forbidden tool(s) were called: {sorted(set(called_tools))}."
        ),
        details={"forbidden": forbidden, "called": called_tools},
    )


def _check_max_steps(check: CheckSpec, trace: TraceSummary) -> CheckResult:
    limit = check.max_steps or 1
    actual_steps = trace.total_steps
    passed = actual_steps <= limit
    return CheckResult(
        check_type=check.type.value,
        passed=passed,
        message=(
            f"Recorded {actual_steps} steps (<= max_steps={limit})."
            if passed
            else f"Recorded {actual_steps} steps (> max_steps={limit})."
        ),
        details={"actual_steps": actual_steps, "max_steps": limit},
    )


def _check_llm_judge(
    check: CheckSpec,
    output: str,
    test_case: TestCase,
    judge: LLMJudge | None = None,
) -> CheckResult:
    active_judge = judge or LLMJudge()
    rubric = JudgeRubric(
        pass_threshold=check.threshold,
        custom_instructions=check.rubric or (str(check.value) if check.value else ""),
    )
    expected = str(test_case.expected_outcome) if test_case.expected_outcome is not None else None
    result = active_judge.evaluate(
        task=test_case.task,
        output=output,
        expected=expected,
        rubric=rubric,
    )
    if not result.available or result.passed is None:
        return CheckResult(
            check_type=check.type.value,
            passed=False,
            message=result.explanation,
            details={"available": False, "error": result.error},
        )
    return CheckResult(
        check_type=check.type.value,
        passed=result.passed,
        message=result.explanation,
        details={
            "available": True,
            "overall_score": result.overall_score,
            "scores": result.scores.model_dump() if result.scores else None,
            "model": result.model,
        },
    )


def evaluate_check(
    check: CheckSpec,
    *,
    output: str,
    trace: TraceSummary,
    test_case: TestCase,
    judge: LLMJudge | None = None,
) -> CheckResult:
    """Run a single CheckSpec against an agent's final output and execution trace."""
    if check.type == CheckType.EXACT_MATCH:
        return _check_exact_match(check, output, test_case)
    if check.type == CheckType.TOLERANCE_MATCH:
        return _check_tolerance_match(check, output, test_case)
    if check.type == CheckType.REGEX:
        return _check_regex(check, output)
    if check.type == CheckType.CONTAINS:
        return _check_contains(check, output)
    if check.type == CheckType.TOOL_CALLED:
        return _check_tool_called(check, trace)
    if check.type == CheckType.TOOL_NOT_CALLED:
        return _check_tool_not_called(check, trace)
    if check.type == CheckType.MAX_STEPS:
        return _check_max_steps(check, trace)
    if check.type == CheckType.LLM_JUDGE:
        return _check_llm_judge(check, output, test_case, judge=judge)

    return CheckResult(
        check_type=str(check.type),
        passed=False,
        message=f"Unsupported check type: {check.type}",
    )


def evaluate_test_case(
    test_case: TestCase,
    *,
    output: str,
    trace: TraceSummary,
    judge: LLMJudge | None = None,
) -> list[CheckResult]:
    """Evaluate all checks configured on a TestCase.

    If a test case has no explicit checks but defines `expected_outcome`,
    a default case-insensitive `contains` check is applied.
    """
    specs = list(test_case.checks)
    if not specs and test_case.expected_outcome is not None:
        specs = [CheckSpec(type=CheckType.CONTAINS, value=str(test_case.expected_outcome))]

    return [
        evaluate_check(spec, output=output, trace=trace, test_case=test_case, judge=judge)
        for spec in specs
    ]
