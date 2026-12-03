"""Regression comparison engine for contrasting two AgentProbe evaluation runs."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from agentprobe.analysis.taxonomy import FailureType
from agentprobe.config import AgentProbeConfig

if TYPE_CHECKING:
    from agentprobe.eval.metrics import (
        CaseConsistencySummary,
        CaseEvaluationResult,
        EvaluationRun,
    )
    from agentprobe.storage.sqlite_store import SQLiteRunStorage


class CaseTransitionType(StrEnum):
    """Outcome transition for a single test case between run_A and run_B."""

    PASS_TO_FAIL = "pass_to_fail"
    FAIL_TO_PASS = "fail_to_pass"
    UNCHANGED_PASS = "unchanged_pass"
    UNCHANGED_FAIL = "unchanged_fail"
    ADDED = "added"
    REMOVED = "removed"


class RegressionVerdict(StrEnum):
    """Overall comparison verdict between baseline run_A and candidate run_B."""

    IMPROVED = "improved"
    REGRESSED = "regressed"
    MIXED = "mixed"
    UNCHANGED = "unchanged"


class MetricDelta(BaseModel):
    """Difference between a run-level metric in run_A (baseline) and run_B (candidate)."""

    name: str
    label: str
    unit: str = ""
    value_a: float | int | None = None
    value_b: float | int | None = None
    delta: float | int | None = None
    higher_is_better: bool | None = None


class FailureTypeDelta(BaseModel):
    """Change in occurrence count for a FailureType between run_A and run_B."""

    failure_type: FailureType
    count_a: int = Field(default=0, ge=0)
    count_b: int = Field(default=0, ge=0)
    delta: int = 0


class CaseComparison(BaseModel):
    """Per-case comparison summary across run_A and run_B."""

    case_id: str
    task: str
    category: str
    difficulty: str
    transition: CaseTransitionType
    passed_a: bool | None = None
    passed_b: bool | None = None
    pass_rate_a: float | None = None
    pass_rate_b: float | None = None
    pass_rate_delta: float | None = None
    attempts_a: int = Field(default=0, ge=0)
    attempts_b: int = Field(default=0, ge=0)
    passed_attempts_a: int = Field(default=0, ge=0)
    passed_attempts_b: int = Field(default=0, ge=0)
    flaky_a: bool = False
    flaky_b: bool = False
    failure_types_a: list[FailureType] = Field(default_factory=list)
    failure_types_b: list[FailureType] = Field(default_factory=list)
    failure_reason_a: str | None = None
    failure_reason_b: str | None = None
    avg_latency_ms_a: float | None = None
    avg_latency_ms_b: float | None = None
    avg_steps_a: float | None = None
    avg_steps_b: float | None = None


class RunComparison(BaseModel):
    """Complete regression comparison between baseline run_A and candidate run_B."""

    run_a_id: str
    run_b_id: str
    suite_name_a: str
    suite_name_b: str
    agent_ref_a: str
    agent_ref_b: str
    verdict: RegressionVerdict
    summary: str
    metric_deltas: list[MetricDelta] = Field(default_factory=list)
    failure_type_deltas: list[FailureTypeDelta] = Field(default_factory=list)
    pass_to_fail: list[CaseComparison] = Field(default_factory=list)
    fail_to_pass: list[CaseComparison] = Field(default_factory=list)
    unchanged_pass: list[CaseComparison] = Field(default_factory=list)
    unchanged_fail: list[CaseComparison] = Field(default_factory=list)
    added_cases: list[CaseComparison] = Field(default_factory=list)
    removed_cases: list[CaseComparison] = Field(default_factory=list)
    all_cases: list[CaseComparison] = Field(default_factory=list)


class RunNotFoundError(LookupError):
    """Raised when one or both requested run IDs do not exist in SQLite storage."""


def _compute_delta(
    value_a: float | int | None,
    value_b: float | int | None,
    *,
    precision: int = 4,
) -> float | int | None:
    """Compute value_b - value_a when both values are present."""
    if value_a is None or value_b is None:
        return None
    if isinstance(value_a, int) and isinstance(value_b, int):
        return value_b - value_a
    return round(float(value_b) - float(value_a), precision)


def _build_metric_deltas(run_a: EvaluationRun, run_b: EvaluationRun) -> list[MetricDelta]:
    """Build ordered run-level metric deltas comparing run_A to run_B."""
    ma = run_a.metrics
    mb = run_b.metrics

    specs: list[tuple[str, str, str, float | int | None, float | int | None, bool | None, int]] = [
        ("success_rate", "Success Rate", "%", ma.success_rate, mb.success_rate, True, 4),
        ("pass_pow_k", "pass^k", "%", ma.pass_pow_k, mb.pass_pow_k, True, 4),
        ("flakiness_rate", "Flakiness Rate", "%", ma.flakiness_rate, mb.flakiness_rate, False, 4),
        ("avg_steps", "Avg Steps", "steps", ma.avg_steps, mb.avg_steps, False, 3),
        ("avg_latency_ms", "Avg Latency", "ms", ma.avg_latency_ms, mb.avg_latency_ms, False, 3),
        (
            "tool_call_validity_rate",
            "Tool Call Validity",
            "%",
            ma.tool_call_validity_rate,
            mb.tool_call_validity_rate,
            True,
            4,
        ),
        ("loop_rate", "Loop Rate", "%", ma.loop_rate, mb.loop_rate, False, 4),
        ("refusal_rate", "Refusal Rate", "%", ma.refusal_rate, mb.refusal_rate, True, 4),
        (
            "total_tokens",
            "Total Tokens",
            "tokens",
            ma.total_tokens.total_tokens,
            mb.total_tokens.total_tokens,
            False,
            0,
        ),
        (
            "estimated_cost_usd",
            "Estimated Cost",
            "USD",
            ma.estimated_cost_usd,
            mb.estimated_cost_usd,
            False,
            8,
        ),
    ]

    deltas: list[MetricDelta] = []
    for name, label, unit, val_a, val_b, higher_is_better, precision in specs:
        deltas.append(
            MetricDelta(
                name=name,
                label=label,
                unit=unit,
                value_a=val_a,
                value_b=val_b,
                delta=_compute_delta(val_a, val_b, precision=precision),
                higher_is_better=higher_is_better,
            )
        )
    return deltas


def _index_case_attempts(
    run: EvaluationRun,
) -> tuple[dict[str, list[CaseEvaluationResult]], dict[str, CaseConsistencySummary]]:
    """Group raw attempts by case_id and resolve per-case consistency summaries."""
    from agentprobe.eval.metrics import compute_consistency_summaries

    attempts_by_case: dict[str, list[CaseEvaluationResult]] = {}
    for item in run.case_results:
        attempts_by_case.setdefault(item.case_id, []).append(item)

    consistency_source = run.metrics.case_consistency or compute_consistency_summaries(
        run.case_results
    )
    consistency_by_case = {item.case_id: item for item in consistency_source}
    return attempts_by_case, consistency_by_case


def _first_failure_reason(attempts: list[CaseEvaluationResult]) -> str | None:
    """Return the first recorded failure reason or error message across attempts."""
    for item in attempts:
        if item.failure is not None:
            return item.failure.reason
        if item.error:
            return item.error
    return None


def _avg_stat(attempts: list[CaseEvaluationResult], attr: str) -> float | None:
    """Compute average steps or latency across attempts for a single case."""
    if not attempts:
        return None
    total = sum(float(getattr(item, attr)) for item in attempts)
    return round(total / len(attempts), 3)


def _build_failure_type_deltas(
    run_a: EvaluationRun,
    run_b: EvaluationRun,
) -> list[FailureTypeDelta]:
    """Compare failure counts by FailureType across both runs."""
    counts_a = {item.failure_type: item.count for item in run_a.metrics.ranked_failures}
    counts_b = {item.failure_type: item.count for item in run_b.metrics.ranked_failures}

    all_types = sorted(
        set(counts_a.keys()) | set(counts_b.keys()),
        key=lambda f_type: (-(counts_b.get(f_type, 0) + counts_a.get(f_type, 0)), f_type.value),
    )

    deltas: list[FailureTypeDelta] = []
    for f_type in all_types:
        a_cnt = counts_a.get(f_type, 0)
        b_cnt = counts_b.get(f_type, 0)
        deltas.append(
            FailureTypeDelta(
                failure_type=f_type,
                count_a=a_cnt,
                count_b=b_cnt,
                delta=b_cnt - a_cnt,
            )
        )
    return deltas


def _determine_verdict(
    *,
    pass_to_fail: list[CaseComparison],
    fail_to_pass: list[CaseComparison],
    success_rate_delta: float,
) -> RegressionVerdict:
    """Determine overall regression verdict from case transitions and success-rate shift."""
    has_regressions = len(pass_to_fail) > 0
    has_improvements = len(fail_to_pass) > 0

    if has_regressions and has_improvements:
        return RegressionVerdict.MIXED
    if has_regressions:
        return RegressionVerdict.REGRESSED
    if has_improvements:
        return RegressionVerdict.IMPROVED
    if success_rate_delta > 0:
        return RegressionVerdict.IMPROVED
    if success_rate_delta < 0:
        return RegressionVerdict.REGRESSED
    return RegressionVerdict.UNCHANGED


def compare_runs(run_a: EvaluationRun, run_b: EvaluationRun) -> RunComparison:
    """Compare baseline run_A against candidate run_B and classify regressions/improvements.

    For repeated evaluations (repeats > 1), per-case pass status uses `pass_pow_k`
    (all attempts passed), while `pass_rate_a`, `pass_rate_b`, and `pass_rate_delta`
    preserve fractional consistency changes across attempts.
    """
    attempts_a, consistency_a = _index_case_attempts(run_a)
    attempts_b, consistency_b = _index_case_attempts(run_b)

    # Preserve deterministic order: run_A order followed by newly added cases in run_B.
    ordered_case_ids = list(
        dict.fromkeys([*attempts_a.keys(), *attempts_b.keys()])
    )

    pass_to_fail: list[CaseComparison] = []
    fail_to_pass: list[CaseComparison] = []
    unchanged_pass: list[CaseComparison] = []
    unchanged_fail: list[CaseComparison] = []
    added_cases: list[CaseComparison] = []
    removed_cases: list[CaseComparison] = []
    all_cases: list[CaseComparison] = []

    for case_id in ordered_case_ids:
        list_a = attempts_a.get(case_id, [])
        list_b = attempts_b.get(case_id, [])
        cons_a = consistency_a.get(case_id)
        cons_b = consistency_b.get(case_id)

        ref_case = list_b[0] if list_b else list_a[0]
        passed_a = cons_a.pass_pow_k if cons_a is not None else None
        passed_b = cons_b.pass_pow_k if cons_b is not None else None
        pass_rate_a = cons_a.pass_rate if cons_a is not None else None
        pass_rate_b = cons_b.pass_rate if cons_b is not None else None

        if cons_a is not None and cons_b is not None:
            if passed_a and not passed_b:
                transition = CaseTransitionType.PASS_TO_FAIL
            elif not passed_a and passed_b:
                transition = CaseTransitionType.FAIL_TO_PASS
            elif passed_a and passed_b:
                transition = CaseTransitionType.UNCHANGED_PASS
            else:
                transition = CaseTransitionType.UNCHANGED_FAIL
        elif cons_b is not None:
            transition = CaseTransitionType.ADDED
        else:
            transition = CaseTransitionType.REMOVED

        comparison = CaseComparison(
            case_id=case_id,
            task=ref_case.task,
            category=ref_case.category,
            difficulty=ref_case.difficulty,
            transition=transition,
            passed_a=passed_a,
            passed_b=passed_b,
            pass_rate_a=pass_rate_a,
            pass_rate_b=pass_rate_b,
            pass_rate_delta=_compute_delta(pass_rate_a, pass_rate_b, precision=4),
            attempts_a=cons_a.attempts if cons_a is not None else 0,
            attempts_b=cons_b.attempts if cons_b is not None else 0,
            passed_attempts_a=cons_a.passed_attempts if cons_a is not None else 0,
            passed_attempts_b=cons_b.passed_attempts if cons_b is not None else 0,
            flaky_a=cons_a.is_flaky if cons_a is not None else False,
            flaky_b=cons_b.is_flaky if cons_b is not None else False,
            failure_types_a=list(cons_a.failure_types) if cons_a is not None else [],
            failure_types_b=list(cons_b.failure_types) if cons_b is not None else [],
            failure_reason_a=_first_failure_reason(list_a),
            failure_reason_b=_first_failure_reason(list_b),
            avg_latency_ms_a=_avg_stat(list_a, "latency_ms"),
            avg_latency_ms_b=_avg_stat(list_b, "latency_ms"),
            avg_steps_a=_avg_stat(list_a, "steps"),
            avg_steps_b=_avg_stat(list_b, "steps"),
        )

        all_cases.append(comparison)
        if transition == CaseTransitionType.PASS_TO_FAIL:
            pass_to_fail.append(comparison)
        elif transition == CaseTransitionType.FAIL_TO_PASS:
            fail_to_pass.append(comparison)
        elif transition == CaseTransitionType.UNCHANGED_PASS:
            unchanged_pass.append(comparison)
        elif transition == CaseTransitionType.UNCHANGED_FAIL:
            unchanged_fail.append(comparison)
        elif transition == CaseTransitionType.ADDED:
            added_cases.append(comparison)
        else:
            removed_cases.append(comparison)

    metric_deltas = _build_metric_deltas(run_a, run_b)
    failure_type_deltas = _build_failure_type_deltas(run_a, run_b)
    sr_delta = round(run_b.metrics.success_rate - run_a.metrics.success_rate, 4)
    verdict = _determine_verdict(
        pass_to_fail=pass_to_fail,
        fail_to_pass=fail_to_pass,
        success_rate_delta=sr_delta,
    )

    summary = (
        f"Verdict: {verdict.value.upper()} | "
        f"success_rate {run_a.metrics.success_rate * 100:.1f}% -> "
        f"{run_b.metrics.success_rate * 100:.1f}% ({sr_delta * 100:+.1f} pp) | "
        f"pass_to_fail={len(pass_to_fail)}, fail_to_pass={len(fail_to_pass)}, "
        f"unchanged_pass={len(unchanged_pass)}, unchanged_fail={len(unchanged_fail)}"
    )
    if added_cases or removed_cases:
        summary += f", added={len(added_cases)}, removed={len(removed_cases)}"

    return RunComparison(
        run_a_id=run_a.run_id,
        run_b_id=run_b.run_id,
        suite_name_a=run_a.suite_name,
        suite_name_b=run_b.suite_name,
        agent_ref_a=run_a.agent_ref,
        agent_ref_b=run_b.agent_ref,
        verdict=verdict,
        summary=summary,
        metric_deltas=metric_deltas,
        failure_type_deltas=failure_type_deltas,
        pass_to_fail=pass_to_fail,
        fail_to_pass=fail_to_pass,
        unchanged_pass=unchanged_pass,
        unchanged_fail=unchanged_fail,
        added_cases=added_cases,
        removed_cases=removed_cases,
        all_cases=all_cases,
    )


def compare_run_ids(
    run_a_id: str,
    run_b_id: str,
    *,
    data_dir: Path | str | None = None,
    store: SQLiteRunStorage | None = None,
) -> RunComparison:
    """Load two stored evaluation runs from SQLite and return their RunComparison."""
    if store is None:
        from agentprobe.storage.sqlite_store import SQLiteRunStorage

        config = AgentProbeConfig(data_dir=Path(data_dir)) if data_dir else AgentProbeConfig()
        store = SQLiteRunStorage(config=config)

    run_a = store.get_run(run_a_id)
    if run_a is None:
        raise RunNotFoundError(f"Baseline run '{run_a_id}' not found in {store.db_path}.")

    run_b = store.get_run(run_b_id)
    if run_b is None:
        raise RunNotFoundError(f"Candidate run '{run_b_id}' not found in {store.db_path}.")

    return compare_runs(run_a, run_b)


def _format_metric_value(value: float | int | None, unit: str) -> str:
    """Format a metric value cleanly for terminal comparison tables."""
    if value is None:
        return "N/A"
    if unit == "%":
        return f"{float(value) * 100:.1f}%"
    if unit == "USD":
        return f"${float(value):.6f}"
    if unit == "tokens":
        return f"{int(value)}"
    if unit == "ms":
        return f"{float(value):.1f} ms"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _format_metric_delta(delta: float | int | None, unit: str) -> str:
    """Format a signed metric delta for terminal comparison tables."""
    if delta is None:
        return "N/A"
    if unit == "%":
        return f"{float(delta) * 100:+.1f} pp"
    if unit == "USD":
        return f"{float(delta):+.6f}"
    if unit == "tokens":
        return f"{int(delta):+d}"
    if unit == "ms":
        return f"{float(delta):+.1f} ms"
    if isinstance(delta, float):
        return f"{delta:+.2f}"
    return f"{delta:+d}"


def format_comparison_report(comparison: RunComparison) -> str:
    """Render a readable CLI comparison report for two evaluation runs."""
    lines: list[str] = [
        f"Comparison: {comparison.run_a_id} (A) vs {comparison.run_b_id} (B)",
        f"  Suite A : {comparison.suite_name_a} | Agent A: {comparison.agent_ref_a}",
        f"  Suite B : {comparison.suite_name_b} | Agent B: {comparison.agent_ref_b}",
        f"  {comparison.summary}",
        "",
        "Metric Differences:",
        f"  {'Metric':<22} {'Run A':>14} {'Run B':>14} {'Delta (B-A)':>14}",
        f"  {'-' * 22} {'-' * 14} {'-' * 14} {'-' * 14}",
    ]

    for item in comparison.metric_deltas:
        if item.value_a is None and item.value_b is None:
            continue
        lines.append(
            f"  {item.label:<22} "
            f"{_format_metric_value(item.value_a, item.unit):>14} "
            f"{_format_metric_value(item.value_b, item.unit):>14} "
            f"{_format_metric_delta(item.delta, item.unit):>14}"
        )

    lines.append("")
    lines.append(f"Pass -> Fail Regressions ({len(comparison.pass_to_fail)}):")
    if comparison.pass_to_fail:
        for case in comparison.pass_to_fail:
            fail_tag = (
                ", ".join(sorted({f.value for f in case.failure_types_b}))
                if case.failure_types_b
                else "failed"
            )
            reason = f" — {case.failure_reason_b}" if case.failure_reason_b else ""
            lines.append(f"  [-] {case.case_id} ({case.category}): [{fail_tag}]{reason}")
    else:
        lines.append("  None")

    lines.append("")
    lines.append(f"Fail -> Pass Improvements ({len(comparison.fail_to_pass)}):")
    if comparison.fail_to_pass:
        for case in comparison.fail_to_pass:
            prev_tag = (
                ", ".join(sorted({f.value for f in case.failure_types_a}))
                if case.failure_types_a
                else "failed"
            )
            lines.append(f"  [+] {case.case_id} ({case.category}): fixed (was [{prev_tag}])")
    else:
        lines.append("  None")

    if comparison.failure_type_deltas:
        lines.append("")
        lines.append("Failure Taxonomy Shifts:")
        for f_delta in comparison.failure_type_deltas:
            lines.append(
                f"  - {f_delta.failure_type.value:<26} "
                f"A={f_delta.count_a} -> B={f_delta.count_b} ({f_delta.delta:+d})"
            )

    return "\n".join(lines)
