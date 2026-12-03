"""Longitudinal statistical reliability drift detection for AgentProbe."""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from agentprobe.analysis.taxonomy import FailureType
from agentprobe.config import AgentProbeConfig

if TYPE_CHECKING:
    from agentprobe.eval.metrics import EvaluationRun
    from agentprobe.storage.sqlite_store import SQLiteRunStorage


class DriftStatus(StrEnum):
    """Overall or per-metric reliability drift state."""

    STABLE = "stable"
    WARNING = "warning"
    DRIFT_DETECTED = "drift_detected"
    INSUFFICIENT_DATA = "insufficient_data"


class MetricDrift(BaseModel):
    """Statistical drift diagnostics for a single reliability metric."""

    name: str
    label: str
    unit: str = ""
    baseline_mean: float | None = None
    baseline_std: float | None = None
    candidate_value: float | None = None
    delta: float | None = None
    z_score: float | None = None
    p_value: float | None = None
    trend_slope: float | None = None
    higher_is_better: bool = True
    status: DriftStatus = DriftStatus.STABLE
    reason: str = ""


class CaseDriftItem(BaseModel):
    """Per-case pass-rate and flakiness drift from baseline window to candidate run."""

    case_id: str
    baseline_pass_rate: float
    candidate_pass_rate: float
    delta: float
    newly_failing: bool = False
    became_flaky: bool = False
    failure_types: list[FailureType] = Field(default_factory=list)


class FailureModeDrift(BaseModel):
    """Shift in a FailureType's frequency compared against rolling baseline runs."""

    failure_type: FailureType
    baseline_avg_count: float = Field(ge=0.0)
    candidate_count: int = Field(ge=0)
    delta: float


class RunTrendPoint(BaseModel):
    """Chronological summary point for trend charts and evolution tracking."""

    run_id: str
    started_at: str
    suite_name: str
    agent_ref: str
    repeats: int = 1
    success_rate: float
    pass_pow_k: float
    flakiness_rate: float
    avg_steps: float
    avg_latency_ms: float
    loop_rate: float


class DriftReport(BaseModel):
    """Complete reliability drift analysis across historical evaluation runs."""

    status: DriftStatus
    drift_score: float = Field(default=0.0, ge=0.0, le=100.0)
    suite_filter: str | None = None
    agent_filter: str | None = None
    window_size: int = Field(default=5, ge=1)
    runs_analyzed: int = Field(default=0, ge=0)
    baseline_run_ids: list[str] = Field(default_factory=list)
    candidate_run_id: str | None = None
    summary: str
    metric_drifts: list[MetricDrift] = Field(default_factory=list)
    case_drifts: list[CaseDriftItem] = Field(default_factory=list)
    failure_mode_drifts: list[FailureModeDrift] = Field(default_factory=list)
    history: list[RunTrendPoint] = Field(default_factory=list)
    alerts: list[str] = Field(default_factory=list)


def _two_proportion_p_value(k1: int, n1: int, k2: int, n2: int) -> tuple[float | None, float | None]:
    """Compute two-proportion z-statistic and two-sided p-value using math.erfc."""
    if n1 <= 0 or n2 <= 0:
        return None, None
    p1 = k1 / n1
    p2 = k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    if pooled <= 0.0 or pooled >= 1.0:
        return 0.0, 1.0
    se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2))
    if se <= 0.0:
        return 0.0, 1.0
    z = (p2 - p1) / se
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    return round(z, 4), round(p_val, 6)


def _linear_slope(values: list[float]) -> float | None:
    """Compute ordinary least-squares slope over equally spaced chronological runs."""
    n = len(values)
    if n < 2:
        return None
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    denom = sum((i - x_mean) ** 2 for i in range(n))
    if denom <= 0.0:
        return 0.0
    numer = sum((i - x_mean) * (values[i] - y_mean) for i in range(n))
    return round(numer / denom, 5)


def _is_unfavorable(delta: float, higher_is_better: bool) -> float:
    """Return positive magnitude of unfavorable degradation (0.0 if improved/unchanged)."""
    return max(0.0, -delta) if higher_is_better else max(0.0, delta)


def _evaluate_rate_metric(
    *,
    name: str,
    label: str,
    baseline_runs: list[EvaluationRun],
    candidate_run: EvaluationRun,
    extractor: Callable[[EvaluationRun], float | None],
    counts_extractor: Callable[[EvaluationRun], tuple[int, int]],
    higher_is_better: bool,
) -> MetricDrift:
    """Evaluate drift for a bounded proportion metric using rolling stats + z-test."""
    base_vals: list[float] = []
    k1 = 0
    n1 = 0
    for run in baseline_runs:
        val = extractor(run)
        k_i, n_i = counts_extractor(run)
        if val is not None and n_i > 0:
            base_vals.append(float(val))
            k1 += k_i
            n1 += n_i

    cand_val = extractor(candidate_run)
    k2, n2 = counts_extractor(candidate_run)

    if not base_vals or cand_val is None or n2 <= 0:
        return MetricDrift(
            name=name,
            label=label,
            unit="%",
            candidate_value=float(cand_val) if cand_val is not None else None,
            higher_is_better=higher_is_better,
            status=DriftStatus.STABLE,
            reason="Insufficient observations for statistical comparison.",
        )

    mean_val = round(statistics.fmean(base_vals), 4)
    std_val = round(statistics.pstdev(base_vals), 4) if len(base_vals) >= 2 else 0.0
    delta = round(float(cand_val) - mean_val, 4)
    z_score, p_value = _two_proportion_p_value(k1, n1, k2, n2)
    slope = _linear_slope([*base_vals, float(cand_val)])

    unfav = _is_unfavorable(delta, higher_is_better)
    status = DriftStatus.STABLE
    reason = "Within expected variance."
    if unfav >= 0.05 and p_value is not None and p_value < 0.05:
        status = DriftStatus.DRIFT_DETECTED
        reason = (
            f"Statistically significant degradation ({delta * 100:+.1f} pp, p={p_value:.4f})."
        )
    elif unfav >= 0.05 or (
        unfav >= 0.03 and p_value is not None and p_value < 0.10
    ):
        status = DriftStatus.WARNING
        reason = f"Moderate unfavorable shift ({delta * 100:+.1f} pp)."

    return MetricDrift(
        name=name,
        label=label,
        unit="%",
        baseline_mean=mean_val,
        baseline_std=std_val,
        candidate_value=round(float(cand_val), 4),
        delta=delta,
        z_score=z_score,
        p_value=p_value,
        trend_slope=slope,
        higher_is_better=higher_is_better,
        status=status,
        reason=reason,
    )


def _evaluate_continuous_metric(
    *,
    name: str,
    label: str,
    unit: str,
    baseline_runs: list[EvaluationRun],
    candidate_run: EvaluationRun,
    extractor: Callable[[EvaluationRun], float],
    higher_is_better: bool = False,
) -> MetricDrift:
    """Evaluate drift for continuous metrics (steps, latency) via z-score & slope."""
    base_vals = [float(extractor(r)) for r in baseline_runs]
    cand_val = float(extractor(candidate_run))

    mean_val = round(statistics.fmean(base_vals), 3)
    raw_std = statistics.pstdev(base_vals) if len(base_vals) >= 2 else 0.0
    std_val = round(raw_std, 3)
    delta = round(cand_val - mean_val, 3)

    # Apply a 5% relative noise floor so sub-millisecond jitter does not create huge z-scores.
    effective_std = max(raw_std, abs(mean_val) * 0.05, 1e-6)
    z_score = round(delta / effective_std, 4)
    p_value = round(math.erfc(abs(z_score) / math.sqrt(2.0)), 6)
    slope = _linear_slope([*base_vals, cand_val])

    unfav = _is_unfavorable(delta, higher_is_better)
    rel_increase = unfav / max(abs(mean_val), 1e-6)
    status = DriftStatus.STABLE
    reason = "Within baseline range."
    if rel_increase >= 0.35 and abs(z_score) >= 2.5:
        status = DriftStatus.DRIFT_DETECTED
        reason = f"Sharp unfavorable jump ({delta:+.2f} {unit}, z={z_score:+.2f})."
    elif rel_increase >= 0.20 and abs(z_score) >= 1.5:
        status = DriftStatus.WARNING
        reason = f"Elevated upward drift ({delta:+.2f} {unit}, z={z_score:+.2f})."

    return MetricDrift(
        name=name,
        label=label,
        unit=unit,
        baseline_mean=mean_val,
        baseline_std=std_val,
        candidate_value=round(cand_val, 3),
        delta=delta,
        z_score=z_score,
        p_value=p_value,
        trend_slope=slope,
        higher_is_better=higher_is_better,
        status=status,
        reason=reason,
    )


def _compute_case_drifts(
    baseline_runs: list[EvaluationRun],
    candidate_run: EvaluationRun,
) -> list[CaseDriftItem]:
    """Identify test cases that degraded or became flaky compared to baseline history."""
    from agentprobe.eval.metrics import compute_consistency_summaries

    baseline_rates: dict[str, list[float]] = {}
    baseline_flaky: dict[str, bool] = {}

    for run in baseline_runs:
        consistency = run.metrics.case_consistency or compute_consistency_summaries(run.case_results)
        for item in consistency:
            baseline_rates.setdefault(item.case_id, []).append(item.pass_rate)
            baseline_flaky[item.case_id] = baseline_flaky.get(item.case_id, False) or item.is_flaky

    cand_consistency = candidate_run.metrics.case_consistency or compute_consistency_summaries(
        candidate_run.case_results
    )

    drifts: list[CaseDriftItem] = []
    for item in cand_consistency:
        hist = baseline_rates.get(item.case_id)
        if not hist:
            continue
        base_mean = round(statistics.fmean(hist), 4)
        delta = round(item.pass_rate - base_mean, 4)
        newly_failing = base_mean >= 0.8 and item.pass_rate < 0.5
        became_flaky = item.is_flaky and not baseline_flaky.get(item.case_id, False)
        if delta < -0.05 or newly_failing or became_flaky:
            drifts.append(
                CaseDriftItem(
                    case_id=item.case_id,
                    baseline_pass_rate=base_mean,
                    candidate_pass_rate=item.pass_rate,
                    delta=delta,
                    newly_failing=newly_failing,
                    became_flaky=became_flaky,
                    failure_types=list(dict.fromkeys(item.failure_types)),
                )
            )

    drifts.sort(key=lambda d: (d.delta, -int(d.newly_failing), d.case_id))
    return drifts


def _compute_failure_mode_drifts(
    baseline_runs: list[EvaluationRun],
    candidate_run: EvaluationRun,
) -> list[FailureModeDrift]:
    """Track which FailureType counts increased or decreased versus rolling baseline."""
    n_base = len(baseline_runs)
    base_totals: dict[FailureType, int] = {}
    for run in baseline_runs:
        for item in run.metrics.ranked_failures:
            base_totals[item.failure_type] = base_totals.get(item.failure_type, 0) + item.count

    cand_counts: dict[FailureType, int] = {
        item.failure_type: item.count for item in candidate_run.metrics.ranked_failures
    }

    all_types = set(base_totals.keys()) | set(cand_counts.keys())
    items: list[FailureModeDrift] = []
    for f_type in all_types:
        avg_base = round(base_totals.get(f_type, 0) / n_base, 3) if n_base > 0 else 0.0
        cand_cnt = cand_counts.get(f_type, 0)
        items.append(
            FailureModeDrift(
                failure_type=f_type,
                baseline_avg_count=avg_base,
                candidate_count=cand_cnt,
                delta=round(cand_cnt - avg_base, 3),
            )
        )

    items.sort(key=lambda x: (-x.delta, -x.candidate_count, x.failure_type.value))
    return items


def _compute_drift_score(metric_drifts: list[MetricDrift]) -> float:
    """Compute a bounded 0-100 degradation drift score from unfavorable metric shifts.

    Weights:
      - success_rate drop: up to 35 pts (saturated at -25 pp)
      - pass^k drop: up to 25 pts (saturated at -25 pp)
      - flakiness_rate rise: up to 15 pts (saturated at +25 pp)
      - loop_rate rise: up to 10 pts (saturated at +20 pp)
      - tool_call_validity_rate drop: up to 10 pts (saturated at -20 pp)
      - avg_steps + avg_latency_ms relative bloat (>20% & z>=1.5): up to 5 pts
    """
    by_name = {m.name: m for m in metric_drifts}
    score = 0.0

    def _rate_penalty(metric_name: str, weight: float, scale: float) -> float:
        m = by_name.get(metric_name)
        if m is None or m.delta is None:
            return 0.0
        unfav = _is_unfavorable(m.delta, m.higher_is_better)
        return min(weight, (unfav / scale) * weight)

    score += _rate_penalty("success_rate", 35.0, 0.25)
    score += _rate_penalty("pass_pow_k", 25.0, 0.25)
    score += _rate_penalty("flakiness_rate", 15.0, 0.25)
    score += _rate_penalty("loop_rate", 10.0, 0.20)
    score += _rate_penalty("tool_call_validity_rate", 10.0, 0.20)

    for cont_name in ("avg_steps", "avg_latency_ms"):
        m = by_name.get(cont_name)
        if (
            m is not None
            and m.delta is not None
            and m.baseline_mean is not None
            and m.z_score is not None
            and m.delta > 0
            and abs(m.z_score) >= 1.5
        ):
            rel = m.delta / max(abs(m.baseline_mean), 1e-6)
            if rel > 0.20:
                score += min(2.5, (rel - 0.20) * 5.0)

    return round(min(100.0, max(0.0, score)), 2)


def analyze_reliability_drift(
    runs: list[EvaluationRun],
    *,
    window: int = 5,
    candidate_run_id: str | None = None,
    drift_threshold: float = 50.0,
    warning_threshold: float = 20.0,
    suite_filter: str | None = None,
    agent_filter: str | None = None,
) -> DriftReport:
    """Analyze longitudinal reliability drift across chronological EvaluationRuns."""
    if window < 1:
        raise ValueError("window must be at least 1.")

    ordered = sorted(runs, key=lambda r: r.started_at)
    history = [
        RunTrendPoint(
            run_id=r.run_id,
            started_at=r.started_at.isoformat(),
            suite_name=r.suite_name,
            agent_ref=r.agent_ref,
            repeats=r.metrics.repeats,
            success_rate=r.metrics.success_rate,
            pass_pow_k=r.metrics.pass_pow_k,
            flakiness_rate=r.metrics.flakiness_rate,
            avg_steps=r.metrics.avg_steps,
            avg_latency_ms=r.metrics.avg_latency_ms,
            loop_rate=r.metrics.loop_rate,
        )
        for r in ordered
    ]

    if len(ordered) < 2:
        return DriftReport(
            status=DriftStatus.INSUFFICIENT_DATA,
            drift_score=0.0,
            suite_filter=suite_filter,
            agent_filter=agent_filter,
            window_size=window,
            runs_analyzed=len(ordered),
            candidate_run_id=ordered[0].run_id if ordered else None,
            summary=(
                f"Need at least 2 evaluation runs to detect drift (found {len(ordered)})."
            ),
            history=history,
        )

    if candidate_run_id is not None:
        idx_matches = [i for i, r in enumerate(ordered) if r.run_id == candidate_run_id]
        if not idx_matches:
            raise ValueError(f"Candidate run '{candidate_run_id}' not found in provided runs.")
        cand_idx = idx_matches[-1]
        if cand_idx == 0:
            return DriftReport(
                status=DriftStatus.INSUFFICIENT_DATA,
                drift_score=0.0,
                suite_filter=suite_filter,
                agent_filter=agent_filter,
                window_size=window,
                runs_analyzed=1,
                candidate_run_id=candidate_run_id,
                summary="Candidate run is the earliest recorded run; no prior baseline exists.",
                history=history,
            )
        candidate_run = ordered[cand_idx]
        preceding = ordered[:cand_idx]
    else:
        candidate_run = ordered[-1]
        preceding = ordered[:-1]

    baseline_runs = preceding[-window:]
    metric_drifts = [
        _evaluate_rate_metric(
            name="success_rate",
            label="Success Rate",
            baseline_runs=baseline_runs,
            candidate_run=candidate_run,
            extractor=lambda r: r.metrics.success_rate,
            counts_extractor=lambda r: (r.metrics.passed_cases, r.metrics.total_cases),
            higher_is_better=True,
        ),
        _evaluate_rate_metric(
            name="pass_pow_k",
            label="pass^k",
            baseline_runs=baseline_runs,
            candidate_run=candidate_run,
            extractor=lambda r: r.metrics.pass_pow_k,
            counts_extractor=lambda r: (
                round(r.metrics.pass_pow_k * max(r.metrics.unique_cases, 1)),
                max(r.metrics.unique_cases, len({c.case_id for c in r.case_results})),
            ),
            higher_is_better=True,
        ),
        _evaluate_rate_metric(
            name="flakiness_rate",
            label="Flakiness Rate",
            baseline_runs=baseline_runs,
            candidate_run=candidate_run,
            extractor=lambda r: r.metrics.flakiness_rate,
            counts_extractor=lambda r: (
                r.metrics.flaky_cases_count,
                max(r.metrics.unique_cases, len({c.case_id for c in r.case_results})),
            ),
            higher_is_better=False,
        ),
        _evaluate_rate_metric(
            name="tool_call_validity_rate",
            label="Tool Call Validity",
            baseline_runs=baseline_runs,
            candidate_run=candidate_run,
            extractor=lambda r: r.metrics.tool_call_validity_rate,
            counts_extractor=lambda r: (
                sum(c.valid_tool_calls_count for c in r.case_results),
                sum(c.tool_calls_count for c in r.case_results),
            ),
            higher_is_better=True,
        ),
        _evaluate_rate_metric(
            name="loop_rate",
            label="Loop Rate",
            baseline_runs=baseline_runs,
            candidate_run=candidate_run,
            extractor=lambda r: r.metrics.loop_rate,
            counts_extractor=lambda r: (
                round(r.metrics.loop_rate * r.metrics.total_cases),
                r.metrics.total_cases,
            ),
            higher_is_better=False,
        ),
        _evaluate_continuous_metric(
            name="avg_steps",
            label="Avg Steps",
            unit="steps",
            baseline_runs=baseline_runs,
            candidate_run=candidate_run,
            extractor=lambda r: r.metrics.avg_steps,
            higher_is_better=False,
        ),
        _evaluate_continuous_metric(
            name="avg_latency_ms",
            label="Avg Latency",
            unit="ms",
            baseline_runs=baseline_runs,
            candidate_run=candidate_run,
            extractor=lambda r: r.metrics.avg_latency_ms,
            higher_is_better=False,
        ),
    ]

    drift_score = _compute_drift_score(metric_drifts)
    core_critical = any(
        m.status == DriftStatus.DRIFT_DETECTED
        and m.name in {"success_rate", "pass_pow_k", "tool_call_validity_rate", "loop_rate"}
        for m in metric_drifts
    )
    any_warning = any(m.status in (DriftStatus.WARNING, DriftStatus.DRIFT_DETECTED) for m in metric_drifts)

    if drift_score >= drift_threshold or core_critical:
        overall_status = DriftStatus.DRIFT_DETECTED
    elif drift_score >= warning_threshold or any_warning:
        overall_status = DriftStatus.WARNING
    else:
        overall_status = DriftStatus.STABLE

    alerts = [
        f"[{m.status.value.upper()}] {m.label}: {m.reason}"
        for m in metric_drifts
        if m.status != DriftStatus.STABLE
    ]

    case_drifts = _compute_case_drifts(baseline_runs, candidate_run)
    failure_mode_drifts = _compute_failure_mode_drifts(baseline_runs, candidate_run)

    summary = (
        f"Drift Status: {overall_status.value.upper()} | "
        f"Drift Score: {drift_score:.1f}/100 | "
        f"Baseline runs={len(baseline_runs)} -> Candidate={candidate_run.run_id}"
    )

    return DriftReport(
        status=overall_status,
        drift_score=drift_score,
        suite_filter=suite_filter,
        agent_filter=agent_filter,
        window_size=window,
        runs_analyzed=len(baseline_runs) + 1,
        baseline_run_ids=[r.run_id for r in baseline_runs],
        candidate_run_id=candidate_run.run_id,
        summary=summary,
        metric_drifts=metric_drifts,
        case_drifts=case_drifts,
        failure_mode_drifts=failure_mode_drifts,
        history=history[-(window + 1) :] if candidate_run_id is None else history,
        alerts=alerts,
    )


def detect_drift_from_storage(
    *,
    data_dir: Path | str | None = None,
    store: SQLiteRunStorage | None = None,
    suite_name: str | None = None,
    agent_ref: str | None = None,
    window: int = 5,
    candidate_run_id: str | None = None,
    drift_threshold: float = 50.0,
) -> DriftReport:
    """Load matching historical runs from SQLite and run drift detection."""
    if store is None:
        from agentprobe.storage.sqlite_store import SQLiteRunStorage

        config = AgentProbeConfig(data_dir=Path(data_dir)) if data_dir else AgentProbeConfig()
        store = SQLiteRunStorage(config=config)

    raw_rows = store.list_runs(limit=200)
    filtered_ids = [
        row["run_id"]
        for row in raw_rows
        if (suite_name is None or row["suite_name"] == suite_name)
        and (agent_ref is None or row["agent_ref"] == agent_ref)
    ]
    loaded_runs: list[EvaluationRun] = []
    for run_id in filtered_ids:
        run_obj = store.get_run(run_id)
        if run_obj is not None:
            loaded_runs.append(run_obj)

    return analyze_reliability_drift(
        loaded_runs,
        window=window,
        candidate_run_id=candidate_run_id,
        drift_threshold=drift_threshold,
        suite_filter=suite_name,
        agent_filter=agent_ref,
    )


def format_drift_report(report: DriftReport) -> str:
    """Render a clear terminal report for reliability drift detection."""
    lines = [
        report.summary,
        f"  Filters : suite={report.suite_filter or 'all'} | agent={report.agent_filter or 'all'}",
    ]
    if report.status == DriftStatus.INSUFFICIENT_DATA:
        lines.append(f"  Note    : {report.summary}")
        return "\n".join(lines)

    lines.append("")
    lines.append("Metric Drift Analysis:")
    lines.append(
        f"  {'Metric':<20} {'Base Mean':>12} {'Candidate':>12} {'Delta':>11} {'p-val':>9}  Status"
    )
    lines.append(
        f"  {'-' * 20} {'-' * 12} {'-' * 12} {'-' * 11} {'-' * 9}  {'-' * 14}"
    )

    for m in report.metric_drifts:
        if m.baseline_mean is None or m.candidate_value is None:
            continue
        if m.unit == "%":
            base_str = f"{m.baseline_mean * 100:.1f}%"
            cand_str = f"{m.candidate_value * 100:.1f}%"
            delta_str = f"{(m.delta or 0.0) * 100:+.1f} pp"
        else:
            base_str = f"{m.baseline_mean:.2f}"
            cand_str = f"{m.candidate_value:.2f}"
            delta_str = f"{(m.delta or 0.0):+.2f}"
        p_str = f"{m.p_value:.4f}" if m.p_value is not None else "N/A"
        lines.append(
            f"  {m.label:<20} {base_str:>12} {cand_str:>12} {delta_str:>11} {p_str:>9}  {m.status.value}"
        )

    if report.alerts:
        lines.append("")
        lines.append("Alerts:")
        for alert in report.alerts:
            lines.append(f"  - {alert}")

    if report.case_drifts:
        lines.append("")
        lines.append("Drifting Cases:")
        for c in report.case_drifts[:10]:
            tags: list[str] = []
            if c.newly_failing:
                tags.append("newly_failing")
            if c.became_flaky:
                tags.append("became_flaky")
            tag_str = f" [{', '.join(tags)}]" if tags else ""
            lines.append(
                f"  - {c.case_id}: {c.baseline_pass_rate * 100:.0f}% -> "
                f"{c.candidate_pass_rate * 100:.0f}% ({c.delta * 100:+.1f} pp){tag_str}"
            )

    increasing_failures = [f for f in report.failure_mode_drifts if f.delta > 0]
    if increasing_failures:
        lines.append("")
        lines.append("Rising Failure Modes:")
        for f in increasing_failures:
            lines.append(
                f"  - {f.failure_type.value}: base_avg={f.baseline_avg_count:.2f} -> "
                f"candidate={f.candidate_count} ({f.delta:+.2f})"
            )

    return "\n".join(lines)
