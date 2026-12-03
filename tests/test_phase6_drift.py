"""Tests for longitudinal reliability drift detection, CI gate, and HTML drift report."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from typer.testing import CliRunner

from agentprobe import (
    CaseConsistencySummary,
    CaseEvaluationResult,
    DriftStatus,
    EvaluationRun,
    FailureClassification,
    FailureType,
    RankedFailureItem,
    RunMetrics,
    SQLiteRunStorage,
    analyze_reliability_drift,
    detect_drift_from_storage,
    render_drift_html,
    run_evaluation,
    write_drift_html,
)
from agentprobe.cli import app


def _make_synthetic_run(
    run_id: str,
    *,
    offset_hours: int,
    passed_count: int,
    total_count: int = 20,
    pass_pow_k: float | None = None,
    flaky_count: int = 0,
    avg_steps: float = 3.0,
    avg_latency_ms: float = 120.0,
    loop_rate: float = 0.0,
    failure_type: FailureType | None = FailureType.WRONG_TOOL,
    suite_name: str = "drift_suite",
    agent_ref: str = "demo:agent",
) -> EvaluationRun:
    started = datetime(2026, 12, 1, 10, 0, tzinfo=UTC) + timedelta(hours=offset_hours)
    failed_count = total_count - passed_count
    success_rate = round(passed_count / total_count, 4)
    resolved_pass_k = pass_pow_k if pass_pow_k is not None else success_rate
    flakiness_rate = round(flaky_count / total_count, 4)

    case_results: list[CaseEvaluationResult] = []
    consistency: list[CaseConsistencySummary] = []
    for idx in range(total_count):
        case_id = f"case_{idx:02d}"
        is_pass = idx < passed_count
        failure = None
        if not is_pass and failure_type is not None:
            failure = FailureClassification(
                failure_type=failure_type,
                rule_id="synthetic",
                reason="Synthetic failure for drift test.",
            )
        case_results.append(
            CaseEvaluationResult(
                case_id=case_id,
                attempt=1,
                task=f"Task {case_id}",
                category="general",
                difficulty="medium",
                trace_id=f"tr_{run_id}_{idx}",
                passed=is_pass,
                steps=round(avg_steps),
                latency_ms=avg_latency_ms,
                tool_calls_count=1,
                valid_tool_calls_count=1 if is_pass else 0,
                failure=failure,
            )
        )
        consistency.append(
            CaseConsistencySummary(
                case_id=case_id,
                attempts=2,
                passed_attempts=2 if is_pass else (1 if idx < passed_count + flaky_count else 0),
                failed_attempts=0 if is_pass else (1 if idx < passed_count + flaky_count else 2),
                pass_rate=1.0 if is_pass else (0.5 if idx < passed_count + flaky_count else 0.0),
                pass_pow_k=is_pass,
                is_flaky=(not is_pass and idx < passed_count + flaky_count),
                failure_types=[failure_type] if (not is_pass and failure_type) else [],
            )
        )

    ranked_failures = []
    if failed_count > 0 and failure_type is not None:
        ranked_failures = [
            RankedFailureItem(
                rank=1,
                failure_type=failure_type,
                count=failed_count,
                share_of_failures=1.0,
                case_ids=[c.case_id for c in case_results if not c.passed],
                sample_reason="Synthetic failure",
            )
        ]

    metrics = RunMetrics(
        total_cases=total_count,
        unique_cases=total_count,
        repeats=2,
        passed_cases=passed_count,
        failed_cases=failed_count,
        success_rate=success_rate,
        pass_pow_k=resolved_pass_k,
        flaky_cases_count=flaky_count,
        flakiness_rate=flakiness_rate,
        avg_steps=avg_steps,
        avg_latency_ms=avg_latency_ms,
        tool_call_validity_rate=success_rate,
        loop_rate=loop_rate,
        case_consistency=consistency,
        ranked_failures=ranked_failures,
    )
    return EvaluationRun(
        run_id=run_id,
        suite_name=suite_name,
        suite_path="suite.yaml",
        agent_ref=agent_ref,
        started_at=started,
        ended_at=started + timedelta(seconds=5),
        metrics=metrics,
        case_results=case_results,
    )


def test_drift_insufficient_data_and_stable_runs() -> None:
    single = [_make_synthetic_run("r1", offset_hours=0, passed_count=18)]
    insufficient = analyze_reliability_drift(single)
    assert insufficient.status == DriftStatus.INSUFFICIENT_DATA
    assert insufficient.drift_score == 0.0

    stable_runs = [
        _make_synthetic_run("r1", offset_hours=0, passed_count=18, avg_steps=3.0, avg_latency_ms=110.0),
        _make_synthetic_run("r2", offset_hours=1, passed_count=18, avg_steps=3.1, avg_latency_ms=115.0),
        _make_synthetic_run("r3", offset_hours=2, passed_count=18, avg_steps=2.9, avg_latency_ms=108.0),
        _make_synthetic_run("r4", offset_hours=3, passed_count=18, avg_steps=3.0, avg_latency_ms=112.0),
    ]
    stable_report = analyze_reliability_drift(stable_runs, window=3)
    assert stable_report.status == DriftStatus.STABLE
    assert stable_report.drift_score == 0.0
    assert stable_report.alerts == []
    assert len(stable_report.history) == 4


def test_drift_detects_statistical_degradation_and_root_attribution() -> None:
    runs = [
        _make_synthetic_run("b1", offset_hours=0, passed_count=19, pass_pow_k=0.95, avg_steps=3.0),
        _make_synthetic_run("b2", offset_hours=1, passed_count=18, pass_pow_k=0.90, avg_steps=3.1),
        _make_synthetic_run("b3", offset_hours=2, passed_count=19, pass_pow_k=0.95, avg_steps=3.0),
        _make_synthetic_run(
            "cand_bad",
            offset_hours=3,
            passed_count=10,
            pass_pow_k=0.40,
            flaky_count=4,
            avg_steps=6.2,
            avg_latency_ms=260.0,
            loop_rate=0.20,
            failure_type=FailureType.INFINITE_LOOP,
        ),
    ]
    report = analyze_reliability_drift(runs, window=3)
    assert report.status == DriftStatus.DRIFT_DETECTED
    assert report.drift_score >= 50.0
    assert len(report.alerts) >= 2
    assert len(report.case_drifts) >= 5
    assert any(c.newly_failing for c in report.case_drifts)
    assert report.failure_mode_drifts[0].failure_type == FailureType.INFINITE_LOOP
    assert report.failure_mode_drifts[0].delta > 0

    sr_metric = next(m for m in report.metric_drifts if m.name == "success_rate")
    assert sr_metric.p_value is not None and sr_metric.p_value < 0.01
    assert sr_metric.trend_slope is not None and sr_metric.trend_slope < 0


def test_drift_html_report_escaping_and_svg(tmp_path: Path) -> None:
    runs = [
        _make_synthetic_run("h1", offset_hours=0, passed_count=18),
        _make_synthetic_run("h2", offset_hours=1, passed_count=12, flaky_count=3),
    ]
    report = analyze_reliability_drift(runs)
    report.summary = "<script>alert('xss')</script>"

    html = render_drift_html(report)
    assert "<!DOCTYPE html>" in html
    assert "<polyline" in html
    assert "<script>alert('xss')</script>" not in html
    assert "&lt;script&gt;" in html

    out_path = write_drift_html(report, tmp_path / "reports" / "drift.html")
    assert out_path.is_file()


def test_storage_and_cli_drift_gate(tmp_path: Path) -> None:
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(
        """
suite_name: ci_drift_suite
cases:
  - id: c1
    task: "t1"
    checks: [{type: exact_match, value: "ok"}]
  - id: c2
    task: "t2"
    checks: [{type: exact_match, value: "ok"}]
  - id: c3
    task: "t3"
    checks: [{type: exact_match, value: "ok"}]
  - id: c4
    task: "t4"
    checks: [{type: exact_match, value: "ok"}]
""",
        encoding="utf-8",
    )

    data_dir = tmp_path / ".agentprobe"
    # Two good baseline runs
    run_evaluation(suite_file, lambda _t: "ok", run_id="d_run_1", data_dir=data_dir)
    run_evaluation(suite_file, lambda _t: "ok", run_id="d_run_2", data_dir=data_dir)

    # Ensure deterministic chronological ordering when timestamps are close.
    store = SQLiteRunStorage(db_path=data_dir / "agentprobe.db")
    runner = CliRunner()
    html_ok = tmp_path / "drift_ok.html"
    res_ok = runner.invoke(
        app,
        [
            "drift",
            "--suite",
            "ci_drift_suite",
            "--data-dir",
            str(data_dir),
            "--fail-on-drift",
            "--html",
            str(html_ok),
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert "STABLE" in res_ok.output
    assert html_ok.is_file()

    # Add a degraded candidate run via SQLite with explicit later timestamp.
    bad_run = _make_synthetic_run("d_run_3", offset_hours=5, passed_count=4, total_count=20)
    bad_run.suite_name = "ci_drift_suite"
    store.save_run(bad_run)

    # Filter out the 4-case synthetic mismatch by checking direct storage on homogeneous runs:
    homogeneous_dir = tmp_path / "homog"
    homog_store = SQLiteRunStorage(db_path=homogeneous_dir / "agentprobe.db")
    for idx, passed in enumerate((19, 19, 18, 6)):
        r = _make_synthetic_run(
            f"hr_{idx}",
            offset_hours=idx,
            passed_count=passed,
            total_count=20,
            suite_name="homog_suite",
        )
        homog_store.save_run(r)

    drift_rep = detect_drift_from_storage(
        data_dir=homogeneous_dir,
        suite_name="homog_suite",
        window=3,
    )
    assert drift_rep.status == DriftStatus.DRIFT_DETECTED

    res_fail = runner.invoke(
        app,
        [
            "drift",
            "--suite",
            "homog_suite",
            "--data-dir",
            str(homogeneous_dir),
            "--fail-on-drift",
        ],
    )
    assert res_fail.exit_code == 1
    assert "DRIFT_DETECTED" in res_fail.output
