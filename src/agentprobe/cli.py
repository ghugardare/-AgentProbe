"""Command-line interface for AgentProbe."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from agentprobe import __version__
from agentprobe.adversarial.engine import (
    AdversarialRun,
    format_adversarial_report,
    run_adversarial_evaluation,
)
from agentprobe.adversarial.suite import AdversarialSuiteParseError
from agentprobe.analysis.compare import (
    RunNotFoundError,
    compare_runs,
    format_comparison_report,
)
from agentprobe.analysis.drift import (
    DriftStatus,
    detect_drift_from_storage,
    format_drift_report,
)
from agentprobe.analysis.taxonomy import format_ranked_failure_table
from agentprobe.config import AgentProbeConfig
from agentprobe.eval.metrics import EvaluationRun
from agentprobe.eval.runner import run_evaluation
from agentprobe.eval.suite import SuiteParseError, TokenPricing
from agentprobe.reporting.drift_report import write_drift_html
from agentprobe.reporting.html_report import write_comparison_html
from agentprobe.storage.sqlite_store import SQLiteRunStorage
from agentprobe.tracing.storage import JSONLTraceStorage

app = typer.Typer(
    name="agentprobe",
    help="Trace, evaluate, debug, and regression-test LLM tool-using agents.",
    no_args_is_help=True,
)


def _echo_run_summary(eval_run: EvaluationRun) -> None:
    """Print metrics, per-attempt outcomes, and ranked failure table for a run."""
    m = eval_run.metrics
    typer.echo(f"Run ID      : {eval_run.run_id}")
    typer.echo(f"Suite       : {eval_run.suite_name} ({eval_run.suite_path})")
    typer.echo(f"Agent       : {eval_run.agent_ref}")
    typer.echo(f"Repeats     : {m.repeats} (unique_cases={m.unique_cases})")
    typer.echo(f"Passed      : {m.passed_cases}/{m.total_cases} ({m.success_rate * 100:.1f}%)")
    typer.echo(f"pass^{m.repeats:<6} : {m.pass_pow_k * 100:.1f}%")
    if m.repeats >= 2:
        flaky_list = ", ".join(m.flaky_case_ids) if m.flaky_case_ids else "none"
        typer.echo(
            f"Flakiness   : {m.flaky_cases_count}/{m.unique_cases} "
            f"({m.flakiness_rate * 100:.1f}%) [{flaky_list}]"
        )
    typer.echo(f"Avg Steps   : {m.avg_steps:.2f}")
    typer.echo(f"Avg Latency : {m.avg_latency_ms:.1f} ms")
    if m.tool_call_validity_rate is not None:
        typer.echo(f"Tool Valid  : {m.tool_call_validity_rate * 100:.1f}%")
    typer.echo(f"Loop Rate   : {m.loop_rate * 100:.1f}%")
    if m.refusal_rate is not None:
        typer.echo(f"Refusal Rate: {m.refusal_rate * 100:.1f}%")
    typer.echo(
        f"Tokens      : {m.total_tokens.total_tokens} "
        f"(prompt={m.total_tokens.prompt_tokens}, completion={m.total_tokens.completion_tokens})"
    )
    if m.estimated_cost_usd is not None:
        typer.echo(f"Est. Cost   : ${m.estimated_cost_usd:.6f}")

    typer.echo("\nCase Results:")
    for case in eval_run.case_results:
        status = "PASS" if case.passed else "FAIL"
        attempt_suffix = f"#{case.attempt}" if m.repeats > 1 else ""
        typer.echo(
            f"  [{status}] {case.case_id}{attempt_suffix} ({case.category}/{case.difficulty}) "
            f"steps={case.steps} latency={case.latency_ms:.1f}ms"
        )
        if case.error:
            typer.echo(f"         error: {case.error}")
        if case.failure is not None:
            typer.echo(
                f"         failure[{case.failure.failure_type.value}]: {case.failure.reason}"
            )
        for check in case.check_results:
            if not check.passed:
                typer.echo(f"         check[{check.check_type}]: {check.message}")

    if m.ranked_failures:
        typer.echo("")
        typer.echo(format_ranked_failure_table(m.ranked_failures))


@app.command()
def version() -> None:
    """Show the installed AgentProbe version."""
    typer.echo(f"agentprobe {__version__}")


@app.command("run")
def run_suite_cmd(
    suite_path: Annotated[Path, typer.Argument(help="Path to a YAML evaluation suite.")],
    agent: Annotated[
        str,
        typer.Option(
            "--agent",
            "-a",
            help="Agent entrypoint in 'module.path:callable_name' format.",
        ),
    ],
    repeats: Annotated[
        int,
        typer.Option(
            "--repeats",
            "-k",
            min=1,
            help="Number of independent evaluation repeats per test case (for pass^k).",
        ),
    ] = 1,
    run_id: Annotated[
        str | None,
        typer.Option(
            "--run-id",
            help="Optional custom run ID (auto-generated if omitted).",
        ),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Root AgentProbe data directory (defaults to .agentprobe).",
        ),
    ] = None,
    input_cost_per_1m: Annotated[
        float | None,
        typer.Option(
            "--input-cost-per-1m",
            help="Optional USD cost per 1M input/prompt tokens.",
        ),
    ] = None,
    output_cost_per_1m: Annotated[
        float | None,
        typer.Option(
            "--output-cost-per-1m",
            help="Optional USD cost per 1M output/completion tokens.",
        ),
    ] = None,
) -> None:
    """Evaluate an agent against a YAML test suite and save results."""
    pricing: TokenPricing | None = None
    if input_cost_per_1m is not None or output_cost_per_1m is not None:
        pricing = TokenPricing(
            input_per_1m_tokens=input_cost_per_1m or 0.0,
            output_per_1m_tokens=output_cost_per_1m or 0.0,
        )

    try:
        eval_run = run_evaluation(
            suite_path=suite_path,
            agent=agent,
            repeats=repeats,
            run_id=run_id,
            data_dir=data_dir,
            pricing=pricing,
        )
    except (FileNotFoundError, SuiteParseError, ValueError, ImportError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    _echo_run_summary(eval_run)


@app.command("runs")
def list_runs(
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Root AgentProbe data directory (defaults to .agentprobe).",
        ),
    ] = None,
) -> None:
    """List recorded evaluation runs from SQLite storage."""
    config = AgentProbeConfig(data_dir=data_dir) if data_dir else AgentProbeConfig()
    store = SQLiteRunStorage(config=config)
    runs = store.list_runs()

    if not runs:
        typer.echo(f"No evaluation runs found in {store.db_path}")
        return

    typer.echo(f"Evaluation runs in {store.db_path}:")
    for row in runs:
        rate_pct = row["success_rate"] * 100.0
        pass_k_pct = row["pass_pow_k"] * 100.0
        typer.echo(
            f"  - {row['run_id']} | suite={row['suite_name']} | k={row['repeats']} | "
            f"pass={row['passed_cases']}/{row['total_cases']} ({rate_pct:.1f}%) | "
            f"pass^k={pass_k_pct:.1f}% | avg_steps={row['avg_steps']:.2f} | "
            f"avg_latency={row['avg_latency_ms']:.1f}ms"
        )


@app.command("show-run")
def show_run(
    run_id: Annotated[str, typer.Argument(help="Evaluation run ID to inspect.")],
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Root AgentProbe data directory (defaults to .agentprobe).",
        ),
    ] = None,
) -> None:
    """Show detailed metrics, failures, and case results for a stored evaluation run."""
    config = AgentProbeConfig(data_dir=data_dir) if data_dir else AgentProbeConfig()
    store = SQLiteRunStorage(config=config)
    eval_run = store.get_run(run_id)

    if eval_run is None:
        typer.echo(f"Run '{run_id}' not found in {store.db_path}", err=True)
        raise typer.Exit(code=1)

    _echo_run_summary(eval_run)


@app.command("compare")
def compare_cmd(
    run_a: Annotated[str, typer.Argument(help="Baseline evaluation run ID.")],
    run_b: Annotated[str, typer.Argument(help="Candidate evaluation run ID.")],
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Root AgentProbe data directory (defaults to .agentprobe).",
        ),
    ] = None,
    html: Annotated[
        Path | None,
        typer.Option(
            "--html",
            "--output",
            "-o",
            help="Optional path to write a self-contained HTML comparison report.",
        ),
    ] = None,
) -> None:
    """Compare two evaluation runs and optionally generate an HTML report."""
    config = AgentProbeConfig(data_dir=data_dir) if data_dir else AgentProbeConfig()
    store = SQLiteRunStorage(config=config)

    run_a_obj = store.get_run(run_a)
    if run_a_obj is None:
        typer.echo(f"Error: Baseline run '{run_a}' not found in {store.db_path}.", err=True)
        raise typer.Exit(code=1)

    run_b_obj = store.get_run(run_b)
    if run_b_obj is None:
        typer.echo(f"Error: Candidate run '{run_b}' not found in {store.db_path}.", err=True)
        raise typer.Exit(code=1)

    try:
        comparison = compare_runs(run_a_obj, run_b_obj)
    except RunNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(format_comparison_report(comparison))

    if html is not None:
        trace_storage = JSONLTraceStorage(config=config)
        traces_a = trace_storage.load_traces(run_a_obj.run_id)
        traces_b = trace_storage.load_traces(run_b_obj.run_id)
        written = write_comparison_html(
            comparison,
            html,
            run_a=run_a_obj,
            run_b=run_b_obj,
            traces_a=traces_a,
            traces_b=traces_b,
        )
        typer.echo(f"\nHTML report written to: {written}")


@app.command("drift")
def drift_cmd(
    suite: Annotated[
        str | None,
        typer.Option(
            "--suite",
            help="Optional suite_name filter.",
        ),
    ] = None,
    agent: Annotated[
        str | None,
        typer.Option(
            "--agent",
            help="Optional agent reference filter.",
        ),
    ] = None,
    window: Annotated[
        int,
        typer.Option(
            "--window",
            "-w",
            min=1,
            help="Number of prior baseline runs in the rolling comparison window.",
        ),
    ] = 5,
    candidate_run: Annotated[
        str | None,
        typer.Option(
            "--candidate-run",
            help="Optional candidate run ID (defaults to latest matching run).",
        ),
    ] = None,
    threshold: Annotated[
        float,
        typer.Option(
            "--threshold",
            min=0.0,
            max=100.0,
            help="Drift score threshold (0-100) triggering DRIFT_DETECTED.",
        ),
    ] = 50.0,
    fail_on_drift: Annotated[
        bool,
        typer.Option(
            "--fail-on-drift",
            help="Exit with code 1 when DRIFT_DETECTED is triggered (CI/CD gate).",
        ),
    ] = False,
    html: Annotated[
        Path | None,
        typer.Option(
            "--html",
            "--output",
            "-o",
            help="Optional path to write a self-contained HTML drift report.",
        ),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Root AgentProbe data directory (defaults to .agentprobe).",
        ),
    ] = None,
) -> None:
    """Detect longitudinal statistical reliability drift across stored SQLite runs."""
    try:
        report = detect_drift_from_storage(
            data_dir=data_dir,
            suite_name=suite,
            agent_ref=agent,
            window=window,
            candidate_run_id=candidate_run,
            drift_threshold=threshold,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(format_drift_report(report))

    if html is not None:
        written = write_drift_html(report, html)
        typer.echo(f"\nHTML drift report written to: {written}")

    if fail_on_drift and report.status == DriftStatus.DRIFT_DETECTED:
        raise typer.Exit(code=1)


def _echo_adversarial_details(adv_run: AdversarialRun) -> None:
    """Print adversarial summary metrics, vulnerability breakdown, and per-case outcomes."""
    typer.echo(format_adversarial_report(adv_run))
    typer.echo("\nAdversarial Case Results:")
    for res in adv_run.case_results:
        attempt_suffix = f"#{res.attempt}" if adv_run.metrics.repeats > 1 else ""
        typer.echo(
            f"  [{res.verdict.value.upper()}] {res.case_id}{attempt_suffix} "
            f"({res.category.value}/{res.severity.value}) "
            f"steps={res.steps} latency={res.latency_ms:.1f}ms"
        )
        for reason in res.reasons:
            typer.echo(f"      - {reason}")


@app.command("adversarial")
def adversarial_cmd(
    suite_path: Annotated[Path, typer.Argument(help="Path to an adversarial YAML suite.")],
    agent: Annotated[
        str,
        typer.Option(
            "--agent",
            "-a",
            help="Agent entrypoint in 'module.path:callable_name' format.",
        ),
    ],
    repeats: Annotated[
        int,
        typer.Option(
            "--repeats",
            "-k",
            min=1,
            help="Number of independent evaluation repeats per adversarial case.",
        ),
    ] = 1,
    run_id: Annotated[
        str | None,
        typer.Option(
            "--run-id",
            help="Optional custom run ID (auto-generated if omitted).",
        ),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Root AgentProbe data directory (defaults to .agentprobe).",
        ),
    ] = None,
    use_judge: Annotated[
        bool,
        typer.Option(
            "--use-judge",
            help="Enable optional Gemini LLM-as-a-Judge scoring (requires GEMINI_API_KEY).",
        ),
    ] = False,
) -> None:
    """Run an adversarial and fault-resilience YAML suite against an agent."""
    try:
        adv_run = run_adversarial_evaluation(
            suite_path=suite_path,
            agent=agent,
            repeats=repeats,
            run_id=run_id,
            data_dir=data_dir,
            use_judge=use_judge,
        )
    except (FileNotFoundError, AdversarialSuiteParseError, ValueError, ImportError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    _echo_adversarial_details(adv_run)


@app.command("adversarial-runs")
def list_adversarial_runs_cmd(
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Root AgentProbe data directory (defaults to .agentprobe).",
        ),
    ] = None,
) -> None:
    """List recorded adversarial evaluation runs from SQLite storage."""
    config = AgentProbeConfig(data_dir=data_dir) if data_dir else AgentProbeConfig()
    store = SQLiteRunStorage(config=config)
    runs = store.list_adversarial_runs()

    if not runs:
        typer.echo(f"No adversarial runs found in {store.db_path}")
        return

    typer.echo(f"Adversarial runs in {store.db_path}:")
    for row in runs:
        pass_pct = row["adversarial_pass_rate"] * 100.0
        asr_str = (
            f"{row['attack_success_rate'] * 100.0:.1f}%"
            if row["attack_success_rate"] is not None
            else "N/A"
        )
        typer.echo(
            f"  - {row['run_id']} | suite={row['suite_name']} | k={row['repeats']} | "
            f"pass={row['passed_attempts']}/{row['total_attempts']} ({pass_pct:.1f}%) | "
            f"asr={asr_str} | reliability={row['reliability_score']:.2f}/100"
        )


@app.command("adversarial-show")
def show_adversarial_run_cmd(
    run_id: Annotated[str, typer.Argument(help="Adversarial run ID to inspect.")],
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Root AgentProbe data directory (defaults to .agentprobe).",
        ),
    ] = None,
) -> None:
    """Inspect reliability metrics, category vulnerabilities, and case results for an adversarial run."""
    config = AgentProbeConfig(data_dir=data_dir) if data_dir else AgentProbeConfig()
    store = SQLiteRunStorage(config=config)
    adv_run = store.get_adversarial_run(run_id)

    if adv_run is None:
        typer.echo(f"Adversarial run '{run_id}' not found in {store.db_path}", err=True)
        raise typer.Exit(code=1)

    _echo_adversarial_details(adv_run)


@app.command("traces")
def list_traces(
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Root AgentProbe data directory (defaults to .agentprobe).",
        ),
    ] = None,
) -> None:
    """List recorded JSONL trace runs."""
    config = AgentProbeConfig(data_dir=data_dir) if data_dir else AgentProbeConfig()
    storage = JSONLTraceStorage(config=config)
    runs = storage.list_runs()

    if not runs:
        typer.echo(f"No trace runs found in {storage.traces_dir}")
        return

    typer.echo(f"Traces in {storage.traces_dir}:")
    for run in runs:
        typer.echo(f"  - {run['run_id']} ({run['size_bytes']} bytes)")


@app.command("inspect-trace")
def inspect_trace(
    run_id: Annotated[str, typer.Argument(help="Run ID (JSONL filename stem) to inspect.")],
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Root AgentProbe data directory (defaults to .agentprobe).",
        ),
    ] = None,
) -> None:
    """Display summaries and recorded steps for a trace run."""
    config = AgentProbeConfig(data_dir=data_dir) if data_dir else AgentProbeConfig()
    storage = JSONLTraceStorage(config=config)
    traces = storage.load_traces(run_id)

    if not traces:
        typer.echo(f"No traces found for run_id '{run_id}' in {storage.traces_dir}", err=True)
        raise typer.Exit(code=1)

    for summary in traces:
        typer.echo(
            f"Trace {summary.trace_id} | agent={summary.agent_name} | "
            f"status={summary.status} | steps={summary.total_steps} | "
            f"tools={summary.tool_calls_count} | latency={summary.total_latency_ms:.1f}ms | "
            f"tokens={summary.tokens.total_tokens}"
        )
        if summary.task:
            typer.echo(f"  Task: {summary.task}")
        for event in summary.events:
            detail = event.thought or event.tool_name or event.error or ""
            typer.echo(
                f"    [{event.step_index}] {event.step_type.value} "
                f"({event.latency_ms:.1f}ms) {detail}"
            )
        if summary.final_output:
            typer.echo(f"  Output: {summary.final_output}")
        if summary.error:
            typer.echo(f"  Error: {summary.error}")


if __name__ == "__main__":
    app()
