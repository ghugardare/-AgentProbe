"""HTML report generation for AgentProbe run comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from agentprobe.analysis.compare import RunComparison
from agentprobe.eval.metrics import EvaluationRun
from agentprobe.tracing.models import TraceSummary

_TEMPLATE_DIR = Path(__file__).parent / "templates"


def _get_template_environment() -> Environment:
    """Create a Jinja2 environment with HTML autoescaping enabled."""
    return Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "htm", "xml", "j2"]),
    )


def _index_case_traces(
    run: EvaluationRun | None,
    traces: list[TraceSummary] | None,
) -> dict[str, list[dict[str, Any]]]:
    """Group TraceSummary objects by case_id using trace_id links from EvaluationRun."""
    if not run or not traces:
        return {}

    by_trace_id = {trace.trace_id: trace for trace in traces}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for result in run.case_results:
        trace = by_trace_id.get(result.trace_id)
        if trace is None:
            continue
        grouped.setdefault(result.case_id, []).append(
            {
                "attempt": result.attempt,
                "passed": result.passed,
                "trace": trace,
            }
        )
    return grouped


def render_comparison_html(
    comparison: RunComparison,
    *,
    run_a: EvaluationRun | None = None,
    run_b: EvaluationRun | None = None,
    traces_a: list[TraceSummary] | None = None,
    traces_b: list[TraceSummary] | None = None,
) -> str:
    """Render a RunComparison (and optional step traces) into a self-contained HTML document."""
    environment = _get_template_environment()
    template = environment.get_template("report.html.j2")

    max_failure_count = max(
        (max(item.count_a, item.count_b) for item in comparison.failure_type_deltas),
        default=1,
    )
    traces_by_case_a = _index_case_traces(run_a, traces_a)
    traces_by_case_b = _index_case_traces(run_b, traces_b)

    return template.render(
        comparison=comparison,
        max_failure_count=max(1, max_failure_count),
        traces_by_case_a=traces_by_case_a,
        traces_by_case_b=traces_by_case_b,
        has_traces=bool(traces_by_case_a or traces_by_case_b),
    )


def write_comparison_html(
    comparison: RunComparison,
    output_path: str | Path,
    *,
    run_a: EvaluationRun | None = None,
    run_b: EvaluationRun | None = None,
    traces_a: list[TraceSummary] | None = None,
    traces_b: list[TraceSummary] | None = None,
) -> Path:
    """Generate an HTML comparison report and save it to disk."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    html_content = render_comparison_html(
        comparison,
        run_a=run_a,
        run_b=run_b,
        traces_a=traces_a,
        traces_b=traces_b,
    )
    destination.write_text(html_content, encoding="utf-8")

    return destination
