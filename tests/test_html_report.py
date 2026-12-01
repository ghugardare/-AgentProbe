
from pathlib import Path

from agentprobe.analysis.compare import (
    CaseComparison,
    CaseTransitionType,
    MetricDelta,
    RegressionVerdict,
    RunComparison,
)
from agentprobe.reporting.html_report import (
    render_comparison_html,
    write_comparison_html,
)


def make_comparison() -> RunComparison:
    """Create sample comparison data without calling any external API."""
    regression = CaseComparison(
        case_id="case_regression_01",
        task="Calculate the correct total",
        category="calculation",
        difficulty="easy",
        transition=CaseTransitionType.PASS_TO_FAIL,
        passed_a=True,
        passed_b=False,
        failure_reason_b="Incorrect calculation result",
    )

    improvement = CaseComparison(
        case_id="case_improvement_01",
        task="Find the correct policy",
        category="knowledge",
        difficulty="medium",
        transition=CaseTransitionType.FAIL_TO_PASS,
        passed_a=False,
        passed_b=True,
        failure_reason_a="Incorrect policy retrieved",
    )

    return RunComparison(
        run_a_id="run_baseline",
        run_b_id="run_candidate",
        suite_name_a="demo_suite",
        suite_name_b="demo_suite",
        agent_ref_a="demo_agent_v1",
        agent_ref_b="demo_agent_v2",
        verdict=RegressionVerdict.MIXED,
        summary="Sample comparison: one regression and one improvement.",
        metric_deltas=[
            MetricDelta(
                name="success_rate",
                label="Success Rate",
                unit="%",
                value_a=0.8,
                value_b=0.7,
                delta=-0.1,
                higher_is_better=True,
            )
        ],
        pass_to_fail=[regression],
        fail_to_pass=[improvement],
    )


def test_render_comparison_html_contains_report_content() -> None:
    html = render_comparison_html(make_comparison())

    assert "<!DOCTYPE html>" in html
    assert "AgentProbe" in html
    assert "mixed" in html
    assert "run_baseline" in html
    assert "run_candidate" in html
    assert "case_regression_01" in html
    assert "case_improvement_01" in html
    assert "Metric Comparison" in html


def test_render_comparison_html_escapes_untrusted_html() -> None:
    comparison = make_comparison()
    comparison.summary = "<script>alert('unsafe')</script>"

    html = render_comparison_html(comparison)

    assert "<script>alert('unsafe')</script>" not in html
    assert "&lt;script&gt;" in html


def test_render_empty_comparison() -> None:
    comparison = make_comparison()
    comparison.pass_to_fail = []
    comparison.fail_to_pass = []
    comparison.metric_deltas = []
    comparison.failure_type_deltas = []

    html = render_comparison_html(comparison)

    assert "No regressions detected." in html
    assert "No improvements detected." in html
    assert "No failure taxonomy data available." in html


def test_write_comparison_html_creates_file_and_parent_directories(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "reports" / "nested" / "comparison.html"

    result = write_comparison_html(make_comparison(), output_path)

    assert result == output_path
    assert output_path.is_file()

    saved_html = output_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in saved_html
    assert "AgentProbe" in saved_html
    assert "run_baseline" in saved_html


def test_write_comparison_html_returns_path(tmp_path: Path) -> None:
    output_path = tmp_path / "comparison.html"

    result = write_comparison_html(make_comparison(), output_path)

    assert isinstance(result, Path)
    assert result.exists()

