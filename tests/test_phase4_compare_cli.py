"""Phase 4 tests for run comparison, CLI integration, and trace-backed HTML reports."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentprobe.analysis.compare import (
    CaseTransitionType,
    RegressionVerdict,
    RunNotFoundError,
    compare_run_ids,
    compare_runs,
    format_comparison_report,
)
from agentprobe.cli import app
from agentprobe.eval import run_evaluation
from agentprobe.tracing import get_current_trace, trace_tool


def test_compare_runs_detects_regressions_improvements_and_verdict(tmp_path: Path) -> None:
    suite_path = tmp_path / "compare_suite.yaml"
    suite_path.write_text(
        """
suite_name: compare_test_suite
pricing:
  input_per_1m_tokens: 1.0
  output_per_1m_tokens: 2.0
cases:
  - id: case_regress
    task: "regress_task"
    category: math
    checks:
      - type: exact_match
        value: "42"
  - id: case_improve
    task: "improve_task"
    category: knowledge
    checks:
      - type: exact_match
        value: "ok"
  - id: case_stable
    task: "stable_task"
    category: general
    checks:
      - type: exact_match
        value: "yes"
""",
        encoding="utf-8",
    )

    @trace_tool("mock_calc")
    def mock_calc(val: str) -> str:
        return val

    def agent_v1(task: str) -> str:
        ctx = get_current_trace()
        if ctx is not None:
            ctx.record_llm_call(thought="v1 turn", prompt_tokens=100, completion_tokens=50)
        if "regress" in task:
            return mock_calc("42")
        if "improve" in task:
            return "wrong"
        return "yes"

    def agent_v2(task: str) -> str:
        ctx = get_current_trace()
        if ctx is not None:
            ctx.record_llm_call(thought="v2 turn", prompt_tokens=80, completion_tokens=40)
        if "regress" in task:
            return "99"
        if "improve" in task:
            return "ok"
        return "yes"

    data_dir = tmp_path / ".agentprobe"
    run_a = run_evaluation(suite_path, agent_v1, run_id="cmp_a", data_dir=data_dir)
    run_b = run_evaluation(suite_path, agent_v2, run_id="cmp_b", data_dir=data_dir)

    comp = compare_runs(run_a, run_b)
    assert comp.verdict == RegressionVerdict.MIXED
    assert [c.case_id for c in comp.pass_to_fail] == ["case_regress"]
    assert [c.case_id for c in comp.fail_to_pass] == ["case_improve"]
    assert [c.case_id for c in comp.unchanged_pass] == ["case_stable"]
    assert comp.all_cases[0].transition == CaseTransitionType.PASS_TO_FAIL

    loaded_comp = compare_run_ids("cmp_a", "cmp_b", data_dir=data_dir)
    assert loaded_comp.verdict == RegressionVerdict.MIXED

    text_report = format_comparison_report(loaded_comp)
    assert "Pass -> Fail Regressions (1)" in text_report
    assert "Fail -> Pass Improvements (1)" in text_report

    with pytest.raises(RunNotFoundError, match="missing_run"):
        compare_run_ids("cmp_a", "missing_run", data_dir=data_dir)


def test_cli_compare_generates_html_report_with_trace_viewer(tmp_path: Path) -> None:
    suite_path = tmp_path / "cli_cmp_suite.yaml"
    suite_path.write_text(
        """
suite_name: cli_cmp_suite
cases:
  - id: c_alpha
    task: "alpha"
    checks:
      - type: exact_match
        value: "ALPHA_OK"
      - type: tool_called
        tool: upper_tool
  - id: c_beta
    task: "beta"
    checks:
      - type: exact_match
        value: "BETA_OK"
""",
        encoding="utf-8",
    )

    @trace_tool("upper_tool")
    def upper_tool(text: str) -> str:
        return f"{text.upper()}_OK"

    def baseline_agent(task: str) -> str:
        if task == "alpha":
            return "WRONG"
        return "BETA_OK"

    def improved_agent(task: str) -> str:
        if task == "alpha":
            return upper_tool(task)
        return "BETA_OK"

    data_dir = tmp_path / ".agentprobe"
    run_evaluation(suite_path, baseline_agent, run_id="cli_base", data_dir=data_dir)
    run_evaluation(suite_path, improved_agent, run_id="cli_cand", data_dir=data_dir)

    html_out = tmp_path / "out" / "compare.html"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "compare",
            "cli_base",
            "cli_cand",
            "--data-dir",
            str(data_dir),
            "--html",
            str(html_out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "IMPROVED" in res.output
    assert "HTML report written to:" in res.output
    assert html_out.is_file()

    content = html_out.read_text(encoding="utf-8")
    assert "Failure Breakdown Chart" in content
    assert "Interactive Trace Viewer" in content
    assert "upper_tool" in content
    assert "trace-box" in content

    missing_res = runner.invoke(
        app,
        ["compare", "cli_base", "does_not_exist", "--data-dir", str(data_dir)],
    )
    assert missing_res.exit_code == 1
    assert "not found" in missing_res.output


def test_jinja_template_packaged_in_reporting() -> None:
    template_file = resources.files("agentprobe.reporting").joinpath("templates/report.html.j2")
    assert template_file.is_file()
