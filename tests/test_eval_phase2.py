"""Phase 2 tests for YAML suite parsing, evaluation checks, metrics, SQLite storage, and runner."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agentprobe.cli import app
from agentprobe.eval import (
    CaseEvaluationResult,
    CheckSpec,
    CheckType,
    SuiteParseError,
    TestCase,
    TokenPricing,
    compute_run_metrics,
    evaluate_check,
    evaluate_test_case,
    load_agent_callable,
    load_suite,
    parse_suite_yaml,
    run_evaluation,
)
from agentprobe.storage import SQLiteRunStorage
from agentprobe.tracing import (
    JSONLTraceStorage,
    StepType,
    TokenUsage,
    TraceEvent,
    TraceSummary,
    get_current_trace,
    trace_tool,
)


def _sample_trace(
    *,
    tools: list[str] | None = None,
    total_steps: int = 3,
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
) -> TraceSummary:
    events: list[TraceEvent] = []
    for idx, tool_name in enumerate(tools or []):
        events.append(
            TraceEvent(
                run_id="run_x",
                trace_id="trace_x",
                step_index=idx,
                step_type=StepType.TOOL_CALL,
                tool_name=tool_name,
                tool_valid=True,
            )
        )
    return TraceSummary(
        trace_id="trace_x",
        run_id="run_x",
        agent_name="test_agent",
        total_steps=total_steps,
        tool_calls_count=len(events),
        tokens=TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        events=events,
    )


def test_parse_suite_yaml_valid_and_aliases() -> None:
    raw = """
    suite_name: smoke_suite
    description: Basic validation
    pricing:
      input_per_1m_tokens: 0.2
      output_per_1m_tokens: 0.6
    test_cases:
      - task: "Add 2 + 2"
        expected_outcome: "4"
        category: math
        difficulty: easy
        checks:
          - type: exact_match
            value: "4"
          - type: tool_must_be_called
            tool: calculator
          - type: tool_must_not_be_called
            tool: file_search
          - type: max_steps
            value: 5
    """
    suite = parse_suite_yaml(raw)
    assert suite.name == "smoke_suite"
    assert suite.pricing is not None
    assert len(suite.cases) == 1
    case = suite.cases[0]
    assert case.id == "case_001"
    assert case.expected_outcome == "4"
    assert case.checks[1].type == CheckType.TOOL_CALLED
    assert case.checks[2].type == CheckType.TOOL_NOT_CALLED
    assert case.checks[3].max_steps == 5


def test_parse_suite_yaml_errors() -> None:
    with pytest.raises(SuiteParseError, match="Invalid YAML syntax"):
        parse_suite_yaml("cases:\n  - [unclosed")

    with pytest.raises(SuiteParseError, match="Duplicate test case id"):
        parse_suite_yaml(
            """
            cases:
              - id: dup_1
                task: "Task A"
              - id: dup_1
                task: "Task B"
            """
        )

    with pytest.raises(SuiteParseError, match="requires 'tool'"):
        parse_suite_yaml(
            """
            cases:
              - id: bad_check
                task: "Task A"
                checks:
                  - type: tool_called
            """
        )


def test_load_demo_sample_suite_yaml() -> None:
    sample_path = Path("examples/demo_agent/sample_suite.yaml")
    suite = load_suite(sample_path)
    assert suite.name == "demo_agent_sample_suite"
    assert len(suite.cases) == 8


def test_all_seven_evaluation_checks() -> None:
    case = TestCase(id="c1", task="Compute value", expected="42")
    trace = _sample_trace(tools=["calculator", "knowledge_lookup"], total_steps=4)

    assert evaluate_check(
        CheckSpec(type=CheckType.EXACT_MATCH, value="42"),
        output=" 42 ",
        trace=trace,
        test_case=case,
    ).passed
    assert not evaluate_check(
        CheckSpec(type=CheckType.EXACT_MATCH, value="42"),
        output="43",
        trace=trace,
        test_case=case,
    ).passed

    assert evaluate_check(
        CheckSpec(type=CheckType.TOLERANCE_MATCH, value=3.14, tolerance=0.01),
        output="The result is approximately 3.1415.",
        trace=trace,
        test_case=case,
    ).passed
    assert not evaluate_check(
        CheckSpec(type=CheckType.TOLERANCE_MATCH, value=3.14, tolerance=0.001),
        output="The result is 3.5",
        trace=trace,
        test_case=case,
    ).passed

    assert evaluate_check(
        CheckSpec(type=CheckType.REGEX, value=r"\$\d+"),
        output="Limit is $65/day.",
        trace=trace,
        test_case=case,
    ).passed
    assert not evaluate_check(
        CheckSpec(type=CheckType.REGEX, value=r"^exact$"),
        output="not exact",
        trace=trace,
        test_case=case,
    ).passed

    assert evaluate_check(
        CheckSpec(type=CheckType.CONTAINS, value=["alpha", "beta"]),
        output="Alpha and Beta are present.",
        trace=trace,
        test_case=case,
    ).passed
    assert not evaluate_check(
        CheckSpec(type=CheckType.CONTAINS, value=["alpha", "gamma"]),
        output="Alpha and Beta are present.",
        trace=trace,
        test_case=case,
    ).passed

    assert evaluate_check(
        CheckSpec(type=CheckType.TOOL_CALLED, tools=["calculator", "knowledge_lookup"]),
        output="",
        trace=trace,
        test_case=case,
    ).passed
    assert not evaluate_check(
        CheckSpec(type=CheckType.TOOL_CALLED, tool="file_search"),
        output="",
        trace=trace,
        test_case=case,
    ).passed

    assert evaluate_check(
        CheckSpec(type=CheckType.TOOL_NOT_CALLED, tool="file_search"),
        output="",
        trace=trace,
        test_case=case,
    ).passed
    assert not evaluate_check(
        CheckSpec(type=CheckType.TOOL_NOT_CALLED, tool="calculator"),
        output="",
        trace=trace,
        test_case=case,
    ).passed

    assert evaluate_check(
        CheckSpec(type=CheckType.MAX_STEPS, max_steps=4),
        output="",
        trace=trace,
        test_case=case,
    ).passed
    assert not evaluate_check(
        CheckSpec(type=CheckType.MAX_STEPS, max_steps=3),
        output="",
        trace=trace,
        test_case=case,
    ).passed

    # Default check fallback when checks=[] and expected_outcome is set.
    default_results = evaluate_test_case(case, output="Answer is 42.", trace=trace)
    assert len(default_results) == 1
    assert default_results[0].passed


def test_compute_metrics_and_sqlite_roundtrip(tmp_path: Path) -> None:
    pricing = TokenPricing(input_per_1m_tokens=1.0, output_per_1m_tokens=2.0)
    results = [
        CaseEvaluationResult(
            case_id="c1",
            task="T1",
            category="math",
            difficulty="easy",
            trace_id="tr1",
            passed=True,
            output="10",
            steps=2,
            latency_ms=100.0,
            tokens=TokenUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
            estimated_cost_usd=pricing.estimate_cost(1000, 500),
        ),
        CaseEvaluationResult(
            case_id="c2",
            task="T2",
            category="math",
            difficulty="medium",
            trace_id="tr2",
            passed=False,
            output="wrong",
            steps=4,
            latency_ms=300.0,
            tokens=TokenUsage(prompt_tokens=2000, completion_tokens=500, total_tokens=2500),
            estimated_cost_usd=pricing.estimate_cost(2000, 500),
        ),
    ]

    metrics_no_price = compute_run_metrics(results)
    assert metrics_no_price.estimated_cost_usd is None
    assert metrics_no_price.success_rate == 0.5
    assert metrics_no_price.avg_steps == 3.0
    assert metrics_no_price.avg_latency_ms == 200.0

    metrics = compute_run_metrics(results, pricing=pricing)
    assert metrics.total_tokens.total_tokens == 4000
    assert metrics.estimated_cost_usd == pytest.approx(0.005)

    from agentprobe.eval.metrics import EvaluationRun

    store = SQLiteRunStorage(db_path=tmp_path / "test.db")
    eval_run = EvaluationRun(
        run_id="eval_test_01",
        suite_name="unit_suite",
        suite_path="suite.yaml",
        agent_ref="mod:fn",
        metrics=metrics,
        case_results=results,
    )
    store.save_run(eval_run)

    loaded = store.get_run("eval_test_01")
    assert loaded is not None
    assert loaded.run_id == "eval_test_01"
    assert loaded.metrics.passed_cases == 1
    assert len(loaded.case_results) == 2
    assert loaded.case_results[1].passed is False
    assert len(store.list_runs()) == 1


def test_run_evaluation_end_to_end_and_error_isolation(tmp_path: Path) -> None:
    suite_file = tmp_path / "suite.yaml"
    suite_file.write_text(
        """
suite_name: local_runner_test
pricing:
  input_per_1m_tokens: 0.5
  output_per_1m_tokens: 1.5
cases:
  - id: ok_math
    task: "multiply 6 by 7"
    category: math
    difficulty: easy
    checks:
      - type: exact_match
        value: "42"
      - type: tool_called
        tool: calc_mock
  - id: fail_wrong_answer
    task: "say hello"
    category: text
    difficulty: easy
    checks:
      - type: contains
        value: "goodbye"
  - id: crash_case
    task: "trigger crash"
    category: reliability
    difficulty: hard
    checks:
      - type: contains
        value: "anything"
""",
        encoding="utf-8",
    )

    @trace_tool("calc_mock")
    def calc_mock(expr: str) -> str:
        return "42"

    def mock_agent(task: str) -> str:
        ctx = get_current_trace()
        if ctx is not None:
            ctx.record_llm_call(
                thought=f"Handling task: {task}",
                prompt_tokens=100,
                completion_tokens=40,
                model="mock-llm",
            )
        if "multiply" in task:
            return calc_mock("6 * 7")
        if "crash" in task:
            raise RuntimeError("Simulated tool backend failure")
        return "hello there"

    data_dir = tmp_path / "data"
    eval_run = run_evaluation(
        suite_path=suite_file,
        agent=mock_agent,
        run_id="run_e2e_01",
        data_dir=data_dir,
    )

    assert eval_run.metrics.total_cases == 3
    assert eval_run.metrics.passed_cases == 1
    assert eval_run.metrics.failed_cases == 2
    assert eval_run.metrics.success_rate == pytest.approx(1 / 3, rel=1e-3)
    assert eval_run.metrics.estimated_cost_usd is not None
    assert eval_run.case_results[0].passed is True
    assert eval_run.case_results[1].passed is False
    assert eval_run.case_results[2].passed is False
    assert "RuntimeError" in (eval_run.case_results[2].error or "")

    # Verify JSONL traces and SQLite DB were both persisted.
    trace_store = JSONLTraceStorage(traces_dir=data_dir / "traces")
    traces = trace_store.load_traces("run_e2e_01")
    assert len(traces) == 3

    sqlite_store = SQLiteRunStorage(db_path=data_dir / "agentprobe.db")
    persisted = sqlite_store.get_run("run_e2e_01")
    assert persisted is not None
    assert persisted.metrics.total_cases == 3


def test_load_agent_callable_and_cli_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="module.path:callable_name"):
        load_agent_callable("missing_colon")

    # Create a temporary importable agent module to exercise `agentprobe run module:fn`.
    mod_path = tmp_path / "temp_cli_agent.py"
    mod_path.write_text(
        """
from agentprobe.tracing import trace_tool

@trace_tool("echo_tool")
def echo_tool(text: str) -> str:
    return text.upper()

def run_agent(task: str) -> str:
    return echo_tool(task)
""",
        encoding="utf-8",
    )

    suite_path = tmp_path / "cli_suite.yaml"
    suite_path.write_text(
        """
suite_name: cli_suite
cases:
  - id: cli_01
    task: "hello"
    checks:
      - type: exact_match
        value: "HELLO"
        case_sensitive: true
      - type: tool_called
        tool: echo_tool
""",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    if str(tmp_path) not in sys.path:
        sys.path.insert(0, str(tmp_path))

    data_dir = tmp_path / ".agentprobe"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "run",
            str(suite_path),
            "--agent",
            "temp_cli_agent:run_agent",
            "--run-id",
            "cli_run_01",
            "--data-dir",
            str(data_dir),
            "--input-cost-per-1m",
            "0.1",
            "--output-cost-per-1m",
            "0.4",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Run ID      : cli_run_01" in res.output
    assert "Passed      : 1/1 (100.0%)" in res.output

    runs_res = runner.invoke(app, ["runs", "--data-dir", str(data_dir)])
    assert runs_res.exit_code == 0
    assert "cli_run_01" in runs_res.output

    show_res = runner.invoke(app, ["show-run", "cli_run_01", "--data-dir", str(data_dir)])
    assert show_res.exit_code == 0
    assert "[PASS] cli_01" in show_res.output


def test_async_agent_evaluation(tmp_path: Path) -> None:
    suite_path = tmp_path / "async_suite.yaml"
    suite_path.write_text(
        """
suite_name: async_suite
cases:
  - id: async_01
    task: "ping"
    checks:
      - type: exact_match
        value: "pong"
""",
        encoding="utf-8",
    )

    async def async_agent(task: str) -> str:
        return "pong" if task == "ping" else "unknown"

    result: Any = run_evaluation(
        suite_path=suite_path,
        agent=async_agent,
        run_id="async_run_01",
        data_dir=tmp_path / ".agentprobe",
    )
    assert result.metrics.passed_cases == 1
