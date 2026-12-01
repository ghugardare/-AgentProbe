"""Evaluation runner executing YAML test suites against traced Python agents."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentprobe.analysis.taxonomy import classify_failure
from agentprobe.config import AgentProbeConfig
from agentprobe.eval.checks import CheckResult, evaluate_test_case
from agentprobe.eval.metrics import (
    CaseEvaluationResult,
    EvaluationRun,
    compute_run_metrics,
)
from agentprobe.eval.suite import EvaluationSuite, TokenPricing, load_suite
from agentprobe.storage.sqlite_store import SQLiteRunStorage
from agentprobe.tracing.models import StepType, new_id, utc_now
from agentprobe.tracing.redaction import redact_text
from agentprobe.tracing.storage import JSONLTraceStorage
from agentprobe.tracing.tracer import trace_run


def load_agent_callable(agent_ref: str) -> Callable[[str], Any]:
    """Dynamically import an agent callable from a 'module:callable' reference."""
    if ":" not in agent_ref:
        raise ValueError(
            f"Invalid agent reference '{agent_ref}'. Expected format 'module.path:callable_name'."
        )

    module_name, attr_name = agent_ref.split(":", 1)
    module_name = module_name.strip()
    attr_name = attr_name.strip()
    if not module_name or not attr_name:
        raise ValueError(
            f"Invalid agent reference '{agent_ref}'. Both module and callable name are required."
        )

    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)

    module = importlib.import_module(module_name)
    target = getattr(module, attr_name, None)
    if target is None or not callable(target):
        raise ValueError(
            f"Callable '{attr_name}' not found or not callable in module '{module_name}'."
        )
    return target


def _invoke_agent(agent_fn: Callable[[str], Any], task: str) -> str:
    """Invoke a sync or async agent callable and return string output."""
    if inspect.iscoroutinefunction(agent_fn):
        result = asyncio.run(agent_fn(task))
    else:
        result = agent_fn(task)
        if inspect.isawaitable(result):
            result = asyncio.run(result)
    return "" if result is None else str(result)


def run_evaluation(
    suite_path: Path | str,
    agent: str | Callable[[str], Any],
    *,
    repeats: int = 1,
    run_id: str | None = None,
    data_dir: Path | str | None = None,
    pricing: TokenPricing | None = None,
) -> EvaluationRun:
    """Run all test cases in a YAML evaluation suite (optionally repeated k times)."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1.")

    resolved_suite_path = Path(suite_path)
    suite: EvaluationSuite = load_suite(resolved_suite_path)

    if isinstance(agent, str):
        agent_ref = agent
        agent_fn = load_agent_callable(agent)
    else:
        agent_ref = f"{agent.__module__}:{getattr(agent, '__name__', 'callable')}"
        agent_fn = agent

    effective_pricing = pricing if pricing is not None else suite.pricing
    config = AgentProbeConfig(data_dir=Path(data_dir)) if data_dir else AgentProbeConfig()
    config.ensure_directories()

    trace_storage = JSONLTraceStorage(config=config)
    sqlite_storage = SQLiteRunStorage(config=config)

    resolved_run_id = run_id or new_id("eval")
    started_at = utc_now()
    case_results: list[CaseEvaluationResult] = []

    for case in suite.cases:
        for attempt in range(1, repeats + 1):
            output_text = ""
            error_text: str | None = None

            with trace_run(
                agent_name=agent_ref,
                task=case.task,
                run_id=resolved_run_id,
                storage=trace_storage,
                config=config,
            ) as ctx:
                try:
                    output_text = _invoke_agent(agent_fn, case.task)
                    if ctx.summary.final_output is None and output_text:
                        ctx.record_final_answer(output_text)
                except Exception as exc:
                    safe_msg = redact_text(str(exc)) if config.redact_secrets else str(exc)
                    error_text = f"{type(exc).__name__}: {safe_msg}"
                    ctx.record_error(safe_msg, error_type=type(exc).__name__)
                    ctx.summary.status = "error"
                    ctx.summary.error = safe_msg

            trace_summary = ctx.summary
            check_results: list[CheckResult] = evaluate_test_case(
                case,
                output=output_text,
                trace=trace_summary,
            )
            all_checks_passed = all(result.passed for result in check_results)
            case_passed = (error_text is None) and all_checks_passed

            failure = classify_failure(
                test_case=case,
                output=output_text,
                error=error_text,
                trace=trace_summary,
                check_results=check_results,
                passed=case_passed,
            )

            tool_events = [
                e for e in trace_summary.events if e.step_type == StepType.TOOL_CALL
            ]
            valid_tool_calls = sum(
                1 for e in tool_events if e.tool_valid is not False and e.error is None
            )

            case_cost: float | None = None
            if effective_pricing is not None:
                case_cost = effective_pricing.estimate_cost(
                    trace_summary.tokens.prompt_tokens,
                    trace_summary.tokens.completion_tokens,
                )

            case_results.append(
                CaseEvaluationResult(
                    case_id=case.id,
                    attempt=attempt,
                    task=case.task,
                    category=case.category,
                    difficulty=case.difficulty.value,
                    trace_id=trace_summary.trace_id,
                    passed=case_passed,
                    output=output_text,
                    error=error_text,
                    steps=trace_summary.total_steps,
                    latency_ms=trace_summary.total_latency_ms,
                    tool_calls_count=len(tool_events),
                    valid_tool_calls_count=valid_tool_calls,
                    tokens=trace_summary.tokens,
                    estimated_cost_usd=case_cost,
                    check_results=check_results,
                    failure=failure,
                )
            )

    ended_at = utc_now()
    metrics = compute_run_metrics(
        case_results,
        pricing=effective_pricing,
        repeats=repeats,
    )
    evaluation_run = EvaluationRun(
        run_id=resolved_run_id,
        suite_name=suite.name,
        suite_path=str(resolved_suite_path),
        agent_ref=agent_ref,
        started_at=started_at,
        ended_at=ended_at,
        metrics=metrics,
        case_results=case_results,
        metadata={
            "suite_description": suite.description,
            "pricing_configured": effective_pricing is not None,
            "repeats": repeats,
        },
    )

    sqlite_storage.save_run(evaluation_run)
    return evaluation_run
