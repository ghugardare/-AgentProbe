"""Phase 1 tests for AgentProbe core tracing, redaction, JSONL storage, and demo tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentprobe.tracing import (
    REDACTED,
    JSONLTraceStorage,
    StepType,
    trace_agent,
    trace_run,
    trace_tool,
)
from examples.demo_agent.agent import DemoReActAgent, LLMResponse
from examples.demo_agent.tools import calculator, file_search, knowledge_lookup


def test_context_manager_and_tool_decorator_persist_jsonl(tmp_path: Path) -> None:
    storage = JSONLTraceStorage(traces_dir=tmp_path)

    @trace_tool("add_numbers")
    def add_numbers(a: int, b: int) -> int:
        return a + b

    with trace_run(
        agent_name="math_agent",
        task="Add 3 and 4",
        run_id="run_test_01",
        storage=storage,
    ) as ctx:
        ctx.record_thought("I should call add_numbers.")
        result = add_numbers(3, 4)
        ctx.record_llm_call(
            thought="Done computing.",
            prompt_tokens=10,
            completion_tokens=5,
            model="test-model",
        )
        ctx.record_final_answer(f"Result is {result}")

    traces = storage.load_traces("run_test_01")
    assert len(traces) == 1
    summary = traces[0]
    assert summary.status == "completed"
    assert summary.total_steps == 4
    assert summary.tool_calls_count == 1
    assert summary.tokens.total_tokens == 15
    assert summary.final_output == "Result is 7"
    assert [e.step_type for e in summary.events] == [
        StepType.THOUGHT,
        StepType.TOOL_CALL,
        StepType.LLM_CALL,
        StepType.FINAL_ANSWER,
    ]
    assert summary.events[1].tool_name == "add_numbers"
    assert summary.events[1].tool_input == {"a": 3, "b": 4}
    assert summary.events[1].tool_output == 7


def test_trace_agent_decorator_and_secret_redaction(tmp_path: Path) -> None:
    storage = JSONLTraceStorage(traces_dir=tmp_path)

    @trace_tool("fetch_profile")
    def fetch_profile(api_key: str, user: str) -> dict[str, str]:
        return {"user": user, "authorization": f"Bearer {api_key}"}

    @trace_agent("secret_test_agent", run_id="run_secret_01", storage=storage)
    def run_agent(task: str) -> str:
        fake_key = "AIzaSyDummyKeyValue1234567890ABCDEF"
        data = fetch_profile(api_key=fake_key, user="alice")
        return f"Fetched for {data['user']} using key {fake_key}"

    output = run_agent("Check user alice")
    assert "alice" in output

    raw_jsonl = storage.path_for_run("run_secret_01").read_text(encoding="utf-8")
    assert "AIzaSyDummyKeyValue1234567890ABCDEF" not in raw_jsonl
    assert REDACTED in raw_jsonl


def test_demo_tools_and_react_loop(tmp_path: Path) -> None:
    assert calculator("25 * 4 + sqrt(81)") == "109"
    assert "65" in file_search("meals")
    assert "pass^k" in knowledge_lookup("pass_k")

    turns = iter(
        [
            LLMResponse(
                text="Thought: Need to compute 12 * 12.\nAction: calculator\nAction Input: 12 * 12",
                prompt_tokens=20,
                completion_tokens=12,
                total_tokens=32,
            ),
            LLMResponse(
                text="Thought: I have the result.\nFinal Answer: 144",
                prompt_tokens=30,
                completion_tokens=8,
                total_tokens=38,
            ),
        ]
    )

    storage = JSONLTraceStorage(traces_dir=tmp_path)
    agent = DemoReActAgent(llm_fn=lambda _prompt: next(turns))
    with trace_run(agent_name="demo_react", task="What is 12*12?", run_id="run_demo_01", storage=storage):
        answer = agent.run("What is 12*12?")

    assert answer == "144"
    loaded = storage.load_traces("run_demo_01")
    assert len(loaded) == 1
    assert loaded[0].tool_calls_count == 1
    assert loaded[0].tokens.total_tokens == 70


def test_tool_exception_is_recorded_and_reraised(tmp_path: Path) -> None:
    storage = JSONLTraceStorage(traces_dir=tmp_path)

    with (
        pytest.raises(ValueError, match="Division by zero"),
        trace_run(
            agent_name="err_agent",
            task="divide by zero",
            run_id="run_err_01",
            storage=storage,
        ),
    ):
        calculator("10 / 0")

    loaded = storage.load_traces("run_err_01")
    assert len(loaded) == 1
    assert loaded[0].status == "error"
    assert loaded[0].error_count >= 1
