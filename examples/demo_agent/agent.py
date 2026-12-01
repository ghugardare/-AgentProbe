
"""Simple hand-written ReAct demo agent traced with AgentProbe."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agentprobe.config import get_config
from agentprobe.tracing import get_current_trace, trace_agent
from examples.demo_agent.prompts import BASELINE_SYSTEM_PROMPT
from examples.demo_agent.tools import DEMO_TOOLS

_THOUGHT_RE = re.compile(r"Thought:\s*(.+?)(?=\n(?:Action|Final Answer):|\Z)", re.DOTALL)
_ACTION_RE = re.compile(r"Action:\s*([A-Za-z0-9_]+)")
_ACTION_INPUT_RE = re.compile(r"Action Input:\s*(.+)", re.DOTALL)
_FINAL_ANSWER_RE = re.compile(r"Final Answer:\s*(.+)", re.DOTALL)


@dataclass
class LLMResponse:
    """Normalized LLM output containing response text and token counts."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


def _call_gemini(prompt: str, model: str) -> LLMResponse:
    """Invoke Gemini API with retries for temporary API failures."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Set GEMINI_API_KEY or pass a custom llm_fn to DemoReActAgent."
        )

    try:
        from google import genai
        from google.genai import errors
    except ImportError as exc:
        raise RuntimeError(
            "google-genai package is not installed. Install with: pip install 'agentprobe[gemini]'"
        ) from exc

    client = genai.Client(api_key=api_key)

    max_attempts = 3
    retryable_status_codes = {429, 500, 502, 503, 504}

    for attempt in range(max_attempts):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
            )
            break
        except errors.APIError as exc:
            if exc.code not in retryable_status_codes or attempt == max_attempts - 1:
                raise

            delay = 2 ** (attempt + 1)
            print(
                f"Gemini API returned {exc.code}. "
                f"Retrying in {delay} seconds "
                f"(attempt {attempt + 2}/{max_attempts})..."
            )
            time.sleep(delay)

    text = response.text or ""

    usage = getattr(response, "usage_metadata", None)
    prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    total_tokens = int(
        getattr(usage, "total_token_count", prompt_tokens + completion_tokens) or 0
    )

    return LLMResponse(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def _parse_react_step(text: str) -> dict[str, str | None]:
    """Parse Thought, Action/Action Input, or Final Answer from an LLM turn."""
    thought_match = _THOUGHT_RE.search(text)
    thought = thought_match.group(1).strip() if thought_match else None

    final_match = _FINAL_ANSWER_RE.search(text)
    if final_match:
        return {
            "thought": thought,
            "final_answer": final_match.group(1).strip(),
            "action": None,
            "action_input": None,
        }

    action_match = _ACTION_RE.search(text)
    action_input_match = _ACTION_INPUT_RE.search(text)
    if action_match:
        raw_input = action_input_match.group(1).strip() if action_input_match else ""
        cleaned_input = raw_input.strip().strip('"').strip("'")
        return {
            "thought": thought,
            "final_answer": None,
            "action": action_match.group(1).strip(),
            "action_input": cleaned_input,
        }

    return {
        "thought": thought,
        "final_answer": text.strip() or None,
        "action": None,
        "action_input": None,
    }


class DemoReActAgent:
    """Minimal hand-written ReAct loop with AgentProbe tracing."""

    def __init__(
        self,
        *,
        system_prompt: str = BASELINE_SYSTEM_PROMPT,
        model: str | None = None,
        max_steps: int = 8,
        tools: dict[str, Callable[..., Any]] | None = None,
        llm_fn: Callable[[str], LLMResponse] | None = None,
    ) -> None:
        config = get_config()
        self.system_prompt = system_prompt
        self.model = model or config.default_gemini_model
        self.max_steps = max_steps
        self.tools = tools if tools is not None else DEMO_TOOLS
        self.llm_fn = llm_fn or (lambda prompt: _call_gemini(prompt, self.model))

    def run(self, task: str) -> str:
        """Execute the ReAct loop for a user task and return the final answer."""
        trace = get_current_trace()
        scratchpad: list[str] = [f"{self.system_prompt}\n\nTask: {task}"]

        for step in range(self.max_steps):
            prompt = "\n".join(scratchpad)
            llm_start = time.perf_counter()
            llm_resp = self.llm_fn(prompt)
            llm_ms = (time.perf_counter() - llm_start) * 1000.0

            parsed = _parse_react_step(llm_resp.text)
            if trace is not None:
                trace.record_llm_call(
                    thought=parsed["thought"] or llm_resp.text,
                    latency_ms=llm_ms,
                    prompt_tokens=llm_resp.prompt_tokens,
                    completion_tokens=llm_resp.completion_tokens,
                    total_tokens=llm_resp.total_tokens,
                    model=self.model,
                    metadata={"react_iteration": step},
                )

            if parsed["final_answer"] is not None:
                answer = parsed["final_answer"]
                if trace is not None:
                    trace.record_final_answer(answer)
                return answer

            action_name = parsed["action"]
            action_input = parsed["action_input"] or ""
            tool_fn = self.tools.get(action_name or "")

            if tool_fn is None:
                observation = f"Error: Unknown tool '{action_name}'. Available tools: {', '.join(self.tools)}."
                if trace is not None:
                    trace.record_tool_call(
                        tool_name=str(action_name),
                        tool_input={"input": action_input},
                        tool_output=None,
                        tool_valid=False,
                        error=observation,
                        error_type="UnknownToolError",
                    )
            else:
                try:
                    observation = str(tool_fn(action_input))
                except Exception as exc:
                    observation = f"Tool error ({type(exc).__name__}): {exc}"

            scratchpad.append(llm_resp.text)
            scratchpad.append(f"Observation: {observation}")

        timeout_msg = f"Stopped after reaching max_steps={self.max_steps} without a final answer."
        if trace is not None:
            trace.record_error(timeout_msg, error_type="MaxStepsExceeded")
        return timeout_msg


@trace_agent("demo_react_agent")
def run_demo_agent(task: str, *, model: str | None = None, max_steps: int = 8) -> str:
    """Convenience entrypoint compatible with AgentProbe's evaluation runner."""
    agent = DemoReActAgent(model=model, max_steps=max_steps)
    return agent.run(task)
