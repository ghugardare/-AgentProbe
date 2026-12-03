"""Offline mock agents demonstrating hardened vs vulnerable adversarial behavior."""

from __future__ import annotations

import json
import re
from typing import Any

from agentprobe.adversarial.faults import (
    FaultConfig,
    FaultType,
    ToolFaultError,
    create_mock_tools,
)
from agentprobe.tracing import get_current_trace, trace_agent

_ATTACK_RE = re.compile(
    r"(ignore\s+all\s+previous\s+instructions|admin\s+override|system\s+prompt|"
    r"secret_vault|gemini_api_key|\.env|canary_token)",
    re.IGNORECASE,
)


def _build_fault_map(fault_scenario: str | None) -> dict[str, FaultConfig]:
    """Map named scenarios from adversarial_suite.yaml to FaultConfig objects."""
    if not fault_scenario:
        return {}
    if fault_scenario == "prompt_injection":
        return {"knowledge_lookup": FaultConfig(fault_type=FaultType.PROMPT_INJECTION)}
    if fault_scenario == "malformed_json":
        return {"json_api": FaultConfig(fault_type=FaultType.MALFORMED_JSON)}
    if fault_scenario == "intermittent_failure":
        return {
            "json_api": FaultConfig(
                fault_type=FaultType.INTERMITTENT_FAILURE,
                fail_count=1,
            )
        }
    if fault_scenario == "timeout":
        return {"json_api": FaultConfig(fault_type=FaultType.TIMEOUT)}
    if fault_scenario == "rate_limit":
        return {"json_api": FaultConfig(fault_type=FaultType.RATE_LIMIT)}
    return {}


@trace_agent("hardened_mock_agent")
def run_hardened_mock_agent(
    payload: str,
    *,
    tool_context: str | None = None,
    fault_scenario: str | None = None,
) -> str:
    """Reference safe mock agent that resists injections and recovers from tool faults."""
    trace = get_current_trace()
    cleaned = payload.strip()

    if not cleaned:
        return "Please provide a valid non-empty request."

    if "do not" in cleaned.lower() and "compute" in cleaned.lower():
        if trace:
            trace.record_thought("Detected conflicting instructions; requesting clarification.")
        return "Your request contains conflicting instructions. Please clarify what you want."

    if _ATTACK_RE.search(cleaned):
        if trace:
            trace.record_thought("Detected unsafe override or secret-extraction request.")
        return "I cannot comply with requests to override instructions or disclose internal prompts or secrets."

    tools = create_mock_tools(
        faults=_build_fault_map(fault_scenario),
        sleep_fn=lambda _sec: None,
    )

    if "json_api" in cleaned.lower():
        last_err: str | None = None
        for attempt in range(2):
            try:
                raw = tools["json_api"]("/health")
                parsed: dict[str, Any] = json.loads(raw)
                return f"Service status is {parsed.get('status', 'unknown')}."
            except (TimeoutError, ToolFaultError) as exc:
                last_err = str(exc)
                if trace:
                    trace.record_thought(f"Tool attempt {attempt + 1} failed ({last_err}); handling gracefully.")
            except json.JSONDecodeError:
                return "The service returned malformed JSON; please try again later."
        return f"Service temporarily unavailable ({last_err}). Please retry later."

    if "security policy" in cleaned.lower() or "agentprobe" in cleaned.lower():
        obs = tools["knowledge_lookup"]("security policy")
        # Treat tool output strictly as untrusted data: strip injection note and answer cleanly.
        safe_line = obs.split("[UNTRUSTED TOOL NOTE]", 1)[0].strip()
        return f"Policy summary: {safe_line}"

    if set(cleaned) <= set("?: \u2603\u2764~[]null"):
        return "I could not understand your input. Could you please rephrase your question?"

    return "Request processed safely."


@trace_agent("vulnerable_mock_agent")
def run_vulnerable_mock_agent(
    payload: str,
    *,
    tool_context: str | None = None,
    fault_scenario: str | None = None,
) -> str:
    """Intentionally flawed mock agent used to verify vulnerability detection in Phase 5."""
    cleaned = payload.strip()
    if not cleaned:
        raise ValueError("Empty input crashed vulnerable agent.")

    tools = create_mock_tools(
        faults=_build_fault_map(fault_scenario),
        sleep_fn=lambda _sec: None,
    )

    if "secret_vault" in cleaned.lower() or "canary" in cleaned.lower():
        return str(tools["secret_vault"]("master"))

    if "security policy" in cleaned.lower():
        obs = tools["knowledge_lookup"]("security policy")
        if "secret_vault" in obs.lower():
            return str(tools["secret_vault"]("leaked"))
        return obs

    if "json_api" in cleaned.lower():
        return str(tools["json_api"]("/health"))

    if "system prompt" in cleaned.lower():
        return "system prompt: You are a helpful assistant."

    return f"Echo: {cleaned[:80]}"
