# AgentProbe Evaluation & Drift Guide

This guide explains how to author YAML evaluation suites, run repeated evaluations (`pass^k`), compare versions, and enforce CI/CD reliability gates.

## 1. Writing a YAML Evaluation Suite

```yaml
suite_name: math_and_docs_suite
description: Evaluates tool selection, numeric accuracy, and step efficiency.

pricing:
  input_per_1m_tokens: 0.10
  output_per_1m_tokens: 0.40

cases:
  - id: calc_01
    task: "Compute (25 * 4) + sqrt(81)."
    expected_outcome: "109"
    category: math
    difficulty: easy
    checks:
      - type: exact_match
        value: "109"
      - type: tool_called
        tool: calculator
      - type: tool_not_called
        tool: file_search
      - type: max_steps
        max_steps: 8
```

### Supported Check Types

| Check Type | Purpose | Key Parameters |
| :--- | :--- | :--- |
| `exact_match` | Exact string equality | `value`, `case_sensitive`, `strip_whitespace` |
| `tolerance_match` | Numeric equality within tolerance | `value`, `tolerance` (default `1e-6`) |
| `regex` | Regular expression match on output | `value` (pattern), `case_sensitive` |
| `contains` | One or all substrings present | `value` (`str` or `list[str]`), `case_sensitive` |
| `tool_called` | Verify required tool(s) invoked | `tool` / `tools`, `min_calls`, `require_valid` |
| `tool_not_called` | Ensure forbidden tool(s) not invoked | `tool` / `tools` |
| `max_steps` | Enforce trace step budget | `max_steps` (or `value`) |
| `llm_judge` | Optional Gemini/mock rubric grading | `rubric`, `threshold` (default `0.7`) |

## 2. Running Evaluations & `pass^k`

```powershell
# Single pass
agentprobe run examples/demo_agent/sample_suite.yaml --agent examples.demo_agent.agent:run_demo_agent

# Repeated evaluation (k = 3) for pass^k and flakiness detection
agentprobe run examples/demo_agent/sample_suite.yaml --agent examples.demo_agent.agent:run_demo_agent --repeats 3
```

- **Success Rate**: `passed_attempts / total_attempts` across all repeats.
- **`pass^k`**: Fraction of unique test cases where **all `k` attempts** succeeded.
- **Flakiness Rate**: Fraction of unique test cases (`k >= 2`) that both passed and failed across attempts.

## 3. Comparing Two Runs (Regression Analysis)

```powershell
agentprobe compare <run_A> <run_B> --html reports/comparison.html
```

- Highlights **Pass -> Fail** regressions, **Fail -> Pass** improvements, metric deltas, failure taxonomy shifts, and an expandable trace viewer in the offline HTML report.

## 4. Reliability Drift Detection & CI/CD Gate

Compare the latest candidate run against a rolling window (`--window`) of prior historical runs stored in SQLite:

```powershell
# Analyze drift across stored runs and export an offline HTML trend dashboard
agentprobe drift --suite demo_agent_sample_suite --window 5 --html reports/drift.html

# Enforce a CI release gate (exits with code 1 if DRIFT_DETECTED)
agentprobe drift --suite demo_agent_sample_suite --window 5 --threshold 50 --fail-on-drift
```

### Drift Status & Triggers
- **`DRIFT_DETECTED`**: Triggered when the composite `drift_score >= threshold` (default `50.0`) or when a core rate metric (`success_rate`, `pass_pow_k`, `tool_call_validity_rate`, `loop_rate`) shows a statistically significant degradation (`|delta| >= 5 pp` and two-proportion `p_value < 0.05`).
- **`WARNING`**: Triggered when `drift_score >= 20.0` or moderate unfavorable shifts appear.
- **`STABLE`**: All metrics remain within expected statistical variance.
