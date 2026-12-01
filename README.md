# AgentProbe

**AgentProbe** is a Python library and CLI tool for tracing, evaluating, debugging, and regression-testing LLM tool-using agents. It records step-by-step execution traces, classifies failure modes, measures multi-run consistency (`pass^k`), and generates self-contained HTML comparison reports across agent versions.

## Features (Phases 1–4)

- **Execution Tracing (Phase 1)**: `@trace_agent`, `@trace_tool`, `@trace_step` decorators and `trace_run(...)` context manager writing append-only JSONL traces with automatic secret redaction.
- **YAML Evaluation Suites & Runner (Phase 2)**: Declarative YAML suites validated with Pydantic, SQLite run persistence, token/cost tracking, and 7 built-in checks (`exact_match`, `tolerance_match`, `regex`, `contains`, `tool_called`, `tool_not_called`, `max_steps`).
- **Failure Taxonomy & Reliability Metrics (Phase 3)**: Rule-based classification across 8 failure modes (`wrong_tool`, `invalid_tool_args`, `infinite_loop`, `gave_up_early`, `hallucinated_answer`, `ignored_instruction`, `prompt_injection_followed`, `timeout`), ranked failure tables, `--repeats N`, `pass^k`, and flakiness detection.
- **Regression Comparison & HTML Reporting (Phase 4)**: `agentprobe compare run_A run_B` with metric deltas, Pass→Fail / Fail→Pass transitions, failure breakdown chart, and an offline self-contained Jinja2 HTML report with an interactive expandable trace viewer.

## Architecture Overview

```mermaid
flowchart LR
    Agent["Python / Gemini Agent"] -->|"trace_run / @trace_tool"| Tracer["Tracing + Redaction"]
    Tracer -->|"JSONL per run"| Traces[".agentprobe/traces/*.jsonl"]
    Suite["YAML Suite"] --> Runner["Evaluation Runner"]
    Runner --> Checks["7 Evaluation Checks"]
    Checks --> Taxonomy["Failure Taxonomy"]
    Runner --> SQLite[".agentprobe/agentprobe.db"]
    SQLite --> Compare["compare_runs(run_A, run_B)"]
    Traces --> Report["Jinja2 HTML Report"]
    Compare --> Report
```

## Installation

Requires Python 3.11+.

```powershell
# Install core package and CLI
pip install -e .

# Install with Gemini demo support and dev tools (pytest, ruff)
pip install -e ".[all]"
```

## 60-Second Quickstart

1. Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (only needed when running the live Gemini demo agent).
2. Run an evaluation suite:

```powershell
agentprobe run examples/demo_agent/sample_suite.yaml --agent examples.demo_agent.agent:run_demo_agent --repeats 3
```

3. List recorded runs or inspect one run:

```powershell
agentprobe runs
agentprobe show-run <run_id>
agentprobe inspect-trace <run_id>
```

## Phase 4: Comparing Runs & Generating HTML Reports

Compare a baseline run (`run_A`) against a candidate run (`run_B`) in the terminal:

```powershell
agentprobe compare <run_A> <run_B>
```

Generate a self-contained offline HTML comparison report (including metric deltas, failure breakdown chart, regressions/improvements, and expandable step-by-step traces):

```powershell
agentprobe compare <run_A> <run_B> --html reports/comparison.html
```

Custom data directories are supported on all commands via `--data-dir`:

```powershell
agentprobe compare <run_A> <run_B> --data-dir .agentprobe --output reports/comparison.html
```

### Python API Example

```python
from agentprobe import compare_run_ids, write_comparison_html

comparison = compare_run_ids("run_a", "run_b")
print(comparison.verdict, comparison.summary)
write_comparison_html(comparison, "reports/comparison.html")
```

## Evaluation Results (Baseline vs. Improved — Pending Phase 6)

| Metric | Baseline | Improved |
| :--- | :--- | :--- |
| Success Rate | `{{SUCCESS_RATE}}` | `{{IMPROVED_SUCCESS_RATE}}` |
| pass^k | `{{PASS_POW_K}}` | `{{IMPROVED_PASS_POW_K}}` |
| Avg Steps | `{{AVG_STEPS}}` | `{{IMPROVED_AVG_STEPS}}` |
| Avg Latency (ms) | `{{AVG_LATENCY_MS}}` | `{{IMPROVED_AVG_LATENCY_MS}}` |

## Development Verification

```powershell
pytest -v
ruff check .
```
