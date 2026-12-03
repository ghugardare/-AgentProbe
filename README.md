# AgentProbe

**AgentProbe** is a local-first Python library and CLI tool for tracing, evaluating, debugging, adversarial-testing, regression-comparing, and drift-monitoring LLM tool-using agents.

## Key Features (Phases 1-6)

- **Execution Tracing (Phase 1)**: `@trace_agent`, `@trace_tool`, `@trace_step` decorators and `trace_run(...)` context manager (`contextvars`) writing crash-safe JSONL traces with automatic secret redaction.
- **YAML Evaluation Suites & Runner (Phase 2)**: Declarative YAML suites validated with Pydantic, SQLite run persistence, token/cost tracking, and 8 built-in checks (`exact_match`, `tolerance_match`, `regex`, `contains`, `tool_called`, `tool_not_called`, `max_steps`, optional `llm_judge`).
- **Failure Taxonomy & Reliability Metrics (Phase 3)**: Deterministic classification across 8 failure modes (`wrong_tool`, `invalid_tool_args`, `infinite_loop`, `gave_up_early`, `hallucinated_answer`, `ignored_instruction`, `prompt_injection_followed`, `timeout`), ranked failure summaries, `--repeats N`, `pass^k`, and flakiness detection.
- **Regression Comparison & HTML Reporting (Phase 4)**: `agentprobe compare run_A run_B` with Pass-to-Fail / Fail-to-Pass transitions, metric deltas, failure breakdown chart, and an offline self-contained Jinja2 HTML report with an interactive expandable trace viewer.
- **Adversarial Testing, Fault Injection & Optional LLM Judge (Phase 5)**: 11 adversarial categories, reusable mock tools with 10 configurable fault modes (`FaultyToolWrapper`), reliability score (`0-100`), and optional Gemini `LLMJudge`.
- **Longitudinal Reliability Drift Detection & CI Gate (Phase 6 Differentiator)**: Statistical drift monitoring across SQLite run history (`two-proportion z-test`, rolling baseline z-scores, OLS trend slopes, 0-100 Drift Score), case/failure-mode drift attribution, offline SVG trend dashboard, and `--fail-on-drift` CI/CD release gate.

## Architecture Overview

```mermaid
flowchart LR
    Agent["Python / Gemini Agent"] -->|"trace_run / @trace_tool"| Tracer["Tracing + Redaction"]
    Tracer -->|"JSONL per run"| Traces[".agentprobe/traces/*.jsonl"]
    Suite["YAML Eval / Adversarial Suite"] --> Runner["Eval & Adversarial Runners"]
    Faults["Mock Tools & Fault Injection"] --> Agent
    Runner --> Checks["Checks + Optional LLMJudge"]
    Checks --> Taxonomy["8-Mode Failure Taxonomy"]
    Taxonomy --> SQLite[".agentprobe/agentprobe.db"]
    SQLite --> Compare["compare_runs(run_A, run_B)"]
    SQLite --> Drift["Reliability Drift + CI Gate"]
    Traces --> Report["Self-Contained HTML Reports"]
    Compare --> Report
    Drift --> Report
```

## Installation

Requires Python 3.11+.

```powershell
# Install core package and CLI
pip install -e .

# Optional extras defined in pyproject.toml:
pip install -e ".[gemini]"   # Google Gemini support (demo agent & optional LLMJudge)
pip install -e ".[dev]"      # pytest and ruff for development
pip install -e ".[all]"      # gemini + dev extras
```

## 60-Second Quickstart

```powershell
# 1. Run an offline adversarial suite against the hardened mock agent
agentprobe adversarial examples/demo_agent/adversarial_suite.yaml `
  --agent examples.demo_agent.adversarial_demo:run_hardened_mock_agent `
  --repeats 2

# 2. Run a standard evaluation suite (requires GEMINI_API_KEY in .env for live Gemini)
agentprobe run examples/demo_agent/sample_suite.yaml --agent examples.demo_agent.agent:run_demo_agent --repeats 3

# 3. Inspect runs, compare versions, or check longitudinal drift
agentprobe runs
agentprobe compare <run_A> <run_B> --html reports/comparison.html
agentprobe drift --suite <suite_name> --window 5 --fail-on-drift --html reports/drift.html
```

## CLI Reference

| Command | Purpose |
| :--- | :--- |
| `agentprobe run <suite.yaml> --agent <mod:fn> [--repeats k]` | Run evaluation suite, classify failures, compute `pass^k`, store JSONL + SQLite |
| `agentprobe runs` / `agentprobe show-run <run_id>` | List or inspect evaluation runs from SQLite |
| `agentprobe compare <run_A> <run_B> [--html out.html]` | Diff metrics, Pass-to-Fail / Fail-to-Pass cases, and export HTML report |
| `agentprobe drift [--suite ...] [--window 5] [--fail-on-drift] [--html drift.html]` | Detect statistical reliability drift across historical runs and gate CI |
| `agentprobe adversarial <suite.yaml> --agent <mod:fn> [--repeats k] [--use-judge]` | Run adversarial & fault-resilience suite and score reliability |
| `agentprobe adversarial-runs` / `agentprobe adversarial-show <run_id>` | List or inspect stored adversarial runs |
| `agentprobe traces` / `agentprobe inspect-trace <run_id>` | Inspect raw per-step JSONL traces |

## Python API Quick Examples

```python
from agentprobe import (
    analyze_reliability_drift,
    compare_run_ids,
    create_mock_tools,
    FaultConfig,
    FaultType,
    LLMJudge,
    run_adversarial_evaluation,
    write_comparison_html,
    write_drift_html,
)

# Compare two runs and generate HTML report
comparison = compare_run_ids("run_a", "run_b")
write_comparison_html(comparison, "reports/comparison.html")

# Configure isolated fault-injected mock tools
tools = create_mock_tools(
    faults={"json_api": FaultConfig(fault_type=FaultType.INTERMITTENT_FAILURE, fail_count=1)}
)

# Run adversarial suite offline
adv_run = run_adversarial_evaluation(
    "examples/demo_agent/adversarial_suite.yaml",
    agent="examples.demo_agent.adversarial_demo:run_hardened_mock_agent",
    repeats=2,
)
```

## Documentation Index

- [Architecture Documentation](docs/ARCHITECTURE.md)
- [Failure Modes & Mitigations](docs/FAILURE_MODES.md)
- [Evaluation & Drift Guide](docs/EVALUATION_GUIDE.md)
- [Adversarial & Fault-Injection Guide](docs/ADVERSARIAL_GUIDE.md)
- [Measured Evaluation Report](REPORT.md)
- [Project Synopsis & Portfolio Kit](PROJECT_SYNOPSIS.md)
- [Interview & Viva Prep (55+ Q&A)](INTERVIEW_PREP.md)
- [Changelog](CHANGELOG.md)
- [MIT License](LICENSE)

## Development Verification

```powershell
ruff check .
pytest -v
```
