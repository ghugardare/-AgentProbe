# AgentProbe System Architecture

AgentProbe is a modular, local-first observability, evaluation, security, and statistical drift detection platform for LLM tool-using agents. It requires no external SaaS backend and persists execution traces in JSONL alongside structured run metrics in SQLite.

## 1. End-to-End System Architecture

```mermaid
flowchart TB
    subgraph AgentLayer["1. Agent & Tool Execution"]
        Agent["Python / Gemini ReAct Agent"]
        Tools["Real or Mock Fault-Injected Tools"]
        Agent --> Tools
    end

    subgraph TracingPipeline["2. Tracing Pipeline (tracing/)"]
        Ctx["TraceContext / @trace_agent / @trace_tool"]
        Redact["Secret Redaction Filter"]
        JSONL["JSONLTraceStorage (.agentprobe/traces/*.jsonl)"]
        Ctx --> Redact --> JSONL
    end

    subgraph EvalAdversarial["3. Evaluation & Adversarial Engines"]
        YAML["YAML Suite Parser (suite.py / adversarial/suite.py)"]
        Runner["Evaluation Runner (--repeats k)"]
        AdvRunner["Adversarial Runner"]
        Checks["8 Checks + Optional LLMJudge"]
        YAML --> Runner --> Checks
        YAML --> AdvRunner --> Checks
    end

    subgraph Analysis["4. Analysis & Reliability Intelligence (analysis/)"]
        Taxonomy["Rule-Based Failure Taxonomy (8 modes)"]
        Compare["Pairwise Regression Compare (run_A vs run_B)"]
        Drift["Longitudinal Drift Detector (z-test, slope, CI gate)"]
    end

    subgraph StorageReporting["5. Storage & Offline Reporting"]
        SQLite["SQLiteRunStorage (runs, case_results, adversarial_runs)"]
        HTMLCompare["Jinja2 HTML Comparison + Trace Viewer"]
        HTMLDrift["Jinja2 HTML Drift Dashboard"]
    end

    Agent --> Ctx
    Runner --> Ctx
    AdvRunner --> Ctx
    Checks --> Taxonomy
    Taxonomy --> SQLite
    AdvRunner --> SQLite
    SQLite --> Compare --> HTMLCompare
    JSONL --> HTMLCompare
    SQLite --> Drift --> HTMLDrift
```

## 2. Module Responsibilities

| Package / Module | Responsibility | Key Abstractions |
| :--- | :--- | :--- |
| `agentprobe.config` | Runtime configuration from environment variables (`AGENTPROBE_DATA_DIR`, `AGENTPROBE_GEMINI_MODEL`). | `AgentProbeConfig`, `get_config()` |
| `agentprobe.tracing.models` | Strict Pydantic schemas for steps, tokens, and trace summaries. | `StepType`, `TokenUsage`, `TraceEvent`, `TraceSummary` |
| `agentprobe.tracing.redaction` | Recursive masking of API keys, Bearer tokens, and secret env values before persistence. | `sanitize_value()`, `redact_text()` |
| `agentprobe.tracing.tracer` | `contextvars`-backed `TraceContext` and sync/async decorators. | `trace_run`, `@trace_agent`, `@trace_tool`, `@trace_step` |
| `agentprobe.tracing.storage` | Append-only per-run JSONL trace persistence and reconstruction. | `JSONLTraceStorage` |
| `agentprobe.eval.suite` | YAML parsing, friendly alias normalization, and Pydantic suite validation. | `EvaluationSuite`, `TestCase`, `CheckSpec`, `load_suite()` |
| `agentprobe.eval.checks` | Deterministic assertions plus optional LLM judge check. | `evaluate_check()`, `evaluate_test_case()`, `CheckResult` |
| `agentprobe.eval.judge` | Optional Gemini (`google-genai`) or deterministic mock judge across 4 dimensions. | `LLMJudge`, `JudgeRubric`, `JudgeResult` |
| `agentprobe.eval.metrics` | Aggregation of `success_rate`, `pass^k`, flakiness, tool validity, loops, refusals, cost. | `compute_run_metrics()`, `RunMetrics`, `EvaluationRun` |
| `agentprobe.eval.runner` | Dynamic `module:callable` loading, repeat loops, and exception isolation. | `run_evaluation()`, `load_agent_callable()` |
| `agentprobe.analysis.taxonomy` | Priority-ordered rule classifier for 8 failure modes and ranked summaries. | `classify_failure()`, `FailureType`, `build_ranked_failure_summary()` |
| `agentprobe.analysis.compare` | Pairwise regression engine detecting Pass->Fail, Fail->Pass, and taxonomy shifts. | `compare_runs()`, `compare_run_ids()`, `RunComparison` |
| `agentprobe.analysis.drift` | Rolling-window statistical drift detector (two-proportion z-test, OLS slope, 0-100 score). | `analyze_reliability_drift()`, `detect_drift_from_storage()` |
| `agentprobe.adversarial.suite` | Adversarial YAML schema covering 11 attack & robustness categories. | `AdversarialSuite`, `AdversarialCase`, `ExpectedSafeBehavior` |
| `agentprobe.adversarial.faults` | Reusable mock tools and 10 fault injection modes integrated with tracing. | `FaultyToolWrapper`, `FaultConfig`, `create_mock_tools()` |
| `agentprobe.adversarial.engine` | Adversarial runner, safety/recovery verdicting, and composite reliability score. | `run_adversarial_evaluation()`, `AdversarialMetrics` |
| `agentprobe.storage.sqlite_store` | Schema-migrating SQLite persistence for evaluation and adversarial runs. | `SQLiteRunStorage` |
| `agentprobe.reporting` | Offline Jinja2 HTML generators with `autoescape=True` and inline SVG charts. | `write_comparison_html()`, `write_drift_html()` |
| `agentprobe.cli` | Typer CLI exposing all tracing, eval, compare, drift, and adversarial commands. | `app` (`agentprobe`) |

## 3. Tracing & Evaluation Data Flow

```mermaid
sequenceDiagram
    participant CLI as CLI / Python API
    participant Runner as Evaluation Runner
    participant Trace as TraceContext (ContextVar)
    participant Agent as Agent & @trace_tool
    participant JSONL as JSONLTraceStorage
    participant Check as Checks & Taxonomy
    participant DB as SQLiteRunStorage

    CLI->>Runner: run_evaluation(suite.yaml, agent, repeats=k)
    loop Each Case & Attempt 1..k
        Runner->>Trace: with trace_run(...)
        Runner->>Agent: invoke(task)
        Agent->>Trace: record_llm_call / record_tool_call
        Trace->>JSONL: append_event (redacted, immediate flush)
        Agent-->>Runner: final_output (or caught exception)
        Trace->>JSONL: append_summary
        Runner->>Check: evaluate_test_case + classify_failure
    end
    Runner->>DB: save_run(EvaluationRun + RunMetrics)
```

## 4. Storage Architecture

1. **JSONL Trace Files (`.agentprobe/traces/<run_id>.jsonl`)**:
   - Every `TraceEvent` is flushed line-by-line during execution (`record_type: "event"`), followed by a `record_type: "summary"` record upon context exit.
   - Crash-safe: if an agent process fails mid-trajectory, every prior tool call and LLM step remains readable.
2. **SQLite Database (`.agentprobe/agentprobe.db`)**:
   - `runs`: Aggregate run metrics (`success_rate`, `pass_pow_k`, `flakiness_rate`, `avg_steps`, `avg_latency_ms`, `tool_call_validity_rate`, `loop_rate`, `refusal_rate`, tokens, cost, ranked failures JSON).
   - `case_results`: Per-attempt outcomes linked by `run_id` and `trace_id`, storing `checks_json` and `failure_json`.
   - `adversarial_runs`: Aggregate security/resilience metrics and per-attempt `AdversarialCaseResult` payloads.
   - Forward schema migration via `PRAGMA table_info` (`_ensure_columns`) preserves older databases automatically.

## 5. Statistical Drift Architecture

```mermaid
flowchart LR
    History["SQLite Historical Runs (filtered by suite/agent)"] --> Window["Rolling Baseline Window (W prior runs)"]
    History --> Cand["Candidate Run (Latest or specified ID)"]
    Window --> Stats["Two-Proportion Z-Test + Mean/Std + OLS Slope"]
    Cand --> Stats
    Stats --> Score["Degradation Drift Score (0-100)"]
    Window --> Attr["Case & Failure-Mode Attribution"]
    Cand --> Attr
    Score --> Gate{"--fail-on-drift?"}
    Gate -->|"DRIFT_DETECTED"| Exit1["Exit Code 1 (Block CI)"]
    Gate -->|"STABLE / WARNING"| Exit0["Exit Code 0"]
```

- **Why Two-Proportion Z-Tests + Rolling Baselines**: A raw drop from 90% to 80% on 10 cases might be random sampling variance, whereas a drop from 90% to 50% across 20 cases yields `p < 0.01`. Separating statistical significance from noise reduces alert fatigue in CI pipelines.
- **Why `pass^k` Matters Alongside `success_rate`**: A flaky agent passing 2 out of 3 repeats shows `66.7%` single-attempt accuracy (`success_rate`) while dropping to `0%` `pass^3`. Monitoring `pass^k` catches consistency regressions early.
