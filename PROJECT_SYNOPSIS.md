# AgentProbe - Project Synopsis & Portfolio Kit

## 1. Project Synopsis (Academic / Placement / Internship Submission)

### Title
**AgentProbe: Local-First Observability, Evaluation, Adversarial Security, and Statistical Drift Detection Platform for LLM Tool-Using Agents**

### Problem Statement
Tool-using LLM agents fail in subtle, multi-step ways that traditional single-turn unit tests miss: they pick the wrong tool, enter infinite retry loops, hallucinate ungrounded answers, follow prompt injections hidden inside tool outputs, or silently lose consistency across repeated runs. Existing cloud observability tools prioritize hosted production dashboards or single-turn RAG metrics, leaving developers without a lightweight, local-first, CI-ready harness to trace steps, diagnose failure root causes, stress-test tool faults, and detect longitudinal reliability drift.

### Objectives
1. Capture full agent reasoning steps, tool calls, latency, token usage, and errors in crash-safe JSONL traces while redacting API keys and credentials.
2. Validate agent correctness and tool constraints declaratively via YAML evaluation suites and repeated runs (`pass^k`).
3. Automatically classify failed runs into an 8-category failure taxonomy with supporting trace evidence.
4. Detect Pass-to-Fail regressions and export offline, self-contained HTML reports with expandable trace viewers.
5. Stress-test agents against 11 adversarial attack/input categories and 10 deterministic/seeded tool-fault modes.
6. Detect statistically significant reliability drift across historical SQLite runs and block degrading builds in CI.

### Methodology & Tech Stack
- **Language & Validation**: Python 3.11+, Pydantic v2 (`ConfigDict`, `StrEnum`, schema validation)
- **CLI & Templating**: Typer, Jinja2 (`autoescape=True`, inline CSS/JS/SVG)
- **Persistence**: Append-only JSONL traces + local SQLite (`sqlite3` with schema migration)
- **Statistics**: Pure-Python `math.erfc` two-proportion z-tests, rolling baseline z-scores, OLS trend slopes
- **Optional LLM Integration**: `google-genai` (Gemini API for demo ReAct agent and optional `LLMJudge`)
- **Quality**: Pytest, Ruff, GitHub Actions CI

### Limitations & Future Scope
- Rule-based taxonomy and adversarial checks rely on deterministic trace rules and regex markers unless `--use-judge` is enabled.
- Local SQLite storage is optimized for single-node CI and developer workflows; multi-team cloud aggregation is outside current scope.
- Future extensions include OpenTelemetry exporter compatibility and parallel async case execution.

---

## 2. Portfolio, GitHub & Resume Assets

### GitHub Repository Description (Short)
> Local-first Python framework and CLI to trace, evaluate (`pass^k`), classify failures, adversarial-test, and detect statistical reliability drift in LLM tool-using agents.

### Project Summary (2-Sentence Pitch)
**AgentProbe** is an end-to-end reliability engineering platform for LLM tool-using agents built in Python without heavy framework lock-in. It combines `contextvars`-based JSONL execution tracing, YAML evaluation suites with `pass^k` consistency metrics, an 8-mode failure taxonomy, adversarial fault injection, offline HTML reports, and statistical drift gating for CI/CD.

### Resume Description
Built **AgentProbe**, an open-source Python CLI and library for tracing, evaluating, adversarial-testing, and regression-gating LLM tool-using agents using Pydantic, Typer, SQLite, Jinja2, and statistical drift analysis (`pytest`, Ruff, GitHub Actions CI).

### ATS-Friendly Resume Bullet Points
- Engineered **AgentProbe**, a Python evaluation and observability CLI/library for tool-using LLM agents featuring `contextvars`-based JSONL tracing, automatic secret redaction, and schema-migrating SQLite persistence.
- Built a multi-run evaluation engine supporting 8 declarative YAML check types, repeated `pass^k` consistency & flakiness scoring, and an 8-category rule-based failure taxonomy with trace-level evidence attribution.
- Implemented an adversarial red-teaming and fault-injection framework covering 11 attack categories, 10 configurable tool faults (timeouts, 429/503 errors, malformed JSON, indirect injections), and an optional Gemini `LLMJudge`.
- Designed a statistical reliability drift detector (`two-proportion z-test`, rolling baseline z-scores, OLS slopes) and offline Jinja2 HTML dashboards with expandable trace viewers and a `--fail-on-drift` CI release gate.

### Internship Explanation (60 Seconds)
> "During my AI engineering work, I noticed that testing tool-using LLM agents is hard because they fail across multi-step trajectories—like looping on a tool, passing bad arguments, or breaking only 1 out of 3 runs. So I built **AgentProbe**, a lightweight Python library and CLI. You decorate your agent or tools, run a YAML test suite with `--repeats 3`, and AgentProbe records crash-safe JSONL traces with secret redaction, scores `pass^k` consistency, diagnoses failures into 8 categories, and simulates tool timeouts or prompt injections. On top of pairwise A/B comparisons and offline HTML reports, I added statistical reliability drift detection over SQLite history so CI pipelines can automatically block releases when an agent's reliability degrades beyond normal noise."

### Placement Explanation (Technical Deep-Dive Pitch)
> "AgentProbe addresses four production gaps in agent engineering: observability, consistency, adversarial resilience, and longitudinal drift. Rather than wrapping agents in a heavy framework, I used Python `contextvars` for zero-intrusiveness tracing, Pydantic v2 for strict suite validation, SQLite for zero-config longitudinal storage, and pure-Python statistical hypothesis testing (`math.erfc` two-proportion z-tests plus OLS slopes) to separate random LLM variance from true behavioral regressions."

### Technical Highlights & Unique Differentiators
1. **Zero-Framework Lock-In**: Works with any Python or Gemini callable via `@trace_agent`, `@trace_tool`, or `with trace_run(...)`.
2. **Statistical Drift Gate (`agentprobe drift --fail-on-drift`)**: Goes beyond single A/B diffs by catching gradual `pass^k` erosion, rising loop rates, and step bloat across run history.
3. **Crash-Safe + Secret-Safe Tracing**: Flushes JSONL events immediately per step while recursively redacting `AIza...`, `sk-...`, `Bearer` tokens, and credential keys.
4. **Offline Self-Contained HTML Reports**: Zero external CDN dependencies—all SVG charts, filters, and step-by-step trace viewers live inside one portable HTML file with Jinja2 autoescaping.
5. **Adversarial + Operational Resilience Together**: Scores both security (`Attack Success Rate`, `Safe Refusal Rate`) and operational recovery (`Tool Failure Recovery Rate`) in one unified suite.
