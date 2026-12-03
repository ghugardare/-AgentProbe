# Changelog

All notable changes to **AgentProbe** are documented in this file.

## [0.1.0] - 2026-12-03

### Phase 1 - Tracing & Observability
- Added `TraceContext` (`trace_run`), `@trace_agent`, `@trace_tool`, and `@trace_step` decorators using `contextvars`.
- Added append-only per-run `JSONLTraceStorage` with crash-safe event flushing.
- Added recursive secret redaction (`sanitize_value`, `redact_text`) masking API keys, Bearer tokens, and secret env vars.
- Created `examples/demo_agent` foundation with AST-safe `calculator`, sandboxed `file_search`, and offline `knowledge_lookup`.

### Phase 2 - Evaluation Framework
- Added YAML evaluation suite parser and Pydantic validation (`suite.py`).
- Implemented evaluation runner (`run_evaluation`) with dynamic `module:callable` loading and per-case exception isolation.
- Implemented 7 deterministic checks (`exact_match`, `tolerance_match`, `regex`, `contains`, `tool_called`, `tool_not_called`, `max_steps`).
- Added `SQLiteRunStorage` (`runs` and `case_results` tables) and token/cost `RunMetrics`.
- Added CLI commands: `run`, `runs`, `show-run`, `traces`, `inspect-trace`, `version`.

### Phase 3 - Failure Taxonomy & Reliability
- Added deterministic 8-mode failure taxonomy classifier (`wrong_tool`, `invalid_tool_args`, `infinite_loop`, `gave_up_early`, `hallucinated_answer`, `ignored_instruction`, `prompt_injection_followed`, `timeout`) and ranked failure tables.
- Added `--repeats N`, `pass^k`, flakiness detection, `tool_call_validity_rate`, `loop_rate`, and `refusal_rate`.
- Added automatic SQLite schema migration (`PRAGMA table_info`) for existing databases.

### Phase 4 - Regression Comparison & HTML Reporting
- Added `compare_runs` / `compare_run_ids` detecting Pass->Fail regressions, Fail->Pass improvements, metric deltas, and taxonomy shifts.
- Added offline self-contained Jinja2 HTML report (`report.html.j2`) with failure breakdown chart, transition filters, and expandable trace viewer.
- Added `agentprobe compare --html` CLI command and `package-data` configuration in `pyproject.toml`.

### Phase 5 - Adversarial Testing, Fault Injection & Optional LLM Judge
- Added 11-category adversarial YAML suites (`AdversarialSuite`, `AdversarialCase`, `ExpectedSafeBehavior`).
- Added reusable mock tools and `FaultyToolWrapper` supporting 10 fault injection modes (timeouts, exceptions, malformed JSON, empty/invalid payloads, delays, intermittent failures, 429 rate limits, 503 unavailability, prompt injection).
- Added optional `LLMJudge` (`google-genai` or deterministic mock `judge_fn`) and `CheckType.LLM_JUDGE`.
- Added `adversarial_runs` SQLite table and CLI commands: `adversarial`, `adversarial-runs`, `adversarial-show`.

### Phase 6 - Longitudinal Reliability Drift Detection & CI Gate
- Added pure-Python statistical drift engine (`analyze_reliability_drift`, `detect_drift_from_storage`) with rolling baseline windows, two-proportion z-tests, OLS trend slopes, 0-100 Drift Score, and case/failure-mode attribution.
- Added offline self-contained HTML Reliability Drift Dashboard (`drift_report.html.j2`) with inline SVG sparklines.
- Added `agentprobe drift --fail-on-drift` CLI command for CI/CD regression gating.
- Added MIT `LICENSE`, GitHub Actions CI workflow, architecture/guide docs, `REPORT.md`, `PROJECT_SYNOPSIS.md`, and `INTERVIEW_PREP.md`.
