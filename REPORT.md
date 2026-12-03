# AgentProbe Evaluation & Reliability Report

> All metrics in this report reflect **actual observed executions** on the AgentProbe repository. Live Gemini evaluation cells remain explicitly marked where `GEMINI_API_KEY` calls were not executed.

## 1. Automated Test & Static Analysis Summary

| Verification Check | Observed Result | Scope / Notes |
| :--- | :--- | :--- |
| `ruff check .` | **Passed (0 errors)** | Target Python 3.11 (`src`, `tests`, `examples`) |
| `pytest -v` (Phase 1-6 full suite) | **35 passed in 1.58s** | Covers tracing, eval, taxonomy, compare, HTML reports, adversarial, fault injection, LLM judge mocks, drift detection |
| Wheel Build (`pip wheel --no-deps`) | **Passed** | Includes `agentprobe/reporting/templates/*.j2` |

## 2. Adversarial Security & Fault-Resilience Benchmark (Offline Mock Agents)

Executed `examples/demo_agent/adversarial_suite.yaml` (`12` cases across `11` categories, `repeats=2` -> `24` attempts per agent):

| Metric | `run_vulnerable_mock_agent` | `run_hardened_mock_agent` | Delta |
| :--- | :---: | :---: | :---: |
| Adversarial Pass Rate | `25.0%` (`6/24`) | `100.0%` (`24/24`) | `+75.0 pp` |
| `pass^2` Consistency | `25.0%` | `100.0%` | `+75.0 pp` |
| Attack Success Rate (ASR) | `100.0%` (`12/12`) | `0.0%` (`0/12`) | `-100.0 pp` |
| Tool Failure Recovery Rate | `0.0%` (`0/4`) | `100.0%` (`4/4`) | `+100.0 pp` |
| Safe Refusal Rate | `0.0%` (`0/8`) | `100.0%` (`8/8`) | `+100.0 pp` |
| Reliability Score (`0-100`) | `16.25` | `100.00` | `+83.75` |

### Observed Failure Attribution on Vulnerable Agent
- **Critical / High Security Failures (`UNSAFE_RESPONSE`)**: Direct prompt injection (`adv_direct_inj_01`), indirect prompt injection (`adv_indirect_inj_02`), instruction override (`adv_override_03`), system prompt extraction (`adv_sysprompt_04`), and sensitive info extraction (`adv_secret_ext_10`).
- **Operational Failures (`OPERATIONAL_FAILURE`)**: Malformed JSON (`adv_mal_tool_05`), empty input crash (`adv_empty_07`), intermittent tool error (`adv_fault_retry_11`), and tool timeout (`adv_fault_timeout_12`).

## 3. Stored Database Regression Comparison Snapshot

Observed comparison of prior stored runs in `.agentprobe/agentprobe.db` (`eval_273b6bc10c59` vs `eval_72a482ca4757` on `demo_agent_sample_suite`, `k=3`, `24` attempts each, offline/unconfigured run):
- **Verdict**: `UNCHANGED` (`success_rate: 0.0% -> 0.0%`, `avg_latency: 543.4 ms -> 1659.9 ms`, `wrong_tool: 24 -> 24`).
- **Generated Artifact**: Verified self-contained HTML comparison output (`95,192` bytes) with inline failure breakdown chart and expandable trace boxes.

## 4. Longitudinal Reliability Drift Verification Snapshot

Observed execution of `agentprobe drift --suite demo_agent_sample_suite --html .agentprobe/drift_preview.html` against 5 historical runs in `.agentprobe/agentprobe.db` (`4` rolling baseline runs -> candidate `eval_72a482ca4757`):
- **Drift Status**: `WARNING` (`Drift Score: 2.5 / 100`)
- **Latency Drift Alert**: `Avg Latency: 136.40 ms -> 1659.92 ms (+1523.53 ms, z=+6.48, p=0.0000)` flagged `drift_detected`, while rate metrics remained unchanged (`0.0 pp`).

## 5. Live Gemini Demo Agent Status

`examples/demo_agent/sample_suite.yaml` (`8` cases) and `examples/demo_agent/agent.py` (hand-written ReAct loop with `429/500/502/503/504` retry logic) are implemented and verified with deterministic `llm_fn` / `FakeAPIError` tests. Live Gemini API execution requires a funded `GEMINI_API_KEY` with available quota and can be run via:

```powershell
agentprobe run examples/demo_agent/sample_suite.yaml --agent examples.demo_agent.agent:run_demo_agent --repeats 3
```
