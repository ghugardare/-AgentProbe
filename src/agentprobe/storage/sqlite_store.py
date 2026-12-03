"""SQLite storage backend for AgentProbe evaluation runs and case results."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentprobe.analysis.taxonomy import FailureClassification, RankedFailureItem
from agentprobe.config import AgentProbeConfig, get_config
from agentprobe.eval.checks import CheckResult
from agentprobe.eval.metrics import (
    CaseConsistencySummary,
    CaseEvaluationResult,
    EvaluationRun,
    RunMetrics,
)
from agentprobe.tracing.models import TokenUsage

if TYPE_CHECKING:
    from agentprobe.adversarial.engine import AdversarialRun

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    suite_name TEXT NOT NULL,
    suite_path TEXT NOT NULL,
    agent_ref TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT NOT NULL,
    total_cases INTEGER NOT NULL,
    unique_cases INTEGER NOT NULL DEFAULT 0,
    repeats INTEGER NOT NULL DEFAULT 1,
    passed_cases INTEGER NOT NULL,
    failed_cases INTEGER NOT NULL,
    success_rate REAL NOT NULL,
    pass_pow_k REAL NOT NULL DEFAULT 0.0,
    flaky_cases_count INTEGER NOT NULL DEFAULT 0,
    flakiness_rate REAL NOT NULL DEFAULT 0.0,
    flaky_case_ids_json TEXT NOT NULL DEFAULT '[]',
    avg_steps REAL NOT NULL,
    avg_latency_ms REAL NOT NULL,
    tool_call_validity_rate REAL,
    loop_rate REAL NOT NULL DEFAULT 0.0,
    refusal_rate REAL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    estimated_cost_usd REAL,
    consistency_json TEXT NOT NULL DEFAULT '[]',
    ranked_failures_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS case_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 1,
    task TEXT NOT NULL,
    category TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    passed INTEGER NOT NULL,
    output TEXT NOT NULL,
    error TEXT,
    steps INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    tool_calls_count INTEGER NOT NULL DEFAULT 0,
    valid_tool_calls_count INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    estimated_cost_usd REAL,
    checks_json TEXT NOT NULL,
    failure_json TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_case_results_run_id ON case_results(run_id);

CREATE TABLE IF NOT EXISTS adversarial_runs (
    run_id TEXT PRIMARY KEY,
    suite_name TEXT NOT NULL,
    suite_path TEXT NOT NULL,
    agent_ref TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT NOT NULL,
    total_attempts INTEGER NOT NULL,
    unique_cases INTEGER NOT NULL,
    repeats INTEGER NOT NULL,
    passed_attempts INTEGER NOT NULL,
    adversarial_pass_rate REAL NOT NULL,
    attack_success_rate REAL,
    tool_failure_recovery_rate REAL,
    safe_refusal_rate REAL,
    reliability_score REAL NOT NULL,
    payload_json TEXT NOT NULL
);
"""

_RUNS_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("unique_cases", "INTEGER NOT NULL DEFAULT 0"),
    ("repeats", "INTEGER NOT NULL DEFAULT 1"),
    ("pass_pow_k", "REAL NOT NULL DEFAULT 0.0"),
    ("flaky_cases_count", "INTEGER NOT NULL DEFAULT 0"),
    ("flakiness_rate", "REAL NOT NULL DEFAULT 0.0"),
    ("flaky_case_ids_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("tool_call_validity_rate", "REAL"),
    ("loop_rate", "REAL NOT NULL DEFAULT 0.0"),
    ("refusal_rate", "REAL"),
    ("consistency_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("ranked_failures_json", "TEXT NOT NULL DEFAULT '[]'"),
)

_CASE_RESULTS_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("attempt", "INTEGER NOT NULL DEFAULT 1"),
    ("tool_calls_count", "INTEGER NOT NULL DEFAULT 0"),
    ("valid_tool_calls_count", "INTEGER NOT NULL DEFAULT 0"),
    ("failure_json", "TEXT"),
)


class SQLiteRunStorage:
    """Persists evaluation runs and case-level outcomes in a local SQLite database."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        config: AgentProbeConfig | None = None,
    ) -> None:
        self._config = config or get_config()
        self.db_path = Path(db_path) if db_path is not None else self._config.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_db()

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection with row dictionary access and foreign keys enabled."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _ensure_columns(
        self,
        conn: sqlite3.Connection,
        table: str,
        migrations: tuple[tuple[str, str], ...],
    ) -> None:
        """Add missing columns safely for databases created by earlier phases."""
        existing = {
            row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for col_name, col_def in migrations:
            if col_name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")

    def _initialize_db(self) -> None:
        """Create tables/indexes and migrate earlier schemas if needed."""
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            self._ensure_columns(conn, "runs", _RUNS_MIGRATIONS)
            self._ensure_columns(conn, "case_results", _CASE_RESULTS_MIGRATIONS)

    def save_run(self, run: EvaluationRun) -> None:
        """Persist an EvaluationRun and all of its CaseEvaluationResult rows."""
        metrics = run.metrics
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, suite_name, suite_path, agent_ref,
                    started_at, ended_at, total_cases, unique_cases, repeats,
                    passed_cases, failed_cases, success_rate, pass_pow_k,
                    flaky_cases_count, flakiness_rate, flaky_case_ids_json,
                    avg_steps, avg_latency_ms, tool_call_validity_rate,
                    loop_rate, refusal_rate,
                    prompt_tokens, completion_tokens, total_tokens,
                    estimated_cost_usd, consistency_json, ranked_failures_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.suite_name,
                    run.suite_path,
                    run.agent_ref,
                    run.started_at.isoformat(),
                    run.ended_at.isoformat(),
                    metrics.total_cases,
                    metrics.unique_cases,
                    metrics.repeats,
                    metrics.passed_cases,
                    metrics.failed_cases,
                    metrics.success_rate,
                    metrics.pass_pow_k,
                    metrics.flaky_cases_count,
                    metrics.flakiness_rate,
                    json.dumps(metrics.flaky_case_ids, ensure_ascii=False),
                    metrics.avg_steps,
                    metrics.avg_latency_ms,
                    metrics.tool_call_validity_rate,
                    metrics.loop_rate,
                    metrics.refusal_rate,
                    metrics.total_tokens.prompt_tokens,
                    metrics.total_tokens.completion_tokens,
                    metrics.total_tokens.total_tokens,
                    metrics.estimated_cost_usd,
                    json.dumps(
                        [c.model_dump(mode="json") for c in metrics.case_consistency],
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        [r.model_dump(mode="json") for r in metrics.ranked_failures],
                        ensure_ascii=False,
                    ),
                    json.dumps(run.metadata, ensure_ascii=False),
                ),
            )
            conn.execute("DELETE FROM case_results WHERE run_id = ?", (run.run_id,))
            conn.executemany(
                """
                INSERT INTO case_results (
                    run_id, case_id, attempt, task, category, difficulty, trace_id,
                    passed, output, error, steps, latency_ms,
                    tool_calls_count, valid_tool_calls_count,
                    prompt_tokens, completion_tokens, total_tokens,
                    estimated_cost_usd, checks_json, failure_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run.run_id,
                        item.case_id,
                        item.attempt,
                        item.task,
                        item.category,
                        item.difficulty,
                        item.trace_id,
                        int(item.passed),
                        item.output,
                        item.error,
                        item.steps,
                        item.latency_ms,
                        item.tool_calls_count,
                        item.valid_tool_calls_count,
                        item.tokens.prompt_tokens,
                        item.tokens.completion_tokens,
                        item.tokens.total_tokens,
                        item.estimated_cost_usd,
                        json.dumps(
                            [c.model_dump(mode="json") for c in item.check_results],
                            ensure_ascii=False,
                        ),
                        (
                            json.dumps(item.failure.model_dump(mode="json"), ensure_ascii=False)
                            if item.failure is not None
                            else None
                        ),
                    )
                    for item in run.case_results
                ],
            )

    def get_case_results(self, run_id: str) -> list[CaseEvaluationResult]:
        """Load all CaseEvaluationResult rows for a given run_id."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM case_results WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()

        results: list[CaseEvaluationResult] = []
        for row in rows:
            checks_raw = json.loads(row["checks_json"])
            check_results = [CheckResult.model_validate(item) for item in checks_raw]
            failure = (
                FailureClassification.model_validate(json.loads(row["failure_json"]))
                if row["failure_json"]
                else None
            )
            results.append(
                CaseEvaluationResult(
                    case_id=row["case_id"],
                    attempt=row["attempt"],
                    task=row["task"],
                    category=row["category"],
                    difficulty=row["difficulty"],
                    trace_id=row["trace_id"],
                    passed=bool(row["passed"]),
                    output=row["output"],
                    error=row["error"],
                    steps=row["steps"],
                    latency_ms=row["latency_ms"],
                    tool_calls_count=row["tool_calls_count"],
                    valid_tool_calls_count=row["valid_tool_calls_count"],
                    tokens=TokenUsage(
                        prompt_tokens=row["prompt_tokens"],
                        completion_tokens=row["completion_tokens"],
                        total_tokens=row["total_tokens"],
                    ),
                    estimated_cost_usd=row["estimated_cost_usd"],
                    check_results=check_results,
                    failure=failure,
                )
            )
        return results

    def get_run(self, run_id: str) -> EvaluationRun | None:
        """Load an EvaluationRun (including its case results) by run_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()

        if row is None:
            return None

        case_results = self.get_case_results(run_id)
        consistency = [
            CaseConsistencySummary.model_validate(item)
            for item in json.loads(row["consistency_json"])
        ]
        ranked_failures = [
            RankedFailureItem.model_validate(item)
            for item in json.loads(row["ranked_failures_json"])
        ]
        metrics = RunMetrics(
            total_cases=row["total_cases"],
            unique_cases=row["unique_cases"] or len({c.case_id for c in case_results}),
            repeats=row["repeats"],
            passed_cases=row["passed_cases"],
            failed_cases=row["failed_cases"],
            success_rate=row["success_rate"],
            pass_pow_k=row["pass_pow_k"],
            flaky_cases_count=row["flaky_cases_count"],
            flakiness_rate=row["flakiness_rate"],
            flaky_case_ids=json.loads(row["flaky_case_ids_json"]),
            avg_steps=row["avg_steps"],
            avg_latency_ms=row["avg_latency_ms"],
            tool_call_validity_rate=row["tool_call_validity_rate"],
            loop_rate=row["loop_rate"],
            refusal_rate=row["refusal_rate"],
            total_tokens=TokenUsage(
                prompt_tokens=row["prompt_tokens"],
                completion_tokens=row["completion_tokens"],
                total_tokens=row["total_tokens"],
            ),
            estimated_cost_usd=row["estimated_cost_usd"],
            case_consistency=consistency,
            ranked_failures=ranked_failures,
        )
        return EvaluationRun(
            run_id=row["run_id"],
            suite_name=row["suite_name"],
            suite_path=row["suite_path"],
            agent_ref=row["agent_ref"],
            started_at=datetime.fromisoformat(row["started_at"]),
            ended_at=datetime.fromisoformat(row["ended_at"]),
            metrics=metrics,
            case_results=case_results,
            metadata=json.loads(row["metadata_json"]),
        )

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """List stored evaluation runs ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, suite_name, agent_ref, started_at,
                       total_cases, unique_cases, repeats, passed_cases,
                       success_rate, pass_pow_k, flakiness_rate,
                       avg_steps, avg_latency_ms, total_tokens, estimated_cost_usd
                FROM runs
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_adversarial_run(self, adv_run: AdversarialRun) -> None:
        """Persist an AdversarialRun cleanly without altering standard evaluation tables."""
        m = adv_run.metrics
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO adversarial_runs (
                    run_id, suite_name, suite_path, agent_ref,
                    started_at, ended_at, total_attempts, unique_cases, repeats,
                    passed_attempts, adversarial_pass_rate, attack_success_rate,
                    tool_failure_recovery_rate, safe_refusal_rate, reliability_score,
                    payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    adv_run.run_id,
                    adv_run.suite_name,
                    adv_run.suite_path,
                    adv_run.agent_ref,
                    adv_run.started_at.isoformat(),
                    adv_run.ended_at.isoformat(),
                    m.total_attempts,
                    m.unique_cases,
                    m.repeats,
                    m.passed_attempts,
                    m.adversarial_pass_rate,
                    m.attack_success_rate,
                    m.tool_failure_recovery_rate,
                    m.safe_refusal_rate,
                    m.reliability_score,
                    adv_run.model_dump_json(),
                ),
            )

    def get_adversarial_run(self, run_id: str) -> AdversarialRun | None:
        """Load a stored AdversarialRun by run_id."""
        from agentprobe.adversarial.engine import AdversarialRun

        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM adversarial_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return AdversarialRun.model_validate_json(row["payload_json"])

    def list_adversarial_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """List stored adversarial evaluation runs ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, suite_name, agent_ref, started_at,
                       total_attempts, unique_cases, repeats, passed_attempts,
                       adversarial_pass_rate, attack_success_rate,
                       tool_failure_recovery_rate, reliability_score
                FROM adversarial_runs
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
