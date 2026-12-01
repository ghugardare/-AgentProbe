"""JSONL trace storage for persisting and loading AgentProbe run traces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentprobe.config import AgentProbeConfig, get_config
from agentprobe.tracing.models import TraceEvent, TraceSummary


class JSONLTraceStorage:
    """Reads and writes per-run trace events and summaries as JSONL files."""

    def __init__(
        self,
        traces_dir: Path | str | None = None,
        config: AgentProbeConfig | None = None,
    ) -> None:
        self._config = config or get_config()
        self.traces_dir = Path(traces_dir) if traces_dir is not None else self._config.traces_dir
        self.traces_dir.mkdir(parents=True, exist_ok=True)

    def path_for_run(self, run_id: str) -> Path:
        """Return the JSONL file path for a given run_id."""
        safe_run_id = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in run_id)
        return self.traces_dir / f"{safe_run_id}.jsonl"

    def _append_record(self, run_id: str, payload: dict[str, Any]) -> Path:
        """Append a single JSON object line to the run's JSONL file."""
        path = self.path_for_run(run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return path

    def append_event(self, event: TraceEvent) -> Path:
        """Persist a single TraceEvent immediately to the run JSONL file."""
        payload = event.model_dump(mode="json")
        payload["record_type"] = "event"
        return self._append_record(event.run_id, payload)

    def append_summary(self, summary: TraceSummary) -> Path:
        """Persist a TraceSummary header/footer without duplicating all event objects."""
        payload = summary.model_dump(mode="json", exclude={"events"})
        payload["record_type"] = "summary"
        return self._append_record(summary.run_id, payload)

    def load_events(self, run_id: str) -> list[TraceEvent]:
        """Load all TraceEvent records for a run_id."""
        path = self.path_for_run(run_id)
        if not path.exists():
            return []

        events: list[TraceEvent] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                raw = json.loads(stripped)
                record_type = raw.pop("record_type", "event")
                if record_type == "event":
                    events.append(TraceEvent.model_validate(raw))
        return events

    def load_traces(self, run_id: str) -> list[TraceSummary]:
        """Reconstruct TraceSummary objects (with attached events) for a run_id."""
        path = self.path_for_run(run_id)
        if not path.exists():
            return []

        events_by_trace: dict[str, list[TraceEvent]] = {}
        summaries_by_trace: dict[str, TraceSummary] = {}
        trace_order: list[str] = []

        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                raw = json.loads(stripped)
                record_type = raw.pop("record_type", "event")
                if record_type == "event":
                    event = TraceEvent.model_validate(raw)
                    if event.trace_id not in events_by_trace:
                        events_by_trace[event.trace_id] = []
                        trace_order.append(event.trace_id)
                    events_by_trace[event.trace_id].append(event)
                elif record_type == "summary":
                    summary = TraceSummary.model_validate(raw)
                    summaries_by_trace[summary.trace_id] = summary
                    if summary.trace_id not in trace_order:
                        trace_order.append(summary.trace_id)

        results: list[TraceSummary] = []
        for trace_id in trace_order:
            events = events_by_trace.get(trace_id, [])
            if trace_id in summaries_by_trace:
                summary = summaries_by_trace[trace_id]
                summary.events = events
            else:
                # Reconstruct a partial summary if the run crashed before writing a summary record.
                first = events[0] if events else None
                summary = TraceSummary(
                    trace_id=trace_id,
                    run_id=first.run_id if first else run_id,
                    agent_name="unknown",
                    status="error",
                    total_steps=len(events),
                    events=events,
                )
            results.append(summary)
        return results

    def list_runs(self) -> list[dict[str, Any]]:
        """List available JSONL run files sorted newest first."""
        if not self.traces_dir.exists():
            return []

        files = sorted(
            self.traces_dir.glob("*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        runs: list[dict[str, Any]] = []
        for file_path in files:
            runs.append(
                {
                    "run_id": file_path.stem,
                    "path": str(file_path),
                    "size_bytes": file_path.stat().st_size,
                }
            )
        return runs
