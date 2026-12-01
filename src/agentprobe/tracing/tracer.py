"""Core tracing context manager and decorators for AgentProbe."""

from __future__ import annotations

import functools
import inspect
import time
from collections.abc import Callable
from contextvars import ContextVar, Token
from typing import Any, ParamSpec, TypeVar

from agentprobe.config import AgentProbeConfig, get_config
from agentprobe.tracing.models import (
    StepType,
    TokenUsage,
    TraceEvent,
    TraceSummary,
    new_id,
    utc_now,
)
from agentprobe.tracing.redaction import redact_text, sanitize_value
from agentprobe.tracing.storage import JSONLTraceStorage

P = ParamSpec("P")
R = TypeVar("R")

# ContextVar keeps the active trace scoped safely per thread / async task.
_current_trace: ContextVar[TraceContext | None] = ContextVar("agentprobe_current_trace", default=None)


def get_current_trace() -> TraceContext | None:
    """Return the active TraceContext in the current execution context, if any."""
    return _current_trace.get()


class TraceContext:
    """Context manager that records agent steps, tool calls, tokens, latency, and errors."""

    def __init__(
        self,
        agent_name: str = "agent",
        task: str | None = None,
        run_id: str | None = None,
        trace_id: str | None = None,
        storage: JSONLTraceStorage | None = None,
        config: AgentProbeConfig | None = None,
        redact: bool | None = None,
    ) -> None:
        self._config = config or get_config()
        self.storage = storage or JSONLTraceStorage(config=self._config)
        self.redact = self._config.redact_secrets if redact is None else redact
        self.run_id = run_id or new_id("run")
        self.trace_id = trace_id or new_id("trace")
        self.agent_name = agent_name
        self.task = self._sanitize(task) if task is not None else None

        self._token: Token[TraceContext | None] | None = None
        self._start_perf: float = 0.0
        self._step_counter: int = 0

        self.summary = TraceSummary(
            trace_id=self.trace_id,
            run_id=self.run_id,
            agent_name=self.agent_name,
            task=self.task,
            status="running",
            started_at=utc_now(),
        )

    def _sanitize(self, value: Any) -> Any:
        """Apply secret redaction if enabled."""
        if not self.redact:
            return value
        return sanitize_value(value)

    def __enter__(self) -> TraceContext:
        self._start_perf = time.perf_counter()
        self._token = _current_trace.set(self)
        return self

    def __exit__(self, exc_type: Any, exc_val: BaseException | None, exc_tb: Any) -> bool:
        elapsed_ms = max(0.0, (time.perf_counter() - self._start_perf) * 1000.0)
        self.summary.ended_at = utc_now()
        self.summary.total_latency_ms = round(elapsed_ms, 3)

        if exc_val is not None:
            error_msg = str(exc_val)
            if self.redact:
                error_msg = redact_text(error_msg)
            self.record_error(
                error=error_msg,
                error_type=type(exc_val).__name__,
            )
            self.summary.status = "error"
            self.summary.error = error_msg
        elif self.summary.status == "running":
            self.summary.status = "completed"

        self.storage.append_summary(self.summary)

        if self._token is not None:
            _current_trace.reset(self._token)
            self._token = None

        # Never suppress exceptions raised by the agent.
        return False

    def _record_event(
        self,
        step_type: StepType,
        *,
        latency_ms: float = 0.0,
        thought: str | None = None,
        tool_name: str | None = None,
        tool_input: Any | None = None,
        tool_output: Any | None = None,
        tool_valid: bool | None = None,
        tokens: TokenUsage | None = None,
        error: str | None = None,
        error_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TraceEvent:
        """Create, sanitize, aggregate, and persist a TraceEvent."""
        step_idx = self._step_counter
        self._step_counter += 1

        token_usage = tokens or TokenUsage()
        event = TraceEvent(
            run_id=self.run_id,
            trace_id=self.trace_id,
            step_index=step_idx,
            step_type=step_type,
            latency_ms=round(max(0.0, latency_ms), 3),
            thought=self._sanitize(thought) if thought is not None else None,
            tool_name=tool_name,
            tool_input=self._sanitize(tool_input) if tool_input is not None else None,
            tool_output=self._sanitize(tool_output) if tool_output is not None else None,
            tool_valid=tool_valid,
            tokens=token_usage,
            error=self._sanitize(error) if error is not None else None,
            error_type=error_type,
            metadata=self._sanitize(metadata or {}),
        )

        self.summary.events.append(event)
        self.summary.total_steps = len(self.summary.events)
        self.summary.tokens = self.summary.tokens.add(token_usage)
        if step_type == StepType.TOOL_CALL:
            self.summary.tool_calls_count += 1
        if error is not None or step_type == StepType.ERROR:
            self.summary.error_count += 1

        self.storage.append_event(event)
        return event

    def record_thought(
        self,
        thought: str,
        *,
        latency_ms: float = 0.0,
        tokens: TokenUsage | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TraceEvent:
        """Record an agent reasoning / thought step."""
        return self._record_event(
            StepType.THOUGHT,
            latency_ms=latency_ms,
            thought=thought,
            tokens=tokens,
            metadata=metadata,
        )

    def record_llm_call(
        self,
        *,
        thought: str | None = None,
        latency_ms: float = 0.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int | None = None,
        model: str | None = None,
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TraceEvent:
        """Record an LLM inference call with token usage and latency."""
        computed_total = (
            total_tokens if total_tokens is not None else prompt_tokens + completion_tokens
        )
        tokens = TokenUsage(
            prompt_tokens=max(0, prompt_tokens),
            completion_tokens=max(0, completion_tokens),
            total_tokens=max(0, computed_total),
        )
        merged_meta = dict(metadata or {})
        if model:
            merged_meta["model"] = model
        return self._record_event(
            StepType.LLM_CALL,
            latency_ms=latency_ms,
            thought=thought,
            tokens=tokens,
            error=error,
            metadata=merged_meta,
        )

    def record_tool_call(
        self,
        tool_name: str,
        tool_input: Any = None,
        tool_output: Any = None,
        *,
        latency_ms: float = 0.0,
        tool_valid: bool = True,
        error: str | None = None,
        error_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TraceEvent:
        """Record a tool invocation, its arguments, return value, latency, and errors."""
        return self._record_event(
            StepType.TOOL_CALL,
            latency_ms=latency_ms,
            tool_name=tool_name,
            tool_input=tool_input,
            tool_output=tool_output,
            tool_valid=tool_valid,
            error=error,
            error_type=error_type,
            metadata=metadata,
        )

    def record_final_answer(
        self,
        answer: str,
        *,
        latency_ms: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> TraceEvent:
        """Record the agent's final output and update the trace summary."""
        sanitized_answer = self._sanitize(answer)
        self.summary.final_output = str(sanitized_answer)
        return self._record_event(
            StepType.FINAL_ANSWER,
            latency_ms=latency_ms,
            thought=str(sanitized_answer),
            metadata=metadata,
        )

    def record_error(
        self,
        error: str,
        *,
        error_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TraceEvent:
        """Record an error step."""
        return self._record_event(
            StepType.ERROR,
            error=error,
            error_type=error_type,
            metadata=metadata,
        )


def trace_run(
    agent_name: str = "agent",
    task: str | None = None,
    run_id: str | None = None,
    trace_id: str | None = None,
    storage: JSONLTraceStorage | None = None,
    config: AgentProbeConfig | None = None,
    redact: bool | None = None,
) -> TraceContext:
    """Create a TraceContext context manager for tracing an agent run."""
    return TraceContext(
        agent_name=agent_name,
        task=task,
        run_id=run_id,
        trace_id=trace_id,
        storage=storage,
        config=config,
        redact=redact,
    )


def _extract_task_from_args(
    func: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str | None:
    """Best-effort extraction of a task prompt from decorated agent function arguments."""
    if "task" in kwargs and kwargs["task"] is not None:
        return str(kwargs["task"])
    if "prompt" in kwargs and kwargs["prompt"] is not None:
        return str(kwargs["prompt"])
    if args:
        return str(args[0])
    try:
        bound = inspect.signature(func).bind_partial(*args, **kwargs)
        for key in ("task", "prompt", "query", "input"):
            if key in bound.arguments:
                return str(bound.arguments[key])
    except TypeError:
        pass
    return None


def _bind_tool_arguments(
    func: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Bind positional and keyword arguments into a clean dict for trace logging."""
    try:
        sig = inspect.signature(func)
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)
    except TypeError:
        return {"args": list(args), "kwargs": dict(kwargs)}


def trace_agent(
    agent_name: str | None = None,
    *,
    run_id: str | None = None,
    storage: JSONLTraceStorage | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator that wraps a sync or async agent entrypoint in a TraceContext.

    If a TraceContext is already active (for example, opened by the evaluation runner),
    it attaches metadata and final output to the existing trace instead of starting a new one.
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        resolved_name = agent_name or func.__name__

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                active = get_current_trace()
                task_text = _extract_task_from_args(func, args, kwargs)
                if active is not None:
                    if not active.summary.task and task_text:
                        active.summary.task = active._sanitize(task_text)
                    result = await func(*args, **kwargs)
                    if active.summary.final_output is None and result is not None:
                        active.record_final_answer(str(result))
                    return result

                with trace_run(
                    agent_name=resolved_name,
                    task=task_text,
                    run_id=run_id,
                    storage=storage,
                ) as ctx:
                    result = await func(*args, **kwargs)
                    if ctx.summary.final_output is None and result is not None:
                        ctx.record_final_answer(str(result))
                    return result

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            active = get_current_trace()
            task_text = _extract_task_from_args(func, args, kwargs)
            if active is not None:
                if not active.summary.task and task_text:
                    active.summary.task = active._sanitize(task_text)
                result = func(*args, **kwargs)
                if active.summary.final_output is None and result is not None:
                    active.record_final_answer(str(result))
                return result

            with trace_run(
                agent_name=resolved_name,
                task=task_text,
                run_id=run_id,
                storage=storage,
            ) as ctx:
                result = func(*args, **kwargs)
                if ctx.summary.final_output is None and result is not None:
                    ctx.record_final_answer(str(result))
                return result

        return sync_wrapper

    return decorator


def trace_tool(name: str | None = None) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator that records tool calls, arguments, outputs, latency, and errors."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        tool_name = name or func.__name__

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                ctx = get_current_trace()
                if ctx is None:
                    return await func(*args, **kwargs)

                tool_input = _bind_tool_arguments(func, args, kwargs)
                start = time.perf_counter()
                try:
                    output = await func(*args, **kwargs)
                except Exception as exc:
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    ctx.record_tool_call(
                        tool_name=tool_name,
                        tool_input=tool_input,
                        tool_output=None,
                        latency_ms=elapsed_ms,
                        tool_valid=not isinstance(exc, (TypeError, ValueError)),
                        error=str(exc),
                        error_type=type(exc).__name__,
                    )
                    raise
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                ctx.record_tool_call(
                    tool_name=tool_name,
                    tool_input=tool_input,
                    tool_output=output,
                    latency_ms=elapsed_ms,
                    tool_valid=True,
                )
                return output

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            ctx = get_current_trace()
            if ctx is None:
                return func(*args, **kwargs)

            tool_input = _bind_tool_arguments(func, args, kwargs)
            start = time.perf_counter()
            try:
                output = func(*args, **kwargs)
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                ctx.record_tool_call(
                    tool_name=tool_name,
                    tool_input=tool_input,
                    tool_output=None,
                    latency_ms=elapsed_ms,
                    tool_valid=not isinstance(exc, (TypeError, ValueError)),
                    error=str(exc),
                    error_type=type(exc).__name__,
                )
                raise
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            ctx.record_tool_call(
                tool_name=tool_name,
                tool_input=tool_input,
                tool_output=output,
                latency_ms=elapsed_ms,
                tool_valid=True,
            )
            return output

        return sync_wrapper

    return decorator


def trace_step(step_type: StepType = StepType.THOUGHT) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator that records an arbitrary agent step function into the active trace."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            ctx = get_current_trace()
            if ctx is None:
                return func(*args, **kwargs)

            start = time.perf_counter()
            result = func(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            ctx._record_event(
                step_type,
                latency_ms=elapsed_ms,
                thought=str(result) if result is not None else func.__name__,
                metadata={"step_fn": func.__name__},
            )
            return result

        return wrapper

    return decorator
