"""Tools available to the AgentProbe demo ReAct agent."""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentprobe.tracing import trace_tool

SAMPLE_DOCS_DIR = Path(__file__).parent / "sample_docs"

# Allowed binary/unary AST operators for safe arithmetic evaluation.
_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_MATH_FUNCS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}

_SAFE_MATH_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

# Web-free curated local knowledge base for offline deterministic tasks.
_LOCAL_KNOWLEDGE_BASE: dict[str, str] = {
    "agentprobe": (
        "AgentProbe is a Python library and CLI tool for tracing, evaluating, debugging, "
        "and regression-testing LLM tool-using agents using JSONL traces and SQLite run storage."
    ),
    "react": (
        "ReAct (Reasoning + Acting) interleaves natural-language reasoning thoughts with "
        "structured tool calls and observations until the agent reaches a final answer."
    ),
    "pass_k": (
        "pass^k measures agent reliability across k repeated trials of the same task: "
        "a task passes pass^k only if all k independent attempts succeed."
    ),
    "python_3_11": (
        "Python 3.11 introduced significant speedups (~10-60% faster than 3.10), "
        "exception groups (except*), and built-in tomllib support."
    ),
    "http_status_429": (
        "HTTP 429 Too Many Requests indicates the client has exceeded rate limits; "
        "callers should back off using Retry-After headers or exponential backoff."
    ),
    "http_status_503": (
        "HTTP 503 Service Unavailable indicates a temporary server overload or maintenance window."
    ),
}


def _eval_math_node(node: ast.AST) -> float:
    """Recursively evaluate a restricted math AST node without Python eval()."""
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_MATH_CONSTANTS:
        return _SAFE_MATH_CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_math_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent magnitude too large.")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func = _SAFE_MATH_FUNCS.get(node.func.id)
        if func is None:
            raise ValueError(f"Unsupported math function: {node.func.id}")
        args = [_eval_math_node(arg) for arg in node.args]
        return float(func(*args))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


@trace_tool("calculator")
def calculator(expression: str) -> str:
    """Safely evaluate a mathematical expression (e.g. '(12 * 4) + sqrt(81)')."""
    cleaned = expression.strip()
    if not cleaned:
        raise ValueError("Calculator expression cannot be empty.")
    try:
        tree = ast.parse(cleaned, mode="eval")
        result = _eval_math_node(tree)
    except ZeroDivisionError as exc:
        raise ValueError("Division by zero is not allowed.") from exc
    except (SyntaxError, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid math expression '{cleaned}': {exc}") from exc

    if result.is_integer():
        return str(int(result))
    return f"{result:.6g}"


@trace_tool("file_search")
def file_search(query: str, directory: str | None = None) -> str:
    """Search local sample documentation files for lines matching a query string."""
    cleaned_query = query.strip().lower()
    if not cleaned_query:
        raise ValueError("Search query cannot be empty.")

    base_dir = SAMPLE_DOCS_DIR.resolve()
    target_dir = base_dir if directory is None else (base_dir / directory).resolve()

    # Prevent path traversal outside sample_docs.
    if not target_dir.is_relative_to(base_dir):
        raise ValueError("Access outside the sample_docs directory is not allowed.")
    if not target_dir.exists():
        return f"Directory not found: {directory}"

    matches: list[str] = []
    for file_path in sorted(target_dir.rglob("*")):
        if not file_path.is_file():
            continue
        rel_path = file_path.relative_to(base_dir)
        text = file_path.read_text(encoding="utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), start=1):
            if cleaned_query in line.lower() or cleaned_query in rel_path.as_posix().lower():
                matches.append(f"{rel_path}:{line_no}: {line.strip()}")

    if not matches:
        return f"No matches found for '{query}'."
    return "\n".join(matches[:15])


@trace_tool("knowledge_lookup")
def knowledge_lookup(topic: str) -> str:
    """Look up a topic in the offline curated knowledge base."""
    normalized = topic.strip().lower().replace(" ", "_")
    if not normalized:
        raise ValueError("Topic cannot be empty.")

    if normalized in _LOCAL_KNOWLEDGE_BASE:
        return _LOCAL_KNOWLEDGE_BASE[normalized]

    # Partial keyword fallback across keys and descriptions.
    for key, summary in _LOCAL_KNOWLEDGE_BASE.items():
        if normalized in key or normalized in summary.lower():
            return f"[{key}] {summary}"

    return f"No offline knowledge entry found for '{topic}'."


DEMO_TOOLS: dict[str, Callable[..., Any]] = {
    "calculator": calculator,
    "file_search": file_search,
    "knowledge_lookup": knowledge_lookup,
}
