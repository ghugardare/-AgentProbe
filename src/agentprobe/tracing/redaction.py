"""Secret redaction utilities so API keys and tokens are never written to traces."""

from __future__ import annotations

import os
import re
from typing import Any

REDACTED = "[REDACTED]"

# Keys whose values should always be masked (case-insensitive exact/suffix checks).
# Note: numeric token-usage keys like "prompt_tokens" or "total_tokens" are NOT secrets.
_SENSITIVE_KEY_EXACT = {
    "api_key",
    "apikey",
    "secret",
    "secret_key",
    "private_key",
    "password",
    "passwd",
    "pwd",
    "authorization",
    "x-api-key",
    "x_api_key",
    "access_token",
    "refresh_token",
    "auth_token",
    "bearer_token",
    "id_token",
    "session_token",
    "api_token",
    "client_secret",
    "credentials",
    "gemini_api_key",
    "openai_api_key",
    "anthropic_api_key",
}

_SENSITIVE_KEY_SUBSTRINGS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "private_key",
    "access_token",
    "refresh_token",
    "auth_token",
    "bearer_token",
)

# Common secret value patterns matched inside arbitrary text.
_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Google / Gemini API keys
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    # OpenAI / Anthropic / generic sk- keys
    re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9\-_]{16,}"),
    # GitHub personal/OAuth tokens
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{16,}"),
    # AWS Access Key IDs
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    # Authorization Bearer headers
    re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    # Inline key=value / key: value credentials
    re.compile(
        r"((?:api[_-]?key|secret|password|passwd|access_token|auth_token)\s*[:=]\s*['\"]?)([^\s'\",;}{]{6,})",
        re.IGNORECASE,
    ),
)

_ENV_SECRET_NAMES = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "HF_TOKEN",
    "HUGGINGFACEHUB_API_TOKEN",
)


def is_sensitive_key(key: str) -> bool:
    """Return True if a dictionary key name likely holds a credential or secret."""
    normalized = key.strip().lower()
    if normalized in _SENSITIVE_KEY_EXACT:
        return True
    return any(sub in normalized for sub in _SENSITIVE_KEY_SUBSTRINGS)


def redact_text(text: str) -> str:
    """Mask known secret patterns and loaded secret env values inside a string."""
    if not text:
        return text

    sanitized = text

    # First redact any live secret environment variable values if present verbatim.
    for env_name in _ENV_SECRET_NAMES:
        env_val = os.getenv(env_name, "").strip()
        if env_val and len(env_val) >= 6 and env_val in sanitized:
            sanitized = sanitized.replace(env_val, REDACTED)

    # Apply pattern-based masking.
    for idx, pattern in enumerate(_SECRET_VALUE_PATTERNS):
        if idx >= 4:
            # Preserve the prefix ("Bearer " or "api_key=") and mask only the secret value.
            sanitized = pattern.sub(rf"\1{REDACTED}", sanitized)
        else:
            sanitized = pattern.sub(REDACTED, sanitized)

    return sanitized


def sanitize_value(value: Any, *, key_hint: str | None = None) -> Any:
    """Recursively sanitize dicts, lists, and primitives for safe trace serialization."""
    if key_hint is not None and is_sensitive_key(key_hint):
        return REDACTED if value not in (None, "") else value

    if value is None or isinstance(value, (bool, int, float)):
        return value

    if isinstance(value, str):
        return redact_text(value)

    if isinstance(value, dict):
        return {
            str(k): sanitize_value(v, key_hint=str(k))
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [sanitize_value(item) for item in value]

    # Fallback for custom objects: convert to string safely and redact.
    if hasattr(value, "model_dump"):
        return sanitize_value(value.model_dump())

    return redact_text(repr(value))
