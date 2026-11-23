"""Helpers for quiet, sanitized provider calls."""

from __future__ import annotations

import contextlib
import io
import os
import re
import threading
from urllib.parse import urlsplit

# stdout/stderr redirection is process-wide, so serialize provider calls that use it.
_provider_output_lock = threading.RLock()

_SECRET_PATTERNS = (
    (
        re.compile(
            r"(?i)(\b(?:api[_-]?key|access[_-]?token|auth(?:orization)?|secret|password)\b\s*[:=]\s*)([^\s,;]+)"
        ),
        r"\1[REDACTED]",
    ),
    (re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/-]+=*"), r"\1[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"), "[REDACTED]"),
    (re.compile(r"\b(?:xox[baprs]-|gh[pousr]_)[A-Za-z0-9_-]{8,}\b"), "[REDACTED]"),
)

def sanitize_provider_error(message: object, secrets: tuple[str, ...] = ()) -> str:
    """Redact common credential formats from provider exception text."""
    sanitized = str(message)
    for pattern, replacement in _SECRET_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    for secret in sorted((value for value in secrets if value), key=len, reverse=True):
        sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized

def provider_request_context(
    entry: dict, timeout: int, secrets: tuple[str, ...] = ()
) -> str:
    """Describe non-secret provider request settings for diagnostic logs."""
    base_url = entry.get("base_url")
    endpoint_host: str = "default"
    if base_url:
        try:
            endpoint_host = urlsplit(str(base_url)).hostname or "custom"
        except ValueError:
            endpoint_host: str = "custom"
        endpoint_host = sanitize_provider_error(endpoint_host, secrets)
    key_source = (
        "inline"
        if entry.get("api_key")
        else (
            "env:" + str(entry["api_key_env"]) if entry.get("api_key_env") else "none"
        )
    )
    return (
        f"model_name={entry.get('model')} timeout_seconds={timeout} "
        f"endpoint_host={endpoint_host} credential_source={key_source} "
        f"credential_present={bool(entry.get('api_key') or (entry.get('api_key_env') and os.getenv(entry['api_key_env'])))}"
    )

def provider_exception_chain(exc: BaseException, secrets: tuple[str, ...] = ()) -> str:
    """Return concise exception class/cause information with credential redaction."""
    parts: list = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen and len(parts) < 5:
        seen.add(id(current))
        parts.append(
            f"{type(current).__module__}.{type(current).__name__}: {sanitize_provider_error(current, secrets)}"
        )
        current = current.__cause__ or current.__context__
    return " <- ".join(parts)

@contextlib.contextmanager
def suppress_provider_output() -> None:
    """Discard provider writes to process stdout/stderr while retaining file logs."""
    with (
        _provider_output_lock,
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        yield
