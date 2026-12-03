"""Provider usage extraction.

Reads the token counters a provider actually returned.  Missing counters stay
``None``: nothing here estimates or derives a value the provider did not send.
"""

from __future__ import annotations

from typing import Any

USAGE_FIELDS: tuple[str, ...] = (
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "reasoning_tokens",
    "total_tokens",
)


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    for method in ("model_dump", "dict"):
        dump = getattr(value, method, None)
        if callable(dump):
            try:
                data = dump()
            except Exception:
                continue
            if isinstance(data, dict):
                return data
    return {}


def _count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value) if value >= 0 else None


def _first(mapping: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        count = _count(mapping.get(key))
        if count is not None:
            return count
    return None


def extract_usage(response: Any) -> dict[str, int | None]:
    """Return provider-reported usage as ``{field: int | None}`` for USAGE_FIELDS."""
    if isinstance(response, dict):
        raw = response.get("usage")
    else:
        raw = getattr(response, "usage", None)
    usage = _as_mapping(raw)
    prompt_details = _as_mapping(usage.get("prompt_tokens_details"))
    input_details = _as_mapping(usage.get("input_tokens_details"))
    completion_details = _as_mapping(usage.get("completion_tokens_details"))
    output_details = _as_mapping(usage.get("output_tokens_details"))
    return {
        "prompt_tokens": _first(usage, "prompt_tokens", "input_tokens"),
        "completion_tokens": _first(usage, "completion_tokens", "output_tokens"),
        "cached_tokens": (
            _first(prompt_details, "cached_tokens")
            if _first(prompt_details, "cached_tokens") is not None
            else _first(input_details, "cached_tokens")
            if _first(input_details, "cached_tokens") is not None
            else _first(usage, "cache_read_input_tokens", "cached_tokens")
        ),
        "reasoning_tokens": (
            _first(completion_details, "reasoning_tokens")
            if _first(completion_details, "reasoning_tokens") is not None
            else _first(output_details, "reasoning_tokens")
        ),
        "total_tokens": _first(usage, "total_tokens"),
    }
