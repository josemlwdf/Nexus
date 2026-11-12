"""Utilities for parsing, validating, and normalizing standardized worker results."""

from __future__ import annotations

import json
import re
from typing import Any

VALID_STATUSES = frozenset({"completed", "partially_completed", "failed", "blocked"})
REQUIRED_KEYS = frozenset({"status", "objective", "result", "verification", "remaining_work", "blockers"})

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def extract_json_candidate(text: str) -> str:
    """Extract a candidate JSON string from text, checking fenced blocks first."""
    text = text.strip()
    match = _JSON_BLOCK_RE.search(text)
    if match:
        return match.group(1).strip()
    # Try finding outer braces if not fenced
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return text[first_brace : last_brace + 1].strip()
    return text


def parse_worker_result(raw_output: str | None) -> dict[str, Any] | None:
    """Parse raw worker output into a standardized worker result dict if conforming.

    Returns the normalized dictionary if successfully parsed, or None if the
    output does not match the structured worker result schema.
    """
    if not raw_output or not isinstance(raw_output, str):
        return None

    candidate = extract_json_candidate(raw_output)
    try:
        data = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return None

    if not isinstance(data, dict):
        return None

    if not is_structured_worker_result(data):
        return None

    return normalize_worker_result(data)


def is_structured_worker_result(data: Any) -> bool:
    """Check whether a dictionary adheres to the standardized worker result schema."""
    if not isinstance(data, dict):
        return False

    # Check presence of primary required keys
    if not REQUIRED_KEYS.issubset(data.keys()):
        return False

    status = data.get("status")
    if not isinstance(status, str) or status.lower() not in VALID_STATUSES:
        return False

    if not isinstance(data.get("objective"), str):
        return False

    if not isinstance(data.get("result"), dict):
        return False

    if not isinstance(data.get("verification"), dict):
        return False

    if not isinstance(data.get("remaining_work"), list):
        return False

    if not isinstance(data.get("blockers"), list):
        return False

    return True


def normalize_worker_result(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize fields of a validated worker result."""
    return {
        "status": str(data["status"]).lower(),
        "objective": str(data["objective"]).strip(),
        "result": dict(data["result"]),
        "verification": dict(data["verification"]),
        "remaining_work": [str(item) for item in data.get("remaining_work", [])],
        "blockers": [str(item) for item in data.get("blockers", [])],
    }
