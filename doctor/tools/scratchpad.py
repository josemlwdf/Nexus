"""Doctor-only persistent scratchpad tool."""
from __future__ import annotations

from pathlib import Path
from typing import Any

SCRATCHPAD_PATH = Path(__file__).resolve().parents[1] / "scratchpad.md"


def _read_content() -> str:
    if not SCRATCHPAD_PATH.exists():
        return ""
    with SCRATCHPAD_PATH.open("r", encoding="utf-8", newline="") as scratch_file:
        return scratch_file.read()


def scratchpad(action: str, content: str | None = None) -> dict[str, Any]:
    """Read or update Doctor's persistent scratchpad."""
    if action not in {"read", "replace", "append", "clean"}:
        raise ValueError("action must be read, replace, append, or clean")
    if action in {"replace", "append"} and not isinstance(content, str):
        raise ValueError("content must be a string for replace and append")
    if action == "read":
        return {"content": _read_content()}
    SCRATCHPAD_PATH.parent.mkdir(parents=True, exist_ok=True)
    if action == "replace":
        with SCRATCHPAD_PATH.open("w", encoding="utf-8", newline="") as scratch_file:
            scratch_file.write(content)
    elif action == "append":
        with SCRATCHPAD_PATH.open("a", encoding="utf-8", newline="") as scratch_file:
            scratch_file.write(content)
    else:
        with SCRATCHPAD_PATH.open("w", encoding="utf-8", newline="") as scratch_file:
            scratch_file.write("")
    return {"content": _read_content()}


def tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "scratchpad",
            "description": "Read, append to, replace, or clean Doctor's persistent scratchpad. Use append to record useful findings and solutions. Only replace or clean when explicitly requested by the user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["read", "replace", "append", "clean"]},
                    "content": {"type": "string", "description": "Literal text to write or append."},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
    }
