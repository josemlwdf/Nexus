"""Emergency protected-tail truncation (P0-2)."""

from __future__ import annotations

from agent_backend.app.agent.context import estimate_tokens
from agent_backend.app.agent.loop import (
    _EMERGENCY_TRUNCATION_MARKER,
    _messages_within_context_limit,
    _truncate_older_tool_outputs,
)


def _big(prefix: str, words: int) -> str:
    return f"{prefix} " + ("word " * words)


def _two_batch_history() -> list[dict]:
    return [
        {"role": "system", "content": _big("Sys", 1500)},
        # Older (superseded) tool batch with a huge result.
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "t0", "type": "function", "function": {"name": "git_manage", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "t0", "content": _big("old", 9000)},
        {"role": "assistant", "content": "reviewed"},
        {"role": "user", "content": "continue"},
        # Live (newest) tool batch — must be preserved.
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "read_files", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "content": _big("live", 40)},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": _big("task", 400)},
    ]


def test_truncates_older_tool_outputs_and_preserves_live_batch() -> None:
    history = _two_batch_history()
    out = _truncate_older_tool_outputs(history, limit=4000, model="gpt-4o")
    assert estimate_tokens(out, model="gpt-4o") <= 4000
    old = next(m for m in out if m.get("tool_call_id") == "t0")
    live = next(m for m in out if m.get("tool_call_id") == "t1")
    assert _EMERGENCY_TRUNCATION_MARKER in old["content"]
    # The live batch is preserved verbatim.
    assert _EMERGENCY_TRUNCATION_MARKER not in live["content"]


def test_context_recovery_never_aborts_when_truncation_can_fit() -> None:
    history = _two_batch_history()
    out = _messages_within_context_limit(model="gpt-4o", messages=history, limit=4000)
    assert estimate_tokens(out, model="gpt-4o") <= 4000


def test_no_truncation_when_already_within_limit() -> None:
    history = _two_batch_history()
    out = _truncate_older_tool_outputs(history, limit=10_000_000, model="gpt-4o")
    assert all(
        _EMERGENCY_TRUNCATION_MARKER not in str(m.get("content")) for m in out
    )
