"""Tests for _extract_commit_summary and the terminal-exit fast path.

Format under test (deterministic, verified-only):
    Committed <sha7>[ on <branch>][ (<N> file(s)[, +A/-D])][: <subject>]
"""

import json

from agent_backend.app.agent.loop import _extract_commit_summary


def _make_tool_msg(call_id: str, content) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def test_summary_from_legacy_flat_sha_and_count():
    messages = [_make_tool_msg("c1", json.dumps({"sha": "abc1234567", "files_committed": 3}))]
    result = _extract_commit_summary(messages, "c1")
    assert result is not None
    assert result.startswith("Committed abc1234")
    assert "3 file(s)" in result


def test_summary_from_enriched_head_and_stat():
    payload = {
        "exit_code": 0,
        "head": {"hash": "deadbeef1234567", "subject": "add login validation", "branch": "main"},
        "commit_stat": {"files": 2, "additions": 12, "deletions": 3},
    }
    result = _extract_commit_summary([_make_tool_msg("c1b", json.dumps(payload))], "c1b")
    assert result == "Committed deadbee on main (2 file(s), +12/-3): add login validation"


def test_summary_fallback_regex_from_text():
    result = _extract_commit_summary([_make_tool_msg("c2", "commit abc1234def on main")], "c2")
    assert result is not None
    assert "abc1234" in result


def test_summary_returns_none_without_sha():
    assert _extract_commit_summary([_make_tool_msg("c3", "error: nothing to commit")], "c3") is None


def test_summary_wrong_call_id():
    messages = [_make_tool_msg("c4", json.dumps({"sha": "deadbeef123"}))]
    assert _extract_commit_summary(messages, "wrong-id") is None


def test_summary_list_content():
    content_blocks = [{"type": "text", "text": "Committed "}, {"type": "text", "text": "sha: abc1234567890 done"}]
    result = _extract_commit_summary([_make_tool_msg("c5", content_blocks)], "c5")
    assert result is not None
    assert "abc1234" in result


def test_summary_no_messages():
    assert _extract_commit_summary([], "c6") is None


def test_summary_files_changed_key():
    messages = [_make_tool_msg("c7", json.dumps({"sha": "deadbeef", "files_changed": 7}))]
    result = _extract_commit_summary(messages, "c7")
    assert result is not None
    assert "7 file(s)" in result


def test_summary_commit_sha_key():
    messages = [_make_tool_msg("c8", json.dumps({"commit_sha": "cafebabe123"}))]
    result = _extract_commit_summary(messages, "c8")
    assert result is not None
    assert result.startswith("Committed cafebab")


def test_summary_no_file_count():
    messages = [_make_tool_msg("c9", json.dumps({"sha": "1234567"}))]
    result = _extract_commit_summary(messages, "c9")
    assert result is not None
    assert "Committed 1234567" in result
    assert "file(s)" not in result


def test_summary_none_on_failed_commit():
    """A non-zero exit code must never produce a success summary."""
    messages = [_make_tool_msg("c10", json.dumps({"exit_code": 1, "sha": "abc1234"}))]
    assert _extract_commit_summary(messages, "c10") is None


def test_summary_none_on_already_clean_outcome():
    payload = {"exit_code": 0, "outcome": "already_clean", "head": {"hash": "abc1234"}}
    assert _extract_commit_summary([_make_tool_msg("c11", json.dumps(payload))], "c11") is None
