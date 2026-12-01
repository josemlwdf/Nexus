"""Tests for _extract_commit_summary and the terminal-exit fast path."""

import json
import pytest

from agent_backend.app.agent.loop import _extract_commit_summary


def _make_tool_msg(call_id: str, content) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def test_extract_commit_summary_from_json_sha():
    messages = [_make_tool_msg("c1", json.dumps({"sha": "abc1234567", "files_committed": 3}))]
    result = _extract_commit_summary(messages, "c1")
    assert result is not None
    assert "[abc1234" in result
    assert "3 file(s)" in result


def test_extract_commit_summary_fallback_regex():
    messages = [_make_tool_msg("c2", "commit abc1234def on main")]
    result = _extract_commit_summary(messages, "c2")
    assert result is not None
    assert "abc1234" in result


def test_extract_commit_summary_returns_none_without_sha():
    messages = [_make_tool_msg("c3", "error: nothing to commit")]
    result = _extract_commit_summary(messages, "c3")
    assert result is None


def test_extract_commit_summary_wrong_call_id():
    messages = [_make_tool_msg("c4", json.dumps({"sha": "deadbeef123"}))]
    result = _extract_commit_summary(messages, "wrong-id")
    assert result is None


def test_extract_commit_summary_list_content():
    content_blocks = [
        {"type": "text", "text": "Committed "},
        {"type": "text", "text": "sha: abc1234567890 done"},
    ]
    messages = [_make_tool_msg("c5", content_blocks)]
    result = _extract_commit_summary(messages, "c5")
    assert result is not None
    assert "abc1234" in result


def test_extract_commit_summary_no_messages():
    result = _extract_commit_summary([], "c6")
    assert result is None


def test_extract_commit_summary_files_changed_key():
    messages = [_make_tool_msg("c7", json.dumps({"sha": "deadbeef", "files_changed": 7}))]
    result = _extract_commit_summary(messages, "c7")
    assert result is not None
    assert "7 file(s)" in result


def test_extract_commit_summary_commit_sha_key():
    messages = [_make_tool_msg("c8", json.dumps({"commit_sha": "cafebabe123"}))]
    result = _extract_commit_summary(messages, "c8")
    assert result is not None
    assert "cafebab" in result  # sha[:7]


def test_extract_commit_summary_no_file_count():
    messages = [_make_tool_msg("c9", json.dumps({"sha": "1234567"}))]
    result = _extract_commit_summary(messages, "c9")
    assert result is not None
    assert "Committed" in result
    assert "file(s)" not in result
    assert "[1234567" in result
