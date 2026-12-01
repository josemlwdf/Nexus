"""Regression tests for new/changed behaviors in agent_backend.app.agent.loop."""

from __future__ import annotations

import json
import os

import pytest

import agent_backend.app.agent.loop as loop
from agent_backend.app.agent.loop import (
    _limit_tool_result_at_ingestion,
    run_agent_loop,
)
from agent_backend.app.agent.native_tool_registry import NATIVE_TOOL_REGISTRY


# ---------------------------------------------------------------------------
# _limit_tool_result_at_ingestion
# ---------------------------------------------------------------------------

_8KB = 8 * 1024
_24KB = 24 * 1024


def test_limit_non_git_diff_under_limit_unchanged():
    content = "x" * (_8KB - 1)
    assert _limit_tool_result_at_ingestion(content, tool_name="terminal_exec") == content


def test_limit_non_git_diff_over_limit_truncated():
    content = "x" * (_8KB + 100)
    result = _limit_tool_result_at_ingestion(content, tool_name="terminal_exec")
    assert result.startswith("x" * _8KB)
    assert "x" * (_8KB + 1) not in result
    assert "[tool output truncated at ingestion]" in result


def test_limit_git_manage_diff_under_24kb_unchanged():
    content = "y" * (_24KB - 1)
    result = _limit_tool_result_at_ingestion(
        content, tool_name="git_manage", tool_arguments={"action": "diff"}
    )
    assert result == content


def test_limit_git_manage_diff_over_24kb_truncated():
    content = "y" * (_24KB + 100)
    result = _limit_tool_result_at_ingestion(
        content, tool_name="git_manage", tool_arguments={"action": "diff"}
    )
    assert result.startswith("y" * _24KB)
    assert "[tool output truncated at ingestion]" in result


def test_limit_git_manage_non_diff_uses_8kb_limit():
    content = "z" * (_8KB + 50)
    result = _limit_tool_result_at_ingestion(
        content, tool_name="git_manage", tool_arguments={"action": "status"}
    )
    assert "[tool output truncated at ingestion]" in result
    assert result.startswith("z" * _8KB)
    assert "z" * (_8KB + 1) not in result


def test_limit_scratchpad_written_and_path_in_result(tmp_path):
    content = "a" * (_8KB + 10)
    result = _limit_tool_result_at_ingestion(
        content,
        tool_name="terminal_exec",
        call_id="myid123",
        session_workspace=str(tmp_path),
    )
    scratchpad = tmp_path / "scratchpads" / "myid123.txt"
    assert scratchpad.exists()
    assert "scratchpads/myid123.txt" in result
    assert "[tool output truncated at ingestion]" in result


def test_limit_scratchpad_oserror_does_not_propagate(tmp_path, monkeypatch):
    # Make scratchpads dir unwritable
    sp_dir = tmp_path / "scratchpads"
    sp_dir.mkdir()
    sp_dir.chmod(0o444)
    content = "b" * (_8KB + 10)
    try:
        result = _limit_tool_result_at_ingestion(
            content,
            tool_name="terminal_exec",
            call_id="failid",
            session_workspace=str(tmp_path),
        )
        assert "[tool output truncated at ingestion]" in result
    finally:
        sp_dir.chmod(0o755)


def test_limit_session_workspace_none_no_scratchpad_ref():
    content = "c" * (_8KB + 10)
    result = _limit_tool_result_at_ingestion(
        content,
        tool_name="terminal_exec",
        call_id="anyid",
        session_workspace=None,
    )
    assert "scratchpads" not in result
    assert "[tool output truncated at ingestion]" in result


# ---------------------------------------------------------------------------
# Goal initialization from prompt
# ---------------------------------------------------------------------------

def _stub_completion(**_kwargs):
    return {"choices": [{"message": {"content": ""}}]}


def test_goal_set_from_non_greeting_prompt(monkeypatch):
    monkeypatch.setattr(loop, "completion", _stub_completion)
    captured = {}

    def context_updater(ctx, checkpoint):
        captured.update(ctx)

    run_agent_loop(
        prompt="fix the bug",
        history=[],
        task_context={"goal": ""},
        context_updater=context_updater,
    )
    assert captured.get("goal") == "fix the bug"


def test_goal_not_set_from_pure_greeting_hi(monkeypatch):
    monkeypatch.setattr(loop, "completion", _stub_completion)
    captured = {}

    def context_updater(ctx, checkpoint):
        captured.update(ctx)

    run_agent_loop(
        prompt="hi",
        history=[],
        task_context={"goal": ""},
        context_updater=context_updater,
    )
    assert captured.get("goal", "") == ""


def test_goal_not_set_from_pure_greeting_hello(monkeypatch):
    monkeypatch.setattr(loop, "completion", _stub_completion)
    captured = {}

    def context_updater(ctx, checkpoint):
        captured.update(ctx)

    run_agent_loop(
        prompt="hello",
        history=[],
        task_context={"goal": ""},
        context_updater=context_updater,
    )
    assert captured.get("goal", "") == ""


def test_goal_set_when_greeting_plus_action(monkeypatch):
    monkeypatch.setattr(loop, "completion", _stub_completion)
    captured = {}

    def context_updater(ctx, checkpoint):
        captured.update(ctx)

    run_agent_loop(
        prompt="hi fix this",
        history=[],
        task_context={"goal": ""},
        context_updater=context_updater,
    )
    assert captured.get("goal") == "hi fix this"


# ---------------------------------------------------------------------------
# _auto_effort via run_agent_loop
# ---------------------------------------------------------------------------

def _make_recording_completion(recorded: list):
    """Return a completion stub that records kwargs and returns a final answer."""
    def _completion(**kwargs):
        recorded.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}
    return _completion


def test_auto_effort_high_on_files_changed_6(monkeypatch):
    recorded: list = []
    monkeypatch.setattr(loop, "completion", _make_recording_completion(recorded))

    run_agent_loop(
        prompt="check this",
        history=[],
        task_context={"files_changed": ["f1", "f2", "f3", "f4", "f5", "f6"]},
    )
    assert recorded, "completion was never called"
    effort = recorded[0].get("reasoning_effort")
    assert effort == "high", f"Expected 'high', got {effort!r}"


def test_auto_effort_not_high_for_5_files_no_failures(monkeypatch):
    recorded: list = []
    monkeypatch.setattr(loop, "completion", _make_recording_completion(recorded))

    run_agent_loop(
        prompt="check this",
        history=[],
        task_context={"files_changed": ["f1", "f2", "f3", "f4", "f5"]},
    )
    assert recorded
    effort = recorded[0].get("reasoning_effort")
    assert effort != "high", f"Expected non-high effort for 5 files, got {effort!r}"


def test_auto_effort_high_on_failed_tool_operation(monkeypatch):
    recorded: list = []
    monkeypatch.setattr(loop, "completion", _make_recording_completion(recorded))

    # Build a history with an active failed tool operation
    failed_history = [
        {
            "role": "user",
            "content": "run the build",
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "tc_fail1",
                    "type": "function",
                    "function": {
                        "name": "terminal_exec",
                        "arguments": json.dumps({"command": "make build"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tc_fail1",
            "content": json.dumps({"error_code": "exec_failed", "error": "build error"}),
        },
    ]

    run_agent_loop(
        prompt="try again",
        history=failed_history,
        task_context={},
    )
    assert recorded
    effort = recorded[0].get("reasoning_effort")
    assert effort == "high", f"Expected 'high' effort on failed ops, got {effort!r}"


# ---------------------------------------------------------------------------
# set_thinking_level removed from registry
# ---------------------------------------------------------------------------

def test_set_thinking_level_not_in_native_registry():
    assert "set_thinking_level" not in NATIVE_TOOL_REGISTRY


# ---------------------------------------------------------------------------
# _provider_messages does NOT mutate tool result content (Task 1 regression)
# ---------------------------------------------------------------------------

def test_provider_messages_does_not_truncate_tool_content():
    from agent_backend.app.agent.loop import _provider_messages

    large_content = "x" * 20_000
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "tool",
            "tool_call_id": "call_abc",
            "content": large_content,
        },
    ]
    result = _provider_messages(messages)
    tool_msgs = [m for m in result if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["content"] == large_content, (
        f"_provider_messages must not truncate tool content; "
        f"got {len(tool_msgs[0]['content'])} chars, expected {len(large_content)}"
    )


def test_provider_messages_strips_metadata_fields():
    from agent_backend.app.agent.loop import _provider_messages

    messages = [
        {
            "role": "tool",
            "tool_call_id": "call_xyz",
            "content": "some result",
            "system_type": "tool_result",
            "model": "gpt-4o",
        },
    ]
    result = _provider_messages(messages)
    assert len(result) == 1
    assert "system_type" not in result[0]
    assert "model" not in result[0]
    assert result[0]["content"] == "some result"


# ---------------------------------------------------------------------------
# Goal initialization from latest user message in history (Task 3)
# ---------------------------------------------------------------------------

def test_goal_set_from_latest_user_message_when_prompt_is_greeting(monkeypatch):
    monkeypatch.setattr(loop, "completion", _stub_completion)
    captured = {}

    def context_updater(ctx, checkpoint):
        captured.update(ctx)

    run_agent_loop(
        prompt="hi",
        history=[{"role": "user", "content": "commit all changes"}],
        task_context={"goal": ""},
        context_updater=context_updater,
    )
    assert captured.get("goal") == "commit all changes"


def test_goal_skips_greeting_history_messages(monkeypatch):
    monkeypatch.setattr(loop, "completion", _stub_completion)
    captured = {}

    def context_updater(ctx, checkpoint):
        captured.update(ctx)

    run_agent_loop(
        prompt="hi",
        history=[
            {"role": "user", "content": "hi"},
            {"role": "user", "content": "deploy everything"},
        ],
        task_context={"goal": ""},
        context_updater=context_updater,
    )
    assert captured.get("goal") == "deploy everything"


def test_goal_not_set_when_all_history_greetings(monkeypatch):
    monkeypatch.setattr(loop, "completion", _stub_completion)
    captured = {}
    called = []

    def context_updater(ctx, checkpoint):
        called.append(True)
        captured.update(ctx)

    run_agent_loop(
        prompt="hi",
        history=[
            {"role": "user", "content": "hello"},
            {"role": "user", "content": "hey"},
        ],
        task_context={"goal": ""},
        context_updater=context_updater,
    )
    assert captured.get("goal", "") == ""


def test_goal_not_overridden_when_already_set(monkeypatch):
    monkeypatch.setattr(loop, "completion", _stub_completion)
    captured = {}

    def context_updater(ctx, checkpoint):
        captured.update(ctx)

    run_agent_loop(
        prompt="fix it",
        history=[],
        task_context={"goal": "existing goal"},
        context_updater=context_updater,
    )
    # context_updater may be called for other reasons; goal must not change
    assert captured.get("goal", "existing goal") == "existing goal"
