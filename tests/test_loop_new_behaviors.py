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


@pytest.mark.parametrize(
    "error_code", ["staging_blocked", "duplicate_failed_call", "unreviewed_staged_files"]
)
def test_auto_effort_not_high_for_deterministic_failures(monkeypatch, error_code):
    recorded: list = []
    monkeypatch.setattr(loop, "completion", _make_recording_completion(recorded))

    history = [
        {"role": "user", "content": "commit all"},
        {
            "role": "assistant",
            "tool_calls": [{
                "id": "tc1", "type": "function",
                "function": {
                    "name": "git_manage",
                    "arguments": json.dumps({"action": "commit", "stage_all": True}),
                },
            }],
        },
        {
            "role": "tool", "tool_call_id": "tc1",
            "content": json.dumps({"error_code": error_code, "error": "rejected"}),
        },
    ]

    run_agent_loop(prompt="commit all", history=history, task_context={})
    assert recorded
    assert recorded[0].get("reasoning_effort") != "high"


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


# ---------------------------------------------------------------------------
# _limit_tool_result_at_ingestion wired at ingestion (item 7)
# ---------------------------------------------------------------------------


def test_limit_tool_result_at_ingestion_called_during_loop(monkeypatch):
    """_limit_tool_result_at_ingestion must be called when a real tool result is
    appended to the conversation — not just defined as dead code."""
    from unittest.mock import patch, MagicMock

    _LARGE_RESULT = "x" * 20_000  # 20 KB — well above any per-tool limit

    _call_count = []
    _original = loop._limit_tool_result_at_ingestion

    def _tracking_ingestion(content, **kwargs):
        _call_count.append(content)
        return _original(content, **kwargs)

    # First completion call returns a tool call; second returns a final answer.
    _turn = [0]

    def _two_turn_completion(**kwargs):
        _turn[0] += 1
        if _turn[0] == 1:
            return {
                "choices": [{
                    "message": {
                        "content": None,
                        "tool_calls": [{
                            "id": "call_ingestion_test",
                            "type": "function",
                            "function": {
                                "name": "git_manage",
                                "arguments": json.dumps({"action": "status"}),
                            },
                        }],
                    }
                }]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    def _large_tool_executor(tool_name, args):
        return {"stdout": _LARGE_RESULT}

    monkeypatch.setattr(loop, "completion", _two_turn_completion)

    with patch.object(loop, "_limit_tool_result_at_ingestion", side_effect=_tracking_ingestion):
        run_agent_loop(
            prompt="check status",
            history=[],
            tool_executor=_large_tool_executor,
        )

    assert _call_count, (
        "_limit_tool_result_at_ingestion was never called; it is still dead code at ingestion"
    )
    # The large content (or at least a significant substring) must have been seen
    assert any(len(c) > 1000 for c in _call_count), (
        f"Expected large content to be passed; got sizes: {[len(c) for c in _call_count]}"
    )


# ---------------------------------------------------------------------------
# git_manage diff: response budgeting, digest coverage and truncation reporting
# ---------------------------------------------------------------------------


def _make_diff_section(filename: str, body_chars: int) -> str:
    """Build a syntactically valid single-file diff section of approximately body_chars."""
    header = f"diff --git a/{filename} b/{filename}\n--- a/{filename}\n+++ b/{filename}\n@@ -1 +1 @@\n"
    body = "+" + "x" * (body_chars - 1) + "\n"
    return header + body


def _mock_run_process_factory(name_only_stdout: str, diff_stdout: str):
    """Return a run_process mock that discriminates git subcommands by args."""
    def _mock(cmd, **kwargs):
        cmd_list = list(cmd)
        cmd_str = " ".join(str(c) for c in cmd_list)
        if "--numstat" in cmd_str and "-p" in cmd_str:
            # Combined numstat + patch capture: emit unquoted numstat records
            # (NUL-terminated) followed by the patch body.
            numstat = "".join(
                f"1\t0\t{name}\0" for name in name_only_stdout.splitlines() if name
            )
            # An empty numstat header (path-scoped download) must not prepend a
            # stray blank NUL record that the parser would mistake for a record.
            return {
                "stdout": (numstat + "\0" + diff_stdout) if numstat else diff_stdout,
                "stderr": "",
                "exit_code": 0,
            }
        if "--name-only" in cmd_str and "-p" not in cmd_str and "--stat" not in cmd_str:
            return {"stdout": name_only_stdout, "stderr": "", "exit_code": 0}
        if "--diff-filter=R" in cmd_str:
            return {"stdout": "", "stderr": "", "exit_code": 0}
        if "ls-files" in cmd_str:
            return {"stdout": "", "stderr": "", "exit_code": 0}
        if "status" in cmd_str and "--porcelain=v2" in cmd_str:
            return {"stdout": "", "stderr": "", "exit_code": 0}
        # rev-parse, branch checks, status, etc.
        return {"stdout": "true", "stderr": "", "exit_code": 0}
    return _mock


def test_no_spurious_stdout_truncated_for_15kb_diff(tmp_path, monkeypatch):
    """stdout_truncated must NOT be set for a 15 KB diff — the old 12 KB threshold bug."""
    from agent_backend.app.tools.lib.utils import support as _support
    from agent_backend.app.tools.lib.git_management.git_manage import git_manage as _gm_module

    _diff_content = _make_diff_section("foo.py", 15_000)  # ~15 KB

    monkeypatch.setattr(_support, "ROOT", tmp_path)
    monkeypatch.setattr(_support, "SESSION_ID", "")  # no ledger recording needed
    (tmp_path / ".git").mkdir()  # satisfy _git_marker check

    monkeypatch.setattr(
        _gm_module,
        "run_process",
        _mock_run_process_factory("foo.py\n", _diff_content),
    )

    result = _gm_module.git_manage(action="diff", repo_path=str(tmp_path))

    assert not result.get("stdout_truncated"), (
        "stdout_truncated must NOT be set for a 15 KB diff (old 12 KB spurious threshold bug)"
    )
    assert "truncated_files_hint" not in result, (
        "truncated_files_hint must NOT be set for a non-truncated diff"
    )
    assert result.get("exit_code", 0) == 0 or "stdout" in result


def test_large_diff_returns_complete_digest(tmp_path, monkeypatch):
    """A whole-change-set diff above the 24 KB budget yields one complete digest.

    The digest covers every changed file (path, stat, state) instead of
    paginated unified-diff pages, so nothing is reported as truncated.
    """
    from agent_backend.app.tools.lib.utils import support as _support
    from agent_backend.app.tools.lib.git_management.git_manage import git_manage as _gm_module

    _diff_content = _make_diff_section("foo.py", 35_000)  # ~35 KB > 24 KB budget

    monkeypatch.setattr(_support, "ROOT", tmp_path)
    monkeypatch.setattr(_support, "SESSION_ID", "")
    (tmp_path / ".git").mkdir()

    monkeypatch.setattr(
        _gm_module,
        "run_process",
        _mock_run_process_factory("foo.py\n", _diff_content),
    )

    result = _gm_module.git_manage(action="diff", repo_path=str(tmp_path))

    assert result.get("review_mode") == "digest_complete"
    assert result.get("digest_complete") is True
    # The digest text is the single per-file listing; `files` holds exceptions only.
    digest_lines = (result.get("stdout") or "").splitlines()
    assert any(ln.startswith(" foo.py ") for ln in digest_lines), digest_lines
    assert result.get("truncated_files") == []
    assert not result.get("stdout_truncated"), (
        "the digest path never truncates the diff, so stdout_truncated must be absent"
    )


def test_digest_covers_every_file_for_large_change_set(tmp_path, monkeypatch):
    """A large multi-file change set produces one digest entry per file.

    Both a fully visible section (a.py) and an oversized section (b.py) must be
    represented in the digest, and nothing is reported as truncated.
    """
    from agent_backend.app.tools.lib.utils import support as _support
    from agent_backend.app.tools.lib.git_management.git_manage import git_manage as _gm_module

    # a.py section: ~1 KB; b.py section: ~40 KB — the whole change set must be
    # summarized by the digest rather than paginated.
    _a_section = _make_diff_section("a.py", 1_000)
    _b_section = _make_diff_section("b.py", 40_000)
    _diff_content = _a_section + _b_section  # ~41 KB

    monkeypatch.setattr(_support, "ROOT", tmp_path)
    monkeypatch.setattr(_support, "SESSION_ID", "")
    (tmp_path / ".git").mkdir()

    monkeypatch.setattr(
        _gm_module,
        "run_process",
        _mock_run_process_factory("a.py\nb.py\n", _diff_content),
    )

    result = _gm_module.git_manage(action="diff", repo_path=str(tmp_path))

    assert result.get("review_mode") == "digest_complete"
    for name in ("a.py", "b.py"):
        assert any(
            ln.startswith(f" {name} ") for ln in result.get("stdout", "").splitlines()
        ), f"{name} must appear in the digest text"
    assert result.get("review_complete") is True
    assert result.get("truncated_files") == []


def test_truncated_files_absent_for_small_diff(tmp_path, monkeypatch):
    """When the diff fits within the limit, truncated_files must be absent."""
    from agent_backend.app.tools.lib.utils import support as _support
    from agent_backend.app.tools.lib.git_management.git_manage import git_manage as _gm_module

    _diff_content = _make_diff_section("a.py", 500) + _make_diff_section("b.py", 500)

    monkeypatch.setattr(_support, "ROOT", tmp_path)
    monkeypatch.setattr(_support, "SESSION_ID", "")
    (tmp_path / ".git").mkdir()

    monkeypatch.setattr(
        _gm_module,
        "run_process",
        _mock_run_process_factory("a.py\nb.py\n", _diff_content),
    )

    result = _gm_module.git_manage(action="diff", repo_path=str(tmp_path))

    assert not result.get("truncated_files"), (
        f"truncated_files must be absent for a small diff; got: {result.get('truncated_files')}"
    )
