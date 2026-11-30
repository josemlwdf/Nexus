"""Regression tests for request-context stability and git commit safety (issue: Stabilize request context).

Five defect groups: A (tool schema instability), B (tool count stability),
C (CRLF diff truncation / commit safety), D (parallel git batch detection),
E (empty/redundant task-context messages), G (effort selection).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

import agent_backend.app.agent.loop as loop
from agent_backend.app.agent.execution_context import select_task_tools, _CORE_TOOLS
from agent_backend.app.agent.loop import _to_litellm_tool_schemas, run_agent_loop
from agent_backend.app.tools.lib.utils.tool_router import _ROUTER_ONLY_GUIDANCE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mcp_tool(name: str, description: str, server: str = "nexus-native") -> dict:
    return {
        "server": server,
        "name": name,
        "tool_id": name,
        "inputSchema": {"type": "object", "properties": {}},
        "description": description,
    }


def _tool_names(schemas: list[dict]) -> set[str]:
    return {s["function"]["name"] for s in schemas}


# ---------------------------------------------------------------------------
# A. get_tool_schema excluded from model-facing tool list
# ---------------------------------------------------------------------------

def test_router_only_tool_excluded_from_model_schemas():
    """Tools with _ROUTER_ONLY_GUIDANCE prefix must not appear in provider schemas."""
    hidden = _make_mcp_tool(
        "get_tool_schema",
        _ROUTER_ONLY_GUIDANCE + " Returns schema for a named tool.",
    )
    visible = _make_mcp_tool("read_files", "Read project files.")

    schemas, _ = _to_litellm_tool_schemas([hidden, visible])
    names = _tool_names(schemas)

    assert "get_tool_schema" not in names
    assert "read_files" in names


def test_router_only_prefix_exclusion_does_not_strip_and_keep():
    """The old behaviour stripped the prefix but kept the tool. New behaviour removes it."""
    hidden_tool = _make_mcp_tool(
        "internal_helper",
        _ROUTER_ONLY_GUIDANCE + " internal routing helper",
    )
    schemas, _ = _to_litellm_tool_schemas([hidden_tool])
    names = _tool_names(schemas)
    assert "internal_helper" not in names


# ---------------------------------------------------------------------------
# B. Tool list stable across requests (greeting → core tools only)
# ---------------------------------------------------------------------------

def test_greeting_uses_core_tools_only():
    """'hi' has no >2-char tokens → select_task_tools returns only core tools."""
    all_tools = [
        {"type": "function", "function": {"name": n, "description": f"{n} does things"}}
        for n in [
            "git_manage", "read_files", "deploy_service", "search_text",
            "web_search", "code_intel", "ask_question",
        ]
    ]
    selected = select_task_tools(all_tools, task_text="hi")
    names = {t["function"]["name"] for t in selected}
    # Core tools included
    assert "git_manage" in names
    assert "read_files" in names
    assert "ask_question" in names
    # Non-core tools excluded when greeting provides no tokens
    assert "deploy_service" not in names
    assert "web_search" not in names
    assert "code_intel" not in names


def test_empty_task_text_returns_core_tools_only():
    """Empty task text also yields only core tools."""
    all_tools = [
        {"type": "function", "function": {"name": "git_manage", "description": "Git"}},
        {"type": "function", "function": {"name": "search_text", "description": "Search"}},
    ]
    selected = select_task_tools(all_tools, task_text="")
    names = {t["function"]["name"] for t in selected}
    assert "git_manage" in names
    assert "search_text" not in names


def test_all_core_tools_always_included():
    """Core tools appear in result regardless of task text."""
    core_tools = [
        {"type": "function", "function": {"name": n, "description": "core"}}
        for n in list(_CORE_TOOLS)[:5]
    ]
    extra = {"type": "function", "function": {"name": "exotic_deploy", "description": "exotic"}}
    tools = core_tools + [extra]

    selected = select_task_tools(tools, task_text="something unrelated")
    names = {t["function"]["name"] for t in selected}
    for t in core_tools:
        assert t["function"]["name"] in names


# ---------------------------------------------------------------------------
# C. CRLF diff and commit safety gate
# ---------------------------------------------------------------------------

@pytest.fixture()
def git_repo(tmp_path, monkeypatch):
    """Create a minimal git repo that the tool can operate on."""
    import agent_backend.app.tools.lib.utils.support as support
    monkeypatch.setattr(support, "ROOT", tmp_path)
    repo = tmp_path
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    return repo


def _write_and_stage(repo: Path, filename: str, content: str | bytes) -> None:
    path = repo / filename
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", filename], cwd=repo, check=True, capture_output=True)


def test_diff_cap_is_256kb(git_repo):
    """Diff subprocess cap must be 256 KB so large files are not silently truncated."""
    # Read the constant from the source rather than import to avoid side-effects.
    source = Path("agent_backend/app/tools/lib/git_management/git_manage/git_manage.py").read_text()
    assert "256 * 1024" in source or "262144" in source, (
        "_diff_max_bytes must be 256*1024 (262144)"
    )


def test_crlf_only_file_replaced_with_notice(git_repo):
    """A file whose only change is LF→CRLF must appear as a one-line notice, not a full hunk."""
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    # Commit a plain LF file
    lf_content = "line one\nline two\nline three\n"
    (git_repo / "sample.txt").write_text(lf_content, encoding="utf-8")
    subprocess.run(["git", "add", "sample.txt"], cwd=git_repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "add sample"], cwd=git_repo, check=True, capture_output=True)

    # Replace with CRLF-only version (stage the change)
    crlf_content = lf_content.replace("\n", "\r\n").encode("utf-8")
    (git_repo / "sample.txt").write_bytes(crlf_content)
    subprocess.run(["git", "add", "sample.txt"], cwd=git_repo, check=True, capture_output=True)

    result = git_manage(action="diff", mode="staged")

    stdout = result.get("stdout", "")
    # Should NOT contain the raw diff hunks for the CRLF file
    assert "@@" not in stdout or "sample.txt: line-ending" in stdout
    # Should mention the CRLF notice
    assert "line-ending" in stdout or result.get("crlf_only_files")
    if result.get("crlf_only_files"):
        assert "sample.txt" in result["crlf_only_files"]


def test_truncated_files_populated_for_crlf_only(git_repo):
    """truncated_files must list files that only have CRLF changes."""
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    lf_content = "\n".join(f"line {i}" for i in range(50)) + "\n"
    (git_repo / "eol_file.txt").write_text(lf_content, encoding="utf-8")
    subprocess.run(["git", "add", "eol_file.txt"], cwd=git_repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=git_repo, check=True, capture_output=True)

    crlf = lf_content.replace("\n", "\r\n").encode("utf-8")
    (git_repo / "eol_file.txt").write_bytes(crlf)
    subprocess.run(["git", "add", "eol_file.txt"], cwd=git_repo, check=True, capture_output=True)

    result = git_manage(action="diff", mode="staged")
    truncated = result.get("truncated_files", [])
    assert "eol_file.txt" in truncated


def test_commit_safety_gate_blocks_crlf_only_staged_files(git_repo):
    """commit with stage_all=True must return error_code=unreviewed_truncated_files for CRLF-only staged files."""
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    # Baseline commit
    lf_content = "alpha\nbeta\ngamma\n"
    (git_repo / "crlf_test.txt").write_text(lf_content, encoding="utf-8")
    subprocess.run(["git", "add", "crlf_test.txt"], cwd=git_repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=git_repo, check=True, capture_output=True)

    # Stage a CRLF-only change
    crlf = lf_content.replace("\n", "\r\n").encode("utf-8")
    (git_repo / "crlf_test.txt").write_bytes(crlf)
    subprocess.run(["git", "add", "crlf_test.txt"], cwd=git_repo, check=True, capture_output=True)

    result = git_manage(action="commit", stage_all=True, message="add whitespace changes")
    assert result.get("error_code") == "unreviewed_truncated_files"
    assert "crlf_test.txt" in result.get("truncated_files", [])


def test_real_changes_not_blocked_by_commit_safety_gate(git_repo):
    """Files with real content changes must pass the commit safety gate."""
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    (git_repo / "real.txt").write_text("original content\n", encoding="utf-8")
    subprocess.run(["git", "add", "real.txt"], cwd=git_repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=git_repo, check=True, capture_output=True)

    (git_repo / "real.txt").write_text("changed content\n", encoding="utf-8")
    subprocess.run(["git", "add", "real.txt"], cwd=git_repo, check=True, capture_output=True)

    result = git_manage(action="commit", stage_all=True, message="update real content")
    assert result.get("error_code") != "unreviewed_truncated_files"
    assert result.get("exit_code") == 0


# ---------------------------------------------------------------------------
# D. Parallel git batch detection: _last_msg_is_git_tool
# ---------------------------------------------------------------------------

def test_parallel_git_batch_detection_sets_flag(monkeypatch):
    """git_state must be suppressed when git_manage is in a parallel trailing batch."""
    captured: list[dict] = []

    def _fake_completion(**kwargs) -> dict:
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    # Build a conversation where the trailing tool batch has BOTH git_manage AND
    # another tool, with git_manage NOT being the very last tool message.
    git_call_id = "g1"
    ctx_call_id = "c1"
    history = [
        {"role": "user", "content": "commit all"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": git_call_id, "type": "function",
                 "function": {"name": "git_manage", "arguments": json.dumps({"action": "diff"})}},
                {"id": ctx_call_id, "type": "function",
                 "function": {"name": "update_task_context", "arguments": json.dumps({"content": {"goal": "test"}})}},
            ],
        },
        {"role": "tool", "tool_call_id": git_call_id, "content": json.dumps({"git_state": "clean"})},
        {"role": "tool", "tool_call_id": ctx_call_id, "content": json.dumps({"ok": True})},
    ]

    result = run_agent_loop(
        prompt="commit all",
        history=history,
        task_context={"git_state": "some git state", "goal": "test"},
    )
    assert result["status"] == "completed"

    # The system messages in the last completion call must NOT include git_state
    if captured:
        last_messages = captured[-1]["messages"]
        combined_content = " ".join(
            str(m.get("content", "")) for m in last_messages
            if isinstance(m, dict) and m.get("role") == "system"
        )
        assert "git_state" not in combined_content


# ---------------------------------------------------------------------------
# E. Empty task context not injected; completed_work deduplication
# ---------------------------------------------------------------------------

def test_empty_task_context_not_injected(monkeypatch):
    """When all active_context fields are empty, no Structured task context message is sent."""
    captured: list[dict] = []

    def _fake_completion(**kwargs) -> dict:
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "hi back"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    result = run_agent_loop(
        prompt="hi",
        history=[{"role": "user", "content": "hi"}],
        task_context={"goal": "", "completed_work": [], "pending_work": []},
    )
    assert result["status"] == "completed"
    assert captured
    last_messages = captured[-1]["messages"]
    for msg in last_messages:
        if isinstance(msg, dict) and msg.get("role") == "system":
            content = str(msg.get("content", ""))
            assert "Structured task context" not in content or "{}" not in content


def test_completed_work_suppressed_after_commit_result(monkeypatch):
    """completed_work must not be re-injected when trailing batch has a commit result."""
    captured: list[dict] = []

    def _fake_completion(**kwargs) -> dict:
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    commit_call_id = "commit1"
    history = [
        {"role": "user", "content": "commit all"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": commit_call_id, "type": "function",
                 "function": {"name": "git_manage",
                              "arguments": json.dumps({"action": "commit", "stage_all": True,
                                                        "message": "add feature"})}},
            ],
        },
        {"role": "tool", "tool_call_id": commit_call_id,
         "content": json.dumps({"exit_code": 0, "stdout": "Created commit abc1234"})},
    ]

    result = run_agent_loop(
        prompt="commit all",
        history=history,
        task_context={
            "goal": "commit changes",
            "completed_work": ["Created commit abc1234"],
        },
    )
    assert result["status"] == "completed"
    assert captured
    last_messages = captured[-1]["messages"]
    for msg in last_messages:
        if isinstance(msg, dict) and msg.get("role") == "system":
            content = str(msg.get("content", ""))
            if "Structured task context" in content:
                assert "completed_work" not in content


# ---------------------------------------------------------------------------
# G. Auto-effort selection
# ---------------------------------------------------------------------------

def test_auto_effort_greeting_low(monkeypatch):
    """Pure greeting with no prior tools must produce reasoning_effort='low'."""
    captured: list[dict] = []

    def _fake_completion(**kwargs) -> dict:
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "hello"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    run_agent_loop(
        prompt="hi",
        history=[{"role": "user", "content": "hi"}],
    )
    assert captured
    effort = captured[-1].get("reasoning_effort")
    assert effort == "low", f"Expected 'low' for greeting, got {effort!r}"


def test_auto_effort_action_request_medium(monkeypatch):
    """A message with an action verb must produce reasoning_effort='medium'."""
    captured: list[dict] = []

    def _fake_completion(**kwargs) -> dict:
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    run_agent_loop(
        prompt="commit all",
        history=[{"role": "user", "content": "commit all"}],
    )
    assert captured
    effort = captured[-1].get("reasoning_effort")
    assert effort == "medium", f"Expected 'medium' for action request, got {effort!r}"


def test_auto_effort_prior_tools_forces_medium(monkeypatch):
    """When prior tool calls exist, effort must be 'medium' even for a short message."""
    captured: list[dict] = []

    def _fake_completion(**kwargs) -> dict:
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    run_agent_loop(
        prompt="ok",
        history=[
            {"role": "user", "content": "do something"},
            {"role": "assistant", "tool_calls": [
                {"id": "t1", "type": "function",
                 "function": {"name": "read_files", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "t1", "content": "{}"},
            {"role": "user", "content": "ok"},
        ],
    )
    assert captured
    effort = captured[-1].get("reasoning_effort")
    assert effort == "medium", f"Expected 'medium' when prior tools exist, got {effort!r}"
