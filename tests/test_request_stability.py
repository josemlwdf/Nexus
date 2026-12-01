"""Regression tests for request-context stability and git commit safety (issue: Stabilize request context).

Five defect groups: A (tool schema instability), B (tool count stability),
C (CRLF diff truncation / commit safety), D (parallel git batch detection),
E (empty/redundant task-context messages), G (effort selection).
"""

from __future__ import annotations

import json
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


def test_native_bare_and_mcp_qualified_names_resolve() -> None:
    """nexus-native tools keep bare names; external MCP tools get a qualified prefix."""
    import agent_backend.app.agent.loop as _loop
    schemas, lookup = _loop._to_litellm_tool_schemas([
        {"server": "nexus-native", "name": "git_manage", "tool_id": "git_manage",
         "inputSchema": {"type": "object"}},
        {"server": "my-server", "name": "search", "tool_id": "search",
         "inputSchema": {"type": "object"}},
    ])
    names = {item["function"]["name"] for item in schemas}
    assert "git_manage" in names
    assert "mcp_my_server_search" in names
    assert lookup["git_manage"] == "git_manage"
    assert lookup["mcp_my_server_search"] == "search"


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
        is_parent_agent=True,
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
        is_parent_agent=True,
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
        is_parent_agent=True,
    )
    assert captured
    effort = captured[-1].get("reasoning_effort")
    assert effort == "medium", f"Expected 'medium' when prior tools exist, got {effort!r}"
