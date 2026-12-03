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
from agent_backend.app.agent.loop import (
    _to_litellm_tool_schemas,
    reset_session_stability,
    run_agent_loop,
)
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

def test_router_alias_excluded_from_model_schemas():
    """The legacy router alias get_tool_schema must not appear in provider schemas."""
    hidden = _make_mcp_tool(
        "get_tool_schema",
        _ROUTER_ONLY_GUIDANCE + " Returns schema for a named tool.",
    )
    visible = _make_mcp_tool("read_files", "Read project files.")

    schemas, _ = _to_litellm_tool_schemas([hidden, visible])
    names = _tool_names(schemas)

    assert "get_tool_schema" not in names
    assert "read_files" in names


def test_router_guidance_prefix_is_stripped_not_dropped():
    """A real native tool whose published description carries the router-guidance
    prefix (as _published_description adds for every non-public tool) must be
    kept with the prefix stripped — dropping it silently removed the tool and
    caused the P0 Tier-1 availability regression."""
    tool = _make_mcp_tool(
        "read_files",
        _ROUTER_ONLY_GUIDANCE + " Read project files.",
    )
    schemas, _ = _to_litellm_tool_schemas([tool])
    names = _tool_names(schemas)
    assert "read_files" in names
    desc = next(s["function"]["description"] for s in schemas if s["function"]["name"] == "read_files")
    assert not desc.startswith(_ROUTER_ONLY_GUIDANCE)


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

def test_auto_effort_greeting_none(monkeypatch):
    """Pure greeting (agent mode, no goal) must produce reasoning_effort='none'."""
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
    assert effort == "none", f"Expected 'none' for greeting, got {effort!r}"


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
        prompt="proceed",
        history=[
            {"role": "user", "content": "do something"},
            {"role": "assistant", "tool_calls": [
                {"id": "t1", "type": "function",
                 "function": {"name": "read_files", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "t1", "content": "{}"},
            {"role": "user", "content": "proceed"},
        ],
    )
    assert captured
    effort = captured[-1].get("reasoning_effort")
    assert effort == "medium", f"Expected 'medium' when prior tools exist, got {effort!r}"


# ---------------------------------------------------------------------------
# H. Greeting gating: lean request, no session context, histories stripped
# ---------------------------------------------------------------------------

def test_greeting_request_omits_session_context(monkeypatch):
    """Greeting turns must not receive the structured session-context message."""
    captured: list[dict] = []

    def _fake_completion(**kwargs) -> dict:
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "hi there"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    run_agent_loop(
        prompt="hi",
        history=[{"role": "user", "content": "hi"}],
        session_context={
            "workspace": "D:/nexus",
            "project_context": "x" * 4000,
            "session_workspace": "D:/nexus/.nexus/sessions/j1",
        },
    )
    assert captured
    blob = "\n".join(
        str(m.get("content", "")) for m in captured[-1]["messages"]
        if isinstance(m, dict) and m.get("role") == "system"
    )
    assert "Structured session context" not in blob
    # Greeting request stays lean.
    total = sum(len(str(m.get("content", ""))) for m in captured[-1]["messages"])
    assert total < 1500, f"greeting request too large: {total} chars"


def test_coding_turn_strips_leading_greeting_exchange(monkeypatch):
    """A coding request that follows a greeting must not carry the greeting pair."""
    captured: list[dict] = []

    def _fake_completion(**kwargs) -> dict:
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hi! I'm NEXUS, ready to help."},
        {"role": "user", "content": "fix the parser bug"},
    ]
    run_agent_loop(
        prompt="fix the parser bug",
        history=history,
    )
    assert captured
    contents = [
        str(m.get("content", "")) for m in captured[-1]["messages"]
        if isinstance(m, dict) and m.get("role") == "user"
    ]
    assert "hi" not in contents, "leading greeting user message must be stripped"
    assert any("fix the parser bug" in c for c in contents)


def test_fast_path_appends_new_assistant_turn(monkeypatch):
    """Fast-path completion keeps the tool-call message intact, appends a new
    assistant message, and emits assistant_message + status_change events."""
    captured: list[dict] = []
    events: list[dict] = []

    def _fake_completion(**kwargs) -> dict:
        captured.append(kwargs)
        return {"choices": [{"message": {
            "content": "Committed the reviewed change.",
            "tool_calls": [{
                "id": "commit-9",
                "type": "function",
                "function": {
                    "name": "git_manage",
                    "arguments": json.dumps({
                        "action": "commit", "stage_all": True,
                        "diff_reviewed": True, "message": "m",
                    }),
                },
            }],
        }}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    result = run_agent_loop(
        prompt="commit the reviewed changes",
        history=[{"role": "user", "content": "commit the reviewed changes"}],
        tool_executor=lambda name, args: {
            "exit_code": 0, "sha": "deadbeef1234567", "files_committed": 3,
        },
        progress_publisher=events.append,
    )
    assert result["status"] == "completed"
    assert len(captured) == 1, "fast path must not make a second provider request"

    hist = result["history"]
    tc_msgs = [m for m in hist if m.get("role") == "assistant" and m.get("tool_calls")]
    assert tc_msgs, "expected the assistant tool-call message in history"
    # Dispatch moves the narration out of the tool-call message; the fast path
    # must not inject the summary back into it.
    assert "Committed" not in str(tc_msgs[0].get("content") or "")
    roles = [m.get("role") for m in hist]
    last_tool = max(i for i, r in enumerate(roles) if r == "tool")
    # A tool_usage system event may sit between the tool result and the summary;
    # the fast-path summary is the final assistant turn after the tool result.
    tail_assistants = [
        m for m in hist[last_tool + 1:] if m.get("role") == "assistant"
    ]
    assert tail_assistants, "fast path must append an assistant message after the tool result"
    assert "Committed" in str(tail_assistants[-1].get("content"))

    types = [e.get("type") for e in events]
    assert "assistant_message" in types
    assert "status_change" in types


# ---------------------------------------------------------------------------
# H. Prefix cache stability (audit: byte-identical tools + messages[0..4])
# ---------------------------------------------------------------------------

def test_request_prefix_is_byte_identical_across_tool_turns(monkeypatch):
    """The audited caching win: between consecutive requests of one turn the
    provider payload's tool schemas and leading messages must be byte-identical
    so the prefix KV cache is reused. Only the dynamic tail may change."""
    from agent_backend.app.agent.toolset_tiers import TIER_1_TOOLS  # noqa: F401

    captured: list[dict] = []
    turn = {"n": 0}

    def _fake_completion(**kwargs) -> dict:
        captured.append(kwargs)
        turn["n"] += 1
        if turn["n"] == 1:
            # First request: model asks for the diff (a git-intent turn keeps
            # git_manage promoted, so tools[] is unchanged on the next request).
            return {"choices": [{"message": {
                "content": "",
                "tool_calls": [{
                    "id": "diff-1",
                    "type": "function",
                    "function": {
                        "name": "git_manage",
                        "arguments": json.dumps({"action": "diff", "mode": "both"}),
                    },
                }],
            }}]}
        # Second request: finish normally.
        return {"choices": [{"message": {"content": "Reviewed the diff."}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    result = run_agent_loop(
        prompt="commit all",
        history=[{"role": "user", "content": "commit all"}],
        tool_executor=lambda name, args: {
            "exit_code": 0, "mode": "both", "stdout": "=== diff ===\n",
            "response_budgeted": True, "truncated_files": [],
        },
    )
    assert result["status"] in ("completed", "needs_llm")
    assert len(captured) >= 2, "expected at least two provider requests"

    first, second = captured[0], captured[1]
    # Tool schemas are sorted deterministically and must not shift between turns
    # when no promotion/demotion happened.
    assert json.dumps(first.get("tools"), sort_keys=True) == json.dumps(
        second.get("tools"), sort_keys=True
    ), "tool schemas must stay byte-identical across consecutive requests"

    # The static system prompt (frozen per turn) is byte-identical. History is
    # append-only, so request 2's messages extend request 1's on the tail only;
    # the audited 4,960-token cacheable prefix is exactly this stable head.
    fm, sm = first["messages"], second["messages"]
    assert sm[: len(fm)] == fm or (
        json.dumps(sm[0], sort_keys=True) == json.dumps(fm[0], sort_keys=True)
        and len(sm) > len(fm)
    ), "request 2 must extend request 1's messages without rewriting the head"
    assert json.dumps(fm[0], sort_keys=True) == json.dumps(sm[0], sort_keys=True), (
        "system prompt (static prefix) must be byte-identical across requests"
    )


# ---------------------------------------------------------------------------
# H. Cross-turn prefix cache stability (Workstream 3)
# ---------------------------------------------------------------------------

def _stability_schema(name: str) -> dict:
    return {
        "server": "nexus-native",
        "name": name,
        "tool_id": name,
        "inputSchema": {"type": "object", "properties": {}},
        "description": f"{name} tool",
    }


def test_cross_turn_prefix_is_byte_identical_after_git_promotion(monkeypatch):
    """Three user turns (commit all → summarize → push) must send the same
    tools[] and messages[0]. git_manage is promoted by the git intent on turn 1
    and must NEVER be demoted when later prompts lack git keywords; the
    AVAILABLE ON DEMAND membership and instruction modules stay frozen too."""
    reset_session_stability()
    captured: list[dict] = []

    def _fake_completion(**kwargs) -> dict:
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    schemas = [
        _stability_schema(name)
        for name in (
            "read_files", "apply_edits", "terminal_exec",
            "git_manage", "web_search", "code_intel",
        )
    ]
    # Conversation identity is job_id/session_workspace — never the shared
    # repository workspace path (which would leak state between conversations).
    session_context = {"job_id": "job-prefix-stability", "workspace": "D:/nexus"}

    history: list[dict] = []
    for prompt in ("commit all", "summarize the work", "push the changes"):
        history = history + [{"role": "user", "content": prompt}]
        result = run_agent_loop(
            prompt=prompt,
            history=history,
            mcp_tool_schemas=schemas,
            session_context=session_context,
        )
        assert result["status"] == "completed"
        history = result["history"]

    assert len(captured) == 3, f"expected one request per turn, got {len(captured)}"

    tools_blobs = [json.dumps(c.get("tools"), sort_keys=True) for c in captured]
    assert tools_blobs[0] == tools_blobs[1] == tools_blobs[2], (
        "tools[] must stay byte-identical across all turns of a session"
    )

    system_blobs = [
        json.dumps(c["messages"][0], sort_keys=True) for c in captured
    ]
    assert system_blobs[0] == system_blobs[1] == system_blobs[2], (
        "messages[0] (system prefix) must stay byte-identical across turns"
    )

    for index, c in enumerate(captured):
        names = {t["function"]["name"] for t in c.get("tools") or []}
        assert "git_manage" in names, (
            f"git_manage was demoted on turn {index + 1} after being promoted"
        )

    # The promotion is sticky for the rest of the session, not just this run.
    assert "git_manage" in loop._sticky_promoted_for("job:job-prefix-stability")
    reset_session_stability()
