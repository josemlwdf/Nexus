"""Regression tests for the session-523b0fd5 audit fixes (F2, F5, R1, R3).

Covers:
- Ingestion exemption: structured git_manage diff results pass through the
  provider tool message unsliced; other oversized tools still truncate.
- Context sync after tool batches: the next request carries the refreshed
  goal and a compact `git:` summary line.
- Fast-path completion: the assistant tool-call message stays byte-identical,
  a NEW assistant turn is appended, and assistant_message/status_change
  events are published.
- Dispatch-level boolean coercion.
- Subagent workspace propagation (R3) and subagent bool coercion.
"""

from __future__ import annotations

import json
import os

import pytest

import agent_backend.app.agent.loop as loop
from agent_backend.app.agent.loop import (
    _resolve_repo_root,
    _strip_greeting_exchanges,
    run_agent_loop,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tool_schema(name: str) -> dict:
    return {
        "name": name,
        "description": f"{name} tool",
        "inputSchema": {"type": "object", "properties": {}},
    }


def _call(name: str, args: dict, call_id: str = "call-1") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _ping_completion(content: str = "done"):
    def _fake(**_kwargs):
        return {"choices": [{"message": {"content": content}}]}

    return _fake


# ---------------------------------------------------------------------------
# 1. Ingestion exemption for budgeted git_manage diff dicts
# ---------------------------------------------------------------------------

def test_budgeted_git_diff_result_ingested_unsliced(monkeypatch):
    """A git_manage diff dict flagged response_budgeted must reach the provider
    tool message verbatim (never raw-string sliced mid-JSON)."""
    big_stdout = "d" * (30 * 1024)  # > 24 KB ingestion cap
    diff_result = {
        "stdout": big_stdout,
        "exit_code": 0,
        "mode": "both",
        "tracked_files": ["a.py"] * 100,
        "response_budgeted": True,
    }
    calls = {"n": 0}

    def _completion(**_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"choices": [{"message": {
                "content": "reviewing the diff",
                "tool_calls": [_call("git_manage", {"action": "diff", "mode": "both"}, "d1")],
            }}]}
        return {"choices": [{"message": {"content": "finished reviewing"}}]}

    monkeypatch.setattr(loop, "completion", _completion)

    result = run_agent_loop(
        prompt="review the changes",
        history=[{"role": "user", "content": "review the changes"}],
        tool_executor=lambda name, args: diff_result,
        is_parent_agent=False,
    )

    tool_msgs = [m for m in result["history"] if m.get("role") == "tool"]
    assert tool_msgs, "expected a tool result message"
    content = tool_msgs[0]["content"]
    assert "[tool output truncated at ingestion]" not in content, (
        "budgeted git diff must not be raw-string truncated at ingestion"
    )
    assert "d" * (30 * 1024) in content, "diff body must be preserved intact"


def test_non_git_large_result_still_truncated_at_ingestion(monkeypatch):
    """A non-git tool result > 8 KB must still be truncated at ingestion."""
    big = "r" * (9 * 1024)
    calls = {"n": 0}

    def _completion(**_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"choices": [{"message": {
                "content": "checking status",
                "tool_calls": [_call("git_manage", {"action": "status"}, "s1")],
            }}]}
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", _completion)

    result = run_agent_loop(
        prompt="check the git status in detail",
        history=[{"role": "user", "content": "check the git status in detail"}],
        tool_executor=lambda name, args: {"stdout": big},
        is_parent_agent=False,
    )
    tool_msgs = [m for m in result["history"] if m.get("role") == "tool"]
    assert tool_msgs
    assert "[tool output truncated at ingestion]" in tool_msgs[0]["content"]


# ---------------------------------------------------------------------------
# 2. Context sync after a tool batch
# ---------------------------------------------------------------------------

def test_context_refreshed_after_tool_batch(monkeypatch):
    """After a tool batch the loop re-reads the canonical store, so request 2
    carries the refreshed goal and a compact `git:` summary line."""
    store = {"goal": "commit all", "git_state": {
        "branch": "feature", "head": "abcdef1234567",
        "working_tree_clean": False,
        "modified_files": ["a.py", "b.py", "c.py"],
        "untracked_files": ["new_test.py"],
    }}
    # The store changes after the first (and only) tool batch executes.
    batches = {"n": 0}

    def provider():
        return dict(store), 0

    captured: list[dict] = []

    def _completion(**kwargs):
        captured.append(kwargs)
        if len(captured) == 1:
            return {"choices": [{"message": {
                "content": "checking status",
                "tool_calls": [_call("git_manage", {"action": "diff", "mode": "both"}, "g1")],
            }}]}
        return {"choices": [{"message": {"content": "all done"}}]}

    monkeypatch.setattr(loop, "completion", _completion)

    def _executor(name, args):
        # Mutate the canonical store as a tool side effect would.
        store["goal"] = "commit all reviewed changes"
        return {
            "stdout": "diff body",
            "exit_code": 0,
            "mode": "both",
            "response_budgeted": True,
            "git_state": dict(store["git_state"]),
        }

    result = run_agent_loop(
        prompt="commit all",
        history=[{"role": "user", "content": "commit all"}],
        task_context={"goal": "commit all"},
        task_context_provider=provider,
        tool_executor=_executor,
        is_parent_agent=False,
    )
    assert result["status"] == "completed"
    assert len(captured) >= 2, "expected a second request after the tool batch"

    second_messages = captured[1]["messages"]
    # The dynamic suffix is appended as a "[System] ..." user message.
    blob = "\n".join(
        str(m.get("content", "")) for m in second_messages if isinstance(m, dict)
    )
    assert "commit all reviewed changes" in blob, (
        "next request must see the refreshed goal from the canonical store"
    )
    assert "git:" in blob and "branch=feature" in blob, (
        "next request must carry the compact git state summary"
    )
    assert "modified=3" in blob


def test_unicode_logo_placeholder():
    """Guard against a stray non-ASCII marker in the summary path (sanity)."""
    summary = loop._git_state_summary({
        "branch": "main", "head": "0123456789abcdef",
        "working_tree_clean": True, "modified_files": [], "untracked_files": [],
    })
    assert summary.startswith("git: branch=main head=0123456 clean=true")
    assert "modified=0" in summary


# ---------------------------------------------------------------------------
# 4. Fast path: no history mutation, appended assistant turn, events
# ---------------------------------------------------------------------------

def test_fast_path_appends_assistant_message_and_emits_events(monkeypatch):
    """A terminal commit batch completes in one provider turn: the tool-call
    assistant message is unchanged, a NEW assistant message is appended, and
    assistant_message + status_change events are published."""
    commit_result = {
        "exit_code": 0,
        "sha": "abcdef1234567890",
        "files_committed": 2,
    }
    calls = {"n": 0}

    def _completion(**_kwargs):
        calls["n"] += 1
        return {"choices": [{"message": {
            "content": "Committed the reviewed change.",
            "tool_calls": [_call(
                "git_manage",
                {"action": "commit", "stage_all": True, "diff_reviewed": True, "message": "m"},
                "commit-1",
            )],
        }}]}

    monkeypatch.setattr(loop, "completion", _completion)
    events: list[dict] = []

    result = run_agent_loop(
        prompt="commit the reviewed changes",
        history=[{"role": "user", "content": "commit the reviewed changes"}],
        tool_executor=lambda name, args: commit_result,
        progress_publisher=events.append,
        is_parent_agent=False,
    )

    assert result["status"] == "completed"
    assert calls["n"] == 1, "fast path must skip the follow-up model turn"

    history = result["history"]
    # The assistant tool-call message must remain unmodified: dispatch moves its
    # content out (pre-existing behavior), and the fast path must NOT rewrite it
    # to carry the post-tool summary.
    tc_msgs = [
        m for m in history
        if m.get("role") == "assistant" and m.get("tool_calls")
    ]
    assert len(tc_msgs) == 1
    assert tc_msgs[0].get("content") in (None, ""), (
        "fast path must not inject the summary into the tool-call message"
    )
    assert "Committed" not in str(tc_msgs[0].get("content") or "")
    # A NEW assistant message follows the tool result (a tool_usage system event
    # may sit between them).
    roles = [m.get("role") for m in history]
    last_tool_idx = max(i for i, r in enumerate(roles) if r == "tool")
    trailing_assistants = [
        m for m in history[last_tool_idx + 1:] if m.get("role") == "assistant"
    ]
    assert trailing_assistants, (
        "fast path must append a new assistant message after the tool result"
    )
    assert "Committed" in str(trailing_assistants[-1].get("content"))

    event_types = [e.get("type") for e in events]
    assert "assistant_message" in event_types
    assert "status_change" in event_types
    status_events = [e for e in events if e.get("type") == "status_change"]
    assert status_events[-1].get("new_status") == "completed"


# ---------------------------------------------------------------------------
# 5. Dispatch-level boolean coercion
# ---------------------------------------------------------------------------

def test_dispatch_coerces_boolean_strings(monkeypatch):
    """String booleans from the model arrive at the executor as real bools."""
    received: dict = {}
    n = {"i": 0}

    def _completion(**_kwargs):
        n["i"] += 1
        if n["i"] > 1:
            return {"choices": [{"message": {"content": "done"}}]}
        return {"choices": [{"message": {
            "content": "working",
            "tool_calls": [_call(
                "git_manage",
                {"action": "diff", "mode": "both",
                 "stage_all": "true", "include_status": "false"},
                "c1",
            )],
        }}]}

    monkeypatch.setattr(loop, "completion", _completion)

    def _executor(name, args):
        received.update(args)
        return {"stdout": "x", "exit_code": 0, "response_budgeted": True}

    run_agent_loop(
        prompt="review the changes",
        history=[{"role": "user", "content": "review the changes"}],
        tool_executor=_executor,
        is_parent_agent=False,
    )
    assert received.get("stage_all") is True
    assert received.get("include_status") is False


# ---------------------------------------------------------------------------
# 6. R3 — subagent workspace propagation + subagent bool coercion
# ---------------------------------------------------------------------------

def test_resolve_repo_root_prefers_workspace(tmp_path):
    session_workspace = tmp_path / ".nexus" / "sessions" / "job-1"
    session_workspace.mkdir(parents=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    resolved = _resolve_repo_root({"workspace": str(repo)})
    assert os.path.realpath(resolved) == os.path.realpath(str(repo))


def test_resolve_repo_root_walks_session_workspace(tmp_path):
    repo = tmp_path / "repo"
    session_dir = repo / ".nexus" / "sessions" / "job-1"
    session_dir.mkdir(parents=True)
    resolved = _resolve_repo_root({"session_workspace": str(session_dir)})
    assert os.path.realpath(resolved) == os.path.realpath(str(repo))


def test_resolve_repo_root_falls_back_to_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    resolved = _resolve_repo_root({})
    assert os.path.realpath(resolved) == os.path.realpath(str(tmp_path))


def test_subagent_workspace_used_for_skill_resolution(tmp_path, monkeypatch):
    """A subagent run (session_context=None) with a non-default cwd resolves the
    repo root to that workspace — captured via the skills index build call."""
    repo = tmp_path / "subrepo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")

    seen_paths: list[str] = []
    real_build = loop.build_skills_index

    def _spy(path):
        seen_paths.append(path)
        return real_build(path)

    monkeypatch.setattr(loop, "build_skills_index", _spy)
    monkeypatch.setattr(loop, "completion", _ping_completion("done"))

    prev = os.getcwd()
    try:
        os.chdir(repo)
        run_agent_loop(
            prompt="implement the feature in this repository now",
            history=[{"role": "user", "content": "implement the feature in this repository now"}],
            session_context=None,
            is_parent_agent=True,
            mode="agent",
        )
    finally:
        os.chdir(prev)

    assert seen_paths, "skills index must be built for a coding task"
    assert os.path.realpath(seen_paths[-1]) == os.path.realpath(str(repo)), (
        "subagent workspace must be the repo root passed to build_skills_index"
    )


_COERCION_PROBE_CALLS: list[dict] = []


def _coercion_probe_tool(**kwargs):
    """Module-level tool callable (worker-eligible) recording received kwargs."""
    _COERCION_PROBE_CALLS.append(dict(kwargs))
    return {"ok": True}


def test_subagent_call_tool_coerces_bool_strings(monkeypatch):
    """subagents/loop.py::_call_tool must normalize string booleans before exec."""
    from agent_backend.app.tools.lib.utils.subagents import loop as sub_loop

    # Force the in-process thread path so the callable runs in this process
    # (the worker path would run it in a child and hide the argument snapshot).
    monkeypatch.setattr(sub_loop, "_is_worker_eligible", lambda _fn: False)

    _COERCION_PROBE_CALLS.clear()
    sub_loop._call_tool(
        _coercion_probe_tool,
        {"include_status": "true", "stage_all": "false"},
        tool_name="git_manage",
    )
    assert len(_COERCION_PROBE_CALLS) == 1
    received = _COERCION_PROBE_CALLS[0]
    assert received.get("include_status") is True
    assert received.get("stage_all") is False


# ---------------------------------------------------------------------------
# Greeting-history stripping (unit-level sanity)
# ---------------------------------------------------------------------------

def test_strip_greeting_exchanges_drops_leading_pair():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hi! I'm NEXUS, your assistant."},
        {"role": "user", "content": "fix the parser bug"},
    ]
    _strip_greeting_exchanges(messages)
    assert messages == [{"role": "user", "content": "fix the parser bug"}]


def test_strip_greeting_exchanges_never_drops_only_exchange():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hi! I'm NEXUS."},
    ]
    _strip_greeting_exchanges(messages)
    assert len(messages) == 2


def test_strip_greeting_exchanges_keeps_tool_replies():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [_call("git_manage", {"action": "status"})]},
        {"role": "user", "content": "fix the bug"},
    ]
    _strip_greeting_exchanges(messages)
    assert len(messages) == 3
