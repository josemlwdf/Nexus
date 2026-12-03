"""Tests for task-scoped conversation-history selection.

Persistence is comprehensive; the LLM request context is selective.  These
tests assert on the serialized request payload (not just database rows) and on
the fact that durable history is never modified by selection.
"""

from __future__ import annotations

import json

import pytest

import agent_backend.app.agent.loop as loop
from agent_backend.app.agent.context_selection import (
    is_greeting_or_small_talk,
    select_history_for_request,
    split_turn_groups,
)


def _call(call_id: str, name: str = "git_manage", args: dict | None = None) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args or {"action": "status"})},
    }


# ---------------------------------------------------------------------------
# Unit: grouping
# ---------------------------------------------------------------------------

def test_split_turn_groups_anchors_on_user_messages():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "fix it"},
        {"role": "assistant", "content": "", "tool_calls": [_call("c1")]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {"role": "assistant", "content": "done"},
    ]
    groups = split_turn_groups(messages)
    assert [len(group) for group in groups] == [2, 4]


def test_greeting_detection_accepts_punctuation_and_rejects_tasks():
    assert is_greeting_or_small_talk("Hi!")
    assert is_greeting_or_small_talk("thanks, ok")
    assert not is_greeting_or_small_talk("commit all")
    assert not is_greeting_or_small_talk("")


# ---------------------------------------------------------------------------
# Unit: selection rules
# ---------------------------------------------------------------------------

def test_selection_drops_greeting_exchange_anywhere():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello! How can I help you today?"},
        {"role": "user", "content": "commit all"},
    ]
    selected = select_history_for_request(messages, active_text="commit all")
    assert selected == [{"role": "user", "content": "commit all"}]


def test_selection_drops_trivial_chat_but_keeps_relevant_work():
    messages = [
        {"role": "user", "content": "fix the parser bug"},
        {"role": "assistant", "content": "Patched parser.py line 40."},
        {"role": "user", "content": "nice, thanks"},
        {"role": "assistant", "content": "You're welcome!"},
        {"role": "user", "content": "now fix the parser memory leak"},
    ]
    selected = select_history_for_request(messages, active_text="fix the parser memory leak")
    contents = [m["content"] for m in selected]
    assert "fix the parser bug" in contents  # overlapping task retained
    assert "nice, thanks" not in contents  # small talk dropped
    assert "You're welcome!" not in contents


def test_selection_drops_unrelated_completed_task():
    messages = [
        {"role": "user", "content": "rename the database migration"},
        {"role": "assistant", "content": "Migration renamed."},
        {"role": "user", "content": "commit all"},
    ]
    selected = select_history_for_request(messages, active_text="commit all")
    assert selected == [{"role": "user", "content": "commit all"}]


def test_selection_keeps_most_recent_tool_turn_for_follow_up():
    messages = [
        {"role": "user", "content": "run the deployment script"},
        {"role": "assistant", "content": "Running."},
        {"role": "user", "content": "do it"},
    ]
    selected = select_history_for_request(messages, active_text="do it")
    contents = [m["content"] for m in selected]
    assert "run the deployment script" in contents
    assert contents[-1] == "do it"


def test_selection_keeps_prior_turn_when_compiled_state_references_it():
    messages = [
        {"role": "user", "content": "rename widget to gizmo"},
        {"role": "assistant", "content": "Renamed widget to gizmo everywhere."},
        {"role": "user", "content": "commit all"},
    ]
    selected = select_history_for_request(
        messages,
        active_text="commit all",
        compiled_state={"pending_work": "verify the gizmo rename"},
    )
    assert any(m.get("role") == "user" and m.get("content") == "rename widget to gizmo" for m in selected)


def test_selection_keeps_incomplete_group():
    messages = [
        {"role": "user", "content": "list the changed files"},
        {"role": "assistant", "content": "", "tool_calls": [_call("c9")]},
        {"role": "user", "content": "commit all"},
    ]
    selected = select_history_for_request(messages, active_text="commit all")
    # The pending tool call cannot be dropped (it would orphan nothing, but the
    # group is incomplete and the model may still need the call shape).
    assert any(m.get("role") == "assistant" and m.get("tool_calls") for m in selected)


def test_selection_never_mutates_input():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "commit all"},
    ]
    before = [dict(m) for m in messages]
    select_history_for_request(messages, active_text="commit all")
    assert messages == before


# ---------------------------------------------------------------------------
# Integration: serialized request payload
# ---------------------------------------------------------------------------

@pytest.fixture()
def captured_requests(monkeypatch):
    captured: list[dict] = []

    def _fake_completion(**kwargs) -> dict:
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)
    return captured


def _request_contents(captured: list[dict], role: str | None = None) -> list[str]:
    contents: list[str] = []
    for message in captured[-1]["messages"]:
        if not isinstance(message, dict):
            continue
        if role is not None and message.get("role") != role:
            continue
        contents.append(str(message.get("content", "")))
    return contents


def test_unrelated_task_request_omits_previous_greeting(captured_requests):
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello! How can I help you today?"},
    ]
    loop.run_agent_loop(
        prompt="commit all",
        history=history + [{"role": "user", "content": "commit all"}],
    )
    assert captured_requests
    user_contents = _request_contents(captured_requests, "user")
    assert not any("Hello! How can I help you today?" in c for c in user_contents)
    assert not any(c.strip() == "hi" for c in user_contents)
    assert any("commit all" in c for c in user_contents)


def test_completed_unrelated_tasks_are_excluded_from_context(captured_requests):
    history = [
        {"role": "user", "content": "rename the database migration"},
        {"role": "assistant", "content": "Migration renamed."},
        {"role": "user", "content": "now commit all"},
    ]
    loop.run_agent_loop(prompt="now commit all", history=history)
    blob = "\n".join(_request_contents(captured_requests))
    assert "rename the database migration" not in blob
    assert "Migration renamed." not in blob


def test_relevant_prior_task_is_retained(captured_requests):
    history = [
        {"role": "user", "content": "fix the parser bug"},
        {"role": "assistant", "content": "Patched parser.py line 40."},
        {"role": "user", "content": "now fix the parser memory leak"},
    ]
    loop.run_agent_loop(prompt="now fix the parser memory leak", history=history)
    blob = "\n".join(_request_contents(captured_requests))
    assert "Patched parser.py line 40." in blob


def test_durable_history_is_untouched_by_selection(captured_requests):
    updates: list[list[dict]] = []
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello! How can I help you today?"},
        {"role": "user", "content": "commit all"},
    ]
    loop.run_agent_loop(
        prompt="commit all",
        history=history,
        history_updater=updates.append,
    )
    assert updates
    persisted = updates[-1]
    assert {"role": "user", "content": "hi"} in persisted
    assert {"role": "assistant", "content": "Hello! How can I help you today?"} in persisted


def test_compiled_specification_is_still_sent(captured_requests):
    compiled = {"goal": "commit all", "criteria": ["all tests pass"]}
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "commit all"},
    ]
    loop.run_agent_loop(
        prompt="commit all",
        history=history,
        compiled_state=compiled,
    )
    blob = "\n".join(_request_contents(captured_requests))
    assert "Compiled task specification" in blob
    assert "all tests pass" in blob


def test_greeting_turn_stays_lean(captured_requests):
    history = [
        {"role": "user", "content": "hi"},
    ]
    loop.run_agent_loop(prompt="hi", history=history)
    total = sum(len(c) for c in _request_contents(captured_requests))
    assert total < 1500
