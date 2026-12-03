"""Provider requests never contain consecutive user messages."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop
from agent_backend.app.agent.loop import _provider_messages, run_agent_loop


def _roles(messages: list[dict]) -> list[str]:
    return [m["role"] for m in messages]


def test_system_event_after_user_is_merged_into_one_user_turn():
    messages = [
        {"role": "system", "content": "prefix"},
        {"role": "user", "content": "fix the bug"},
        {"role": "system", "content": "Compiled task specification: {}"},
    ]
    result = _provider_messages(messages)
    assert _roles(result) == ["system", "user"]
    assert result[1]["content"] == "fix the bug\n\n[System] Compiled task specification: {}"


def test_queued_steering_messages_collapse():
    messages = [
        {"role": "system", "content": "prefix"},
        {"role": "user", "content": "first"},
        {"role": "system", "content": "context"},
        {"role": "user", "content": "steer one"},
        {"role": "user", "content": "steer two"},
    ]
    result = _provider_messages(messages)
    assert _roles(result) == ["system", "user"]
    assert result[1]["content"].split("\n\n") == ["first", "[System] context", "steer one", "steer two"]


def test_assistant_and_tool_pairing_is_preserved():
    call = {"id": "c1", "type": "function", "function": {"name": "read_files", "arguments": "{}"}}
    messages = [
        {"role": "system", "content": "prefix"},
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {"role": "system", "content": "event"},
        {"role": "user", "content": "steer"},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "next"},
    ]
    result = _provider_messages(messages)
    assert _roles(result) == ["system", "user", "assistant", "tool", "user", "assistant", "user"]
    assert result[2]["tool_calls"] == [call]
    assert result[3]["tool_call_id"] == "c1"
    assert result[4]["content"] == "[System] event\n\nsteer"


def test_non_text_user_content_is_not_merged():
    blocks = [{"type": "text", "text": "image prompt"}]
    messages = [
        {"role": "system", "content": "prefix"},
        {"role": "user", "content": blocks},
        {"role": "user", "content": "more"},
    ]
    assert _roles(_provider_messages(messages)) == ["system", "user", "user"]


def test_full_request_with_steering_has_no_adjacent_user_messages(monkeypatch):
    captured: list[list[dict]] = []

    def completion(**kwargs):
        captured.append(kwargs["messages"])
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", completion)
    delivered = {"done": False}

    def consume(history):
        if delivered["done"]:
            return history
        delivered["done"] = True
        return history + [
            {"role": "user", "content": "also update the changelog"},
            {"role": "user", "content": "and bump the version"},
        ]

    run_agent_loop(
        prompt="update the docs",
        history=[{"role": "user", "content": "update the docs"}],
        task_context={"goal": "update the docs", "pending_work": ["docs"]},
        compiled_state={"goal": "Refresh documentation", "constraints": ["no code changes"]},
        steering_message_consumer=consume,
        tool_executor=lambda *_a: {"ok": True},
    )
    for request in captured:
        roles = _roles(request)
        assert all(not (a == b == "user") for a, b in zip(roles, roles[1:])), roles
