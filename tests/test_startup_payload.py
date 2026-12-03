"""Startup payload trimming + Nemotron thinking control (P2-1, P2-2)."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop
from agent_backend.app.agent.native_tool_client import NativeToolClient


def _client_schemas() -> list[dict]:
    return NativeToolClient(".").tool_schemas()


def _run_capture(monkeypatch, prompt: str, **kwargs) -> dict:
    captured: list[dict] = []

    def _completion(**kw) -> dict:
        captured.append(kw)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", _completion)
    loop.reset_session_stability()
    loop.run_agent_loop(
        prompt=prompt,
        history=[{"role": "user", "content": prompt}],
        mcp_tool_schemas=_client_schemas(),
        mode="agent",
        **kwargs,
    )
    loop.reset_session_stability()
    return captured[-1]


def test_hidden_alias_and_mode_ineligible_tools_absent_from_available_on_demand(
    monkeypatch,
) -> None:
    request = _run_capture(
        monkeypatch, "implement a new feature in the codebase"
    )
    system = "\n".join(
        str(m.get("content")) for m in request["messages"] if m.get("role") == "system"
    )
    if "AVAILABLE ON DEMAND" in system:
        assert "get_tool_schema" not in system
        assert "ask_question" not in system
        assert "generate_plan" not in system


def test_subagent_delegation_module_emitted_only_when_promoted(monkeypatch) -> None:
    modules = {"subagent_manage": "SUBAGENT MODULE TEXT"}
    plain = _run_capture(
        monkeypatch, "read one file", tool_instruction_modules=modules
    )
    delegated = _run_capture(
        monkeypatch, "delegate this to a subagent", tool_instruction_modules=modules
    )
    assert not any(
        m.get("role") == "system" and "SUBAGENT MODULE TEXT" == m.get("content")
        for m in plain["messages"]
    )
    assert any(
        m.get("role") == "system" and "SUBAGENT MODULE TEXT" == m.get("content")
        for m in delegated["messages"]
    )


def test_get_capabilities_is_deferred_not_tier1() -> None:
    from agent_backend.app.agent.toolset_tiers import TIER_1_TOOLS, TIER_2_TOOLS

    assert "get_capabilities" in TIER_2_TOOLS
    assert "get_capabilities" not in TIER_1_TOOLS


def test_nemotron_thinking_disabled_for_effort_none() -> None:
    kwargs: dict = {}
    loop._apply_nemotron_thinking(
        kwargs, "nvidia/nemotron-3.5-super-vl-120b-a12b", "none"
    )
    assert kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


def test_nemotron_thinking_left_alone_for_real_reasoning() -> None:
    kwargs: dict = {}
    loop._apply_nemotron_thinking(kwargs, "nvidia/nemotron-3.5", "medium")
    assert "extra_body" not in kwargs


def test_non_nemotron_model_never_gets_thinking_flag() -> None:
    kwargs: dict = {}
    loop._apply_nemotron_thinking(kwargs, "gpt-4o", "none")
    assert "extra_body" not in kwargs


def test_greeting_history_is_stripped_before_coding_turn(monkeypatch) -> None:
    captured: list[dict] = []

    def _completion(**kw) -> dict:
        captured.append(kw)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", _completion)
    loop.reset_session_stability()
    history = [
        {"role": "user", "content": "Hi!"},
        {"role": "assistant", "content": "Hello! How can I help?"},
        {"role": "user", "content": "implement the parser fix"},
    ]
    loop.run_agent_loop(
        prompt="implement the parser fix",
        history=history,
        mcp_tool_schemas=_client_schemas(),
        mode="agent",
    )
    loop.reset_session_stability()
    sent = captured[-1]["messages"]
    joined = " ".join(str(m.get("content")) for m in sent if m.get("role") == "user")
    assert "Hi!" not in joined
    assert "implement the parser fix" in joined
