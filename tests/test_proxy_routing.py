"""Only Nexus utilities and Handy Coder proxy tools are provider callable."""

from __future__ import annotations

import json

from agent_backend.app.agent import loop


def _schemas() -> list[dict]:
    names = [
        "get_capabilities",
        "get_tool_details",
        "invoke_tool",
        "list_dir",
        "read_files",
        "unknown_operation",
    ]
    return [
        {
            "server": "handy-coder",
            "name": name,
            "tool_id": json.dumps(["handy-coder", name]),
            "inputSchema": {"type": "object", "properties": {}},
        }
        for name in names
    ]


def test_provider_sees_only_six_functions_and_routing_guidance(monkeypatch) -> None:
    observed: dict = {}

    def fake_completion(**kwargs):
        observed.update(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    loop.run_agent_loop(
        prompt="inspect",
        history=[{"role": "user", "content": "inspect"}],
        mcp_tool_schemas=_schemas(),
        is_parent_agent=False,
    )

    assert [item["function"]["name"] for item in observed["tools"]] == [
        "ask_question",
        "send_message",
        "update_scratchpad",
        "get_capabilities",
        "get_tool_details",
        "invoke_tool",
    ]
    system_text = "\n".join(
        item["content"] for item in observed["messages"] if item["role"] == "system"
    )
    assert "not callable functions" in system_text
    assert "only through invoke_tool" in system_text


def test_underlying_direct_call_is_rejected_but_proxy_invocation_dispatches(monkeypatch) -> None:
    provider_calls = 0
    executed: list[tuple[str, dict]] = []
    observed: list[list[dict]] = []

    def fake_completion(**kwargs):
        nonlocal provider_calls
        observed.append(kwargs["messages"])
        provider_calls += 1
        target = "list_dir" if provider_calls == 1 else "invoke_tool"
        arguments = (
            {"path": "."}
            if target == "list_dir"
            else {"tool_name": "list_dir", "arguments": {"path": "."}}
        )
        if provider_calls <= 2:
            return {"choices": [{"message": {"tool_calls": [{
                "id": f"call-{provider_calls}",
                "type": "function",
                "function": {"name": target, "arguments": json.dumps(arguments)},
            }]}}]}
        return {"choices": [{"message": {"content": "done"}}]}

    def execute(name: str, arguments: dict) -> dict:
        executed.append((name, arguments))
        return {"ok": True}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = loop.run_agent_loop(
        prompt="list files",
        history=[{"role": "user", "content": "list files"}],
        mcp_tool_schemas=_schemas(),
        tool_executor=execute,
        is_parent_agent=False,
    )

    assert result["status"] == "completed"
    assert executed == [(json.dumps(["handy-coder", "invoke_tool"]), {
        "tool_name": "list_dir", "arguments": {"path": "."}
    })]
    first_tool_result = next(item for item in observed[1] if item.get("role") == "tool")
    assert "not a provider-callable tool" in first_tool_result["content"]
    assert "invoke_tool" in first_tool_result["content"]
