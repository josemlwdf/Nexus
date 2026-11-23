"""Only Nexus utilities and Handy Coder proxy tools are provider callable."""

from __future__ import annotations

import json

from agent_backend.app.agent import loop


def _schemas() -> list[dict]:
    names = [
        "get_capabilities",
        "get_tool_details",
        "invoke_tool",
        "read_file",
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


def test_provider_sees_five_functions_and_routing_guidance(monkeypatch) -> None:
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
        "update_task_context",
        "mcp_handy_coder_get_capabilities",
        "mcp_handy_coder_get_tool_details",
        "mcp_handy_coder_invoke_tool",
    ]
    system_text = "\n".join(
        item["content"] for item in observed["messages"] if item["role"] == "system"
    )


def test_underlying_direct_call_is_normalized_and_proxy_invocation_dispatches(monkeypatch) -> None:
    provider_calls = 0
    executed: list[tuple[str, dict]] = []
    observed: list[list[dict]] = []

    def fake_completion(**kwargs):
        nonlocal provider_calls
        observed.append(kwargs["messages"])
        provider_calls += 1
        target = "read_file" if provider_calls == 1 else "invoke_tool"
        arguments = (
            {"path": "./README.md", "encoding": "utf-8"}
            if target == "read_file"
            else {"tool_name": "read_file", "arguments": {"path": "./README.md", "encoding": "utf-8"}}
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
    assert executed == [
        (json.dumps(["handy-coder", "invoke_tool"]), {
            "tool_name": "read_file", "arguments": {"path": "./README.md", "encoding": "utf-8"}
        }),
        (json.dumps(["handy-coder", "invoke_tool"]), {
            "tool_name": "read_file", "arguments": {"path": "./README.md", "encoding": "utf-8"}
        }),
    ]


def test_unknown_handy_coder_name_is_rejected_and_other_server_routes_normally(monkeypatch) -> None:
    schemas = _schemas() + [{
        "server": "filesystem", "name": "read_files",
        "tool_id": json.dumps(["filesystem", "read_files"]),
        "inputSchema": {"type": "object", "properties": {}},
    }]
    executed: list[tuple[str, dict]] = []
    provider_calls = 0
    observed: list[list[dict]] = []

    def fake_completion(**kwargs):
        nonlocal provider_calls
        observed.append(kwargs["messages"])
        provider_calls += 1
        target = "unknown_action" if provider_calls == 1 else "mcp_filesystem_read_files"
        args = {"path": "x"}
        if provider_calls <= 2:
            return {"choices": [{"message": {"tool_calls": [{
                "id": f"call-{provider_calls}", "type": "function",
                "function": {"name": target, "arguments": json.dumps(args)},
            }]}}]}
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    loop.run_agent_loop(
        prompt="route", history=[{"role": "user", "content": "route"}],
        mcp_tool_schemas=schemas,
        tool_executor=lambda name, args: executed.append((name, args)) or {"ok": True},
    )
    assert executed == [(json.dumps(["filesystem", "read_files"]), {"path": "x"})]
    rejected = next(item for item in observed[1] if item.get("role") == "tool")
    assert "not a provider-callable tool" in rejected["content"]


def test_parent_agent_restriction_applies_to_normalized_direct_action(monkeypatch) -> None:
    executed: list[tuple[str, dict]] = []

    provider_calls = 0

    def fake_completion(**kwargs):
        nonlocal provider_calls
        provider_calls += 1
        if provider_calls == 1:
            return {"choices": [{"message": {"tool_calls": [{
                "id": "call-1", "type": "function",
                "function": {"name": "list_dir", "arguments": '{"path":"."}'},
            }]}}]}
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = loop.run_agent_loop(
        prompt="list", history=[{"role": "user", "content": "list"}],
        mcp_tool_schemas=_schemas(), tool_executor=lambda name, args: executed.append((name, args)),
        is_parent_agent=True,
    )
    assert executed == []
    assert any("Only subagents" in str(item.get("content", "")) for item in result["history"] if item.get("role") == "tool")


def test_published_invoke_alias_is_restricted_for_parent_agent(monkeypatch) -> None:
    executed = []
    requests = 0

    def fake_completion(**kwargs):
        nonlocal requests
        requests += 1
        if requests == 1:
            return {"choices": [{"message": {"tool_calls": [{
                "id": "alias-parent", "type": "function",
                "function": {"name": "mcp_handy_coder_invoke_tool", "arguments": "{}"},
            }]}}]}
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = loop.run_agent_loop(
        prompt="coordinate", history=[{"role": "user", "content": "coordinate"}],
        mcp_tools=["invoke_tool", "get_capabilities", "get_tool_details"],
        is_parent_agent=True,
        tool_executor=lambda name, args: executed.append((name, args)),
    )

    assert executed == []
    assert any(
        "Only subagents" in str(item.get("content", ""))
        for item in result["history"] if item.get("role") == "tool"
    )


def test_published_invoke_alias_is_recognized_in_persisted_failures() -> None:
    call_id = "old-alias-failure"
    history = [
        {"role": "assistant", "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {
                "name": "mcp_handy_coder_invoke_tool",
                "arguments": json.dumps({"tool_name": "read_files", "arguments": {"path": "x"}}),
            },
        }]},
        {"role": "tool", "tool_call_id": call_id,
         "content": '{"error_code":"operational_failure","error":"failed"}'},
    ]

    assert loop._failed_nested_call_keys(history) == {
        ("read_files", '{"path":"x"}'): 2
    }
