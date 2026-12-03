"""Native tool routing: nexus-native tools are provider-callable directly."""

from __future__ import annotations

import json

from agent_backend.app.agent import loop


def _native_schemas(names: list[str] | None = None) -> list[dict]:
    if names is None:
        names = ["get_capabilities", "get_tool_details", "read_files", "list_dir"]
    return [
        {
            "server": "nexus-native",
            "name": name,
            "tool_id": name,
            "inputSchema": {"type": "object", "properties": {}},
        }
        for name in names
    ]


def test_tier2_get_capabilities_is_deferred_by_default(monkeypatch) -> None:
    """get_capabilities is Tier-2: withheld from tools[] and advertised on demand."""
    observed: dict = {}

    def fake_completion(**kwargs):
        observed.update(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    loop.run_agent_loop(
        prompt="inspect",
        history=[{"role": "user", "content": "inspect"}],
        mcp_tool_schemas=_native_schemas(["get_capabilities", "get_tool_details"]),
    )

    names = [item["function"]["name"] for item in observed["tools"]]
    assert "get_tool_details" in names
    assert "get_capabilities" not in names
    system = observed["messages"][0]["content"]
    assert "get_capabilities" in system


def test_native_tool_direct_call_dispatches_to_executor(monkeypatch) -> None:
    """The executor receives the native tool name and arguments directly."""
    provider_calls = 0
    executed: list[tuple[str, dict]] = []

    def fake_completion(**kwargs):
        nonlocal provider_calls
        provider_calls += 1
        if provider_calls == 1:
            return {"choices": [{"message": {"tool_calls": [{
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "mcp_nexus_native_read_files",
                    "arguments": json.dumps({"path": "./README.md"}),
                },
            }]}}]}
        return {"choices": [{"message": {"content": "done"}}]}

    def execute(name: str, arguments: dict) -> dict:
        executed.append((name, arguments))
        return {"content": "file content"}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = loop.run_agent_loop(
        prompt="read file",
        history=[{"role": "user", "content": "read file"}],
        mcp_tool_schemas=_native_schemas(["get_capabilities", "read_files"]),
        tool_executor=execute,
    )

    assert result["status"] == "completed"
    assert executed == [("read_files", {"path": "./README.md"})]


def test_unknown_tool_returns_error_with_discovery_guidance(monkeypatch) -> None:
    """Unknown tool calls receive an error suggesting get_capabilities."""
    executed: list = []
    provider_calls = 0

    def fake_completion(**kwargs):
        nonlocal provider_calls
        provider_calls += 1
        if provider_calls == 1:
            return {"choices": [{"message": {"tool_calls": [{
                "id": "call-1", "type": "function",
                "function": {"name": "unknown_action", "arguments": "{}"},
            }]}}]}
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = loop.run_agent_loop(
        prompt="route", history=[{"role": "user", "content": "route"}],
        mcp_tool_schemas=_native_schemas(["get_capabilities"]),
        tool_executor=lambda name, args: executed.append((name, args)) or {"ok": True},
    )
    assert executed == []
    tool_responses = [
        item for item in result["history"]
        if item.get("role") == "tool"
    ]
    assert tool_responses
    assert "get_capabilities" in tool_responses[0].get("content", "")


def test_other_mcp_server_routes_normally_alongside_native(monkeypatch) -> None:
    """Non-native servers route normally alongside nexus-native tools."""
    schemas = _native_schemas(["get_capabilities"]) + [{
        "server": "filesystem", "name": "read_files",
        "tool_id": json.dumps(["filesystem", "read_files"]),
        "inputSchema": {"type": "object", "properties": {}},
    }]
    executed: list = []
    provider_calls = 0

    def fake_completion(**kwargs):
        nonlocal provider_calls
        provider_calls += 1
        if provider_calls == 1:
            return {"choices": [{"message": {"tool_calls": [{
                "id": "call-1", "type": "function",
                "function": {"name": "mcp_filesystem_read_files", "arguments": '{"path":"x"}'},
            }]}}]}
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    loop.run_agent_loop(
        prompt="route", history=[{"role": "user", "content": "route"}],
        mcp_tool_schemas=schemas,
        tool_executor=lambda name, args: executed.append((name, args)) or {"ok": True},
    )
    assert executed == [(json.dumps(["filesystem", "read_files"]), {"path": "x"})]


def test_failed_nested_call_keys_empty_for_direct_native_calls() -> None:
    """Direct native tool failures are not tracked by the invoke_tool retry mechanism."""
    call_id = "failed-call"
    history = [
        {"role": "assistant", "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {
                "name": "mcp_nexus_native_read_files",
                "arguments": json.dumps({"path": "x"}),
            },
        }]},
        {"role": "tool", "tool_call_id": call_id,
         "content": '{"error_code":"operational_failure","error":"failed"}'},
    ]

    # Direct native tool calls are not tracked by the invoke_tool retry mechanism
    assert loop._failed_nested_call_keys(history) == {}
