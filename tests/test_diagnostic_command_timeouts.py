"""Regression coverage for diagnostic commands that hang in the MCP server."""

from __future__ import annotations

import asyncio

import pytest

from agent_backend.app.agent.mcp_client import MCPClientManager


@pytest.mark.parametrize(
    ("command", "arguments"),
    [
        ("find . -maxdepth 2 -type f", {"command": "find . -maxdepth 2 -type f", "cwd": "/mnt/d/nexus"}),
        ("git status --short", {"command": "git status --short", "cwd": "/mnt/d/nexus"}),
    ],
)
def test_diagnostic_command_hang_is_bounded_by_mcp_call_timeout(
    command: str,
    arguments: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stuck Handy Coder diagnostic call must return control at the deadline."""
    manager = MCPClientManager(tool_call_timeout_seconds=0.01)
    manager.load({"handy-coder": {
        "command": "handy-coder",
        "args": [],
        "tools": ["invoke_tool"],
    }})
    observed: list[tuple[str, list[str], str, dict[str, object]]] = []

    async def hang(server_command, server_args, tool_name, tool_arguments):  # noqa: ANN001
        observed.append((server_command, server_args, tool_name, tool_arguments))
        await asyncio.Event().wait()

    monkeypatch.setattr(manager, "_call_tool_async", hang)

    with pytest.raises(TimeoutError):
        manager.call_tool("invoke_tool", {
            "tool_name": "terminal_exec",
            "arguments": arguments,
        })

    assert observed == [(
        "handy-coder",
        [],
        "invoke_tool",
        {"tool_name": "terminal_exec", "arguments": arguments},
    )]
    assert command == arguments["command"]
