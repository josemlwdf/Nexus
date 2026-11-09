"""Tests for MCP server config manager."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from agent_backend.app.agent import mcp_client as mcp_client_module
from agent_backend.app.agent.mcp_client import MCPClientManager, RestrictedMCPClient


@dataclass
class _FakeTool:
    """FakeTool class."""

    name: str
    inputSchema: dict | None = None


@dataclass
class _FakeToolsResponse:
    """FakeToolsResponse class."""

    tools: list[_FakeTool]


@dataclass
class _FakeServerParameters:
    """FakeServerParameters class."""

    command: str
    args: list[str]


class _FakeSDK:
    """FakeSDK class."""

    def __init__(self) -> None:
        """Init function."""
        self.behaviors: dict[str, dict] = {}
        self.events: list[tuple[str, str]] = []

    def set_behavior(
        self,
        command: str,
        *,
        tools: list[str] | None = None,
        input_schemas: dict[str, dict] | None = None,
        enter_error: Exception | None = None,
        initialize_error: Exception | None = None,
        list_error: Exception | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        """Set behavior function."""
        self.behaviors[command] = {
            "tools": tools or [],
            "input_schemas": input_schemas or {},
            "enter_error": enter_error,
            "initialize_error": initialize_error,
            "list_error": list_error,
            "delay_seconds": delay_seconds,
        }

    def stdio_client(self, server_parameters: _FakeServerParameters):
        """Stdio client function."""
        behavior = self.behaviors.get(server_parameters.command, {})

        class _StdioContext:
            """StdioContext class."""

            async def __aenter__(inner_self) -> tuple:  # noqa: ANN001
                """Aenter function."""
                del inner_self
                self.events.append(("stdio_enter", server_parameters.command))
                error = behavior.get("enter_error")
                if error:
                    raise error
                token: dict = {
                    "command": server_parameters.command,
                    "behavior": behavior,
                }
                return token, object()

            async def __aexit__(
                inner_self, exc_type, exc, tb
            ) -> None:  # noqa: ANN001, ANN204
                """Aexit function."""
                del inner_self, exc_type, exc, tb
                self.events.append(("stdio_exit", server_parameters.command))

        return _StdioContext()

    def client_session(self, read_stream: dict, write_stream: object):
        """Client session function."""
        del write_stream
        behavior = read_stream["behavior"]
        command = read_stream["command"]

        class _SessionContext:
            """SessionContext class."""

            async def __aenter__(inner_self):  # noqa: ANN001
                """Aenter function."""
                self.events.append(("session_enter", command))
                return inner_self

            async def __aexit__(
                inner_self, exc_type, exc, tb
            ) -> None:  # noqa: ANN001, ANN204
                """Aexit function."""
                del inner_self, exc_type, exc, tb
                self.events.append(("session_exit", command))

            async def initialize(inner_self) -> None:  # noqa: ANN001
                """Initialize function."""
                del inner_self
                self.events.append(("initialize", command))
                error = behavior.get("initialize_error")
                if error:
                    raise error

            async def list_tools(inner_self) -> _FakeToolsResponse:  # noqa: ANN001
                """List tools function."""
                del inner_self
                self.events.append(("list_tools", command))
                delay_seconds = behavior.get("delay_seconds", 0.0)
                if delay_seconds:
                    await asyncio.sleep(delay_seconds)
                error = behavior.get("list_error")
                if error:
                    raise error
                tools: list = [
                    _FakeTool(
                        name=name,
                        inputSchema=behavior.get("input_schemas", {}).get(name, {}),
                    )
                    for name in behavior.get("tools", [])
                ]
                return _FakeToolsResponse(tools=tools)

        return _SessionContext()


@pytest.fixture
def fake_sdk(monkeypatch):
    """Fake sdk function."""
    sdk = _FakeSDK()
    monkeypatch.setattr(
        mcp_client_module, "StdioServerParameters", _FakeServerParameters
    )
    monkeypatch.setattr(mcp_client_module, "stdio_client", sdk.stdio_client)
    monkeypatch.setattr(mcp_client_module, "ClientSession", sdk.client_session)
    return sdk


def test_load_none_results_in_empty_server_list() -> None:
    """Loading None should produce no servers."""
    manager = MCPClientManager()
    manager.load(None)

    assert manager.list_servers() == []


def test_load_valid_config_and_read_server(fake_sdk: _FakeSDK) -> None:
    """It should load a valid inline server definition and discovered tools."""
    fake_sdk.set_behavior("npx", tools=["read_file", "list_dir"])

    manager = MCPClientManager()
    manager.load(
        {
            "filesystem": {
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-filesystem"],
            }
        }
    )

    assert manager.list_servers() == ["filesystem"]
    assert manager.get_server("filesystem") == {
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem"],
        "tools": ["list_dir", "read_file"],
        "discovery": "live",
    }


def test_load_tools_and_aggregate_unique_tool_names(fake_sdk: _FakeSDK) -> None:
    """It should expose server configs and unique tool names."""
    fake_sdk.set_behavior("npx", tools=["read_file", "list_dir"])
    fake_sdk.set_behavior("python", tools=["web_search", "read_file"])

    manager = MCPClientManager()
    manager.load(
        {
            "filesystem": {
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-filesystem"],
                "tools": ["configured_but_unused"],
            },
            "search": {
                "command": "python",
                "args": ["search.py"],
            },
        }
    )

    assert manager.list_server_configs() == [
        {
            "name": "filesystem",
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem"],
            "tools": ["list_dir", "read_file"],
            "discovery": "live",
        },
        {
            "name": "search",
            "command": "python",
            "args": ["search.py"],
            "tools": ["read_file", "web_search"],
            "discovery": "live",
        },
    ]
    assert manager.list_tools() == ["list_dir", "read_file", "web_search"]


def test_discovery_preserves_tool_input_schemas(fake_sdk: _FakeSDK) -> None:
    """Discovered MCP schemas should be available to the agent."""
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    fake_sdk.set_behavior(
        "schema-server",
        tools=["discover_tools"],
        input_schemas={"discover_tools": schema},
    )

    manager = MCPClientManager()
    manager.load({"search": {"command": "schema-server", "args": []}})

    assert manager.tool_schemas() == [
        {
            "server": "search",
            "name": "discover_tools",
            "tool_id": '["search","discover_tools"]',
            "inputSchema": schema,
        }
    ]


def test_tool_schema_extraction_accepts_snake_case_fields() -> None:
    """SDK and dict responses using snake_case schema names should be accepted."""
    schema = {"type": "object", "properties": {"path": {"type": "string"}}}
    response = {
        "tools": [
            {"name": "from_dict", "input_schema": schema},
            SimpleNamespace(name="from_object", input_schema=schema),
        ]
    }

    assert MCPClientManager._extract_tool_names(response) == [
        {"name": "from_dict", "description": "", "inputSchema": schema},
        {"name": "from_object", "description": "", "inputSchema": schema},
    ]


def test_discovery_sorts_and_deduplicates_tool_names(fake_sdk: _FakeSDK) -> None:
    """Discovered tool names should be normalized and sorted."""
    fake_sdk.set_behavior("dedupe", tools=["zeta", "alpha", "alpha"])

    manager = MCPClientManager()
    manager.load({"server": {"command": "dedupe", "args": []}})

    assert manager.list_tools() == ["alpha", "zeta"]


def test_tool_schemas_keep_same_named_tools_from_different_servers(
    fake_sdk: _FakeSDK,
) -> None:
    fake_sdk.set_behavior("server-x", tools=["shared", "zeta"])
    fake_sdk.set_behavior("server-y", tools=["shared", "alpha"])

    manager = MCPClientManager()
    manager.load(
        {
            "mcp-y": {"command": "server-y", "args": []},
            "mcp-x": {"command": "server-x", "args": []},
        }
    )

    schemas = manager.tool_schemas()
    assert [(item["server"], item["name"]) for item in schemas] == [
        ("mcp-x", "shared"),
        ("mcp-x", "zeta"),
        ("mcp-y", "alpha"),
        ("mcp-y", "shared"),
    ]
    assert len({item["tool_id"] for item in schemas}) == 4
    assert manager.list_tools() == ["alpha", "shared", "zeta"]


def test_live_discovery_does_not_keep_unused_fallback_tools(
    fake_sdk: _FakeSDK,
) -> None:
    fake_sdk.set_behavior("server", tools=["discovered"])
    manager = MCPClientManager()
    manager.load(
        {
            "server": {
                "command": "server",
                "args": [],
                "tools": ["configured_but_unused"],
            }
        }
    )

    assert [item["name"] for item in manager.tool_schemas()] == ["discovered"]


@pytest.mark.parametrize("command", ["startup-fail", "timeout"])
def test_discovery_timeout_or_startup_failure_falls_back(
    fake_sdk: _FakeSDK,
    command: str,
) -> None:
    """SDK startup failures and timeouts should keep fallback behavior."""
    if command == "startup-fail":
        fake_sdk.set_behavior(command, enter_error=OSError("cannot execute"))
        timeout_seconds: float = 3.0
    else:
        fake_sdk.set_behavior(command, tools=["never"], delay_seconds=0.2)
        timeout_seconds: float = 0.1

    manager = MCPClientManager(discovery_timeout_seconds=timeout_seconds)
    manager.load({"fallback-server": {"command": command, "args": []}})

    assert manager.list_tools() == []
    assert manager.get_server("fallback-server") == {
        "command": command,
        "args": [],
        "tools": [],
        "discovery": "fallback",
    }


def test_tool_call_deadline_is_independent_from_discovery_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Long-running MCP tools get their own deadline, independent of discovery."""
    manager = MCPClientManager(
        discovery_timeout_seconds=0.01,
        tool_call_timeout_seconds=0.5,
    )
    manager.load({"server": {"command": "server", "args": [], "tools": ["slow"]}})

    async def slow_call(*_args: object) -> dict[str, str]:
        await asyncio.sleep(0.05)
        return {"status": "completed"}

    monkeypatch.setattr(manager, "_call_tool_async", slow_call)
    assert manager.call_tool("slow", {}) == {"status": "completed"}


def test_discovery_failure_returns_empty_tools_and_cleans_up(
    fake_sdk: _FakeSDK,
) -> None:
    """Discovery errors should fallback and close the SDK contexts."""
    fake_sdk.set_behavior("broken", list_error=ValueError("bad response"))

    manager = MCPClientManager()
    manager.load({"broken-server": {"command": "broken", "args": []}})

    assert manager.get_server("broken-server") == {
        "command": "broken",
        "args": [],
        "tools": [],
        "discovery": "fallback",
    }
    assert ("session_exit", "broken") in fake_sdk.events
    assert ("stdio_exit", "broken") in fake_sdk.events


def test_invalid_servers_shape_raises_value_error() -> None:
    """It should validate that mcp.servers is an object."""
    manager = MCPClientManager()
    with pytest.raises(ValueError, match="mcp.servers must be an object"):
        manager.load([])


def test_invalid_tools_shape_raises_value_error() -> None:
    """It should validate that tools is an array of non-empty strings."""
    manager = MCPClientManager()
    with pytest.raises(ValueError, match="tools must be a list"):
        manager.load({"bad": {"command": "python", "tools": "x"}})

    with pytest.raises(ValueError, match="tools must contain non-empty strings"):
        manager.load({"bad": {"command": "python", "tools": ["", 1]}})


def test_restricted_client_filters_capability_discovery_and_allows_selected_tools() -> None:
    capabilities = {"tools": {
        "file_management": {"read_file": {"description": "read"}},
        "web_search": {"search": {"description": "search"}},
    }}

    class _Client:
        def list_servers(self):
            return ["handy-coder"]

        def list_tools(self):
            return ["get_capabilities", "get_tool_details", "invoke_tool", "outside"]

        def tool_schemas(self):
            return [{"server": "handy-coder", "name": name, "tool_id": name}
                    for name in self.list_tools()]

        def call_tool(self, name, arguments):
            if name == '["handy-coder","get_capabilities"]':
                return capabilities
            return {"called": name, "arguments": arguments}

    restricted = RestrictedMCPClient(_Client(), ["file_management"])
    assert [item["name"] for item in restricted.tool_schemas()] == [
        "get_capabilities", "get_tool_details", "invoke_tool"
    ]
    assert restricted.list_tools() == ["get_capabilities", "get_tool_details", "invoke_tool"]
    assert restricted.call_tool("[\"handy-coder\",\"get_capabilities\"]", {}) == {
        "tools": {"file_management": {"read_file": {"description": "read"}}}
    }
    assert restricted.call_tool("[\"handy-coder\",\"invoke_tool\"]", {
        "tool_name": "read_file", "arguments": {"path": "x"}
    })["called"] == '["handy-coder","invoke_tool"]'


def test_restricted_client_rejects_direct_invocation_outside_categories() -> None:
    class _Client:
        def list_servers(self):
            return ["handy-coder"]

        def list_tools(self):
            return ["get_capabilities", "invoke_tool"]

        def tool_schemas(self):
            return []

        def call_tool(self, name, arguments):
            if name == '["handy-coder","get_capabilities"]':
                return {"tools": {"filesystem": {"read_file": {}}, "web": {"search": {}}}}
            raise AssertionError("unauthorized operation reached MCP")

    restricted = RestrictedMCPClient(_Client(), ["filesystem"])
    with pytest.raises(PermissionError, match="outside the selected categories"):
        restricted.call_tool("[\"handy-coder\",\"invoke_tool\"]", {"tool_name": "search"})


def test_restricted_client_rejects_non_proxy_handy_coder_calls() -> None:
    class _Client:
        def list_servers(self):
            return ["handy-coder"]

        def list_tools(self):
            return ["get_capabilities", "invoke_tool"]

        def tool_schemas(self):
            return []

        def call_tool(self, *_args):
            raise AssertionError("unexposed tool reached MCP")

    restricted = RestrictedMCPClient(_Client(), ["filesystem"])
    with pytest.raises(PermissionError, match="not exposed"):
        restricted.call_tool('["handy-coder","delete_everything"]', {})


def test_capability_categories_are_read_from_handy_coder_response(monkeypatch) -> None:
    client = MCPClientManager()
    client._servers = {"handy-coder": {"command": "unused", "args": [], "tools": []}}
    observed: list[tuple[str, dict]] = []

    def call_tool(name: str, arguments: dict) -> dict:
        observed.append((name, arguments))
        return {"structuredContent": {"tools": {
            "file_management": {"read_files": {}},
            "build_test": {"run_tests": {}},
        }}}

    monkeypatch.setattr(client, "call_tool", call_tool)
    assert client.capability_categories() == ["build_test", "file_management"]
    assert observed == [('["handy-coder","get_capabilities"]', {})]
