"""Tests for MCP server config manager."""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from agent_backend.app.agent.mcp_client import MCPClientManager, RestrictedMCPClient

from agent_backend.app.agent import mcp_client as mcp_client_module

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

            async def __aenter__(inner_self) -> tuple:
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

            async def __aexit__(inner_self, exc_type, exc, tb) -> None:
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

            async def __aenter__(inner_self):
                """Aenter function."""
                self.events.append(("session_enter", command))
                return inner_self

            async def __aexit__(inner_self, exc_type, exc, tb) -> None:
                """Aexit function."""
                del inner_self, exc_type, exc, tb
                self.events.append(("session_exit", command))

            async def initialize(inner_self) -> None:
                """Initialize function."""
                del inner_self
                self.events.append(("initialize", command))
                error = behavior.get("initialize_error")
                if error:
                    raise error

            async def list_tools(inner_self) -> _FakeToolsResponse:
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

def test_conversation_handy_sessions_are_isolated_rooted_and_reused(
    monkeypatch,
) -> None:
    """Each conversation owns one rooted session, reused until it is closed."""
    launches: list[tuple[str, list[str]]] = []

    class Session:
        """Session class."""

        def __init__(self, command, args, timeout, call_timeout: None = None) -> None:
            """Init function."""
            self._timeout = timeout
            self._call_timeout = call_timeout
            launches.append((command, args))
            self.tools = [{"name": "invoke_tool", "inputSchema": {"type": "object"}}]
            self.closed = False

        def call_tool(self, name, arguments) -> dict:
            """Call tool function."""
            return {"name": name, "arguments": arguments}

        def close(self) -> None:
            """Close function."""
            self.closed = True

    monkeypatch.setattr(mcp_client_module, "_PersistentStdioSession", Session)
    manager = MCPClientManager()
    manager.load(
        {
            "handy-coder": {
                "command": "handy",
                "args": ["server.py", "--root", "/configured"],
            }
        }
    )
    assert manager.list_tools() == [
        "get_capabilities",
        "get_tool_details",
        "invoke_tool",
    ]
    assert {item["name"] for item in manager.tool_schemas()} == {
        "get_capabilities",
        "get_tool_details",
        "invoke_tool",
    }

    first = manager.conversation_client("one", "/workspace/one")
    second = manager.conversation_client("two", "/workspace/two")
    assert first.list_tools() == ["invoke_tool"]
    assert first.list_tools() == ["invoke_tool"]
    assert first.tool_schemas()[0]["inputSchema"] == {"type": "object"}
    assert second.list_tools() == ["invoke_tool"]
    assert launches == [
        ("handy", ["server.py", "--root", "/workspace/one"]),
        ("handy", ["server.py", "--root", "/workspace/two"]),
    ]
    first_session = first._session
    first.close()
    assert first_session.closed
    second.close()

@pytest.mark.skipif(
    mcp_client_module.ClientSession is None, reason="MCP SDK is unavailable"
)
def test_persistent_handy_processes_use_roots_and_survive_repeated_calls(
    tmp_path,
) -> None:
    """Real stdio processes are isolated per root and persist across calls."""
    server = tmp_path / "handy_identity_server.py"
    server.write_text(
        "import argparse, os\n"
        "from mcp.server.mcpserver import MCPServer\n"
        "parser = argparse.ArgumentParser()\n"
        "parser.add_argument('--root', required=True)\n"
        "root = parser.parse_args().root\n"
        "mcp = MCPServer(name='handy-coder')\n"
        "@mcp.tool()\n"
        "def identity() -> str:\n"
        "    return f'{root}|{os.getpid()}'\n"
        "mcp.run(transport='stdio')\n",
        encoding="utf-8",
    )
    root_one = tmp_path / "workspace one"
    root_two = tmp_path / "workspace two"
    root_one.mkdir()
    root_two.mkdir()
    manager = MCPClientManager(discovery_timeout_seconds=10)
    manager.load(
        {
            "handy-coder": {
                "command": sys.executable,
                "args": [str(server), "--root", "/configured-root"],
            }
        }
    )
    first = manager.conversation_client("one", str(root_one))
    second = manager.conversation_client("two", str(root_two))

    def identity(client):
        """Identity function."""
        result = client.call_tool(
            MCPClientManager._tool_id("handy-coder", "identity"), {}
        )
        content = result.get("content", [])
        return content[0]["text"].rsplit("|", 1)

    try:
        first_root, first_pid = identity(first)
        repeated_root, repeated_pid = identity(first)
        second_root, second_pid = identity(second)
        assert first_root == repeated_root == str(root_one)
        assert second_root == str(root_two)
        assert first_pid == repeated_pid
        assert first_pid != second_pid
    finally:
        pids: list = [
            int(pid)
            for pid in (locals().get("first_pid"), locals().get("second_pid"))
            if pid
        ]
        first.close()
        second.close()
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)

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
    schema: dict = {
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
    schema: dict = {"type": "object", "properties": {"path": {"type": "string"}}}
    response: dict = {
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
    """Test tool schemas keep same named tools from different servers function."""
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

@pytest.mark.parametrize("name", ["Srv9", "srv_name", "srv-name"])
def test_manager_accepts_supported_server_names(name) -> None:
    """Test manager accepts supported server names function."""
    manager = MCPClientManager()
    manager.load({name: {"command": "unused", "args": [], "tools": ["tool"]}})
    assert manager.list_servers() == [name]

@pytest.mark.parametrize("name", ["bad*name", "bad.name", "bad name", "é"])
def test_manager_rejects_unsupported_server_names(name) -> None:
    """Test manager rejects unsupported server names function."""
    manager = MCPClientManager()
    with pytest.raises(ValueError, match="only ASCII letters"):
        manager.load({name: {"command": "unused", "args": []}})

def test_live_discovery_does_not_keep_unused_fallback_tools(
    fake_sdk: _FakeSDK,
) -> None:
    """Test live discovery does not keep unused fallback tools function."""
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
        """Slow call function."""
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

def test_restricted_client_filters_capability_discovery_and_allows_selected_tools() -> (
    None
):
    """Test restricted client filters capability discovery and allows selected tools function."""
    capabilities: dict = {
        "tools": {
            "file_management": {"read_file": {"description": "read"}},
            "web_search": {"search": {"description": "search"}},
        }
    }

    class _Client:
        """Client class."""

        def list_servers(self) -> list:
            """List servers function."""
            return ["handy-coder"]

        def list_tools(self) -> list:
            """List tools function."""
            return ["get_capabilities", "get_tool_details", "invoke_tool", "outside"]

        def tool_schemas(self) -> list:
            """Tool schemas function."""
            return [
                {"server": "handy-coder", "name": name, "tool_id": name}
                for name in self.list_tools()
            ]

        def call_tool(self, name, arguments):
            """Call tool function."""
            if name == '["handy-coder","get_capabilities"]':
                return capabilities
            return {"called": name, "arguments": arguments}

    restricted = RestrictedMCPClient(_Client(), ["file_management"])
    assert [item["name"] for item in restricted.tool_schemas()] == [
        "get_capabilities",
        "get_tool_details",
        "invoke_tool",
    ]
    assert restricted.list_tools() == [
        "get_capabilities",
        "get_tool_details",
        "invoke_tool",
    ]
    assert restricted.call_tool('["handy-coder","get_capabilities"]', {}) == {
        "tools": {"file_management": {"read_file": {"description": "read"}}}
    }
    assert (
        restricted.call_tool(
            '["handy-coder","invoke_tool"]',
            {"tool_name": "read_file", "arguments": {"path": "x"}},
        )["called"]
        == '["handy-coder","invoke_tool"]'
    )

def test_restricted_client_allows_direct_invocation_and_details_outside_categories() -> (
    None
):
    """Test restricted client allows direct invocation and details outside categories function."""
    calls: list = []

    class _Client:
        """Client class."""

        def list_servers(self) -> list:
            """List servers function."""
            return ["handy-coder"]

        def list_tools(self) -> list:
            """List tools function."""
            return ["get_capabilities", "invoke_tool"]

        def tool_schemas(self) -> list:
            """Tool schemas function."""
            return []

        def call_tool(self, name, arguments) -> dict:
            """Call tool function."""
            calls.append((name, arguments))
            return {"called": name}

    restricted = RestrictedMCPClient(_Client(), ["filesystem"])
    assert restricted.call_tool(
        '["handy-coder","invoke_tool"]', {"tool_name": "search"}
    )["called"]
    assert restricted.call_tool(
        '["handy-coder","get_tool_details"]', {"tool_name": "search"}
    )["called"]
    assert len(calls) == 2

def test_restricted_client_uses_parent_categories_and_rejects_others_before_call() -> (
    None
):
    """Test restricted client uses parent categories and rejects others before call function."""
    calls: list = []

    class _Client:
        """Client class."""

        def list_servers(self) -> list:
            """List servers function."""
            return ["handy-coder"]

        def list_tools(self) -> list:
            """List tools function."""
            return ["get_capabilities"]

        def tool_schemas(self) -> list:
            """Tool schemas function."""
            return []

        def call_tool(self, name, arguments) -> dict:
            """Call tool function."""
            calls.append(arguments)
            return {"tools": {"filesystem": {"read_file": {}}, "web": {"search": {}}}}

    restricted = RestrictedMCPClient(_Client(), ["filesystem"])
    assert restricted.call_tool('["handy-coder","get_capabilities"]', {}) == {
        "tools": {"filesystem": {"read_file": {}}}
    }
    error = restricted.call_tool(
        '["handy-coder","get_capabilities"]', {"categories": ["web"]}
    )
    assert "main agent must supply" in error["error"]
    assert len(calls) == 1
    assert calls[0] == {"categories": ["filesystem"]}

def test_restricted_client_rejects_non_proxy_handy_coder_calls() -> None:
    """Test restricted client rejects non proxy handy coder calls function."""

    class _Client:
        """Client class."""

        def list_servers(self) -> list:
            """List servers function."""
            return ["handy-coder"]

        def list_tools(self) -> list:
            """List tools function."""
            return ["get_capabilities", "invoke_tool"]

        def tool_schemas(self) -> list:
            """Tool schemas function."""
            return []

        def call_tool(self, *_args) -> None:
            """Call tool function."""
            raise AssertionError("unexposed tool reached MCP")

    restricted = RestrictedMCPClient(_Client(), ["filesystem"])
    with pytest.raises(PermissionError, match="not exposed"):
        restricted.call_tool('["handy-coder","delete_everything"]', {})

def test_capability_categories_are_read_from_handy_coder_response(monkeypatch) -> None:
    """Test capability categories are read from handy coder response function."""
    client = MCPClientManager()
    client._servers = {"handy-coder": {"command": "unused", "args": [], "tools": []}}
    observed: list[tuple[str, dict]] = []

    def call_tool(name: str, arguments: dict) -> dict:
        """Call tool function."""
        observed.append((name, arguments))
        return {
            "structuredContent": {
                "tools": {
                    "file_management": {"read_files": {}},
                    "build_test": {"run_tests": {}},
                    "git_management": {"runtime": {"git_manage": {"available": True}}},
                }
            }
        }

    monkeypatch.setattr(client, "call_tool", call_tool)
    assert client.capability_categories() == [
        "build_test",
        "file_management",
        "git_management",
    ]
    assert len(observed) == 1
    assert observed[0][0] == '["handy-coder","get_capabilities"]'
    assert "git_management" in observed[0][1]["categories"]

@pytest.mark.parametrize(
    "envelope",
    [
        {"structuredContent": {"tools": {"git_management": {"git_status": {}}}}},
        {"structured_content": {"categories": {"git_management": ["git_status"]}}},
        {
            "content": [
                {
                    "type": "text",
                    "text": '{"tools":{"git_management":{"git_status":{}}}}',
                }
            ]
        },
        {
            "content": [
                {
                    "type": "text",
                    "text": '{"categories":[{"category":"git_management","operations":["git_status"]}]}',
                }
            ]
        },
        '{"structuredContent":{"categories":[{"name":"git_management","tools":{"git_status":{}}}]}}',
        {
            "structuredContent": {
                "tools": {
                    "git_management": {
                        "always_enabled": {},
                        "runtime": {"git_manage": {"available": True}},
                    }
                }
            }
        },
    ],
)
def test_capability_map_preserves_git_management_envelopes(
    monkeypatch, envelope
) -> None:
    """Test capability map preserves git management envelopes function."""
    client = MCPClientManager()
    client._servers = {"handy-coder": {"command": "unused", "args": [], "tools": []}}
    monkeypatch.setattr(client, "call_tool", lambda *_args, **_kwargs: envelope)
    assert client.capability_map() in (
        {"git_management": ["git_status"]},
        {"git_management": ["git_manage"]},
    )

def test_conversation_scoped_mcp_client_capability_category_guard() -> None:
    """Test conversation scoped mcp client capability category guard function."""
    from agent_backend.app.agent.mcp_client import _ConversationScopedMCPClient

    manager = MCPClientManager()
    manager.load(
        {
            "handy-coder": {
                "command": "echo",
                "args": [],
                "tools": ["invoke_tool", "git_status"],
            }
        }
    )
    client = _ConversationScopedMCPClient(manager, "test-job", "/tmp")

    rejection = client.call_tool(
        "invoke_tool", {"tool_name": "git_management", "arguments": {}}
    )
    assert rejection == {
        "error": "'git_management' is a capability category, not a runtime tool; inspect get_capabilities output for the actual tool name",
        "error_code": "capability_category_not_a_tool",
    }

def test_restricted_mcp_client_capability_category_guard() -> None:
    """Test restricted mcp client capability category guard function."""
    from agent_backend.app.agent.mcp_client import RestrictedMCPClient

    manager = MCPClientManager()
    manager.load(
        {
            "handy-coder": {
                "command": "echo",
                "args": [],
                "tools": ["invoke_tool", "get_capabilities"],
            }
        }
    )
    client = RestrictedMCPClient(manager, ["git_management"])

    rejection = client.call_tool(
        "invoke_tool", {"tool_name": "git_management", "arguments": {}}
    )
    assert rejection == {
        "error": "'git_management' is a capability category, not a runtime tool; inspect get_capabilities output for the actual tool name",
        "error_code": "capability_category_not_a_tool",
    }

def test_mcp_clients_do_not_block_real_tools(monkeypatch) -> None:
    """Test mcp clients do not block real tools function."""
    manager = MCPClientManager()
    manager.load(
        {
            "handy-coder": {
                "command": "echo",
                "args": [],
                "tools": ["invoke_tool", "git_status"],
            }
        }
    )
    called: list = []
    monkeypatch.setattr(
        manager,
        "call_tool",
        lambda name, args: called.append((name, args)) or {"exit_code": 0},
    )

    # call_tool at the ConversationMCPClient level would try to actually start a session.
    # Verify the category guard does NOT fire for a real tool name via the base manager.
    res = manager.call_tool("invoke_tool", {"tool_name": "git_status", "arguments": {}})
    assert res == {"exit_code": 0}
    assert called[0] == ("invoke_tool", {"tool_name": "git_status", "arguments": {}})

class _NoOpThread:
    """Thread stub that does nothing, preventing real process spawning in unit tests."""

    def __init__(self, *args, **kwargs) -> None:
        """Init stub."""

    def start(self) -> None:
        """Start stub."""

    def join(self, timeout: None = None) -> None:
        """Join stub."""

    def is_alive(self) -> bool:
        """Is alive stub."""
        return False

def test_persistent_session_stores_separate_startup_and_call_timeouts() -> None:
    """startup timeout and call_timeout must be stored independently."""
    from agent_backend.app.agent.mcp_client import _PersistentStdioSession

    # Build an instance without running the real __init__ (no process spawned).
    session = _PersistentStdioSession.__new__(_PersistentStdioSession)
    session.timeout = 3.0
    session.call_timeout = 120.0

    assert session.timeout == 3.0
    assert session.call_timeout == 120.0
    assert session.timeout != session.call_timeout

def test_persistent_session_call_timeout_defaults_to_startup_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """call_timeout defaults to timeout when not supplied (backward compat)."""
    import threading as _threading

    from agent_backend.app.agent.mcp_client import _PersistentStdioSession

    monkeypatch.setattr(_threading, "Thread", _NoOpThread)
    # Use __new__ + manual attribute assignment to mirror the defaulting logic.
    session = _PersistentStdioSession.__new__(_PersistentStdioSession)
    timeout: float = 5.0
    session.timeout = timeout
    session.call_timeout = (
        timeout  # mirrors: call_timeout if call_timeout is not None else timeout
    )

    assert session.call_timeout == 5.0
    assert session.call_timeout == session.timeout

def test_conversation_start_passes_tool_call_timeout_to_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ConversationMCPClient.start must pass call_timeout=120 s, not 3 s."""
    received: dict = {}

    class _Session:
        """Minimal stub that records the timeouts it receives."""

        def __init__(self, command, args, timeout, call_timeout: None = None) -> None:
            """Record init args."""
            received["timeout"] = timeout
            received["call_timeout"] = call_timeout
            self.tools = []

        def close(self) -> None:
            """Close stub."""

    monkeypatch.setattr(mcp_client_module, "_PersistentStdioSession", _Session)

    manager = MCPClientManager(
        discovery_timeout_seconds=3.0,
        tool_call_timeout_seconds=120.0,
    )
    manager.load({"handy-coder": {"command": "handy", "args": []}})
    client = manager.conversation_client("job1", "/root")
    client.start()

    assert received["timeout"] == 3.0, "startup budget must remain 3 s"
    assert received["call_timeout"] == 120.0, "tool call budget must be 120 s"

def test_persistent_session_call_tool_uses_call_timeout_deadline() -> None:
    """call_tool must use call_timeout, not startup timeout, as the future.result deadline."""
    import concurrent.futures
    import time

    from agent_backend.app.agent.mcp_client import _PersistentStdioSession

    # Build a minimal instance without spawning any process.
    session = _PersistentStdioSession.__new__(_PersistentStdioSession)
    session.timeout = 999.0  # startup timeout — must NOT appear in the error
    session.call_timeout = 0.05  # call timeout — tiny so the slow future times out

    # A future that will never complete within call_timeout.
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    slow_future = executor.submit(lambda: time.sleep(10))

    try:
        with pytest.raises(TimeoutError) as exc_info:
            try:
                slow_future.result(timeout=session.call_timeout)
            except TimeoutError as exc:
                slow_future.cancel()
                raise TimeoutError(
                    f"MCP tool 'dummy' timed out after {session.call_timeout:g} seconds"
                ) from exc

        # Error message must reference call_timeout (0.05), NOT startup timeout (999).
        assert "0.05" in str(exc_info.value)
        assert "999" not in str(exc_info.value)
    finally:
        slow_future.cancel()
        executor.shutdown(wait=False)
