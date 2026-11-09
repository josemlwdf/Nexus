"""In-memory MCP server configuration manager with SDK-based stdio discovery."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Literal

try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
except ImportError:  # pragma: no cover - exercised via fallback behavior
    ClientSession = None  # type: ignore[assignment]
    StdioServerParameters = None  # type: ignore[assignment]
    stdio_client = None  # type: ignore[assignment]

_DEFAULT_DISCOVERY_TIMEOUT_SECONDS = 3.0
_DEFAULT_TOOL_CALL_TIMEOUT_SECONDS = 120.0

DiscoveryStatus = Literal["live", "fallback"]


class MCPClientManager:
    """Holds validated MCP server definitions and discovered tool names."""

    def __init__(
        self,
        discovery_timeout_seconds: float | None = None,
        tool_call_timeout_seconds: float | None = None,
    ) -> None:
        """Initialize with an empty server registry."""
        configured_timeout = (
            discovery_timeout_seconds
            if discovery_timeout_seconds is not None
            else float(
                os.getenv(
                    "NEXUS_MCP_DISCOVERY_TIMEOUT_SECONDS",
                    str(_DEFAULT_DISCOVERY_TIMEOUT_SECONDS),
                )
            )
        )
        self._discovery_timeout_seconds = max(0.1, configured_timeout)
        configured_call_timeout = (
            tool_call_timeout_seconds
            if tool_call_timeout_seconds is not None
            else float(os.getenv(
                "NEXUS_MCP_CALL_TIMEOUT_SECONDS",
                str(_DEFAULT_TOOL_CALL_TIMEOUT_SECONDS),
            ))
        )
        self._tool_call_timeout_seconds = max(0.1, configured_call_timeout)
        self._servers: dict[str, dict[str, Any]] = {}
        self._tool_index: dict[str, tuple[str, str, dict[str, Any]]] = {}

    def load(self, servers: dict[str, Any] | None) -> None:
        """Load and validate MCP server definitions from config."""
        if servers is None:
            self._servers = {}
            self._tool_index = {}
            return
        if not isinstance(servers, dict):
            raise ValueError("mcp.servers must be an object")

        # Publish configured fallback tools immediately. Live discovery can be
        # slow (for example, an npx server may need to install packages).
        validated: dict[str, dict[str, Any]] = {}
        tool_index: dict[str, tuple[str, str, dict[str, Any]]] = {}
        for name, config in servers.items():
            if not isinstance(config, dict):
                raise ValueError(f"MCP server '{name}' must be an object")

            command = config.get("command")
            args = config.get("args", [])
            tools_metadata = config.get("tools", [])

            if not command or not isinstance(command, str):
                raise ValueError(f"MCP server '{name}' missing valid command")
            if not isinstance(args, list):
                raise ValueError(f"MCP server '{name}' args must be a list")
            if not isinstance(tools_metadata, list):
                raise ValueError(f"MCP server '{name}' tools must be a list")
            if not all(isinstance(tool, str) and tool for tool in tools_metadata):
                raise ValueError(
                    f"MCP server '{name}' tools must contain non-empty strings"
                )

            fallback_tools = [{"name": tool} for tool in tools_metadata]
            validated[name] = {
                "command": command,
                "args": [str(arg) for arg in args],
                "tools": [tool["name"] for tool in fallback_tools],
                "discovery": "fallback",
            }
            for tool in fallback_tools:
                tool_index[self._tool_id(name, tool["name"])] = (
                    name,
                    tool["name"],
                    {},
                )

        self._servers = validated
        self._tool_index = tool_index

        tool_index = {}
        for name, config in servers.items():
            discovered_tools, discovery = self._discover_tools_for_server(
                command=config["command"],
                args=[str(arg) for arg in config.get("args", [])],
                timeout_seconds=self._discovery_timeout_seconds,
            )
            tools_metadata = config.get("tools", [])
            if not discovered_tools and tools_metadata:
                discovered_tools = [{"name": tool} for tool in tools_metadata]

            tool_list = [tool["name"] if isinstance(tool, dict) else tool for tool in discovered_tools]
            validated[name] = {**validated[name], "tools": tool_list, "discovery": discovery}
            for tool in discovered_tools:
                if isinstance(tool, dict):
                    tool_index[self._tool_id(name, tool["name"])] = (
                        name,
                        tool["name"],
                        tool.get("inputSchema", {}),
                    )

        self._servers = validated
        self._tool_index = tool_index

    def list_servers(self) -> list[str]:
        """Return sorted MCP server names."""
        return sorted(self._servers.keys())

    def list_server_configs(self) -> list[dict[str, Any]]:
        """Return sorted MCP server definitions including tools and discovery status."""
        return [
            {"name": name, **self._servers[name]}
            for name in sorted(self._servers.keys())
        ]

    def list_tools(self) -> list[str]:
        """Return sorted unique MCP tool names across all configured servers."""
        tools: set[str] = set()
        for config in self._servers.values():
            tools.update(config.get("tools", []))
        return sorted(tools)

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Return every server/tool definition with JSON schemas."""
        return [
            {
                "server": server,
                "name": name,
                "tool_id": tool_id,
                "inputSchema": schema,
            }
            for tool_id, (server, name, schema) in sorted(
                self._tool_index.items(),
                key=lambda item: (
                    item[1][0].casefold(),
                    item[1][1].casefold(),
                    item[0],
                ),
            )
        ]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Execute a discovered tool in a fresh MCP stdio session."""
        tool_id = name
        if tool_id not in self._tool_index:
            matches = [
                candidate
                for candidate, (_, tool_name, _) in self._tool_index.items()
                if tool_name == name
            ]
            if len(matches) > 1:
                raise ValueError(f"Ambiguous MCP tool name: {name}")
            if matches:
                tool_id = matches[0]
            else:
                raise ValueError(f"Unknown MCP tool: {name}")
        server_name, tool_name, _ = self._tool_index[tool_id]
        server = self._servers[server_name]
        return asyncio.run(asyncio.wait_for(
            self._call_tool_async(server["command"], server["args"], tool_name, arguments),
            timeout=self._tool_call_timeout_seconds,
        ))

    @staticmethod
    def _tool_id(server: str, name: str) -> str:
        """Create an unambiguous internal key for a server/tool pair."""
        return json.dumps([server, name], ensure_ascii=False, separators=(",", ":"))

    async def _call_tool_async(self, command: str, args: list[str], name: str, arguments: dict[str, Any]) -> Any:
        if ClientSession is None or StdioServerParameters is None or stdio_client is None:
            raise RuntimeError("mcp SDK is not available")
        async with stdio_client(StdioServerParameters(command=command, args=args)) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(name, arguments)
                if hasattr(result, "model_dump"):
                    return result.model_dump(mode="json")
                return str(result)

    def get_server(self, name: str) -> dict[str, Any] | None:
        """Return a configured MCP server by name."""
        return self._servers.get(name)

    def restricted_to_categories(self, categories: list[str]) -> "RestrictedMCPClient":
        """Return a child-facing view restricted to Handy Coder categories."""
        return RestrictedMCPClient(self, categories)

    def capability_categories(self) -> list[str]:
        """Read the current Handy Coder categories from its capability response."""
        return sorted(self.capability_map())

    def capability_map(self) -> dict[str, list[str]]:
        """Read the live map of Handy Coder categories to operation names."""
        server = next(
            (item for item in self.list_servers() if item.casefold() == "handy-coder"),
            None,
        )
        if server is None:
            return {}
        try:
            result = self.call_tool(self._tool_id(server, "get_capabilities"), {})
        except Exception:
            return {}
        categories = RestrictedMCPClient._category_tools(result)
        operation_map: dict[str, list[str]] = {}
        for category, operations in categories.items():
            if isinstance(operations, dict):
                names = operations.keys()
            elif isinstance(operations, list):
                names = (item.get("name") if isinstance(item, dict) else item for item in operations)
            else:
                continue
            operation_map[str(category)] = sorted(name for name in names if isinstance(name, str))
        return operation_map

    def _discover_tools_for_server(
        self,
        *,
        command: str,
        args: list[str],
        timeout_seconds: float,
    ) -> tuple[list[dict[str, Any]], DiscoveryStatus]:
        """Discover MCP tools via the official SDK, with empty fallback when unavailable."""
        try:
            tool_names = asyncio.run(
                asyncio.wait_for(
                    self._discover_tools_for_server_async(command=command, args=args),
                    timeout=timeout_seconds,
                )
            )
            return tool_names, "live"
        except (  # pragma: no cover - specific branches covered in tests
            asyncio.TimeoutError,
            OSError,
            RuntimeError,
            ValueError,
        ):
            return [], "fallback"

    async def _discover_tools_for_server_async(
        self,
        *,
        command: str,
        args: list[str],
    ) -> list[dict[str, Any]]:
        """Initialize SDK session and return sorted tool names."""
        if (
            ClientSession is None
            or StdioServerParameters is None
            or stdio_client is None
        ):
            raise RuntimeError("mcp SDK is not available")

        server_parameters = StdioServerParameters(command=command, args=args)
        async with stdio_client(server_parameters) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools_response = await session.list_tools()
                return self._extract_tool_names(tools_response)

    @staticmethod
    def _extract_tool_names(tools_response: Any) -> list[dict[str, Any]]:
        """Extract tool names and input schemas from an SDK response payload."""
        tools: Any = None
        if hasattr(tools_response, "tools"):
            tools = getattr(tools_response, "tools")
        elif isinstance(tools_response, dict):
            tools = tools_response.get("tools")

        if not isinstance(tools, list):
            return []

        names: dict[str, dict[str, Any]] = {}
        for tool in tools:
            if isinstance(tool, dict):
                name = tool.get("name")
                schema = tool.get("inputSchema", tool.get("input_schema", {}))
                description = tool.get("description", "")
            elif hasattr(tool, "name"):
                name = getattr(tool, "name")
                schema = getattr(
                    tool,
                    "inputSchema",
                    getattr(tool, "input_schema", {}),
                )
                description = getattr(tool, "description", "")
            else:
                continue
            if isinstance(name, str) and name:
                if hasattr(schema, "model_dump"):
                    try:
                        schema = schema.model_dump(mode="json", by_alias=True)
                    except TypeError:
                        schema = schema.model_dump(mode="json")
                elif hasattr(schema, "dict") and callable(schema.dict):
                    try:
                        schema = schema.dict(by_alias=True)
                    except TypeError:
                        schema = schema.dict()
                names[name] = {
                    "name": name,
                    "description": description,
                    "inputSchema": schema if isinstance(schema, dict) else {},
                }

        return [names[name] for name in sorted(names)]


class RestrictedMCPClient:
    """A child-facing MCP view restricted to Handy Coder capability groups.

    Handy Coder exposes its operations through ``get_capabilities`` and
    ``invoke_tool``. The selected category list is therefore enforced against
    Handy Coder's live capability response, rather than a Nexus-maintained
    category map.
    """

    PROXY_TOOLS = frozenset({"get_capabilities", "get_tool_details", "invoke_tool"})

    def __init__(self, client: MCPClientManager, categories: list[str]) -> None:
        if not isinstance(categories, list) or not all(
            isinstance(category, str) and category.strip() for category in categories
        ):
            raise ValueError("categories must be a list of non-empty strings")
        self._client = client
        self._categories = frozenset(category.strip() for category in categories)

    def _handy_server(self) -> str | None:
        servers = self._client.list_servers()
        return next((server for server in servers if server.casefold() == "handy-coder"), None)

    @staticmethod
    def _payload(result: Any) -> Any:
        """Unwrap common MCP envelopes and JSON text blocks."""
        if isinstance(result, dict):
            for key in ("structuredContent", "structured_content"):
                if isinstance(result.get(key), (dict, list)):
                    return result[key]
            content = result.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        try:
                            return json.loads(block["text"])
                        except (TypeError, ValueError):
                            pass
        return result

    @classmethod
    def _category_tools(cls, result: Any) -> dict[str, Any]:
        payload = cls._payload(result)
        if not isinstance(payload, dict):
            return {}
        categories = payload.get("tools", payload.get("categories", payload))
        return categories if isinstance(categories, dict) else {}

    @classmethod
    def _tool_categories(cls, result: Any) -> dict[str, set[str]]:
        """Build tool-to-category membership from Handy Coder's response."""
        membership: dict[str, set[str]] = {}
        for category, tools in cls._category_tools(result).items():
            if isinstance(tools, dict):
                names = tools.keys()
            elif isinstance(tools, list):
                names = [
                    item.get("name") if isinstance(item, dict) else item
                    for item in tools
                ]
            else:
                continue
            for name in names:
                if isinstance(name, str) and name:
                    membership.setdefault(name, set()).add(str(category))
        return membership

    def _raw_capabilities(self) -> Any:
        server = self._handy_server()
        if server is None:
            raise ValueError("Handy Coder MCP server is unavailable")
        return self._client.call_tool(
            MCPClientManager._tool_id(server, "get_capabilities"), {}
        )

    def list_tools(self) -> list[str]:
        """Return only the Handy Coder proxy entry points for a child."""
        tools = self._client.list_tools()
        return sorted(set(tools) & self.PROXY_TOOLS)

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Expose the proxy schemas, with discovery described as restricted."""
        return [
            {**item, "description": self._restricted_description(item)}
            for item in self._client.tool_schemas()
            if item.get("server", "").casefold() == "handy-coder"
            and item.get("name") in self.PROXY_TOOLS
        ]

    def _restricted_description(self, item: dict[str, Any]) -> str:
        description = item.get("description", "")
        if item.get("name") == "get_capabilities":
            return (
                f"{description} Only selected categories are returned: "
                f"{', '.join(sorted(self._categories))}."
            )
        return description

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Enforce the category allowlist at the final tool execution boundary."""
        try:
            parsed = json.loads(name)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, list) and len(parsed) == 2:
            server_name, tool_name = parsed
        else:
            server_name, tool_name = self._handy_server(), name
        if server_name and str(server_name).casefold() == "handy-coder":
            if tool_name not in self.PROXY_TOOLS:
                raise PermissionError("Handy Coder tool is not exposed to child agents")
            if tool_name == "get_capabilities":
                return self._filtered_capabilities(self._raw_capabilities())
            if tool_name in {"invoke_tool", "get_tool_details"}:
                target = self._target_tool(arguments)
                if not target:
                    raise PermissionError("Handy Coder operation name is required")
                capabilities = self._raw_capabilities()
                categories = self._tool_categories(capabilities).get(target, set())
                if not categories.intersection(self._categories):
                    raise PermissionError(
                        f"Handy Coder operation '{target}' is outside the selected categories "
                        f"{sorted(self._categories)}; available operations by selected category: "
                        f"{self._selected_capability_context(capabilities)}"
                    )
        return self._client.call_tool(name, arguments)

    def _selected_capability_context(self, result: Any) -> dict[str, list[str]]:
        category_map = self._category_tools(result)
        context: dict[str, list[str]] = {}
        for category in sorted(self._categories):
            tools = category_map.get(category)
            if isinstance(tools, dict):
                names = tools.keys()
            elif isinstance(tools, list):
                names = (item.get("name") if isinstance(item, dict) else item for item in tools)
            else:
                names = ()
            context[category] = sorted(name for name in names if isinstance(name, str))
        return context

    @staticmethod
    def _target_tool(arguments: dict[str, Any]) -> str | None:
        for key in ("tool_name", "name", "tool"):
            target = arguments.get(key)
            if isinstance(target, str) and target:
                return target
        return None

    def _filtered_capabilities(self, result: Any) -> Any:
        payload = self._payload(result)
        if not isinstance(payload, dict):
            return result
        categories = self._category_tools(payload)
        filtered = {
            category: tools
            for category, tools in categories.items()
            if category in self._categories
        }
        # Preserve unrelated response metadata, replacing the category map at
        # the same location used by the upstream response.
        copied = dict(payload)
        key = "tools" if isinstance(payload.get("tools"), dict) else "categories"
        if key in payload:
            copied[key] = filtered
        else:
            copied = filtered
        return copied
