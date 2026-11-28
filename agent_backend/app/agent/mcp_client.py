"""In-memory MCP server configuration manager with SDK-based stdio discovery."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
from contextlib import AsyncExitStack
from typing import Any, Literal

from .tool_names import (
    category_tool_rejection,
    is_capability_category,
    normalize_handy_coder_tool_name,
)

try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
except ImportError:  # pragma: no cover - exercised via fallback behavior
    ClientSession = None  # type: ignore[assignment]
    StdioServerParameters = None  # type: ignore[assignment]
    stdio_client = None  # type: ignore[assignment]

_DEFAULT_DISCOVERY_TIMEOUT_SECONDS = 3.0
_DEFAULT_TOOL_CALL_TIMEOUT_SECONDS = 120.0
LOGGER = logging.getLogger("nexus.backend")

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
            else float(
                os.getenv(
                    "NEXUS_MCP_CALL_TIMEOUT_SECONDS",
                    str(_DEFAULT_TOOL_CALL_TIMEOUT_SECONDS),
                )
            )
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
            if (
                not isinstance(name, str)
                or re.fullmatch(r"[A-Za-z0-9_-]+", name, flags=re.ASCII) is None
            ):
                raise ValueError(
                    f"MCP server name '{name}' may contain only ASCII letters, digits, underscores, and hyphens"
                )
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

            configured_tools = list(tools_metadata)
            if name.casefold() == "handy-coder":
                configured_tools = sorted(
                    set(configured_tools)
                    | {"get_capabilities", "get_tool_details", "invoke_tool"}
                )
            fallback_tools: list = [{"name": tool} for tool in configured_tools]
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

        tool_index: dict = {}
        for name, config in servers.items():
            if name.casefold() == "handy-coder":
                # Handy Coder is conversation-scoped. Keep proxy names visible
                # before a conversation starts; its real schemas are learned
                # from that conversation's persistent process.
                validated[name] = {
                    **validated[name],
                    "tools": sorted(
                        set(validated[name]["tools"])
                        | {"get_capabilities", "get_tool_details", "invoke_tool"}
                    ),
                    "discovery": "fallback",
                }
                for tool_name in validated[name]["tools"]:
                    tool_index[self._tool_id(name, tool_name)] = (name, tool_name, {})
                continue
            discovered_tools, discovery = self._discover_tools_for_server(
                command=config["command"],
                args=[str(arg) for arg in config.get("args", [])],
                timeout_seconds=self._discovery_timeout_seconds,
            )
            tools_metadata = config.get("tools", [])
            if not discovered_tools and tools_metadata:
                discovered_tools: list = [{"name": tool} for tool in tools_metadata]
            if not discovered_tools:
                discovered_tools: list = [
                    {"name": tool} for tool in validated[name]["tools"]
                ]

            tool_list: list = [
                tool["name"] if isinstance(tool, dict) else tool
                for tool in discovered_tools
            ]
            validated[name] = {
                **validated[name],
                "tools": tool_list,
                "discovery": discovery,
            }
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
            matches: list = [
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
        return asyncio.run(
            asyncio.wait_for(
                self._call_tool_async(
                    server["command"], server["args"], tool_name, arguments
                ),
                timeout=self._tool_call_timeout_seconds,
            )
        )

    @staticmethod
    def _tool_id(server: str, name: str) -> str:
        """Create an unambiguous internal key for a server/tool pair."""
        return json.dumps([server, name], ensure_ascii=False, separators=(",", ":"))

    async def _call_tool_async(
        self, command: str, args: list[str], name: str, arguments: dict[str, Any]
    ) -> Any:
        """Call tool async function."""
        if (
            ClientSession is None
            or StdioServerParameters is None
            or stdio_client is None
        ):
            raise RuntimeError("mcp SDK is not available")
        async with (
            stdio_client(StdioServerParameters(command=command, args=args)) as (
                read_stream,
                write_stream,
            ),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            result = await session.call_tool(name, arguments)
            if hasattr(result, "model_dump"):
                return result.model_dump(mode="json")
            return str(result)

    def get_server(self, name: str) -> dict[str, Any] | None:
        """Return a configured MCP server by name."""
        return self._servers.get(name)

    def conversation_client(self, job_id: str, root: str) -> ConversationMCPClient:
        """Create an isolated Handy Coder session for one conversation."""
        return ConversationMCPClient(self, job_id, root)

    def restricted_to_categories(self, categories: list[str]) -> RestrictedMCPClient:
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
            # Handy Coder returns only a usage hint for an empty request. Ask
            # for its category sections so this is a live allowlist.
            result = self.call_tool(
                self._tool_id(server, "get_capabilities"),
                {
                    "categories": [
                        "ai_coordination",
                        "workspace_context",
                        "file_management",
                        "code_analysis",
                        "build_test",
                        "web",
                        "system",
                        "image",
                        "git_management",
                        "skills",
                        "planning",
                        "documentation",
                        "communication",
                    ]
                },
            )
        except Exception as exc:
            LOGGER.warning("failed to discover Handy Coder capabilities: %s", exc)
            return {}
        categories = RestrictedMCPClient._category_tools(result)
        operation_map: dict[str, list[str]] = {}
        for category, operations in categories.items():
            if isinstance(operations, dict):
                names = operations.keys()
            elif isinstance(operations, list):
                names = (
                    item.get("name") if isinstance(item, dict) else item
                    for item in operations
                )
            else:
                continue
            operation_map[str(category)] = sorted(
                name for name in names if isinstance(name, str)
            )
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
            TimeoutError,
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
        async with (
            stdio_client(server_parameters) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            tools_response = await session.list_tools()
            return self._extract_tool_names(tools_response)

    @staticmethod
    def _extract_tool_names(tools_response: Any) -> list[dict[str, Any]]:
        """Extract tool names and input schemas from an SDK response payload."""
        tools: Any = None
        if hasattr(tools_response, "tools"):
            tools = tools_response.tools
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
                name = tool.name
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

class _PersistentStdioSession:
    """Keep one MCP stdio process and SDK session alive on a private event loop."""

    def __init__(
        self,
        command: str,
        args: list[str],
        timeout: float,
        call_timeout: float | None = None,
    ) -> None:
        """Init function."""
        self.command = command
        self.args = args
        self.timeout = timeout
        self.call_timeout = call_timeout if call_timeout is not None else timeout
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._session: Any = None
        self._error: BaseException | None = None
        self.tools: list[dict[str, Any]] = []
        self._thread = threading.Thread(
            target=self._run, name="handy-coder-session", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(timeout):
            self.close()
            raise TimeoutError("Handy Coder MCP session startup timed out")
        if self._error:
            raise RuntimeError(
                "Handy Coder MCP session failed to start"
            ) from self._error

    def _run(self) -> None:
        """Run function."""
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._serve())
        except BaseException as exc:
            self._error = exc
            self._ready.set()
        finally:
            loop.close()

    async def _serve(self) -> None:
        """Serve function."""
        if (
            ClientSession is None
            or StdioServerParameters is None
            or stdio_client is None
        ):
            raise RuntimeError("mcp SDK is not available")
        async with AsyncExitStack() as stack:
            read_stream, write_stream = await stack.enter_async_context(
                stdio_client(
                    StdioServerParameters(command=self.command, args=self.args)
                )
            )
            self._session = await stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await self._session.initialize()
            self.tools = MCPClientManager._extract_tool_names(
                await self._session.list_tools()
            )
            self._ready.set()
            await asyncio.to_thread(self._stop.wait)

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Call tool function."""
        if not self._loop or not self._session:
            raise RuntimeError("Handy Coder MCP session is not running")
        future = asyncio.run_coroutine_threadsafe(
            self._session.call_tool(name, arguments), self._loop
        )
        try:
            result = future.result(timeout=self.call_timeout)
        except TimeoutError as exc:
            # Stop the pending request where possible so a timed out call does
            # not continue consuming the persistent session in the background.
            future.cancel()
            raise TimeoutError(
                f"MCP tool '{name}' timed out after {self.call_timeout:g} seconds"
            ) from exc
        return (
            result.model_dump(mode="json")
            if hasattr(result, "model_dump")
            else str(result)
        )

    def close(self) -> None:
        """Close function."""
        if self._thread.is_alive():
            self._stop.set()
            self._thread.join(timeout=2)

class ConversationMCPClient:
    """Conversation-scoped tool view using a persistent Handy Coder process."""

    def __init__(self, base: MCPClientManager, job_id: str, root: str) -> None:
        """Init function."""
        self._base = base
        self.job_id = job_id
        self.root = root
        self._session: _PersistentStdioSession | None = None
        self._lock = threading.RLock()
        self._startup_failed = False

    def _handy_name(self) -> str | None:
        """Handy name function."""
        return next(
            (
                name
                for name in self._base.list_servers()
                if name.casefold() == "handy-coder"
            ),
            None,
        )

    @staticmethod
    def _root_args(args: list[str], root: str) -> list[str]:
        """Root args function."""
        result: list[str] = []
        skip: bool = False
        for arg in args:
            if skip:
                skip: bool = False
                continue
            if arg == "--root":
                skip: bool = True
            elif arg.startswith("--root="):
                continue
            else:
                result.append(arg)
        result.extend(["--root", root])
        return result

    def start(self) -> None:
        """Start function."""
        with self._lock:
            if (
                self._session is not None
                or self._startup_failed
                or self._handy_name() is None
            ):
                return
            config = self._base.get_server(self._handy_name())
            assert config is not None
            try:
                self._session = _PersistentStdioSession(
                    config["command"],
                    self._root_args(config["args"], self.root),
                    self._base._discovery_timeout_seconds,
                    call_timeout=self._base._tool_call_timeout_seconds,
                )
            except Exception as exc:
                self._startup_failed = True
                LOGGER.warning(
                    "failed to start Handy Coder for conversation %s: %s",
                    self.job_id,
                    exc,
                )

    def close(self) -> None:
        """Close function."""
        with self._lock:
            session, self._session = self._session, None
        if session:
            session.close()

    def list_tools(self) -> list[str]:
        """List tools function."""
        self.start()
        if self._session is None:
            return self._base.list_tools()
        handy = (
            {item["name"] for item in self._session.tools} if self._session else set()
        )
        return sorted(
            (set(self._base.list_tools()) - self._configured_handy_tools()) | handy
        )

    def _configured_handy_tools(self) -> set[str]:
        """Configured handy tools function."""
        name = self._handy_name()
        config = self._base.get_server(name) if name else None
        return set(config.get("tools", [])) if config else set()

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Tool schemas function."""
        self.start()
        if self._session is None:
            return self._base.tool_schemas()
        handy_name = self._handy_name()
        schemas: list = [
            item for item in self._base.tool_schemas() if item["server"] != handy_name
        ]
        if handy_name and self._session:
            schemas.extend(
                {
                    "server": handy_name,
                    "name": item["name"],
                    "tool_id": MCPClientManager._tool_id(handy_name, item["name"]),
                    "inputSchema": item.get("inputSchema", {}),
                    "description": item.get("description", ""),
                }
                for item in self._session.tools
            )
        return schemas

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Call tool function."""
        try:
            parsed = json.loads(name)
        except (TypeError, ValueError):
            parsed: None = None
        handy_name = self._handy_name()
        tool_name = parsed[1] if isinstance(parsed, list) and len(parsed) == 2 else name
        server_name = (
            parsed[0] if isinstance(parsed, list) and len(parsed) == 2 else None
        )
        if normalize_handy_coder_tool_name(tool_name) == "invoke_tool":
            target = arguments.get("tool_name") if isinstance(arguments, dict) else None
            if is_capability_category(target):
                return category_tool_rejection(str(target).strip())
        if handy_name and (
            server_name == handy_name
            or (server_name is None and tool_name in self._configured_handy_tools())
        ):
            self.start()
            if self._session is None:
                raise ValueError("Handy Coder MCP server is unavailable")
            return self._session.call_tool(tool_name, arguments)
        return self._base.call_tool(name, arguments)

    def list_server_configs(self) -> list[dict[str, Any]]:
        """List server configs function."""
        configs = self._base.list_server_configs()
        handy_name = self._handy_name()
        if handy_name and self._session:
            discovered: set = {item["name"] for item in self._session.tools}
            for item in configs:
                if item["name"] == handy_name:
                    item["tools"] = sorted(discovered)
                    item["discovery"] = "live"
        return configs

_ConversationScopedMCPClient = ConversationMCPClient

class RestrictedMCPClient:
    """A child-facing MCP view restricted to Handy Coder capability groups.

    Handy Coder exposes its operations through ``get_capabilities`` and
    ``invoke_tool``. The selected category list is therefore enforced against
    Handy Coder's live capability response, rather than a Nexus-maintained
    category map.
    """

    PROXY_TOOLS = frozenset({"get_capabilities", "get_tool_details", "invoke_tool"})

    def __init__(self, client: MCPClientManager, categories: list[str]) -> None:
        """Init function."""
        if not isinstance(categories, list) or not all(
            isinstance(category, str) and category.strip() for category in categories
        ):
            raise ValueError("categories must be a list of non-empty strings")
        self._client = client
        self._categories = frozenset(category.strip() for category in categories)

    def _handy_server(self) -> str | None:
        """Handy server function."""
        servers = self._client.list_servers()
        return next(
            (server for server in servers if server.casefold() == "handy-coder"), None
        )

    @staticmethod
    def _payload(result: Any) -> Any:
        """Unwrap common MCP envelopes and JSON text blocks."""
        if isinstance(result, str):
            try:
                return RestrictedMCPClient._payload(json.loads(result))
            except (TypeError, ValueError):
                return result
        if isinstance(result, dict):
            for key in ("structuredContent", "structured_content"):
                if key in result:
                    return RestrictedMCPClient._payload(result[key])
            content = result.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        payload = RestrictedMCPClient._payload(block["text"])
                        if isinstance(payload, (dict, list)):
                            return payload
        return result

    @classmethod
    def _category_tools(cls, result: Any) -> dict[str, Any]:
        """Category tools function."""
        payload = cls._payload(result)
        if not isinstance(payload, dict):
            return {}
        categories = payload.get("tools", payload.get("categories", payload))
        # Some MCP servers encode categories as a list of named groups.
        if isinstance(categories, list):
            categories: dict = {
                item.get("name", item.get("category", item.get("id"))): item.get(
                    "tools", item.get("operations", item.get("capabilities", []))
                )
                for item in categories
                if isinstance(item, dict)
                and isinstance(
                    item.get("name", item.get("category", item.get("id"))), str
                )
            }
        if isinstance(categories, dict):
            normalized: dict[str, Any] = {}
            for category, group in categories.items():
                if isinstance(group, dict) and any(
                    key in group for key in ("always_enabled", "runtime")
                ):
                    operations: dict[str, Any] = {}
                    for section in ("always_enabled", "runtime"):
                        tools = group.get(section)
                        if isinstance(tools, dict):
                            operations.update(tools)
                    normalized[str(category)] = operations
                else:
                    normalized[str(category)] = group
            categories = normalized
        return categories if isinstance(categories, dict) else {}

    @classmethod
    def _tool_categories(cls, result: Any) -> dict[str, set[str]]:
        """Build tool-to-category membership from Handy Coder's response."""
        membership: dict[str, set[str]] = {}
        for category, tools in cls._category_tools(result).items():
            if isinstance(tools, dict):
                names = tools.keys()
            elif isinstance(tools, list):
                names: list = [
                    item.get("name") if isinstance(item, dict) else item
                    for item in tools
                ]
            else:
                continue
            for name in names:
                if isinstance(name, str) and name:
                    membership.setdefault(name, set()).add(str(category))
        return membership

    def _raw_capabilities(self, categories: list[str]) -> Any:
        """Raw capabilities function."""
        server = self._handy_server()
        if server is None:
            raise ValueError("Handy Coder MCP server is unavailable")
        return self._client.call_tool(
            MCPClientManager._tool_id(server, "get_capabilities"),
            {"categories": categories},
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
        """Restricted description function."""
        description = item.get("description", "")
        if item.get("name") == "get_capabilities":
            return (
                f"{description} You may request only categories supplied by the "
                "main agent; omitting categories discovers that supplied list."
            )
        return description

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Restrict discovery categories while proxying other calls unchanged."""
        try:
            parsed = json.loads(name)
        except (TypeError, ValueError):
            parsed: None = None
        if isinstance(parsed, list) and len(parsed) == 2:
            server_name, tool_name = parsed
        else:
            server_name, tool_name = self._handy_server(), name
        if server_name and str(server_name).casefold() == "handy-coder":
            if tool_name not in self.PROXY_TOOLS:
                raise PermissionError("Handy Coder tool is not exposed to child agents")
            if normalize_handy_coder_tool_name(tool_name) == "invoke_tool":
                target = (
                    self._target_tool(arguments)
                    if isinstance(arguments, dict)
                    else None
                )
                if is_capability_category(target):
                    return category_tool_rejection(str(target).strip())
            if tool_name == "get_capabilities":
                requested = arguments.get("categories")
                if requested is None:
                    requested = sorted(self._categories)
                if not isinstance(requested, list) or not all(
                    isinstance(category, str) and category.strip()
                    for category in requested
                ):
                    return {"error": "categories must be an array of category names"}
                requested = list(
                    dict.fromkeys(category.strip() for category in requested)
                )
                denied: list = [
                    category
                    for category in requested
                    if category not in self._categories
                ]
                if denied:
                    return {
                        "error": (
                            f"Requested categories {denied} were not supplied by the main agent. "
                            "The main agent must supply those categories when spawning you."
                        ),
                        "error_code": "category_not_supplied_by_parent",
                    }
                return self._filtered_capabilities(
                    self._raw_capabilities(requested), set(requested)
                )
        return self._client.call_tool(name, arguments)

    def _selected_capability_context(self, result: Any) -> dict[str, list[str]]:
        """Selected capability context function."""
        category_map = self._category_tools(result)
        context: dict[str, list[str]] = {}
        for category in sorted(self._categories):
            tools = category_map.get(category)
            if isinstance(tools, dict):
                names = tools.keys()
            elif isinstance(tools, list):
                names = (
                    item.get("name") if isinstance(item, dict) else item
                    for item in tools
                )
            else:
                names: tuple = ()
            context[category] = sorted(name for name in names if isinstance(name, str))
        return context

    @staticmethod
    def _target_tool(arguments: dict[str, Any]) -> str | None:
        """Target tool function."""
        for key in ("tool_name", "name", "tool"):
            target = arguments.get(key)
            if isinstance(target, str) and target:
                return target
        return None

    def _filtered_capabilities(
        self, result: Any, allowed: set[str] | None = None
    ) -> Any:
        """Filtered capabilities function."""
        payload = self._payload(result)
        if not isinstance(payload, dict):
            return result
        categories = self._category_tools(payload)
        filtered: dict = {
            category: tools
            for category, tools in categories.items()
            if category in (self._categories if allowed is None else allowed)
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
