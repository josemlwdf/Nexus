"""Native tool client: wraps tools from app/tools/lib as a local MCPServer."""

from __future__ import annotations

import asyncio
import copy
import json
import threading
from typing import Any

from mcp.server.mcpserver import MCPServer

from ..tools.lib.utils import support
from ..tools.lib.utils.tool_router import install
from ..tools.lib.utils.error_handler import install as install_error_handler

_mcp: MCPServer | None = None
_mcp_lock = threading.Lock()


def _get_mcp() -> MCPServer:
    global _mcp
    if _mcp is not None:
        return _mcp
    with _mcp_lock:
        if _mcp is not None:
            return _mcp
        mcp = MCPServer("nexus-native")
        install(mcp)
        install_error_handler(mcp)

        from ..tools.lib.workspace_context.get_capabilities.get_capabilities import (
            register as reg_get_capabilities,
        )
        from ..tools.lib.documentation.get_tool_details.get_tool_details import (
            register as reg_get_tool_details,
        )
        from ..tools.lib.file_management.read_files.read_files import (
            register as reg_read_files,
        )
        from ..tools.lib.file_management.create_file.create_file import (
            register as reg_create_file,
        )
        from ..tools.lib.file_management.apply_edits.apply_edits import (
            register as reg_apply_edits,
        )
        from ..tools.lib.file_management.find_files.find_files import (
            register as reg_find_files,
        )
        from ..tools.lib.file_management.list_dir.list_dir import (
            register as reg_list_dir,
        )
        from ..tools.lib.code_analysis.search_text.search_text import (
            register as reg_search_text,
        )
        from ..tools.lib.code_analysis.code_polish.code_polish import (
            register as reg_code_polish,
        )
        from ..tools.lib.code_analysis.code_get_diagnostics.code_get_diagnostics import (
            register as reg_code_get_diagnostics,
        )
        from ..tools.lib.code_analysis.code_intel.code_intel import (
            register as reg_code_intel,
        )
        from ..tools.lib.build_test.build_project.build_project import (
            register as reg_build_project,
        )
        from ..tools.lib.build_test.run_tests.run_tests import (
            register as reg_run_tests,
        )
        from ..tools.lib.web.web_search.web_search import (
            register as reg_web_search,
        )
        from ..tools.lib.web.web_fetch_docs.web_fetch_docs import (
            register as reg_web_fetch_docs,
        )
        from ..tools.lib.web.capture_url_screenshot.capture_url_screenshot import (
            register as reg_capture_url_screenshot,
        )
        from ..tools.lib.system.terminal_exec.terminal_exec import (
            register as reg_terminal_exec,
        )
        from ..tools.lib.image.inspect_image.inspect_image import (
            register as reg_inspect_image,
        )
        from ..tools.lib.git_management.git_manage.git_manage import (
            register as reg_git_manage,
        )
        from ..tools.lib.skills.skills_manage.skills_manage import (
            register as reg_skills_manage,
        )
        from ..tools.lib.workspace_context.subagent_manage.subagent_manage import (
            register as reg_subagent_manage,
        )

        reg_get_capabilities(mcp)
        reg_get_tool_details(mcp)
        reg_read_files(mcp)
        reg_create_file(mcp)
        reg_apply_edits(mcp)
        reg_find_files(mcp)
        reg_list_dir(mcp)
        reg_search_text(mcp)
        reg_code_polish(mcp)
        reg_code_get_diagnostics(mcp)
        reg_code_intel(mcp)
        reg_build_project(mcp)
        reg_run_tests(mcp)
        reg_web_search(mcp)
        reg_web_fetch_docs(mcp)
        reg_capture_url_screenshot(mcp)
        reg_terminal_exec(mcp)
        reg_inspect_image(mcp)
        reg_git_manage(mcp)
        reg_skills_manage(mcp)
        reg_subagent_manage(mcp)

        _mcp = mcp
        return _mcp


_ALWAYS_VISIBLE = frozenset({"get_capabilities"})


def _get_capabilities_called(history: list[dict]) -> bool:
    """Return True if get_capabilities was called in conversation history."""
    for msg in history:
        if msg.get("role") != "assistant":
            continue
        for call in (msg.get("tool_calls") or []):
            fn = call.get("function", {})
            name = fn.get("name", "")
            if name in {"get_capabilities", "mcp_nexus_native_get_capabilities"}:
                return True
    return False


class NativeToolClient:
    """Thin wrapper around the MCPServer for native tool execution."""

    def __init__(self, workspace_root: str = ".", session_id: str | None = None):
        self._workspace_root = workspace_root
        self._session_id = session_id
        self._lock = threading.Lock()

    def set_workspace_root(self, root: str, session_id: str | None = None) -> None:
        with self._lock:
            self._workspace_root = root
            if session_id is not None:
                self._session_id = session_id

    def _ensure_root(self) -> None:
        with self._lock:
            support.set_root(self._workspace_root)
            if self._session_id is not None:
                support.SESSION_ID = self._session_id
            # STATE_DIR is a process-wide, root-keyed cache (see
            # support.ensure_state_dir); do not clear it here — a concurrent job
            # may already be relying on it, and the key prevents cross-job reuse.

    def list_server_configs(self) -> list[dict]:
        """Return empty server configs (native tools need no external servers)."""
        return []

    def list_tools(self, history: list[dict] | None = None) -> list[str]:
        """Return names of currently visible tools."""
        return [s["name"] for s in self.tool_schemas(history)]

    def tool_schemas(self, history: list[dict] | None = None) -> list[dict]:
        """Return the full set of native tool schemas immediately."""
        self._ensure_root()
        mcp = _get_mcp()
        manager = getattr(mcp, "_tool_manager", None)
        all_tools: dict = getattr(manager, "_tools", {})
        schemas = []
        for name, tool in all_tools.items():
            schema = getattr(tool, "parameters", None)
            if schema is None:
                schema = getattr(tool, "input_schema", None)
            schemas.append({
                "server": "nexus-native",
                "name": name,
                "tool_id": name,
                "inputSchema": copy.deepcopy(schema) if schema else {},
                "description": getattr(tool, "description", ""),
            })
        return schemas

    def call_tool(self, name: str, args: dict) -> Any:
        """Execute a native tool by name with the current workspace root."""
        self._ensure_root()
        mcp = _get_mcp()
        manager = getattr(mcp, "_tool_manager", None)

        # AnyIO dispatches tool handlers to a worker thread; the context-local
        # root must be bound for the whole call so that thread inherits it.
        with support.root_scope(self._workspace_root):
            try:
                result = asyncio.run(manager.call_tool(name, args, None))
            except RuntimeError:
                loop = asyncio.new_event_loop()
                try:
                    result = loop.run_until_complete(manager.call_tool(name, args, None))
                finally:
                    loop.close()

        if hasattr(result, "structuredContent") and result.structuredContent is not None:
            return result.structuredContent
        if hasattr(result, "content"):
            content = result.content
            if isinstance(content, list) and len(content) == 1:
                item = content[0]
                if hasattr(item, "text"):
                    try:
                        return json.loads(item.text)
                    except Exception:
                        return item.text
        return result
