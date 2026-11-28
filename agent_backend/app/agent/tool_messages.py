"""Format native tool-usage system messages in conversations."""

from __future__ import annotations

import json
from typing import Any

from rich.markup import escape

from nexus_tui.palette import palette_color

from .native_tool_registry import NATIVE_TOOL_REGISTRY

MAX_PARAM_LENGTH = 150

HANDY_CODER_ROOT_TOOLS = {
    "discover_tools",
    "get_capabilities",
    "get_tool_details",
    "invoke_tool",
}

HANDY_CODER_CORE_TOOLS = {
    "read_files",
    "create_file",
    "apply_edits",
    "terminal_exec",
    "search_text",
    "find_files",
    "code_get_diagnostics",
    "run_tests",
    "build_project",
    "git_manage",
    "web_search",
    "capture_url_screenshot",
    "code_intel",
    "get_capabilities",
    "get_tool_details",
    "skills_manage",
    "orchestrator",
    "web_fetch_docs",
}

def _truncate(text: str, max_length: int = MAX_PARAM_LENGTH) -> str:
    """Truncate text to max_length with ellipsis if needed."""
    if len(text) > max_length:
        return text[:max_length] + "..."
    return text

PARAM_HIGHLIGHT_COLOR = palette_color("status")
TOOL_HIGHLIGHT_COLOR = palette_color("accent")
BRAND_COLOR = palette_color("status")

def _highlight(
    text: str, truncate: bool = False, max_length: int = MAX_PARAM_LENGTH
) -> str:
    """Safely escape and format a highlighted parameter for Rich markup."""
    cleaned = _truncate(text, max_length) if truncate else text
    return f"[bold {PARAM_HIGHLIGHT_COLOR}]{escape(cleaned)}[/]"

def format_tool_usage_system_message(
    raw_tool_name: str,
    arguments: dict[str, Any] | None,
) -> str:
    """Format one compact, consistent user-facing line for a tool invocation."""
    args = dict(arguments or {})
    tool_name = (raw_tool_name or "").strip()
    # Older providers persisted the advertised tool names as a JSON array.
    # The call is singular in history, so use its first string name.
    if tool_name.startswith("["):
        try:
            legacy_names = json.loads(tool_name)
            if isinstance(legacy_names, list) and len(legacy_names) != 2:
                tool_name = next(
                    (
                        name.strip()
                        for name in legacy_names
                        if isinstance(name, str) and name.strip()
                    ),
                    tool_name,
                )
        except (TypeError, ValueError):
            pass
    # MCP client tool IDs are serialized server/name pairs.
    mcp_server: None = None
    try:
        tool_id = json.loads(tool_name)
        if isinstance(tool_id, list) and len(tool_id) == 2:
            mcp_server, tool_name = str(tool_id[0]), str(tool_id[1])
    except (TypeError, ValueError):
        pass

    # Normalize tool names (e.g. MCP prefixes if any, such as handy_coder_invoke_tool)
    for known in HANDY_CODER_ROOT_TOOLS | HANDY_CODER_CORE_TOOLS:
        if tool_name == known or tool_name.endswith(f"_{known}"):
            tool_name = known
            break

    # Check if this is a nested invocation via invoke_tool
    is_nested_invoke = tool_name == "invoke_tool"
    nested_tool_name: None = None
    if is_nested_invoke:
        nested_tool_name = str(args.get("tool_name") or "").strip()
        nested_args = args.get("arguments")
        if isinstance(nested_args, str):
            try:
                nested_args = json.loads(nested_args)
            except Exception:
                nested_args: dict = {}
        if isinstance(nested_args, dict):
            args = nested_args
        if nested_tool_name:
            tool_name = nested_tool_name

    if mcp_server == "nexus-native":
        mcp_server = None
    if is_nested_invoke:
        if tool_name in NATIVE_TOOL_REGISTRY or tool_name in HANDY_CODER_CORE_TOOLS:
            mcp_server = None
        else:
            mcp_server = mcp_server or "nativetool"
    native_tool_names = set(NATIVE_TOOL_REGISTRY) | HANDY_CODER_CORE_TOOLS
    source = (
        "native-tool"
        if tool_name in native_tool_names or tool_name == "update_scratchpad"
        else (mcp_server or "nativetool")
    )

    # Select the most useful identifying argument for the called operation.
    candidates: list = [
        "paths",
        "path",
        "file_path",
        "filePath",
        "command",
        "cmd",
        "query",
        "pattern",
        "url",
        "target",
        "tool_name",
        "action",
        "name",
        "question",
        "message",
        "content",
        "kwargs",
    ]
    main_key = next((key for key in candidates if args.get(key)), None)
    if main_key is None and args:
        main_key = next(iter(args))
    if tool_name == "update_task_context" and "content" in args:
        # The call event already stores at most 100 characters; this limit also
        # protects rendering of older histories that may contain the full value.
        value = str(args["content"])
        if len(value) > 100:
            value = value[:97] + "..."
        parameter = value or "empty context patch"
    elif main_key is None:
        parameter: str = "no parameters"
    else:
        value = args[main_key]
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, ensure_ascii=False)
        parameter = _truncate(str(value))
    parameter_markup = _highlight(parameter)
    line = (
        f"[bold {BRAND_COLOR}]NEXUS[/] used "
        f"[bold {TOOL_HIGHLIGHT_COLOR}]{escape(source)}[/] / "
        f"[bold {TOOL_HIGHLIGHT_COLOR}]{escape(tool_name)}[/]: "
        f"{parameter_markup}"
    )
    return line
