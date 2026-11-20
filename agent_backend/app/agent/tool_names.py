"""Canonical recognition for Handy Coder proxy tool names."""

import json
from typing import Any


def normalize_handy_coder_tool_name(name: Any) -> Any:
    """Map accepted invoke_tool aliases to the legacy operation name."""
    if not isinstance(name, str):
        return name
    if name in {"invoke_tool", "mcp_handy_coder_invoke_tool"}:
        return "invoke_tool"
    try:
        qualified = json.loads(name)
    except (TypeError, ValueError):
        return name
    if qualified == ["handy-coder", "invoke_tool"]:
        return "invoke_tool"
    return name
