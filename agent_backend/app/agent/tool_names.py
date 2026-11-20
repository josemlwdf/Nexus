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


HANDY_CODER_CAPABILITY_CATEGORIES = frozenset({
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
})


def is_capability_category(name: Any) -> bool:
    if not isinstance(name, str):
        return False
    return name.strip().casefold() in {cat.casefold() for cat in HANDY_CODER_CAPABILITY_CATEGORIES}


def category_tool_rejection(category: str) -> dict[str, str]:
    return {
        "error": f"'{category}' is a capability category, not a runtime tool; inspect get_capabilities output for the actual tool name",
        "error_code": "capability_category_not_a_tool",
    }

