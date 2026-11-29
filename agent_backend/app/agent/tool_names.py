"""Canonical recognition for Nexus proxy tool names."""

import json
from typing import Any

def normalize_tool_name(name: Any) -> Any:
    """Map accepted invoke_tool aliases to the canonical operation name."""
    if not isinstance(name, str):
        return name
    if name in {"invoke_tool", "mcp_nexus_invoke_tool"}:
        return "invoke_tool"
    try:
        qualified = json.loads(name)
    except (TypeError, ValueError):
        return name
    if qualified == ["nexus", "invoke_tool"]:
        return "invoke_tool"
    return name

# Discovery/introspection tools that carry no actionable evidence.
# Defined here (leaf module) so both goals.py and loop.py can import it
# without risk of circular imports.
DISCOVERY_META_TOOLS = frozenset(
    {
        "get_capabilities",
        "mcp_nexus_get_capabilities",
        "get_tool_details",
        "mcp_nexus_get_tool_details",
        "nexus_get_capabilities",
        "nexus_get_tool_details",
    }
)

CAPABILITY_CATEGORIES = frozenset(
    {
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
    }
)

def is_capability_category(name: Any) -> bool:
    """Is capability category function."""
    if not isinstance(name, str):
        return False
    return name.strip().casefold() in {
        cat.casefold() for cat in CAPABILITY_CATEGORIES
    }

def category_tool_rejection(category: str) -> dict[str, str]:
    """Category tool rejection function."""
    return {
        "error": f"'{category}' is a capability category, not a runtime tool; inspect get_capabilities output for the actual tool name",
        "error_code": "capability_category_not_a_tool",
    }
