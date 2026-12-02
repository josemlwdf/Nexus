"""Boolean-string coercion for tool arguments.

Open-weight models sometimes return boolean parameters as the strings
"true"/"false" (or "1"/"0", "yes"/"no"). Schema validators reject those, so
this module normalizes them to real booleans immediately before tool
execution. Only string values are ever touched; everything else passes
through unchanged, and unknown values are never guessed.
"""

from __future__ import annotations

from typing import Any

# MCP tools exposed through the native bridge carry this prefix
# (e.g. mcp_nexus_native_git_manage -> git_manage).
_MCP_NATIVE_PREFIX = "mcp_nexus_native_"

# Static fallback for registry misses, seeded with the boolean-heavy params
# of the tools most likely to receive string booleans from open-weight models.
_STATIC_BOOL_PARAMS: dict[str, frozenset[str]] = {
    "git_manage": frozenset(
        {
            "include_status",
            "stage_all",
            "diff_reviewed",
            "all",
            "force",
            "diff_stat",
            "name_only",
            "oneline",
            "all_refs",
            "set_upstream",
            "force_with_lease",
            "tags",
            "dry_run",
            "preview_only",
        }
    ),
    "spawn_subagent": frozenset({"wait_for_result", "defer_user_messages"}),
}

# Conventional boolean parameter names: coerced even for tools that are not
# in the registry or the static fallback table.
_CONVENTIONAL_BOOL_KEYS = frozenset(
    {
        "include_status",
        "stage_all",
        "diff_reviewed",
        "all",
        "force",
        "force_with_lease",
        "dry_run",
        "preview_only",
        "recursive",
        "verbose",
        "wait_for_result",
        "defer_user_messages",
        "set_upstream",
        "tags",
        "oneline",
        "all_refs",
        "diff_stat",
        "name_only",
    }
)

_TRUTHY_STRINGS = frozenset({"true", "1", "yes", "on"})
_FALSY_STRINGS = frozenset({"false", "0", "no", "off"})


def _registry_bool_params(base_name: str) -> set[str]:
    """Extract boolean-typed parameter names from NATIVE_TOOL_REGISTRY."""
    bool_params: set[str] = set()
    try:
        from .native_tool_registry import NATIVE_TOOL_REGISTRY

        entry = NATIVE_TOOL_REGISTRY.get(base_name)
        if isinstance(entry, dict):
            schema = entry.get("schema")
            if isinstance(schema, dict):
                properties = schema.get("properties")
                if isinstance(properties, dict):
                    for param_name, param_spec in properties.items():
                        if (
                            isinstance(param_spec, dict)
                            and param_spec.get("type") == "boolean"
                        ):
                            bool_params.add(str(param_name))
    except Exception:  # noqa: BLE001 — coercion must never raise
        pass
    if not bool_params:
        bool_params |= set(_STATIC_BOOL_PARAMS.get(base_name, frozenset()))
    return bool_params


def _base_tool_name(tool_name: str) -> str:
    """Strip the MCP native prefix so registry lookups hit the base name."""
    if tool_name.startswith(_MCP_NATIVE_PREFIX):
        return tool_name[len(_MCP_NATIVE_PREFIX) :]
    return tool_name


def coerce_bool_strings(tool_name: str, args: dict) -> dict:
    """Coerce "true"/"false"-style strings to booleans for known bool params.

    Only top-level string values for boolean parameters are converted.
    Numeric strings ("10"), non-string values, and unrecognized words are
    left untouched. Never raises: on any internal error the original args
    are returned unchanged.
    """
    if not isinstance(args, dict) or not args:
        return args
    try:
        base_name = _base_tool_name(str(tool_name or ""))
        bool_params = _registry_bool_params(base_name)
        # Conventional boolean names are coerced even for unregistered tools.
        bool_params |= _CONVENTIONAL_BOOL_KEYS.intersection(args.keys())
        if not bool_params:
            return args

        coerced: dict[str, Any] = {}
        changed = False
        for key, value in args.items():
            if key in bool_params and isinstance(value, str):
                normalized = value.strip().lower()
                if normalized in _TRUTHY_STRINGS:
                    coerced[key] = True
                    changed = True
                    continue
                if normalized in _FALSY_STRINGS:
                    coerced[key] = False
                    changed = True
                    continue
            coerced[key] = value
        return coerced if changed else args
    except Exception:  # noqa: BLE001 — coercion must never raise
        return args
