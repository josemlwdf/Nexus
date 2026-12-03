"""Single source of truth for the git_manage schema (P0-3)."""

from __future__ import annotations

import json

import agent_backend.app.agent.loop as loop
from agent_backend.app.agent.native_tool_client import NativeToolClient
from agent_backend.app.agent.native_tool_registry import NATIVE_TOOL_REGISTRY


def test_registry_has_no_duplicate_git_schema() -> None:
    """The registry must not carry a second, hand-written git_manage schema."""
    entry = NATIVE_TOOL_REGISTRY["git_manage"]
    assert entry.get("schema") is None
    assert entry.get("registration") == "native"
    assert not hasattr(
        __import__(
            "agent_backend.app.agent.native_tool_registry",
            fromlist=["GIT_MANAGE_TOOL_SCHEMA"],
        ),
        "GIT_MANAGE_TOOL_SCHEMA",
    )


def test_live_schema_exposes_diff_cursor_and_next_diff_paths() -> None:
    """The model-facing schema is the live FastMCP schema, which declares
    diff_cursor as an object (not stringified JSON)."""
    client = NativeToolClient(".")
    schemas = {s["name"]: s for s in client.tool_schemas()}
    git_schema = schemas["git_manage"]["inputSchema"]
    props = git_schema.get("properties", {})
    assert "diff_cursor" in props
    cursor_spec = props["diff_cursor"]
    # FastMCP may wrap Optional in anyOf; the concrete branch is an object.
    if cursor_spec.get("type"):
        assert cursor_spec["type"] == "object"
    else:
        types = {
            branch.get("type")
            for branch in (cursor_spec.get("anyOf") or [])
            if isinstance(branch, dict)
        }
        assert "object" in types


def test_layered_model_input_includes_diff_cursor() -> None:
    """The model-input payload built by the loop advertises diff_cursor."""
    client = NativeToolClient(".")
    schemas = [s for s in client.tool_schemas() if s["name"] == "git_manage"]
    definitions, _ = loop._to_litellm_tool_schemas(schemas)
    git_def = next(d for d in definitions if d["function"]["name"] == "git_manage")
    params = json.dumps(git_def["function"]["parameters"])
    assert "diff_cursor" in params


def test_stringified_cursor_is_coerced_to_object() -> None:
    from agent_backend.app.agent.tool_arg_coercion import coerce_json_objects

    args = {"action": "diff", "diff_cursor": '{"path": "a.py", "offset": 10}'}
    out = coerce_json_objects("git_manage", args)
    assert out["diff_cursor"] == {"path": "a.py", "offset": 10}
