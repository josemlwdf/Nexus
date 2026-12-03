"""Tests for the get_capabilities native tool — schema shape, category filtering, and tool expansion."""

from __future__ import annotations

import json
from pathlib import Path

import agent_backend.app.agent.loop as agent_loop
from agent_backend.app.agent.native_tool_client import NativeToolClient


CORE = {
    "read_files", "create_file", "apply_edits", "find_files", "list_dir",
    "git_manage", "terminal_exec",
}


def test_native_core_is_visible_after_capability_discovery(
    tmp_path, monkeypatch
) -> None:
    # tool_schemas() now returns all tools immediately (progressive disclosure removed).
    client = NativeToolClient(str(tmp_path))
    initial_schemas = client.tool_schemas()
    first = {item["name"] for item in initial_schemas}
    assert "get_capabilities" in first
    assert CORE <= first
    assert "search_text" in first

    requests = []
    monkeypatch.setattr(agent_loop, "completion", lambda **kwargs: (
        requests.append(kwargs)
        or {"choices": [{"message": {"content": "ready"}}]}
    ))
    agent_loop.run_agent_loop(
        prompt="Use the available tools for this task.",
        history=[{"role": "user", "content": "Use the available tools for this task."}],
        mode="agent",
        mcp_tool_schemas=initial_schemas,
        tool_executor=client.call_tool,
    )
    first_request_names = {
        item["function"]["name"] for item in requests[0]["tools"]
    }
    # get_capabilities is deferred (Tier-2): it is advertised via AVAILABLE ON
    # DEMAND rather than the tools[] surface, and remains dispatchable.
    assert "get_capabilities" not in first_request_names

    # tool_schemas(history) also returns all tools regardless of history.
    history = [{
        "role": "assistant",
        "tool_calls": [{
            "function": {"name": "get_capabilities"},
        }],
    }]
    expanded = {item["name"] for item in client.tool_schemas(history)}
    assert CORE <= expanded
    assert {"get_tool_details", "search_text", "code_intel"} <= expanded

    assert "error_code" not in client.call_tool(
        "create_file", {
            "path": "marker.txt", "content": "before",
            "summary": "Create native dispatch fixture",
        }
    )
    assert "error" not in client.call_tool("read_files", {"paths": ["marker.txt"]})
    assert "error" not in client.call_tool("apply_edits", {
        "edits": [{"path": "marker.txt", "pattern": "before", "replacement": "after"}],
        "summary": "Exercise native edit dispatch",
    })
    assert "error" not in client.call_tool("find_files", {"glob_pattern": "marker"})
    assert "error" not in client.call_tool("list_dir", {"path": "."})
    assert "error" not in client.call_tool("terminal_exec", {"command": "python --version"})

    git_client = NativeToolClient(str(Path.cwd()))
    result = git_client.call_tool("git_manage", {"action": "status"})
    assert isinstance(result, dict)
    assert "error" not in result
    assert "_porcelain_v2" not in result
    assert "working_tree" not in result
    assert "untracked_files" in result
    assert set(result) >= {"staged", "modified", "deleted", "git_state"}
    assert isinstance(result["git_state"], dict)


def test_capability_defaults_categories_and_compact_payload() -> None:
    client = NativeToolClient(str(Path.cwd()))
    client.tool_schemas()
    from agent_backend.app.tools.lib.workspace_context.get_capabilities.get_capabilities import (
        get_capabilities,
    )

    default = get_capabilities()
    empty = get_capabilities(categories=[])
    assert default == empty
    # "documentation" is not a tool category; calling it returns a skills-only view, not the default.
    core_names = {
        name
        for category in default["tools"].values()
        for name in category
    }
    assert CORE <= core_names
    assert all(set(item) == {"description", "available"}
               for category in default["tools"].values() for item in category.values())
    assert all(item["available"] is None or isinstance(item["available"], bool)
               for category in default["tools"].values() for item in category.values())

    explicit = get_capabilities(categories=["code_analysis"])
    assert set(explicit["tools"]) == {"code_analysis"}
    assert {"search_text", "code_intel"} <= set(explicit["tools"]["code_analysis"])

    planned = get_capabilities(categories=["planning"])
    assert "tools" not in planned or "planning" not in planned["tools"]
    assert "skills" in planned
    assert any(item["name"] == "plan" for item in planned["skills"])

    from agent_backend.app.agent.native_tool_client import _get_mcp
    tool = _get_mcp()._tool_manager._tools["get_capabilities"]
    props = tool.parameters["properties"]
    # The API now uses a single "categories" list parameter.
    assert "categories" in props
    categories_enum = set(props["categories"]["items"]["enum"])
    # planning/documentation/communication are valid category strings in the enum.
    assert {"planning", "documentation", "communication"} <= categories_enum
    # "core" is not a valid category name.
    assert "core" not in categories_enum

    tool_categories = categories_enum - {"planning", "documentation", "communication", "workspace_context"}
    full = get_capabilities(categories=list(tool_categories))
    assert set(full["tools"]) == {
        "file_management", "code_analysis", "build_test", "web", "system",
        "image", "git_management", "skills",
    }
    assert all(category and all(set(details) == {"description", "available"}
                               for details in category.values())
               for category in full["tools"].values())
    full_tool_names = {
        name for category in full["tools"].values() for name in category
    }
    assert {"read_files", "git_manage", "terminal_exec", "code_intel"} <= full_tool_names
    assert "documentation" not in full["tools"]
    assert "communication" not in full["tools"]
