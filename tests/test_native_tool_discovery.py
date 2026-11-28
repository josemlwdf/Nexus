from __future__ import annotations

import json
from pathlib import Path

from agent_backend.app.agent.native_tool_client import NativeToolClient
import agent_backend.app.agent.loop as agent_loop


CORE = {
    "read_files", "create_file", "apply_edits", "find_files", "list_dir",
    "git_manage", "terminal_exec",
}


def test_native_core_is_visible_before_capability_discovery_and_expands_after(
    tmp_path, monkeypatch
) -> None:
    client = NativeToolClient(str(tmp_path))
    initial_schemas = client.tool_schemas()
    first = {item["name"] for item in initial_schemas}
    assert CORE <= first
    assert "get_capabilities" in first
    assert "search_text" not in first

    requests = []
    monkeypatch.setattr(agent_loop, "completion", lambda **kwargs: (
        requests.append(kwargs)
        or {"choices": [{"message": {"content": "ready"}}]}
    ))
    agent_loop.run_agent_loop(
        prompt="Use the available tools for this task.",
        history=[{"role": "user", "content": "Use the available tools for this task."}],
        mode="agent",
        is_parent_agent=True,
        mcp_tool_schemas=initial_schemas,
        tool_executor=client.call_tool,
    )
    first_request_names = {
        item["function"]["name"] for item in requests[0]["tools"]
    }
    assert {f"mcp_nexus_native_{name}" for name in CORE} <= first_request_names
    assert not any("handy_coder" in name or "invoke_tool" in name for name in first_request_names)

    history = [{
        "role": "assistant",
        "tool_calls": [{
            "function": {"name": "mcp_nexus_native_get_capabilities"},
        }],
    }]
    expanded = {item["name"] for item in client.tool_schemas(history)}
    assert CORE <= expanded
    assert {"get_tool_details", "search_text", "code_intel"} <= expanded

    # Exercise every initially exposed core route through the same client used
    # to build the schemas. File operations stay inside the isolated workspace.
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


def test_capability_defaults_categories_and_compact_payload() -> None:
    client = NativeToolClient(str(Path.cwd()))
    client.tool_schemas()  # Initialize the registered native capability tool.
    from agent_backend.app.tools.lib.workspace_context.get_capabilities.get_capabilities import (
        get_capabilities,
    )

    default = get_capabilities()
    empty = get_capabilities(categories=[])
    assert default == empty
    assert get_capabilities(categories=["documentation"]) == default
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
    assert {"planning", "documentation", "communication"} <= set(props)
    assert set(props["categories"]["items"]["enum"]).isdisjoint(
        {"core", "documentation", "communication"}
    )

    full = get_capabilities(categories=list(props["categories"]["items"]["enum"]))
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


def test_capability_then_discovered_git_call_dispatches_on_next_request(monkeypatch) -> None:
    client = NativeToolClient(str(Path.cwd()))
    history = [
        {"role": "user", "content": "Check the repository status."},
        {
            "role": "assistant",
            "tool_calls": [{
                "id": "cap-call",
                "type": "function",
                "function": {
                    "name": "mcp_nexus_native_get_capabilities",
                    "arguments": "{}",
                },
            }],
        },
        {"role": "tool", "tool_call_id": "cap-call", "content": "{}"},
    ]
    requests = []
    calls = []

    def completion(**kwargs):
        requests.append(kwargs)
        if len(requests) == 1:
            return {"choices": [{"message": {
                "role": "assistant",
                "tool_calls": [{
                    "id": "git-call",
                    "type": "function",
                    "function": {
                        "name": "mcp_nexus_native_git_manage",
                        "arguments": json.dumps({"action": "status"}),
                    },
                }],
            }}]}
        return {"choices": [{"message": {"content": "Status checked."}}]}

    def dispatch(name, arguments):
        calls.append((name, arguments))
        return client.call_tool(name, arguments)

    monkeypatch.setattr(agent_loop, "completion", completion)
    result = agent_loop.run_agent_loop(
        prompt="Check the repository status.",
        history=history,
        mode="agent",
        is_parent_agent=True,
        mcp_tool_schemas=client.tool_schemas(history),
        tool_executor=dispatch,
    )
    assert result["status"] == "completed"
    assert "mcp_nexus_native_git_manage" in {
        tool["function"]["name"] for tool in requests[0]["tools"]
    }
    assert calls == [("git_manage", {"action": "status"})]

