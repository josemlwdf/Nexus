"""Tests for the read_files native tool — duplicate-call rejection and corrected-argument retry."""

from __future__ import annotations

import json

import agent_backend.app.agent.loop as agent_loop


def test_native_identical_failed_retry_is_rejected_before_execution(monkeypatch) -> None:
    calls = []
    requests = []

    def completion(**kwargs):
        requests.append(kwargs)
        if len(requests) <= 2:
            return {"choices": [{"message": {
                "role": "assistant",
                "content": "I will try the same operation.",
                "tool_calls": [{
                    "id": f"attempt-{len(requests)}",
                    "type": "function",
                    "function": {
                        "name": "read_files",
                        "arguments": json.dumps({"paths": ["missing.txt"]}),
                    },
                }],
            }}]}
        return {"choices": [{"message": {"role": "assistant", "content": "Done"}}]}

    def execute(name, args):
        calls.append((name, args))
        return {"error_code": "not_found", "message": "missing"}

    monkeypatch.setattr(agent_loop, "completion", completion)
    result = agent_loop.run_agent_loop(
        prompt="Read this file",
        history=[{"role": "user", "content": "Read this file"}],
        mode="agent",
        is_parent_agent=True,
        mcp_tool_schemas=[{
            "server": "nexus-native", "name": "read_files", "tool_id": "read_files",
            "inputSchema": {"type": "object", "properties": {"paths": {"type": "array"}}},
            "description": "read files",
        }],
        tool_executor=execute,
    )
    results = [m for m in result["history"] if m.get("role") == "tool"]
    assert len(calls) == 1
    assert json.loads(results[1]["content"])["error_code"] == "duplicate_failed_call"
    assistant_turns = [m for m in requests[1]["messages"] if m.get("role") == "assistant" and m.get("tool_calls")]
    assert assistant_turns and "content" not in assistant_turns[0]


def test_native_corrected_arguments_can_run_after_a_failure(monkeypatch) -> None:
    calls = []
    requests = []
    argument_sets = [
        {"paths": ["missing.txt"]},
        {"paths": ["present.txt"]},
    ]

    def completion(**kwargs):
        requests.append(kwargs)
        if len(requests) <= len(argument_sets):
            return {"choices": [{"message": {
                "role": "assistant",
                "tool_calls": [{
                    "id": f"corrected-{len(requests)}",
                    "type": "function",
                    "function": {
                        "name": "read_files",
                        "arguments": json.dumps(argument_sets[len(requests) - 1]),
                    },
                }],
            }}]}
        return {"choices": [{"message": {"role": "assistant", "content": "Done"}}]}

    def execute(name, args):
        calls.append((name, args))
        return {"error_code": "not_found", "message": "missing"} if len(calls) == 1 else {"content": "found"}

    monkeypatch.setattr(agent_loop, "completion", completion)
    result = agent_loop.run_agent_loop(
        prompt="Read the available file",
        history=[{"role": "user", "content": "Read the available file"}],
        mode="agent",
        is_parent_agent=True,
        mcp_tool_schemas=[{
            "server": "nexus-native", "name": "read_files", "tool_id": "read_files",
            "inputSchema": {"type": "object", "properties": {"paths": {"type": "array"}}},
            "description": "read files",
        }],
        tool_executor=execute,
    )
    assert result["status"] == "completed"
    assert [args for _name, args in calls] == argument_sets
