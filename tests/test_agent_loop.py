"""Module documentation."""

import json
import os

import pytest

from agent_backend.app.agent import loop
from agent_backend.app.agent.loop import (
    AWAITING_INPUT_MARKER,
    MODEL_NOT_FOUND_ERROR,
    run_agent_loop,
)

def test_run_agent_loop_completes_with_fallback_response(monkeypatch) -> None:
    """Test run agent loop completes with fallback response function."""
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **_kwargs: {"choices": [{"message": {"content": ""}}]},
    )
    result = run_agent_loop(
        prompt="hello",
        history=[{"role": "user", "content": "hello"}],
    )

    assert result["status"] == "completed"
    assert "Processed prompt: hello" in result["output"]
    assert result["history"][-1]["role"] == "assistant"

def test_run_agent_loop_does_not_pause_for_input_marker(monkeypatch) -> None:
    """Only an explicit ask_question tool call pauses the job."""
    monkeypatch.setattr(
        loop, "completion", lambda **_kwargs: {"choices": [{"message": {"content": "Could you share more?"}}]}
    )
    result = run_agent_loop(
        prompt="ignored",
        history=[{"role": "user", "content": f"please {AWAITING_INPUT_MARKER}"}],
    )
    assert result["status"] == "completed"
    assert "Could you share more?" in result["output"]
    assert result["history"][-1]["role"] == "assistant"

def test_run_agent_loop_applies_provider_prefix_to_unprefixed_model(
    monkeypatch,
) -> None:
    """It should send provider-prefixed model names to LiteLLM when needed."""
    observed: dict[str, str] = {}

    def _fake_completion(*, model, messages, tools=None) -> dict:
        """Fake completion function."""
        del messages, tools
        observed["model"] = model
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    result = run_agent_loop(
        prompt="hello",
        history=[{"role": "user", "content": "hello"}],
        model="gpt-x",
        provider="openai",
    )

    assert result["status"] == "completed"
    assert observed["model"] == "openai/gpt-x"

def test_run_agent_loop_does_not_double_prefix_model(monkeypatch) -> None:
    """It should keep already-prefixed LiteLLM model names unchanged."""
    observed: dict[str, str] = {}

    def _fake_completion(*, model, messages, tools=None) -> dict:
        """Fake completion function."""
        del messages, tools
        observed["model"] = model
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    result = run_agent_loop(
        prompt="hello",
        history=[{"role": "user", "content": "hello"}],
        model="openai/gpt-x",
        provider="openai",
    )

    assert result["status"] == "completed"
    assert observed["model"] == "openai/gpt-x"

def _tool_attempt(call_id: str, name: str, arguments: dict, result: dict) -> list[dict]:
    """Tool attempt function."""
    return [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)},
    ]

def test_prune_superseded_attempts_by_success_or_duplicate_arguments() -> None:
    """Test prune superseded attempts by success or duplicate arguments function."""
    history: list = [{"role": "user", "content": "work"}]
    history += _tool_attempt(
        "failed-old", "read_files", {"path": "a"}, {"error": "missing"}
    )
    history += _tool_attempt(
        "other-tool", "search_text", {"path": "a"}, {"error": "missing"}
    )
    history += _tool_attempt(
        "different-args", "read_files", {"path": "b"}, {"content": "b"}
    )
    history += _tool_attempt(
        "same-old",
        "terminal_exec",
        {"command": "pytest", "cwd": "."},
        {"content": "old"},
    )
    history += _tool_attempt(
        "same-new",
        "terminal_exec",
        {"cwd": ".", "command": "pytest"},
        {"error": "retry failed"},
    )
    original = json.loads(json.dumps(history))

    pruned = loop._prune_superseded_tool_attempts(history)

    retained_ids: set = {
        item.get("tool_call_id") for item in pruned if item.get("role") == "tool"
    }
    assert retained_ids == {"other-tool", "different-args", "same-old", "same-new"}
    assert history == original
    assert not any(
        call.get("id") == "failed-old"
        for item in pruned
        if item.get("role") == "assistant"
        for call in item.get("tool_calls", [])
    )

def test_prune_retains_failures_until_success_and_resets_on_success() -> None:
    """Test prune retains failures until success and resets on success function."""
    history: list = []
    history += _tool_attempt(
        "a1", "read_files", {"path": "a"}, {"error": "one", "error_count": 1}
    )
    history += _tool_attempt(
        "b1", "search_text", {}, {"error": "other", "error_count": 1}
    )
    history += _tool_attempt(
        "a2", "read_files", {"path": "b"}, {"error": "two", "error_count": 2}
    )

    # Failures with different arguments are kept until a successful call occurs
    pruned = loop._prune_superseded_tool_attempts(history)
    assert {
        item.get("tool_call_id") for item in pruned if item.get("role") == "tool"
    } == {"a1", "a2", "b1"}
    assert loop._consecutive_tool_failures(history, "read_files") == 2
    assert loop._consecutive_tool_failures(history, "search_text") == 1

    # Once a successful read_files call is performed, all older failures for read_files are pruned
    history += _tool_attempt("a3", "read_files", {"path": "c"}, {"content": "ok"})
    pruned_after_success = loop._prune_superseded_tool_attempts(history)
    assert {
        item.get("tool_call_id")
        for item in pruned_after_success
        if item.get("role") == "tool"
    } == {"b1", "a3"}
    assert loop._consecutive_tool_failures(history, "read_files") == 0

def test_success_resets_consecutive_tool_failure_count() -> None:
    """Test success resets consecutive tool failure count function."""
    history = _tool_attempt("a1", "read_files", {}, {"error": "one", "error_count": 1})
    history += _tool_attempt("a2", "read_files", {"retry": True}, {"content": "ok"})

    assert loop._consecutive_tool_failures(history, "read_files") == 0
    pruned = loop._prune_superseded_tool_attempts(history)
    assert {
        item.get("tool_call_id") for item in pruned if item.get("role") == "tool"
    } == {"a2"}

def test_prune_duplicate_tool_calls_keeps_latest_result() -> None:
    """Test prune duplicate tool calls keeps latest result function."""
    history: list = []
    history += _tool_attempt(
        "old-read", "read_files", {"path": "config.py"}, {"content": "v1"}
    )
    history += _tool_attempt(
        "other", "search_text", {"query": "foo"}, {"content": "matches"}
    )
    history += _tool_attempt(
        "new-read", "read_files", {"path": "config.py"}, {"content": "v2"}
    )

    pruned = loop._prune_duplicate_tool_calls(history)
    retained_ids: set = {
        item.get("tool_call_id") for item in pruned if item.get("role") == "tool"
    }
    assert retained_ids == {"other", "new-read"}

def test_prune_unwraps_invoke_tool_and_cleans_failures_after_successful_commit() -> (
    None
):
    """Old failed calls for git_manage and invoke_tool wrapper errors are removed on commit success."""
    messages: list = [
        {"role": "user", "content": "commit my changes"},
        # 1. Incorrect invoke_tool arguments (wrapper failure)
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": '{"bad_key": "val"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": json.dumps({"error": "missing tool_name"}),
        },
        # 2. Invalid Git staging arguments (git_manage MCP error via isError: true)
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {
                                "tool_name": "git_manage",
                                "arguments": {
                                    "action": "add",
                                    "args": ["--invalid-flag"],
                                },
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c2",
            "content": json.dumps(
                {
                    "isError": True,
                    "content": [{"type": "text", "text": "Error: invalid flag"}],
                }
            ),
        },
        # 3. Repeated staging timeout (exit_code 124)
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c3",
                    "type": "function",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {
                                "tool_name": "git_manage",
                                "arguments": {"action": "add", "args": ["all"]},
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c3",
            "content": json.dumps({"exit_code": 124, "stderr": "timed out"}),
        },
        # 4. Unsuccessful terminal command (terminal_exec exit_code 1)
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c4",
                    "type": "function",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {
                                "tool_name": "terminal_exec",
                                "arguments": {"command": "pytest"},
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c4",
            "content": json.dumps({"exit_code": 1, "stderr": "tests failed"}),
        },
        # 5. Invalid commit message (git_manage isError: true)
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c5",
                    "type": "function",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {
                                "tool_name": "git_manage",
                                "arguments": {
                                    "action": "commit",
                                    "args": ["-m", "commit changes"],
                                },
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c5",
            "content": json.dumps(
                {
                    "isError": True,
                    "content": [
                        {"type": "text", "text": "Error: message cannot contain commit"}
                    ],
                }
            ),
        },
        # 6. Successful commit
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c6",
                    "type": "function",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {
                                "tool_name": "git_manage",
                                "arguments": {
                                    "action": "commit",
                                    "args": ["-m", "implement feature"],
                                },
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c6",
            "content": json.dumps({"exit_code": 0, "commit": "abc1234"}),
        },
        # 7. Git status check
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c7",
                    "type": "function",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {
                                "tool_name": "git_manage",
                                "arguments": {"action": "status"},
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c7",
            "content": json.dumps({"status": "clean"}),
        },
        # 8. Duplicate Git status check
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c8",
                    "type": "function",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {
                                "tool_name": "git_manage",
                                "arguments": {"action": "status"},
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c8",
            "content": json.dumps({"status": "clean"}),
        },
    ]

    pruned = loop._prune_superseded_tool_attempts(messages)
    pruned = loop._prune_duplicate_tool_calls(pruned)

    retained_tool_ids: set = {
        item.get("tool_call_id") for item in pruned if item.get("role") == "tool"
    }
    # c1 (invoke_tool error), c2 (staging args), c3 (staging timeout), c5 (commit msg) are pruned because git commit / invoke_tool succeeded.
    # c4 (terminal_exec error) is KEPT because terminal_exec hasn't succeeded.
    # c6 (successful commit) is KEPT.
    # c7 is pruned because c8 is a duplicate call with identical parameters.
    # c8 is KEPT (latest status).
    assert retained_tool_ids == {"c4", "c6", "c8"}

def test_agent_loop_persists_consecutive_failure_count_in_tool_results(
    monkeypatch,
) -> None:
    """Test agent loop persists consecutive failure count in tool results function."""
    calls: int = 0

    def fake_completion(**_kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        if calls <= 2:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": f"failure-{calls}",
                                    "type": "function",
                                    "function": {
                                        "name": "search",
                                        "arguments": json.dumps({"attempt": calls}),
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = loop.run_agent_loop(
        prompt="search",
        history=[{"role": "user", "content": "search"}],
        mcp_tools=["search"],
        tool_executor=lambda *_args: {"error": "failed"},
    )

    error_counts: list = [
        json.loads(item["content"])["error_count"]
        for item in result["history"]
        if item.get("role") == "tool"
    ]
    assert error_counts == [1, 2]

def test_prune_superseded_attempt_preserves_other_calls_in_group() -> None:
    """Test prune superseded attempt preserves other calls in group function."""
    grouped: dict = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "failed",
                "type": "function",
                "function": {"name": "read_files", "arguments": '{"path":"a"}'},
            },
            {
                "id": "keep",
                "type": "function",
                "function": {"name": "search_text", "arguments": '{"query":"a"}'},
            },
        ],
    }
    messages: list = [
        {"role": "user", "content": "work"},
        grouped,
        {"role": "tool", "tool_call_id": "failed", "content": '{"error":"missing"}'},
        {"role": "tool", "tool_call_id": "keep", "content": '{"content":"found"}'},
        *_tool_attempt("retry", "read_files", {"path": "a"}, {"content": "found"}),
    ]

    pruned = loop._prune_superseded_tool_attempts(messages)

    grouped_after = next(item for item in pruned if item.get("role") == "assistant")
    assert [call["id"] for call in grouped_after["tool_calls"]] == ["keep"]
    assert {
        item.get("tool_call_id") for item in pruned if item.get("role") == "tool"
    } == {"keep", "retry"}

def test_agent_request_prunes_history_without_mutating_stored_messages(
    monkeypatch,
) -> None:
    """Test agent request prunes history without mutating stored messages function."""
    requests: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        requests.append(kwargs["messages"])
        return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    history: list = [{"role": "user", "content": "retry"}]
    history += _tool_attempt("old", "read_files", {"path": "a"}, {"error": "missing"})
    history += _tool_attempt("new", "read_files", {"path": "b"}, {"content": "found"})
    original = json.loads(json.dumps(history))

    result = run_agent_loop(prompt="retry", history=history)

    assert result["status"] == "completed"
    assert history == original
    request_ids: set = {
        item.get("tool_call_id") for item in requests[0] if item.get("role") == "tool"
    }
    assert request_ids == {"new"}
    assistant_calls: list = [
        call.get("id")
        for item in requests[0]
        if item.get("role") == "assistant"
        for call in item.get("tool_calls", [])
    ]
    assert assistant_calls == ["new"]

def test_run_agent_loop_records_model_for_provider_generated_messages(
    monkeypatch,
) -> None:
    """It should attribute tool calls and replies to the provider that answered."""
    calls: list = []
    provider_requests: list = []

    def _fake_completion(*, model, messages, tools=None) -> dict:
        """Fake completion function."""
        del tools
        calls.append(model)
        provider_requests.append(messages)
        if model == "openai/primary":
            raise RuntimeError("primary unavailable")
        if calls.count(model) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "update_task_context",
                                        "arguments": '{"content":"remember this"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "answer"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)
    result = run_agent_loop(
        prompt="hello",
        history=[{"role": "user", "content": "hello"}],
        llm_providers=[
            {"id": "primary", "provider": "openai", "model": "primary"},
            {"id": "fallback", "provider": "anthropic", "model": "fallback"},
        ],
    )

    assistant_messages: list = [
        item for item in result["history"] if item.get("role") == "assistant"
    ]
    assert result["status"] == "completed"
    assert result["selected_model"] == "fallback"
    assert result["selected_model_fallback"] is True
    assert [item.get("content") for item in assistant_messages] == [None, "answer"]
    assert all(item["model"] == "fallback" for item in assistant_messages)
    assert all(item["provider"] == "anthropic" for item in assistant_messages)
    assert all(
        "model" not in message and "provider" not in message
        for message in provider_requests[-1]
    )

def test_run_agent_loop_includes_mcp_tools_in_litellm_request(monkeypatch) -> None:
    """It should send discovered MCP tools in the LiteLLM tools request field."""
    observed: dict[str, object] = {}

    def _fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        observed.update(kwargs)
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    result = run_agent_loop(
        prompt="hello",
        history=[{"role": "user", "content": "hello"}],
        model="gpt-x",
        provider="openai",
        mcp_tools=["invoke_tool", "get_tool_details", "get_capabilities"],
        is_parent_agent=False,
    )

    assert result["status"] == "completed"
    assert isinstance(observed.get("tools"), list)
    function_names: list = [item["function"]["name"] for item in observed["tools"]]
    assert "update_task_context" not in function_names
    # Tool selection can omit MCP proxies when the task does not need them.
    assert set(function_names).issubset(
        {
            "mcp_handy_coder_get_capabilities",
            "mcp_handy_coder_get_tool_details",
            "mcp_handy_coder_invoke_tool",
        }
    )
    assert "manage_execution_registry" not in function_names
    from agent_backend.app.agent.tools.task_context import TASK_CONTEXT_TOOL_DESCRIPTION

    assert "after task execution has begun" in TASK_CONTEXT_TOOL_DESCRIPTION

def test_agent_keeps_handy_coder_proxies_on_initial_and_followup_requests(
    monkeypatch,
) -> None:
    """Test agent keeps handy coder proxies on initial and followup requests function."""
    requests: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        requests.append(kwargs)
        if len(requests) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "capabilities",
                                    "type": "function",
                                    "function": {
                                        "name": "mcp_handy_coder_get_capabilities",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="Summarize a short poem.",
        history=[{"role": "user", "content": "Summarize a short poem."}],
        mcp_tools=["invoke_tool", "get_tool_details", "get_capabilities"],
        tool_executor=lambda *_args: {"capabilities": []},
    )

    expected: set = {
        "mcp_handy_coder_get_capabilities",
        "mcp_handy_coder_get_tool_details",
        "mcp_handy_coder_invoke_tool",
    }
    assert result["status"] == "completed"
    assert len(requests) == 2
    for request in requests:
        sent: set = {item["function"]["name"] for item in request["tools"]}
        assert expected <= sent

def test_agent_preserves_discovered_handy_coder_schemas_through_filtering(
    monkeypatch,
) -> None:
    """Test agent preserves discovered handy coder schemas through filtering function."""
    observed: dict = {}

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        observed.update(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    invoke_schema: dict = {
        "type": "object",
        "properties": {
            "tool_name": {"type": "string"},
            "arguments": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
            },
        },
        "required": ["tool_name", "arguments"],
    }
    schemas: list = [
        {
            "server": "handy-coder",
            "name": name,
            "tool_id": name,
            "inputSchema": invoke_schema
            if name == "invoke_tool"
            else {"type": "object", "properties": {}},
        }
        for name in ("get_capabilities", "get_tool_details", "invoke_tool")
    ]
    result = run_agent_loop(
        prompt="Summarize a short poem.",
        history=[{"role": "user", "content": "Summarize a short poem."}],
        mcp_tool_schemas=schemas,
    )

    assert result["status"] == "completed"
    functions: dict = {
        item["function"]["name"]: item["function"] for item in observed["tools"]
    }
    assert {
        "mcp_handy_coder_get_capabilities",
        "mcp_handy_coder_get_tool_details",
        "mcp_handy_coder_invoke_tool",
    } <= functions.keys()
    assert functions["mcp_handy_coder_invoke_tool"]["parameters"] == invoke_schema

def test_plan_mode_handy_coder_exposure_is_unchanged(monkeypatch) -> None:
    """Test plan mode handy coder exposure is unchanged function."""
    observed: dict = {}
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **kwargs: (
            observed.update(kwargs)
            or {"choices": [{"message": {"content": "planned"}}]}
        ),
    )
    schemas: list = [
        {
            "server": "handy-coder",
            "name": name,
            "tool_id": name,
            "inputSchema": {"type": "object", "properties": {}},
        }
        for name in ("get_capabilities", "get_tool_details", "invoke_tool")
    ]

    result = run_agent_loop(
        prompt="make a plan",
        history=[{"role": "user", "content": "make a plan"}],
        mode="plan",
        mcp_tool_schemas=schemas,
    )

    assert result["status"] == "completed"
    names: set = {item["function"]["name"] for item in observed["tools"]}
    assert {
        "mcp_handy_coder_get_capabilities",
        "mcp_handy_coder_get_tool_details",
        "mcp_handy_coder_invoke_tool",
        "search_repository",
        "generate_plan",
    } <= names

def test_parent_agent_exposes_native_mcp_and_spawn_tools(monkeypatch) -> None:
    """Test parent agent exposes native mcp and spawn tools function."""
    observed: dict[str, object] = {}

    def _fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        observed.update(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)
    result = run_agent_loop(
        prompt="coordinate",
        history=[{"role": "user", "content": "coordinate"}],
        mcp_tools=["invoke_tool", "get_capabilities", "get_tool_details"],
        mcp_tool_schemas=[
            {"server": "handy-coder", "name": name, "tool_id": name}
            for name in ("invoke_tool", "get_capabilities", "get_tool_details")
        ],
        is_parent_agent=True,
        handy_coder_categories=["file_management", "build_test"],
    )
    assert result["status"] == "completed"
    tools = observed["tools"]
    assert [item["function"]["name"] for item in tools] == [
        "mcp_handy_coder_get_capabilities",
        "manage_execution_registry",
        "spawn_subagent",
    ]
    assert tools[-2]["function"]["parameters"]["required"] == ["action"]
    registry_properties = tools[-2]["function"]["parameters"]["properties"]
    assert "conversation_id" not in registry_properties
    assert registry_properties["id"]["type"] == "integer"
    assert "task" in registry_properties
    assert (
        "child_job_id" not in registry_properties
        and "parent_job_id" not in registry_properties
    )
    verification_schema = registry_properties["verification"]
    assert verification_schema["type"] == "object"
    assert verification_schema.get("default") is None
    check_schema = verification_schema["additionalProperties"]
    assert check_schema["required"] == ["passed", "evidence"]
    assert check_schema["properties"]["passed"]["type"] == "boolean"
    assert check_schema["properties"]["evidence"]["type"] == "string"
    assert tools[-1]["function"]["parameters"]["required"] == [
        "goal",
        "categories",
        "working_path",
        "thinking_level",
    ]
    assert (
        "enum"
        not in tools[-1]["function"]["parameters"]["properties"]["categories"]["items"]
    )

def test_registry_tool_rejects_wrong_conversation_id(monkeypatch) -> None:
    """Test registry tool rejects wrong conversation id function."""
    calls: int = 0

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "registry-call",
                                    "type": "function",
                                    "function": {
                                        "name": "manage_execution_registry",
                                        "arguments": json.dumps(
                                            {
                                                "action": "list",
                                                "conversation_id": "wrong",
                                            }
                                        ),
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    invoked: list = []
    result = run_agent_loop(
        prompt="coordinate",
        history=[{"role": "user", "content": "coordinate"}],
        is_parent_agent=True,
        execution_registry_conversation_id="right",
        execution_registry_callback=lambda args: invoked.append(args),
    )
    assert result["status"] == "completed"
    assert invoked == []
    assert any(
        "invalid_conversation_id" in item.get("content", "")
        for item in result["history"]
        if item.get("role") == "tool"
    )

def test_registry_tool_resolves_omitted_conversation_id_from_runtime_context(
    monkeypatch,
) -> None:
    """Test registry tool resolves omitted conversation id from runtime context function."""
    calls: int = 0

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "registry-call",
                                    "type": "function",
                                    "function": {
                                        "name": "manage_execution_registry",
                                        "arguments": json.dumps({"action": "list"}),
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    invoked: list = []
    result = run_agent_loop(
        prompt="coordinate",
        history=[{"role": "user", "content": "coordinate"}],
        is_parent_agent=True,
        execution_registry_conversation_id="trusted-active-conv",
        execution_registry_callback=lambda args: invoked.append(args) or {"jobs": []},
    )
    assert result["status"] == "completed"
    assert invoked == [{"action": "list", "conversation_id": "trusted-active-conv"}]
    tool_messages: list = [
        item for item in result["history"] if item.get("role") == "tool"
    ]
    assert len(tool_messages) == 1
    assert "jobs" in tool_messages[0]["content"]

def test_registry_tool_accepts_matching_conversation_id(monkeypatch) -> None:
    """Test registry tool accepts matching conversation id function."""
    calls: int = 0

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "registry-call",
                                    "type": "function",
                                    "function": {
                                        "name": "manage_execution_registry",
                                        "arguments": json.dumps(
                                            {
                                                "action": "list",
                                                "conversation_id": "trusted-active-conv",
                                            }
                                        ),
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    invoked: list = []
    result = run_agent_loop(
        prompt="coordinate",
        history=[{"role": "user", "content": "coordinate"}],
        is_parent_agent=True,
        execution_registry_conversation_id="trusted-active-conv",
        execution_registry_callback=lambda args: invoked.append(args) or {"jobs": []},
    )
    assert result["status"] == "completed"
    assert invoked == [{"action": "list", "conversation_id": "trusted-active-conv"}]

def test_registry_tool_surfaces_validation_error_as_failed_result(monkeypatch) -> None:
    """Test registry tool surfaces validation error as failed result function."""
    calls: int = 0
    progress: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "registry-call",
                                    "type": "function",
                                    "function": {
                                        "name": "manage_execution_registry",
                                        "arguments": json.dumps(
                                            {"action": "update", "id": 1}
                                        ),
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        return {
            "choices": [{"message": {"content": "The registry update was rejected."}}]
        }

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="coordinate",
        history=[{"role": "user", "content": "coordinate"}],
        is_parent_agent=True,
        execution_registry_conversation_id="trusted-active-conv",
        execution_registry_callback=lambda _args: {
            "error": "invalid_verification",
            "details": {
                "issues": [{"path": "verification.check.passed", "expected": "boolean"}]
            },
        },
        progress_publisher=progress.append,
    )

    tool_result = next(item for item in result["history"] if item.get("role") == "tool")
    payload = json.loads(tool_result["content"])
    assert payload["error"] == "invalid_verification"
    assert payload["details"]["issues"][0]["expected"] == "boolean"
    assert payload["error_count"] == 1
    assert any(
        event.get("type") == "tool_outcome" and event.get("failed") is True
        for event in progress
    )

def test_registry_tool_fails_when_omitted_and_no_runtime_context(monkeypatch) -> None:
    """Test registry tool fails when omitted and no runtime context function."""
    calls: int = 0

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "registry-call",
                                    "type": "function",
                                    "function": {
                                        "name": "manage_execution_registry",
                                        "arguments": json.dumps({"action": "list"}),
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    invoked: list = []
    result = run_agent_loop(
        prompt="coordinate",
        history=[{"role": "user", "content": "coordinate"}],
        is_parent_agent=True,
        execution_registry_conversation_id=None,
        execution_registry_callback=lambda args: invoked.append(args),
    )
    assert result["status"] == "completed"
    assert invoked == []
    assert any(
        "invalid_conversation_id" in item.get("content", "")
        for item in result["history"]
        if item.get("role") == "tool"
    )

def test_parent_spawn_subagent_validates_and_dispatches_arguments(monkeypatch) -> None:
    """Test parent spawn subagent validates and dispatches arguments function."""
    observed: list[dict] = []
    completion_count: int = 0
    advertised_schema: dict = {}
    working_path = os.path.abspath(".")

    def _fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal completion_count
        if kwargs.get("tools"):
            advertised_schema.update(
                next(
                    item["function"]["parameters"]
                    for item in kwargs["tools"]
                    if item["function"]["name"] == "spawn_subagent"
                )
            )
        completion_count += 1
        if completion_count == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "spawn-1",
                                    "type": "function",
                                    "function": {
                                        "name": "spawn_subagent",
                                        "arguments": (
                                            json.dumps(
                                                {
                                                    "goal": "inspect a file",
                                                    "categories": ["filesystem"],
                                                    "working_path": working_path,
                                                    "thinking_level": "low",
                                                }
                                            )
                                        ),
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "validated"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)
    result = run_agent_loop(
        prompt="delegate",
        history=[{"role": "user", "content": "delegate"}],
        spawn_subagent_callback=lambda args: (
            observed.append(args)
            or {"id": 5, "objective": "inspect a file", "status": "running"}
        ),
        is_parent_agent=True,
    )
    assert result["status"] == "completed"
    assert observed == [
        {
            "goal": "inspect a file",
            "categories": ["filesystem"],
            "working_path": working_path,
            "thinking_level": "low",
            "wait_for_result": True,
            "defer_user_messages": False,
        }
    ]
    assert advertised_schema["properties"]["wait_for_result"]["default"] is True
    tool_result = next(
        item
        for item in result["history"]
        if item.get("role") == "tool" and item.get("tool_call_id") == "spawn-1"
    )
    assert json.loads(tool_result["content"]) == {
        "id": 5,
        "objective": "inspect a file",
        "status": "running",
    }
    assert (
        "child_job_id" not in tool_result["content"]
        and "registry_id" not in tool_result["content"]
    )

@pytest.mark.parametrize(
    "flags",
    [
        {"wait_for_result": False, "defer_user_messages": False},
        {"wait_for_result": "false", "defer_user_messages": True},
        {"wait_for_result": True, "defer_user_messages": 1},
        {"blocking": True},
    ],
)
def test_spawn_subagent_rejects_invalid_wait_controls(monkeypatch, flags) -> None:
    """Test spawn subagent rejects invalid wait controls function."""
    calls: int = 0
    observed: list = []

    def fake_completion(**_kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        if calls == 1:
            arguments: dict = {
                "goal": "inspect",
                "categories": [],
                "working_path": os.path.abspath("."),
                "thinking_level": "low",
                **flags,
            }
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "invalid-spawn",
                                    "type": "function",
                                    "function": {
                                        "name": "spawn_subagent",
                                        "arguments": json.dumps(arguments),
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="delegate",
        history=[{"role": "user", "content": "delegate"}],
        spawn_subagent_callback=lambda args: observed.append(args),
        is_parent_agent=True,
    )
    assert result["status"] == "completed"
    assert observed == []
    tool_result = next(
        item
        for item in result["history"]
        if item.get("tool_call_id") == "invalid-spawn"
    )
    assert "error" in tool_result["content"]

def test_spawn_subagent_allows_both_wait_controls_and_wait_takes_precedence(
    monkeypatch,
) -> None:
    """Test spawn subagent allows both wait controls and wait takes precedence function."""
    arguments: dict = {
        "goal": "inspect",
        "categories": [],
        "working_path": os.path.abspath("."),
        "thinking_level": "low",
        "wait_for_result": True,
        "defer_user_messages": True,
    }
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **_kwargs: {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "both-flags",
                                "type": "function",
                                "function": {
                                    "name": "spawn_subagent",
                                    "arguments": json.dumps(arguments),
                                },
                            }
                        ],
                    }
                }
            ]
        },
    )
    observed: list = []
    pending: dict = {"value": False}

    def spawn(args) -> dict:
        """Spawn function."""
        observed.append(args)
        pending["value"] = True
        return {"status": "running"}

    result = run_agent_loop(
        prompt="delegate",
        history=[{"role": "user", "content": "delegate"}],
        spawn_subagent_callback=spawn,
        wait_for_result_pending=lambda: pending["value"],
        defer_user_messages_pending=lambda: pending["value"],
        is_parent_agent=True,
    )
    assert result["status"] == "waiting_for_children"
    assert observed[0]["wait_for_result"] is True
    assert observed[0]["defer_user_messages"] is True

def test_deferred_subagent_allows_tools_and_withholds_replies(monkeypatch) -> None:
    """Test deferred subagent allows tools and withholds replies function."""
    calls: int = 0
    pending: dict = {"value": False}
    updates: list = []

    def fake_completion(**_kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        if calls == 1:
            payload: dict = {
                "goal": "inspect",
                "categories": [],
                "working_path": os.path.abspath("."),
                "thinking_level": "low",
                "wait_for_result": False,
                "defer_user_messages": True,
            }
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "defer-spawn",
                                    "type": "function",
                                    "function": {
                                        "name": "spawn_subagent",
                                        "arguments": json.dumps(payload),
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        if calls == 2:
            return {
                "choices": [
                    {
                        "message": {
                            "content": "hidden tool turn",
                            "tool_calls": [
                                {
                                    "id": "ordinary-tool",
                                    "type": "function",
                                    "function": {
                                        "name": "update_task_context",
                                        "arguments": '{"content":{"pending_work":["still working"]}}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "hidden reply"}}]}

    def spawn(_args) -> dict:
        """Spawn function."""
        pending["value"] = True
        return {"status": "running"}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="delegate",
        history=[{"role": "user", "content": "delegate"}],
        spawn_subagent_callback=spawn,
        defer_user_messages_pending=lambda: pending["value"],
        context_updater=lambda context, checkpoint: updates.append(context.copy()),
        is_parent_agent=True,
    )
    assert result["status"] == "waiting_for_children"
    assert updates[-1]["pending_work"] == ["still working"]
    assert not any(
        item.get("content") in {"hidden tool turn", "hidden reply"}
        for item in result["history"]
    )
    pending["value"] = False
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **_kwargs: {"choices": [{"message": {"content": "final reply"}}]},
    )
    resumed = run_agent_loop(
        prompt="delegate",
        history=result["history"],
        defer_user_messages_pending=lambda: pending["value"],
        is_parent_agent=True,
    )
    assert resumed["status"] == "completed"
    assert resumed["output"] == "final reply"

def test_removed_send_message_tool_is_not_dispatched(monkeypatch) -> None:
    """Test removed send message tool is not dispatched function."""
    called: list = []
    advertised: list = []
    responses = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "removed-message",
                                    "type": "function",
                                    "function": {
                                        "name": "send_message",
                                        "arguments": '{"message":"hello"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "done"}}]},
        ]
    )

    def completion(**kwargs):
        """Completion function."""
        advertised.extend(item["function"]["name"] for item in kwargs.get("tools", []))
        return next(responses)

    monkeypatch.setattr(loop, "completion", completion)
    result = run_agent_loop(
        prompt="hello",
        history=[{"role": "user", "content": "hello"}],
        tool_executor=lambda *args: called.append(args),
        mcp_tool_schemas=[
            {"server": "custom-mcp", "name": "send_message", "tool_id": "send_message"}
        ],
    )
    assert result["status"] == "completed"
    assert called == []
    assert "send_message" not in advertised

def test_blocking_subagent_withholds_text_and_returns_control_to_worker(
    monkeypatch,
) -> None:
    """Test blocking subagent withholds text and returns control to worker function."""
    blockers: set[str] = set()
    calls: int = 0
    invoked: list[dict] = []

    def _fake_completion(*, messages, **_kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "content": "withheld",
                            "tool_calls": [
                                {
                                    "id": "blocking-spawn",
                                    "type": "function",
                                    "function": {
                                        "name": "spawn_subagent",
                                        "arguments": json.dumps(
                                            {
                                                "goal": "inspect",
                                                "categories": [],
                                                "working_path": os.path.abspath("."),
                                                "thinking_level": "low",
                                                "wait_for_result": True,
                                                "defer_user_messages": False,
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        assert calls == 2
        assert not any(
            "text was skipped" in str(item.get("content", "")) for item in messages
        )
        assert any(item.get("role") == "tool" for item in messages)
        return {"choices": [{"message": {"content": "still withheld"}}]}

    def _spawn_child(args) -> dict:
        """Spawn child function."""
        invoked.append(args)
        blockers.add("child-a")
        return {"status": "running"}

    monkeypatch.setattr(loop, "completion", _fake_completion)
    result = run_agent_loop(
        prompt="delegate",
        history=[{"role": "user", "content": "delegate"}],
        wait_for_result_pending=lambda: bool(blockers),
        spawn_subagent_callback=_spawn_child,
        is_parent_agent=True,
    )
    assert result["status"] == "waiting_for_children"
    assert result["output"] is None
    assert calls == 1
    assert invoked == [
        {
            "goal": "inspect",
            "categories": [],
            "working_path": os.path.abspath("."),
            "thinking_level": "low",
            "wait_for_result": True,
            "defer_user_messages": False,
        }
    ]
    assert not any(
        item.get("role") == "assistant"
        and item.get("content") in {"withheld", "still withheld"}
        for item in result["history"]
    )
    assert not any(
        "text was skipped" in str(item.get("content", "")) for item in result["history"]
    )

def test_provider_reasoning_content_is_persisted_in_conversation_history(
    tmp_path, monkeypatch
) -> None:
    """Test provider reasoning content is persisted in conversation history function."""
    from agent_backend.app.database import create_job, get_job, init_db, update_job

    db_path = str(tmp_path / "reasoning.db")
    init_db(db_path)
    conversation = create_job(db_path, "run a tool and finish")
    responses = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "reasoning before the tool",
                            "tool_calls": [
                                {
                                    "id": "reasoning-tool-call",
                                    "type": "function",
                                    "function": {
                                        "name": "update_task_context",
                                        "arguments": json.dumps(
                                            {
                                                "content": {
                                                    "project_facts": ["saved note"]
                                                }
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "finished",
                            "reasoning_content": "reasoning before the final answer",
                        }
                    }
                ]
            },
        ]
    )
    monkeypatch.setattr(loop, "completion", lambda **_kwargs: next(responses))

    def persist(history) -> None:
        """Persist function."""
        update_job(db_path, conversation["id"], status="running", history=history)

    result = run_agent_loop(
        prompt="run a tool and finish",
        history=conversation["history"],
        history_updater=persist,
    )
    assert result["status"] == "completed"
    stored = get_job(db_path, conversation["id"])
    reasoning: list = [
        item.get("reasoning_content")
        for item in stored["history"]
        if item.get("role") == "assistant"
    ]
    assert "reasoning before the tool" in reasoning
    assert "reasoning before the final answer" in reasoning

def test_child_agent_has_native_tools_but_no_delegation(monkeypatch) -> None:
    """Test child agent has native tools but no delegation function."""
    observed: dict[str, object] = {}

    def _fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        observed.update(kwargs)
        return {"choices": [{"message": {"content": "child done"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)
    run_agent_loop(
        prompt="child task",
        history=[{"role": "user", "content": "child task"}],
        mcp_tools=["invoke_tool", "get_capabilities", "get_tool_details"],
        is_parent_agent=False,
    )
    names: list = [item["function"]["name"] for item in observed["tools"]]
    assert "spawn_subagent" not in names
    assert "update_task_context" not in names
    assert "ask_question" not in names


def test_task_context_tool_appears_after_execution_outcome(monkeypatch) -> None:
    """Context patching is offered after a real task tool returns."""
    requests: list[list[str]] = []
    responses = iter([
        {"choices": [{"message": {"tool_calls": [{
            "id": "work-1", "type": "function",
            "function": {"name": "mcp_example_do_work", "arguments": "{}"},
        }]}}]},
        {"choices": [{"message": {"content": "Finished."}}]},
    ])

    def completion(**kwargs):
        requests.append([item["function"]["name"] for item in kwargs.get("tools", [])])
        return next(responses)

    monkeypatch.setattr(loop, "completion", completion)
    result = run_agent_loop(
        prompt="run do_work",
        history=[{"role": "user", "content": "run do_work"}],
        mcp_tool_schemas=[{"server": "example", "name": "do_work", "tool_id": "do_work"}],
        tool_executor=lambda *_args: {"ok": True},
    )

    assert result["status"] == "completed"
    assert "update_task_context" not in requests[0]
    assert "update_task_context" in requests[1]

def test_run_agent_loop_sends_each_server_tool_in_provider_order(monkeypatch) -> None:
    """Test run agent loop sends each server tool in provider order function."""
    observed: dict[str, object] = {}
    tool_calls: list = []
    completion_count: int = 0

    def _fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal completion_count
        completion_count += 1
        observed.update(kwargs)
        if completion_count == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call-shared",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)
    shared_schema: dict = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    schemas: list = [
        {
            "server": "handy-coder",
            "name": "invoke_tool",
            "tool_id": '["handy-coder","invoke_tool"]',
            "inputSchema": shared_schema,
        },
        {
            "server": "handy-coder",
            "name": "get_capabilities",
            "tool_id": '["handy-coder","get_capabilities"]',
        },
        {
            "server": "handy-coder",
            "name": "get_tool_details",
            "tool_id": '["handy-coder","get_tool_details"]',
        },
    ]

    result = run_agent_loop(
        prompt="hello",
        history=[{"role": "user", "content": "hello"}],
        mcp_tool_schemas=schemas,
        tool_executor=lambda name, args: (
            tool_calls.append((name, args)) or {"ok": True}
        ),
        is_parent_agent=True,
        handy_coder_categories=["git_management"],
    )

    assert result["status"] == "completed"
    functions: list = [item["function"]["name"] for item in observed["tools"]]
    assert functions == [
        "mcp_handy_coder_get_capabilities",
        "manage_execution_registry",
        "spawn_subagent",
        "update_task_context",
    ]
    assert observed["tools"][-3]["function"]["name"] == "manage_execution_registry"
    assert observed["tools"][-3]["function"]["parameters"]["required"] == ["action"]
    assert tool_calls == []

def test_provider_schemas_compact_titles_without_losing_validation() -> None:
    """Test provider schemas compact titles without losing validation function."""
    import json

    from agent_backend.app.agent.loop import _to_litellm_tool_schemas

    schemas: list = [
        {
            "server": "handy-coder",
            "name": "get_capabilities",
            "tool_id": "get_capabilities",
            "description": "Do the operation. (Required: True)",
            "inputSchema": {
                "title": "GeneratedInput",
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "value": {
                        "title": "Value",
                        "type": "string",
                        "description": "Value. (Required: True)",
                        "minLength": 2,
                        "maxLength": 8,
                    }
                },
                "required": ["value"],
            },
        },
        {
            "server": "handy-coder",
            "name": "get_tool_details",
            "tool_id": "get_tool_details",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "server": "handy-coder",
            "name": "invoke_tool",
            "tool_id": "invoke_tool",
            "inputSchema": {"type": "object", "properties": {}},
        },
    ]
    definitions, _ = _to_litellm_tool_schemas(schemas)
    assert len(definitions) == 5
    assert {item["function"]["name"] for item in definitions} == {
        "ask_question",
        "update_task_context",
        "mcp_handy_coder_get_capabilities",
        "mcp_handy_coder_get_tool_details",
        "mcp_handy_coder_invoke_tool",
    }
    compact = definitions[2]["function"]
    assert compact["description"] == "Do the operation."
    assert compact["parameters"]["required"] == ["value"]
    assert compact["parameters"]["additionalProperties"] is False
    prop = compact["parameters"]["properties"]["value"]
    assert prop == {
        "type": "string",
        "description": "Value.",
        "minLength": 2,
        "maxLength": 8,
    }
    old = json.dumps(
        {
            "title": "GeneratedInput",
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "value": {
                    "title": "Value",
                    "type": "string",
                    "description": "Value. (Required: True)",
                    "minLength": 2,
                    "maxLength": 8,
                }
            },
            "required": ["value"],
        },
        separators=(",", ":"),
    )
    new = json.dumps(compact["parameters"], separators=(",", ":"))

    def serialized_tokens(value: str) -> int:
        """Serialized tokens function."""
        import re

        return len(re.findall(r'"(?:[^"\\]|\\.)*"|[^\s,{}:\[\]]+', value))

    assert serialized_tokens(new) < serialized_tokens(old)

def test_qualified_provider_names_keep_original_mcp_routes(monkeypatch) -> None:
    """Test qualified provider names keep original mcp routes function."""
    from agent_backend.app.agent.loop import _to_litellm_tool_schemas, _to_litellm_tools
    from agent_backend.app.agent.mcp_client import MCPClientManager

    schemas: list = [
        {
            "server": "some-server",
            "name": "shared",
            "tool_id": '["some-server","shared"]',
            "inputSchema": {"type": "object"},
        },
        {
            "server": "other",
            "name": "shared",
            "tool_id": '["other","shared"]',
            "inputSchema": {"type": "object"},
        },
        {
            "server": "handy-coder",
            "name": "invoke_tool",
            "tool_id": '["handy-coder","invoke_tool"]',
            "inputSchema": {"type": "object"},
        },
    ]
    definitions, lookup = _to_litellm_tool_schemas(schemas)
    assert {item["function"]["name"] for item in definitions} >= {
        "mcp_some_server_shared",
        "mcp_other_shared",
        "mcp_handy_coder_invoke_tool",
    }
    legacy = _to_litellm_tools(["invoke_tool", "get_capabilities", "get_tool_details"])
    assert {item["function"]["name"] for item in legacy} == {
        "mcp_handy_coder_invoke_tool",
        "mcp_handy_coder_get_capabilities",
        "mcp_handy_coder_get_tool_details",
    }

    manager = MCPClientManager()
    manager._servers = {
        "some-server": {"command": "first", "args": []},
        "other": {"command": "second", "args": []},
        "handy-coder": {"command": "proxy", "args": []},
    }
    manager._tool_index = {
        item["tool_id"]: (item["server"], item["name"], {}) for item in schemas
    }
    calls: list = []

    async def fake_call(command, args, tool, arguments) -> str:
        """Fake call function."""
        calls.append((command, tool, arguments))
        return "routed"

    monkeypatch.setattr(manager, "_call_tool_async", fake_call)
    for provider_name, args in (
        ("mcp_some_server_shared", {"x": 1}),
        ("mcp_other_shared", {"y": 2}),
        ("mcp_handy_coder_invoke_tool", {}),
    ):
        assert manager.call_tool(lookup[provider_name], args) == "routed"
    assert calls == [
        ("first", "shared", {"x": 1}),
        ("second", "shared", {"y": 2}),
        ("proxy", "invoke_tool", {}),
    ]

@pytest.mark.parametrize("structured_key", ["structuredContent", "structured_content"])
def test_normalize_tool_result_for_model_removes_duplicate_json(structured_key) -> None:
    """Test normalize tool result for model removes duplicate json function."""
    structured: dict = {"answer": 42}
    original: dict = {
        structured_key: structured,
        "content": [{"type": "text", "text": '{"answer": 42}'}],
        "isError": False,
    }

    normalized = loop.normalize_tool_result_for_model(original)

    assert normalized == structured
    assert original["content"] == [{"type": "text", "text": '{"answer": 42}'}]

def test_normalize_tool_result_for_model_keeps_other_content_blocks() -> None:
    """Test normalize tool result for model keeps other content blocks function."""
    structured: dict = {"answer": 42}
    other_blocks: list = [
        {"type": "text", "text": "additional details"},
        {"type": "image", "data": "opaque"},
    ]
    result: dict = {
        "structured_content": structured,
        "content": [
            {"type": "text", "text": '{"answer":42}'},
            *other_blocks,
        ],
    }

    assert loop.normalize_tool_result_for_model(result) == {
        "structuredContent": structured,
        "content": other_blocks,
    }

def test_normalize_tool_result_for_model_extracts_text_with_empty_structured_content() -> (
    None
):
    """Test normalize tool result for model extracts text with empty structured content function."""
    result: dict = {
        "structuredContent": None,
        "content": [{"type": "text", "text": "raw"}],
    }
    assert loop.normalize_tool_result_for_model(result) == "raw"

def test_normalize_tool_result_for_model_preserves_nonduplicates() -> None:
    """Test normalize tool result for model preserves nonduplicates function."""
    result: dict = {
        "structuredContent": {"answer": 42},
        "content": [{"type": "text", "text": "not JSON"}],
    }
    assert loop.normalize_tool_result_for_model(result) == result

@pytest.mark.parametrize(
    "tool_payload",
    [
        {"tools": {"file_management": {"list_dir": {"description": "List files"}}}},
        {"name": "list_dir", "inputSchema": {"type": "object"}},
    ],
)
def test_normalize_tool_result_for_model_unwraps_mcp_text_envelope(
    tool_payload,
) -> None:
    """Test normalize tool result for model unwraps mcp text envelope function."""
    original: dict = {
        "meta": None,
        "content": [{"type": "text", "text": json.dumps(tool_payload)}],
        "structured_content": None,
        "is_error": False,
        "result_type": "complete",
    }

    assert loop.normalize_tool_result_for_model(original) == tool_payload
    assert original["content"][0]["text"] == json.dumps(tool_payload)

def test_normalize_tool_result_for_model_extracts_json_and_plain_text() -> None:
    """Test normalize tool result for model extracts json and plain text function."""
    assert loop.normalize_tool_result_for_model(
        {
            "content": [{"type": "text", "text": '{"ok":true}'}],
        }
    ) == {"ok": True}
    assert (
        loop.normalize_tool_result_for_model(
            {
                "content": [{"type": "text", "text": "not JSON"}],
            }
        )
        == "not JSON"
    )

def test_normalize_tool_result_for_model_preserves_errors_and_distinct_blocks() -> None:
    """Test normalize tool result for model preserves errors and distinct blocks function."""
    error: dict = {
        "content": [{"type": "text", "text": '{"error":"bad"}'}],
        "isError": True,
    }
    assert loop.normalize_tool_result_for_model(error) == error

    blocks: list = [
        {"type": "text", "text": "first"},
        {"type": "text", "text": "second"},
        {"type": "image", "data": "opaque"},
    ]
    assert loop.normalize_tool_result_for_model({"content": blocks}) == {
        "content": blocks
    }

def test_agent_loop_sends_normalized_tool_result_to_model(monkeypatch) -> None:
    """Test agent loop sends normalized tool result to model function."""
    sent_messages: list = []
    result: dict = {
        "structuredContent": {"answer": 42},
        "content": [{"type": "text", "text": '{"answer": 42}'}],
    }

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        sent_messages.append(kwargs["messages"])
        if len(sent_messages) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call-normalize",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": '{"tool_name":"x","arguments":{}}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    loop.run_agent_loop(
        prompt="find",
        history=[{"role": "user", "content": "find"}],
        mcp_tools=["invoke_tool"],
        tool_executor=lambda _name, _args: result,
    )

    tool_message = next(
        message for message in sent_messages[1] if message.get("role") == "tool"
    )
    assert tool_message["content"] == '{"answer": 42}'
    assert result["content"] == [{"type": "text", "text": '{"answer": 42}'}]

def test_invoke_tool_validates_envelope_and_enriches_schema_failures(
    monkeypatch,
) -> None:
    """Test invoke tool validates envelope and enriches schema failures function."""
    import json

    calls: list = []
    model_requests: list = []
    nested: list = [
        {"tool_name": "read_files", "arguments": {"path": "x"}},
        {"tool_name": "read_files", "arguments": {"path": "x"}},
        {"tool_name": "read_files", "arguments": {"paths": ["x"]}},
        {"tool_name": "read_files", "arguments": {"path": "y"}},
        {"tool_name": "", "arguments": {}},
    ]

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        model_requests.append(kwargs)
        if len(model_requests) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": str(index),
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps(args),
                                    },
                                }
                                for index, args in enumerate(nested)
                            ]
                        }
                    }
                ]
            }
        if len(model_requests) == 2:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "corrected",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps(nested[2]),
                                    },
                                },
                                {
                                    "id": "changed",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps(nested[3]),
                                    },
                                },
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    def execute(name, args) -> dict:
        """Execute function."""
        calls.append((name, args))
        if name == "get_tool_details":
            return {"schema": {"required": ["paths"]}}
        if args["arguments"].get("path") == "x":
            return {"error_code": "validation_error", "error": "required field paths"}
        return {"error": "file not found", "error_code": "operational_failure"}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="read files",
        history=[{"role": "user", "content": "read files"}],
        mcp_tools=["invoke_tool", "get_tool_details"],
        tool_executor=execute,
    )

    assert result["status"] == "completed"
    assert calls == [
        ("invoke_tool", nested[0]),
        ("get_tool_details", {"tool_name": "read_files"}),
        ("invoke_tool", nested[2]),
        ("invoke_tool", nested[3]),
    ]
    tool_results: list = [
        item["content"] for item in result["history"] if item.get("role") == "tool"
    ]
    assert "tool_details" in tool_results[0]
    assert "duplicate_failed_call" in tool_results[1]
    assert "schema_feedback_required" in tool_results[2]
    assert "schema_feedback_required" in tool_results[3]
    assert "invalid_invoke_tool_envelope" in tool_results[4]
    assert "operational_failure" in tool_results[5]

def test_invalid_invoke_envelope_does_not_poison_corrected_empty_arguments(
    monkeypatch,
) -> None:
    """Test invalid invoke envelope does not poison corrected empty arguments function."""
    calls: list = []
    requests: int = 0

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal requests
        del kwargs
        requests += 1
        if requests == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "bad-envelope",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": '{"tool_name":"inspect","arguments":"{}"}',
                                    },
                                },
                                {
                                    "id": "correct-envelope",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": '{"tool_name":"inspect","arguments":{}}',
                                    },
                                },
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="inspect",
        history=[{"role": "user", "content": "inspect"}],
        mcp_tools=["invoke_tool"],
        tool_executor=lambda name, args: calls.append((name, args)) or {"ok": True},
    )

    assert result["status"] == "completed"
    assert calls == [("invoke_tool", {"tool_name": "inspect", "arguments": {}})]
    tool_results: list = [
        item["content"] for item in result["history"] if item.get("role") == "tool"
    ]
    assert "invalid_invoke_tool_envelope" in tool_results[0]
    assert '"ok": true' in tool_results[1]

def test_published_handy_coder_invoke_alias_uses_proxy_envelope(monkeypatch) -> None:
    """Test published handy coder invoke alias uses proxy envelope function."""
    observed: dict = {}
    calls: list = []
    requests: int = 0
    published_names = set()

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal requests
        requests += 1
        observed.update(kwargs)
        if requests == 1:
            published_names.update(
                tool["function"]["name"] for tool in kwargs.get("tools", [])
            )
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "alias-invalid",
                                    "type": "function",
                                    "function": {
                                        "name": "mcp_handy_coder_invoke_tool",
                                        "arguments": "{}",
                                    },
                                },
                                {
                                    "id": "alias-call",
                                    "type": "function",
                                    "function": {
                                        "name": "mcp_handy_coder_invoke_tool",
                                        "arguments": json.dumps(
                                            {
                                                "tool_name": "read_files",
                                                "arguments": {"path": "x"},
                                            }
                                        ),
                                    },
                                },
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="use invoke_tool to read files from x",
        history=[{"role": "user", "content": "use invoke_tool to read files from x"}],
        mcp_tool_schemas=[
            {
                "server": "handy-coder",
                "name": "invoke_tool",
                "tool_id": '["handy-coder","invoke_tool"]',
                "inputSchema": {"type": "object"},
            }
        ],
        tool_executor=lambda name, args: calls.append((name, args)) or {"ok": True},
        is_parent_agent=False,
    )

    assert "mcp_handy_coder_invoke_tool" in published_names
    assert calls == [
        (
            '["handy-coder","invoke_tool"]',
            {"tool_name": "read_files", "arguments": {"path": "x"}},
        )
    ]
    tool_results: list = [
        item["content"] for item in result["history"] if item.get("role") == "tool"
    ]
    assert any("invalid_invoke_tool_envelope" in content for content in tool_results)

def test_invoke_tool_keeps_validation_error_when_details_lookup_fails(
    monkeypatch,
) -> None:
    """Test invoke tool keeps validation error when details lookup fails function."""
    calls: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        del kwargs
        if not calls:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "invalid",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": '{"tool_name":"read_files","arguments":{"path":"x"}}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    def execute(name, args) -> dict:
        """Execute function."""
        calls.append((name, args))
        if name == "get_tool_details":
            return {
                "error": "registry unavailable",
                "error_code": "operational_failure",
            }
        return {"error": "required field paths", "error_code": "invalid_argument"}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="read",
        history=[{"role": "user", "content": "read"}],
        mcp_tools=["invoke_tool", "get_tool_details"],
        tool_executor=execute,
    )

    assert [name for name, _args in calls] == ["invoke_tool", "get_tool_details"]
    tool_result = next(
        item["content"] for item in result["history"] if item.get("role") == "tool"
    )
    assert "required field paths" in tool_result
    assert "registry unavailable" not in tool_result

def test_failed_invoke_tool_retry_guard_recovers_from_job_history(monkeypatch) -> None:
    """Test failed invoke tool retry guard recovers from job history function."""
    call_count: int = 0
    dispatches: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal call_count
        call_count += 1
        if call_count in {1, 3}:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": f"attempt-{call_count}",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": '{"tool_name":"read_files","arguments":{"paths":["x"]}}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    def execute(name, args) -> dict:
        """Execute function."""
        dispatches.append((name, args))
        return {"error": "temporary failure", "error_code": "operational_failure"}

    monkeypatch.setattr(loop, "completion", fake_completion)
    first = run_agent_loop(
        prompt="read",
        history=[{"role": "user", "content": "read"}],
        mcp_tools=["invoke_tool"],
        tool_executor=execute,
    )
    # The job's coordinator can re-enter the model loop with persisted history.
    second = run_agent_loop(
        prompt="read",
        history=first["history"],
        mcp_tools=["invoke_tool"],
        tool_executor=execute,
    )

    assert second["status"] == "completed"
    assert len(dispatches) == 1
    assert any(
        "duplicate_failed_call" in item.get("content", "")
        for item in second["history"]
        if item.get("role") == "tool"
    )

def test_timeout_allows_one_identical_retry_across_history_reentry(monkeypatch) -> None:
    """Test timeout allows one identical retry across history reentry function."""
    dispatches: list = []
    requests: int = 0

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal requests
        del kwargs
        requests += 1
        if requests not in {1, 3, 5}:
            return {"choices": [{"message": {"content": "done"}}]}
        return {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": f"call-{requests}",
                                "type": "function",
                                "function": {
                                    "name": "invoke_tool",
                                    "arguments": '{"tool_name":"read_files","arguments":{"path":"x"}}',
                                },
                            }
                        ]
                    }
                }
            ]
        }

    def execute(name, args) -> None:
        """Execute function."""
        dispatches.append((name, args))
        raise TimeoutError("timed out")

    monkeypatch.setattr(loop, "completion", fake_completion)
    history: list = [{"role": "user", "content": "read"}]
    first = run_agent_loop(
        prompt="read", history=history, mcp_tools=["invoke_tool"], tool_executor=execute
    )
    second = run_agent_loop(
        prompt="read",
        history=first["history"],
        mcp_tools=["invoke_tool"],
        tool_executor=execute,
    )
    third = run_agent_loop(
        prompt="read",
        history=second["history"],
        mcp_tools=["invoke_tool"],
        tool_executor=execute,
    )

    assert len(dispatches) == 2
    assert any(
        "duplicate_failed_call" in item.get("content", "")
        for item in third["history"]
        if item.get("role") == "tool"
    )

def test_unknown_invoke_target_is_blocked_after_unavailable_result(monkeypatch) -> None:
    """Test unknown invoke target is blocked after unavailable result function."""
    dispatches: list = []
    requests: int = 0

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal requests
        del kwargs
        requests += 1
        if requests not in {1, 3}:
            return {"choices": [{"message": {"content": "done"}}]}
        argument_value = 1 if requests == 1 else 2
        return {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": f"unknown-{requests}",
                                "type": "function",
                                "function": {
                                    "name": "invoke_tool",
                                    "arguments": json.dumps(
                                        {
                                            "tool_name": "missing_action",
                                            "arguments": {"x": argument_value},
                                        }
                                    ),
                                },
                            },
                        ]
                    }
                }
            ]
        }

    def execute(name, args) -> dict:
        """Execute function."""
        dispatches.append((name, args))
        return {"error": "Unknown tool", "error_code": "unknown_tool"}

    monkeypatch.setattr(loop, "completion", fake_completion)
    first = run_agent_loop(
        prompt="use missing action",
        history=[{"role": "user", "content": "use missing action"}],
        mcp_tools=["invoke_tool"],
        tool_executor=execute,
    )
    result = run_agent_loop(
        prompt="use missing action",
        history=first["history"],
        mcp_tools=["invoke_tool"],
        tool_executor=execute,
    )

    assert len(dispatches) == 1
    assert any(
        "duplicate_failed_call" in item.get("content", "")
        for item in result["history"]
        if item.get("role") == "tool"
    )

def test_simple_root_request_uses_provider_default_effort(monkeypatch) -> None:
    """Test simple root request uses provider default effort function."""
    sent: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        sent.append(kwargs)
        if len(sent) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call-once",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": "{}",
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    loop.run_agent_loop(
        prompt="inspect",
        history=[{"role": "user", "content": "inspect"}],
        mcp_tools=["invoke_tool"],
        tool_executor=lambda *_args: {"ok": True},
        is_parent_agent=True,
    )

    assert len(sent) == 2
    assert "reasoning_effort" not in sent[0]
    assert "reasoning_effort" not in sent[1]

def test_one_word_lookup_uses_provider_default_effort(monkeypatch) -> None:
    """Test one word lookup uses provider default effort function."""
    sent: list = []
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **kwargs: (
            sent.append(kwargs)
            or {"choices": [{"message": {"content": "Please specify a location."}}]}
        ),
    )
    loop.run_agent_loop(
        prompt="weather",
        history=[{"role": "user", "content": "weather"}],
        is_parent_agent=True,
    )
    assert "reasoning_effort" not in sent[0]

@pytest.mark.parametrize("mode", ["agent", "plan"])
def test_root_thinking_level_tool_updates_subsequent_requests(
    mode, monkeypatch
) -> None:
    """Test root thinking level tool updates subsequent requests function."""
    sent: list = []
    persisted: list = []
    calls = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "set-level",
                                    "type": "function",
                                    "function": {
                                        "name": "set_thinking_level",
                                        "arguments": '{"level":"low"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "done"}}]},
        ]
    )

    def fake_completion(**kwargs):
        """Fake completion function."""
        sent.append(kwargs)
        return next(calls)

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = loop.run_agent_loop(
        prompt="inspect",
        history=[{"role": "user", "content": "inspect"}],
        mode=mode,
        first_main_request_pending=True,
        thinking_level="medium",
        thinking_level_updater=persisted.append,
        plan_path="/tmp/plan.md" if mode == "plan" else None,
    )

    assert result["status"] == "completed"
    assert sent[0]["reasoning_effort"] == "medium"
    assert sent[1]["reasoning_effort"] == "low"
    assert persisted == ["low"]
    assert any(
        item["function"]["name"] == "set_thinking_level" for item in sent[0]["tools"]
    )

def test_root_thinking_level_default_resets_and_invalid_level_rejected(
    monkeypatch,
) -> None:
    """Test root thinking level default resets and invalid level rejected function."""
    sent: list = []
    selected: list = []
    calls = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "set-default",
                                    "type": "function",
                                    "function": {
                                        "name": "set_thinking_level",
                                        "arguments": '{"level":"default"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "done"}}]},
        ]
    )
    monkeypatch.setattr(
        loop, "completion", lambda **kwargs: (sent.append(kwargs), next(calls))[1]
    )
    loop.run_agent_loop(
        prompt="inspect",
        history=[{"role": "user", "content": "inspect"}],
        mode="agent",
        thinking_level="high",
        thinking_level_updater=selected.append,
    )
    assert "reasoning_effort" not in sent[1]
    assert selected == [None]

    sent.clear()
    invalid_calls = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "set-invalid",
                                    "type": "function",
                                    "function": {
                                        "name": "set_thinking_level",
                                        "arguments": '{"level":"ultra"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "done"}}]},
        ]
    )
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **kwargs: (sent.append(kwargs), next(invalid_calls))[1],
    )
    result = loop.run_agent_loop(
        prompt="inspect",
        history=[{"role": "user", "content": "inspect"}],
        mode="agent",
        thinking_level_updater=selected.append,
    )
    assert result["status"] == "completed"
    assert selected == [None]
    assert any(
        "level must be default" in str(message.get("content"))
        for message in result["history"]
        if message.get("role") == "tool"
    )

@pytest.mark.parametrize(
    "mode,is_parent,has_updater",
    [
        ("agent", False, False),  # child agent
        ("multiagent", True, True),
    ],
)
def test_thinking_level_tool_is_absent_outside_root_agent_and_plan(
    mode, is_parent, has_updater, monkeypatch
) -> None:
    """Test thinking level tool is absent outside root agent and plan function."""
    requests: list = []
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **kwargs: (
            requests.append(kwargs) or {"choices": [{"message": {"content": "done"}}]}
        ),
    )
    loop.run_agent_loop(
        prompt="work",
        history=[{"role": "user", "content": "work"}],
        mode=mode,
        is_parent_agent=is_parent,
        thinking_level_updater=(lambda _level: None) if has_updater else None,
    )
    names: list = [item["function"]["name"] for item in requests[0].get("tools", [])]
    assert "set_thinking_level" not in names

@pytest.mark.parametrize(
    "mode,expected", [("agent", False), ("multiagent", False), ("plan", True)]
)
def test_change_mode_tool_is_available_only_in_plan(
    mode, expected, monkeypatch
) -> None:
    """Test change mode tool is available only in plan function."""
    requests: list = []
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **kwargs: (
            requests.append(kwargs) or {"choices": [{"message": {"content": "done"}}]}
        ),
    )
    loop.run_agent_loop(
        prompt="work",
        history=[{"role": "user", "content": "work"}],
        mode=mode,
        is_parent_agent=mode == "multiagent",
        mode_change_callback=lambda _mode: None,
    )
    names: list = [item["function"]["name"] for item in requests[0].get("tools", [])]
    assert ("change_mode" in names) is expected

def test_change_mode_tool_requires_callback_even_in_plan(monkeypatch) -> None:
    """Test change mode tool requires callback even in plan function."""
    requests: list = []
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **kwargs: (
            requests.append(kwargs) or {"choices": [{"message": {"content": "done"}}]}
        ),
    )
    loop.run_agent_loop(
        prompt="plan",
        history=[{"role": "user", "content": "plan"}],
        mode="plan",
    )
    names: list = [item["function"]["name"] for item in requests[0].get("tools", [])]
    assert "change_mode" not in names

@pytest.mark.parametrize("mode", ["agent", "multiagent"])
def test_change_mode_call_outside_plan_is_rejected(mode, monkeypatch) -> dict:
    """Test change mode call outside plan is rejected function."""
    calls: int = 0
    callback_modes: list = []

    def completion(**_kwargs) -> dict:
        """Completion function."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "mode-call",
                                    "type": "function",
                                    "function": {
                                        "name": "change_mode",
                                        "arguments": '{"mode":"plan"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

    monkeypatch.setattr(loop, "completion", completion)
    result = loop.run_agent_loop(
        prompt="work",
        history=[{"role": "user", "content": "work"}],
        mode=mode,
        is_parent_agent=mode == "multiagent",
        mode_change_callback=callback_modes.append,
    )
    assert result["status"] == "completed"
    assert callback_modes == []
    assert any(
        "mode change is unavailable" in str(item.get("content"))
        for item in result["history"]
        if item.get("role") == "tool"
    )

def test_context_compaction_does_not_consume_first_main_request(monkeypatch) -> None:
    """Test context compaction does not consume first main request function."""
    import agent_backend.app.agent.context as context_module

    sent: list = []
    recorded: list = []

    def fake_compaction(*, context, checkpoint, recorder, **_kwargs) -> tuple:
        """Fake compaction function."""
        recorder({"model": "openai/summary", "messages": []})
        return context, checkpoint

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        sent.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(context_module, "compact_if_needed", fake_compaction)
    monkeypatch.setattr(loop, "completion", fake_completion)
    loop.run_agent_loop(
        prompt="inspect",
        history=[{"role": "user", "content": "inspect"}],
        is_parent_agent=True,
        model_request_recorder=recorded.append,
    )

    assert "reasoning_effort" not in sent[0]
    assert [request["request_type"] for request in recorded] == [
        "context_compaction",
        "main_agent",
    ]

def test_existing_structured_context_is_injected_without_checkpoint(
    monkeypatch,
) -> None:
    """Test existing structured context is injected without checkpoint function."""
    sent: list = []
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **kwargs: (
            sent.append(kwargs) or {"choices": [{"message": {"content": "done"}}]}
        ),
    )
    context: dict = {
        "goal": "ship feature",
        "facts": ["SQLite"],
        "decisions": [],
        "files_inspected": [],
        "files_modified": [],
        "completed_actions": [],
        "errors_and_blockers": [],
        "pending_actions": [],
        "important_tool_results": [],
    }
    loop.run_agent_loop(
        prompt="work",
        history=[{"role": "user", "content": "work"}],
        task_context=context,
    )
    assert any(
        "SQLite" in str(message.get("content")) for message in sent[0]["messages"]
    )

def test_first_main_agent_effort_is_not_reused_for_provider_fallback(
    monkeypatch,
) -> None:
    """Test first main agent effort is not reused for provider fallback function."""
    sent: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        sent.append(kwargs)
        if len(sent) == 1:
            raise RuntimeError("first provider unavailable")
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    loop.run_agent_loop(
        prompt="inspect",
        history=[{"role": "user", "content": "inspect"}],
        llm_providers=[
            {"provider": "openai", "model": "first"},
            {"provider": "openai", "model": "second"},
        ],
        is_parent_agent=True,
    )

    assert "reasoning_effort" not in sent[0]
    assert "reasoning_effort" not in sent[1]

def test_initial_effort_escalates_for_complex_work_and_verification_requires_matching_evidence() -> (
    None
):
    """Test initial effort escalates for complex work and verification requires matching evidence function."""
    from agent_backend.app.agent.loop import _verification_item_supported

    assert _verification_item_supported(
        "Commit created", [("git_manage", {"action": "commit"}, '{"commit":"abc123"}')]
    )
    commit_only: list = [("git_manage", {"action": "commit"}, '{"commit":"abc123"}')]
    assert not _verification_item_supported("Working tree is clean", commit_only)
    commit_with_clean_state: list = [
        (
            "git_manage",
            {"action": "commit"},
            '{"exit_code": 0, "commit": "79b17c6", '
            '"uncommitted_changes": {"staged": [], "unstaged": [], "untracked_files": []}}',
        )
    ]
    assert _verification_item_supported(
        "Working tree is clean", commit_with_clean_state
    )
    commit_partial: list = [
        (
            "git_manage",
            {"action": "commit"},
            '{"exit_code": 0, "uncommitted_changes": {"staged": [], "unstaged": []}}',
        )
    ]
    assert not _verification_item_supported("Working tree is clean", commit_partial)
    commit_nonzero: list = [
        (
            "git_manage",
            {"action": "commit"},
            '{"exit_code": 1, "uncommitted_changes": {"staged": [], "unstaged": [], "untracked_files": []}}',
        )
    ]
    assert not _verification_item_supported("Working tree is clean", commit_nonzero)
    commit_dirty: list = [
        (
            "git_manage",
            {"action": "commit"},
            '{"exit_code": 0, "commit": "79b17c6", '
            '"uncommitted_changes": {"staged": ["foo.py"], "unstaged": [], "untracked_files": []}}',
        )
    ]
    assert not _verification_item_supported("Working tree is clean", commit_dirty)
    clean_status: list = [
        ("git_manage", {"action": "status"}, '{"status":"clean","changes":[]}')
    ]
    assert _verification_item_supported("Working tree is clean", clean_status)
    assert not _verification_item_supported(
        "Working tree is clean",
        [
            (
                "git_manage",
                {"action": "status"},
                '{"message":"working tree is not clean"}',
            )
        ],
    )

@pytest.mark.parametrize(
    "result,expected",
    [
        (
            {
                "exit_code": 0,
                "uncommitted_changes": {
                    "staged": [],
                    "unstaged": [],
                    "untracked_files": [],
                },
            },
            "clean",
        ),
        (
            {
                "exit_code": 0,
                "uncommitted_changes": {
                    "staged": ["foo.py"],
                    "unstaged": [],
                    "untracked_files": [],
                },
            },
            "dirty",
        ),
        ({"exit_code": 0, "commit": "abc123"}, "unknown"),
        ({"exit_code": 0, "uncommitted_changes": None}, "unknown"),
        (
            {"exit_code": 0, "uncommitted_changes": {"staged": [], "unstaged": []}},
            "unknown",
        ),
        (
            {
                "exit_code": 1,
                "uncommitted_changes": {
                    "staged": [],
                    "unstaged": [],
                    "untracked_files": [],
                },
            },
            "unknown",
        ),
        ("raw string result", "unknown"),
        (None, "unknown"),
    ],
)
def test_evaluate_commit_cleanliness(result, expected) -> None:
    """Test evaluate commit cleanliness function."""
    from agent_backend.app.agent.loop import evaluate_commit_cleanliness

    assert evaluate_commit_cleanliness(result) == expected

def test_complex_initial_request_escalates_effort(monkeypatch) -> None:
    """Test complex initial request escalates effort function."""
    sent: list = []
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **kwargs: (
            sent.append(kwargs) or {"choices": [{"message": {"content": "done"}}]}
        ),
    )
    loop.run_agent_loop(
        prompt="Implement a multi-step migration, update the API, and debug compatibility issues across the project.",
        history=[
            {
                "role": "user",
                "content": "Implement a multi-step migration, update the API, and debug compatibility issues across the project.",
            }
        ],
        is_parent_agent=True,
    )
    assert sent[0]["reasoning_effort"] == "high"

def test_context_patch_keeps_supported_verification_and_omits_unsupported(
    monkeypatch,
) -> None:
    """Test context patch keeps supported verification and omits unsupported function."""
    updates: list = []
    first: dict = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "commit-call",
                "type": "function",
                "function": {
                    "name": "invoke_tool",
                    "arguments": '{"tool_name":"git_manage","arguments":{"action":"commit"}}',
                },
            }
        ],
    }
    history: list = [
        {"role": "user", "content": "Update context"},
        first,
        {
            "role": "tool",
            "tool_call_id": "commit-call",
            "content": '{"commit":"abc123"}',
        },
        {
            "role": "system",
            "system_type": "tool_usage",
            "events": [
                {
                    "tool_call_id": "commit-call",
                    "name": "invoke_tool",
                    "arguments": {
                        "tool_name": "git_manage",
                        "arguments": {"action": "commit"},
                    },
                    "status": "SUCCESS",
                }
            ],
        },
    ]
    requests: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        requests.append(kwargs)
        if len(requests) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "ctx",
                                    "type": "function",
                                    "function": {
                                        "name": "update_task_context",
                                        "arguments": '{"content":{"verification":["Commit created","Working tree is clean"]}}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = loop.run_agent_loop(
        prompt="Update context",
        history=history,
        context_updater=lambda ctx, _: updates.append(ctx.copy()),
    )
    assert result["status"] == "completed"
    assert updates[-1]["verification"] == ["Commit created"]
    context_result = next(
        message
        for message in result["history"]
        if message.get("role") == "tool" and message.get("tool_call_id") == "ctx"
    )
    assert "Working tree is clean" in context_result["content"]

def test_context_patch_accepts_clean_status_evidence(monkeypatch) -> None:
    """Test context patch accepts clean status evidence function."""
    updates: list = []
    history: list = [
        {"role": "user", "content": "Update context"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "status-call",
                    "type": "function",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": '{"tool_name":"git_manage","arguments":{"action":"status"}}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "status-call",
            "content": '{"status":"clean","changes":[]}',
        },
        {
            "role": "system",
            "system_type": "tool_usage",
            "events": [
                {
                    "tool_call_id": "status-call",
                    "name": "invoke_tool",
                    "arguments": {
                        "tool_name": "git_manage",
                        "arguments": {"action": "status"},
                    },
                    "status": "SUCCESS",
                }
            ],
        },
    ]
    calls = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "ctx",
                                    "type": "function",
                                    "function": {
                                        "name": "update_task_context",
                                        "arguments": '{"content":{"verification":["Working tree is clean"]}}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "done"}}]},
        ]
    )
    monkeypatch.setattr(loop, "completion", lambda **kwargs: next(calls))
    result = loop.run_agent_loop(
        prompt="Update context",
        history=history,
        context_updater=lambda ctx, _: updates.append(ctx.copy()),
    )
    assert result["status"] == "completed"
    assert updates[-1]["verification"] == ["Working tree is clean"]

def test_run_agent_loop_records_exact_non_credential_provider_request(
    monkeypatch,
) -> None:
    """Test run agent loop records exact non credential provider request function."""
    sent_requests: list[dict] = []
    recorded_requests: list[dict] = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        sent_requests.append(kwargs)
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="hello",
        history=[
            {
                "role": "user",
                "content": "hello",
                "internal_metadata": "not sent",
            }
        ],
        llm_providers=[
            {
                "id": "test-model",
                "provider": "openai",
                "model": "example",
                "api_key": "do-not-record",
                "base_url": "https://example.test/v1",
            }
        ],
        model_request_recorder=recorded_requests.append,
    )

    assert result["status"] == "completed"
    assert recorded_requests == [
        {key: value for key, value in sent_requests[0].items() if key != "api_key"}
        | {"request_type": "main_agent"}
    ]
    assert "do-not-record" not in repr(recorded_requests)
    assert recorded_requests[0]["messages"] == [{"role": "user", "content": "hello"}]

def test_run_agent_loop_continues_after_more_than_three_tool_rounds(
    monkeypatch,
) -> None:
    """Test run agent loop continues after more than three tool rounds function."""
    calls: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        calls.append(kwargs["messages"])
        round_number = len(calls)
        if round_number <= 5:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": f"call-{round_number}",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps(
                                            {
                                                "tool_name": "round_tool",
                                                "arguments": {"round": round_number},
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "finished"}}]}

    executed: list = []
    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="work through tools",
        history=[{"role": "user", "content": "work through tools"}],
        mcp_tools=["invoke_tool"],
        tool_executor=lambda name, args: (
            executed.append((name, args)) or {"round": args["arguments"]["round"]}
        ),
    )

    assert result["status"] == "completed"
    assert result["output"] == "finished"
    assert len(calls) == 6
    assert executed == [
        (
            "invoke_tool",
            {
                "tool_name": "round_tool",
                "arguments": {"round": n},
            },
        )
        for n in range(1, 6)
    ]
    assert [
        message.get("tool_call_id")
        for message in result["history"]
        if message.get("role") == "tool"
    ] == [f"call-{n}" for n in range(1, 6)]

def test_task_context_patch_updates_canonical_context(monkeypatch) -> None:
    """Test task context patch updates canonical context function."""
    requests: list = []
    updates: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        requests.append(kwargs)
        if len(requests) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "ctx",
                                    "type": "function",
                                    "function": {
                                        "name": "update_task_context",
                                        "arguments": '{"content":{"decisions":["Use SQLite"],"verification":["pytest passed"]}}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="Choose",
        history=[{"role": "user", "content": "Choose"}],
        context_updater=lambda ctx, checkpoint: updates.append(ctx.copy()),
    )
    assert result["status"] == "completed"
    assert updates[-1]["decisions"] == ["Use SQLite"]
    assert updates[-1]["verification"] == []
    context_result = next(
        message for message in result["history"] if message.get("role") == "tool"
    )
    assert "omitted" in context_result["content"]
    assert "Structured task context" in requests[1]["messages"][0]["content"]
    assert "scratchpad" not in str(requests[1]["messages"])

def test_selected_instruction_prompt_stays_fixed_after_context_patch(
    monkeypatch,
) -> None:
    """Test selected instruction prompt stays fixed after context patch function."""
    requests: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        requests.append(kwargs)
        if len(requests) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "ctx",
                                    "type": "function",
                                    "function": {
                                        "name": "update_task_context",
                                        "arguments": '{"content":{"pending_work":["Implement and verify several changes"]}}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    agent_prompt: str = (
        "ROLE\nAgent\nCORE RULES\nKeep the prompt fixed.\n"
        "TASK CONTEXT MANAGEMENT\nUpdate context.\nCORE LOOP\nExecute safely."
    )
    result = run_agent_loop(
        prompt="Read one file",
        history=[{"role": "user", "content": "Read one file"}],
        agent_prompt=agent_prompt,
    )
    assert result["status"] == "completed"
    prompt_messages: list = [
        next(
            message["content"]
            for message in request["messages"]
            if message.get("role") == "system"
            and "CORE RULES" in message.get("content", "")
        )
        for request in requests
    ]
    assert len(prompt_messages) == 2
    assert prompt_messages[0] == prompt_messages[1]

def test_non_object_context_patch_is_rejected_without_mutating_context(
    monkeypatch,
) -> None:
    """Test non object context patch is rejected without mutating context function."""
    requests, updates = [], []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        requests.append(kwargs)
        if len(requests) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "ctx",
                                    "type": "function",
                                    "function": {
                                        "name": "update_task_context",
                                        "arguments": '{"content":"milestone note"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="Choose",
        history=[{"role": "user", "content": "Choose"}],
        context_updater=lambda ctx, checkpoint: updates.append(ctx.copy()),
    )
    assert result["status"] == "completed"
    assert all("kwargs" not in update for update in updates)
    tool_result = next(
        message for message in result["history"] if message.get("role") == "tool"
    )
    assert "content must be a JSON object" in tool_result["content"]

def test_successful_tool_outcome_is_not_verification(monkeypatch) -> None:
    """Test successful tool outcome is not verification function."""
    requests, updates = [], []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        requests.append(kwargs)
        if len(requests) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "tool",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": '{"tool_name":"sample","arguments":{}}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="Choose",
        history=[{"role": "user", "content": "Choose"}],
        mcp_tools=["invoke_tool"],
        tool_executor=lambda *_: {"ok": True},
        context_updater=lambda ctx, checkpoint: updates.append(ctx.copy()),
    )
    assert result["status"] == "completed"
    assert not updates or updates[-1]["verification"] == []

def test_task_context_patch_schema_validation() -> None:
    """Test task context patch schema validation function."""
    from agent_backend.app.agent.tools.task_context import (
        apply_task_context_patch,
        validate_task_context_arguments,
    )

    assert validate_task_context_arguments({"content": {"decisions": ["x"]}})[
        "content"
    ] == {"decisions": ["x"]}
    # Omitting the outer {"content": ...} envelope
    assert validate_task_context_arguments({"plan": ["step 1"]})["content"] == {
        "plan": ["step 1"]
    }
    # Non-object content is rejected, and redaction metadata is ignored on replay.
    import pytest

    with pytest.raises(ValueError, match="content must be a JSON object"):
        validate_task_context_arguments({"content": "replace all"})
    assert (
        validate_task_context_arguments({"updated_fields": ["goal"]})["content"] == {}
    )
    context: dict = {
        "goal": "ship dashboard",
        "project_facts": ["Flask"],
        "decisions": ["old"],
        "pending_work": ["finish"],
    }
    updated = apply_task_context_patch(
        context, {"decisions": None, "pending_work": ["verify"]}
    )
    assert updated["decisions"] == []
    assert updated["pending_work"] == ["verify"]
    assert updated["goal"] == "ship dashboard"
    assert updated["project_facts"] == ["Flask"]

    # Plan as list and as string
    with_plan_list = apply_task_context_patch(updated, {"plan": ["step 1", "step 2"]})
    assert with_plan_list["plan"] == ["step 1", "step 2"]
    with_plan_str = apply_task_context_patch(updated, {"plan": "single step"})
    assert with_plan_str["plan"] == ["single step"]

    # String values for canonical list fields automatically coerced to list
    with_str_decision = apply_task_context_patch(
        updated, {"decisions": "single decision"}
    )
    assert with_str_decision["decisions"] == ["single decision"]

    # Arbitrary keys and flexible JSON objects
    with_custom = apply_task_context_patch(
        updated,
        {
            "custom_metric": 42,
            "is_active": True,
            "custom_state": {"phase": "deploy", "retries": 0},
        },
    )
    assert with_custom["custom_metric"] == 42
    assert with_custom["is_active"] is True
    assert with_custom["custom_state"] == {"phase": "deploy", "retries": 0}

    # Clearing arbitrary keys via None
    cleared_custom = apply_task_context_patch(
        with_custom, {"custom_metric": None, "custom_state": None}
    )
    assert "custom_metric" not in cleared_custom
    assert "custom_state" not in cleared_custom
    assert cleared_custom["is_active"] is True

def test_run_agent_loop_adds_steering_before_next_llm_request(monkeypatch) -> None:
    """Test run agent loop adds steering before next llm request function."""
    completion_messages: list = []
    completion_count: int = 0

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal completion_count
        completion_count += 1
        completion_messages.append(kwargs["messages"])
        if completion_count == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {"name": "search", "arguments": "{}"},
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "done"}}]}

    consumer_count: int = 0

    def consume_steering(history) -> list:
        """Consume steering function."""
        nonlocal consumer_count
        consumer_count += 1
        if consumer_count == 2:
            return [{"role": "user", "content": "steer this turn"}]
        return []

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="start",
        history=[{"role": "user", "content": "start"}],
        mcp_tools=["search"],
        tool_executor=lambda *_args: {"result": "ok"},
        steering_message_consumer=consume_steering,
    )

    assert result["status"] == "completed"
    assert completion_count == 2
    assert completion_messages[1][-1] == {
        "role": "user",
        "content": "steer this turn",
    }
    assert result["history"][-2] == {
        "role": "user",
        "content": "steer this turn",
    }

def test_run_agent_loop_returns_model_not_found_error(monkeypatch) -> None:
    """It should return a structured error when LiteLLM says model is missing."""

    def _fake_completion(*, model, messages, tools=None) -> None:
        """Fake completion function."""
        del model, messages, tools
        raise RuntimeError("Model gpt-x was not found. Provider List: ...")

    monkeypatch.setattr(loop, "completion", _fake_completion)

    result = run_agent_loop(
        prompt="hello",
        history=[{"role": "user", "content": "hello"}],
        model="gpt-x",
        provider="openai",
    )

    assert result["status"] == "failed"
    assert result["error"] == f"{MODEL_NOT_FOUND_ERROR}:gpt-x"

def test_context_pruning_uses_temporary_request_copy_and_no_output_cap(
    monkeypatch,
) -> None:
    """Test context pruning uses temporary request copy and no output cap function."""
    history: list = [
        {"role": role, "content": text}
        for role, text in [
            ("system", "first"),
            ("user", "middle a"),
            ("assistant", "middle b"),
            ("user", "latest"),
        ]
    ]
    observed: dict = {}

    def fake_counter(*, model, messages, tools=None):
        """Fake counter function."""
        del model, tools
        return len(messages)

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        observed.update(kwargs)
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(loop, "token_counter", fake_counter)
    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="ignored",
        history=history,
        llm_providers=[
            {"provider": "openai", "model": "gpt-x", "context_window_tokens": 3}
        ],
    )

    assert result["status"] == "completed"
    assert [message["content"] for message in observed["messages"]] == [
        "first",
        "latest",
    ]
    assert [message["content"] for message in history] == [
        "first",
        "middle a",
        "middle b",
        "latest",
    ]
    assert "max_tokens" not in observed

def test_context_pruning_removes_oldest_whole_tool_turn_and_recounts_schemas(
    monkeypatch,
) -> None:
    """Test context pruning removes oldest whole tool turn and recounts schemas function."""
    history: list = [
        {"role": "system", "content": "structured context"},
        {"role": "system", "content": "task context"},
        {"role": "user", "content": "old request"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "one", "arguments": "{}"},
                },
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "two", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "one result"},
        {"role": "tool", "tool_call_id": "c2", "content": "two result"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "current request"},
    ]
    original: list = [dict(message) for message in history]
    schema: list = [{"type": "function", "function": {"name": "tool"}}]
    seen: list = []

    def counter(*, model, messages, tools=None):
        """Counter function."""
        seen.append((model, tools, [message.get("content") for message in messages]))
        return len(messages) + (5 if tools else 0)

    monkeypatch.setattr(loop, "token_counter", counter)
    trimmed = loop._messages_within_context_limit(
        model="gpt-x",
        messages=history,
        limit=8,
        tools=schema,
    )
    assert [message.get("content") for message in trimmed] == [
        "structured context",
        "task context",
        "current request",
    ]
    assert len(seen) >= 2
    assert all(model == "gpt-x" and tools == schema for model, tools, _ in seen)
    assert history == original

def test_context_pruning_protects_unfinished_tool_cycle(monkeypatch) -> None:
    """Test context pruning protects unfinished tool cycle function."""
    messages: list = [
        {"role": "system", "content": "anchor"},
        {"role": "user", "content": "request"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "pending",
                    "type": "function",
                    "function": {"name": "x", "arguments": "{}"},
                }
            ],
        },
    ]
    monkeypatch.setattr(loop, "token_counter", lambda **kwargs: 99)
    with pytest.raises(ValueError, match="context_window_limit_exceeded"):
        loop._messages_within_context_limit(model="gpt-x", messages=messages, limit=1)

def test_fallback_attempts_count_with_each_model_limit(monkeypatch) -> None:
    """Test fallback attempts count with each model limit function."""
    observed: list = []
    monkeypatch.setattr(
        loop, "token_counter", lambda *, model, messages, tools=None: len(messages)
    )

    def fake_completion(*, model, messages, tools=None) -> dict:
        """Fake completion function."""
        del tools
        observed.append((model, [item["content"] for item in messages]))
        if model == "openai/first":
            raise RuntimeError("try the fallback")
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    history: list = []
    for i in range(5):
        history.extend(
            [
                {"role": "user", "content": str(i)},
                {"role": "assistant", "content": f"answer {i}"},
            ]
        )
    result = run_agent_loop(
        prompt="ignored",
        history=history,
        llm_providers=[
            {"provider": "openai", "model": "first", "context_window_tokens": 1},
            {"provider": "openai", "model": "second", "context_window_tokens": 10},
        ],
    )
    assert result["status"] == "completed"
    assert len(observed) == 1
    assert observed[0][1] == [
        item for i in range(1, 5) for item in (str(i), f"answer {i}")
    ]

def test_context_limit_error_when_first_and_latest_do_not_fit(monkeypatch) -> None:
    """Test context limit error when first and latest do not fit function."""
    monkeypatch.setattr(loop, "token_counter", lambda **kwargs: 3)
    monkeypatch.setattr(
        loop, "completion", lambda **kwargs: pytest.fail("should not call completion")
    )
    result = run_agent_loop(
        prompt="ignored",
        history=[
            {"role": "user", "content": "first"},
            {"role": "user", "content": "latest"},
        ],
        llm_providers=[
            {"provider": "openai", "model": "gpt-x", "context_window_tokens": 2}
        ],
    )
    assert result["status"] == "failed"
    assert "context_window_limit_exceeded" in result["error"]

def test_ask_question_tool_pauses_and_preserves_call(monkeypatch) -> None:
    """Test ask question tool pauses and preserves call function."""
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **kwargs: {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "ask_question",
                                    "arguments": '{"question":"Pick","options":["A","B"],"recommended":"B"}',
                                },
                            }
                        ],
                    }
                }
            ]
        },
    )
    result = run_agent_loop(
        prompt="pick", history=[{"role": "user", "content": "pick"}]
    )
    assert result["status"] == "awaiting_input"
    assert result["pending_tool_call_id"] == "call-1"
    assert result["pending_question"] == {
        "question": "Pick",
        "options": ["A", "B"],
        "recommended": "B",
    }
    assert result["history"][-1]["tool_calls"][0]["id"] == "call-1"

def test_ask_question_arguments_validation() -> None:
    """Test ask question arguments validation function."""
    from agent_backend.app.agent.tools.question import validate_question_arguments

    assert (
        validate_question_arguments(
            {"question": "Pick", "options": ["A"], "recommended": "A"}
        )["recommended"]
        == "A"
    )
    assert validate_question_arguments(
        {"question": "Explain", "options": [], "recommended": ""}
    ) == {"question": "Explain", "options": [], "recommended": ""}
    for invalid in (
        {},
        {"question": "x", "options": [1], "recommended": "1"},
        {"question": "x", "options": ["A"], "recommended": "B"},
    ):
        with pytest.raises(ValueError):
            validate_question_arguments(invalid)

def test_invoke_tool_unwraps_update_task_context_for_parent_agent(monkeypatch) -> None:
    """Test invoke tool unwraps update task context for parent agent function."""
    calls: int = 0
    persisted_context: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "ctx-1",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps(
                                            {
                                                "tool_name": "update_task_context",
                                                "arguments": {
                                                    "content": {
                                                        "decisions": [
                                                            "Retain SQLite database"
                                                        ]
                                                    }
                                                },
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {
            "choices": [{"message": {"role": "assistant", "content": "Context saved."}}]
        }

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="start job",
        history=[{"role": "user", "content": "start job"}],
        is_parent_agent=True,
        mode="multiagent",
        context_updater=lambda ctx, cp: persisted_context.append(ctx),
    )

    assert result["status"] == "completed"
    assert any(
        "Retain SQLite database" in ctx.get("decisions", [])
        for ctx in persisted_context
    )
    tool_messages: list = [
        msg for msg in result["history"] if msg.get("role") == "tool"
    ]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "ctx-1"
    parsed_content = json.loads(tool_messages[0]["content"])
    assert parsed_content.get("status") == "updated"
    assert "decisions" in parsed_content.get("fields", [])

def test_invoke_tool_unwraps_update_task_context_for_child_agent(monkeypatch) -> None:
    """Test invoke tool unwraps update task context for child agent function."""
    calls: int = 0

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "ctx-child",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps(
                                            {
                                                "tool_name": "update_task_context",
                                                "arguments": '{"content": {"pending_work": ["Run tests"]}}',
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {
            "choices": [{"message": {"role": "assistant", "content": "Child done."}}]
        }

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="subtask",
        history=[{"role": "user", "content": "subtask"}],
        is_parent_agent=False,
    )

    assert result["status"] == "completed"
    tool_messages: list = [
        msg for msg in result["history"] if msg.get("role") == "tool"
    ]
    assert len(tool_messages) == 1
    parsed = json.loads(tool_messages[0]["content"])
    assert parsed.get("status") == "updated"

def test_invoke_tool_unwraps_other_native_tools(monkeypatch) -> None:
    """Test invoke tool unwraps other native tools function."""
    calls: int = 0
    recorded_thinking: list = []
    spawn_received: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call-think",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps(
                                            {
                                                "tool_name": "set_thinking_level",
                                                "arguments": {"level": "high"},
                                            }
                                        ),
                                    },
                                },
                                {
                                    "id": "call-spawn",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps(
                                            {
                                                "tool_name": "spawn_subagent",
                                                "arguments": {
                                                    "goal": "check system",
                                                    "categories": ["exploration"],
                                                    "working_path": "/tmp",
                                                    "thinking_level": "medium",
                                                },
                                            }
                                        ),
                                    },
                                },
                            ],
                        }
                    }
                ]
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "All native tools executed.",
                    }
                }
            ]
        }

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="manage",
        history=[{"role": "user", "content": "manage"}],
        is_parent_agent=True,
        mode="agent",
        allow_subagents=True,
        thinking_level_updater=recorded_thinking.append,
        spawn_subagent_callback=lambda args: (
            spawn_received.append(args) or {"id": 1, "status": "running"}
        ),
    )

    assert result["status"] == "completed"
    assert recorded_thinking == ["high"]
    assert len(spawn_received) == 1
    assert spawn_received[0]["goal"] == "check system"

def test_invoke_tool_unwrapped_native_duplicate_failure(monkeypatch) -> None:
    """Test invoke tool unwrapped native duplicate failure function."""
    calls: int = 0

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        if calls <= 2:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": f"call-{calls}",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps(
                                            {
                                                "tool_name": "set_thinking_level",
                                                "arguments": {"level": "invalid_level"},
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "stop"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="test invalid",
        history=[{"role": "user", "content": "test invalid"}],
        mode="agent",
        thinking_level_updater=lambda lvl: None,
    )

    tool_messages: list = [
        msg for msg in result["history"] if msg.get("role") == "tool"
    ]
    assert len(tool_messages) == 2
    assert "level must be" in tool_messages[0]["content"]
    assert "duplicate_failed_call" in tool_messages[1]["content"]

def test_agent_mode_subagent_rules_never_injected(monkeypatch) -> None:
    """In agent mode, SUBAGENT RULES and ASYNC EXECUTION are never injected,
    even when the model attempts to call spawn_subagent."""
    calls: int = 0
    prompts_seen: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        messages = kwargs.get("messages", [])
        system_content = next(
            (
                m["content"]
                for m in messages
                if m.get("role") == "system" and "CORE RULES" in m.get("content", "")
            ),
            "",
        )
        prompts_seen.append(system_content)
        return {
            "choices": [{"message": {"role": "assistant", "content": "Done directly."}}]
        }

    monkeypatch.setattr(loop, "completion", fake_completion)
    prompt: str = """ROLE\nAgent\nCORE RULES\nNever invent tools.\nSUBAGENT RULES\nVerify child evidence.\nASYNC EXECUTION\nWait for children.\nCOMMUNICATION RULES\nReport blockers.\nCORE LOOP\nExecute safely."""

    result = run_agent_loop(
        prompt="Do some work",
        history=[{"role": "user", "content": "Do some work"}],
        mode="agent",
        agent_prompt=prompt,
    )

    assert result["status"] == "completed"
    assert len(prompts_seen) >= 1
    for seen in prompts_seen:
        assert "SUBAGENT RULES" not in seen
        assert "ASYNC EXECUTION" not in seen

def test_agent_mode_subagent_rules_never_injected_from_history(monkeypatch) -> None:
    """In agent mode, SUBAGENT RULES are never injected even if history contains
    prior spawn_subagent calls (stale multiagent session data)."""
    prompts_seen: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        messages = kwargs.get("messages", [])
        system_content = next(
            (
                m["content"]
                for m in messages
                if m.get("role") == "system" and "CORE RULES" in m.get("content", "")
            ),
            "",
        )
        prompts_seen.append(system_content)
        return {
            "choices": [{"message": {"role": "assistant", "content": "Acknowledged."}}]
        }

    monkeypatch.setattr(loop, "completion", fake_completion)
    prompt: str = """ROLE\nAgent\nCORE RULES\nNever invent tools.\nSUBAGENT RULES\nVerify child evidence.\nASYNC EXECUTION\nWait for children.\nCOMMUNICATION RULES\nReport blockers.\nCORE LOOP\nExecute safely."""

    history: list = [
        {"role": "user", "content": "run task"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call-prior",
                    "type": "function",
                    "function": {
                        "name": "spawn_subagent",
                        "arguments": json.dumps({"goal": "prior"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-prior", "content": "completed"},
        {"role": "user", "content": "continue task"},
    ]

    result = run_agent_loop(
        prompt="continue task",
        history=history,
        mode="agent",
        agent_prompt=prompt,
    )

    assert result["status"] == "completed"
    assert len(prompts_seen) == 1
    assert "SUBAGENT RULES" not in prompts_seen[0]
    assert "ASYNC EXECUTION" not in prompts_seen[0]

@pytest.mark.parametrize(
    "category",
    ["git_management", "system", "file_management", "code_analysis", "build_test"],
)
def test_invoke_tool_capability_category_guard(monkeypatch, category) -> None:
    """Test invoke tool capability category guard function."""
    calls: int = 0
    executed_tools: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "mcp_handy_coder_invoke_tool",
                                        "arguments": json.dumps(
                                            {"tool_name": category, "arguments": {}}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Done."}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)

    def fake_executor(name, args) -> dict:
        """Fake executor function."""
        executed_tools.append((name, args))
        return {"status": "ok"}

    result = run_agent_loop(
        prompt="Inspect repo",
        history=[{"role": "user", "content": "Inspect repo"}],
        mcp_tools=["invoke_tool", "get_capabilities", "get_tool_details"],
        tool_executor=fake_executor,
    )

    assert result["status"] == "completed"
    assert len(executed_tools) == 0
    tool_results: list = [
        json.loads(item["content"])
        for item in result["history"]
        if item.get("role") == "tool" and item.get("tool_call_id") == "c1"
    ]
    assert len(tool_results) == 1
    assert tool_results[0] == {
        "error": f"'{category}' is a capability category, not a runtime tool; inspect get_capabilities output for the actual tool name",
        "error_code": "capability_category_not_a_tool",
    }

def test_parallel_get_capabilities_and_speculative_category_invoke(monkeypatch) -> None:
    """Test parallel get capabilities and speculative category invoke function."""
    calls: int = 0
    executed_tools: list = []
    recorded_context: dict = {}

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "c-cap",
                                    "type": "function",
                                    "function": {
                                        "name": "mcp_handy_coder_get_capabilities",
                                        "arguments": json.dumps(
                                            {"categories": ["git_management"]}
                                        ),
                                    },
                                },
                                {
                                    "id": "c-inv",
                                    "type": "function",
                                    "function": {
                                        "name": "mcp_handy_coder_invoke_tool",
                                        "arguments": json.dumps(
                                            {
                                                "tool_name": "git_management",
                                                "arguments": {},
                                            }
                                        ),
                                    },
                                },
                            ],
                        }
                    }
                ]
            }
        return {
            "choices": [
                {"message": {"role": "assistant", "content": "Processed discovery."}}
            ]
        }

    monkeypatch.setattr(loop, "completion", fake_completion)

    def fake_executor(name, args) -> dict:
        """Fake executor function."""
        executed_tools.append((name, args))
        if "get_capabilities" in name:
            return {"capabilities": {"git_management": ["git_status"]}}
        return {"status": "unexpected"}

    def fake_context_updater(patch, checkpoint) -> None:
        """Fake context updater function."""
        recorded_context.update(patch)

    result = run_agent_loop(
        prompt="Check status",
        history=[{"role": "user", "content": "Check status"}],
        mcp_tools=["invoke_tool", "get_capabilities", "get_tool_details"],
        tool_executor=fake_executor,
        context_updater=fake_context_updater,
        task_context={"blockers": []},
    )

    assert result["status"] == "completed"
    assert len(executed_tools) == 1
    assert "get_capabilities" in executed_tools[0][0]

    tool_messages: dict = {
        item["tool_call_id"]: json.loads(item["content"])
        for item in result["history"]
        if item.get("role") == "tool"
    }
    assert tool_messages["c-inv"]["error_code"] == "capability_category_not_a_tool"
    assert (
        "is a capability category, not a runtime tool"
        in tool_messages["c-inv"]["error"]
    )

    assert not recorded_context.get("blockers")
    assert not result.get("task_context", {}).get("blockers")

def test_system_message_prefix_order_no_stale_warning(monkeypatch) -> None:
    """ROLE prompt → session context → task context, no stale warning inserted before them."""
    captured: list[dict] = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)

    agent_prompt: str = "ROLE\nYou are a helpful agent.\nCORE RULES\nBe safe."
    session_ctx: dict = {"project": "nexus", "language": "python"}
    task_ctx: dict = {"goal": "Write tests", "pending_work": ["add assertions"]}

    run_agent_loop(
        prompt="do work",
        history=[{"role": "user", "content": "do work"}],
        agent_prompt=agent_prompt,
        session_context=session_ctx,
        task_context=task_ctx,
        # provider returning True = warning already cleared → not shown
        stale_goal_warning_state_provider=lambda: True,
    )

    assert captured, "completion() was never called"
    messages = captured[0]["messages"]
    system_msgs: list = [m for m in messages if m.get("role") == "system"]

    assert len(system_msgs) >= 3, (
        f"Expected at least 3 system messages, got {len(system_msgs)}: "
        f"{[m['content'][:60] for m in system_msgs]}"
    )
    # [0] ROLE prompt — most static, anchors the KV-cache prefix
    assert "ROLE" in system_msgs[0]["content"], (
        f"Expected ROLE prompt at index 0, got: {system_msgs[0]['content'][:80]}"
    )
    # [1] structured session context
    assert "Structured session context" in system_msgs[1]["content"], (
        f"Expected session context at index 1, got: {system_msgs[1]['content'][:80]}"
    )
    assert "nexus" in system_msgs[1]["content"]
    # [2] structured task context
    assert "Structured task context" in system_msgs[2]["content"], (
        f"Expected task context at index 2, got: {system_msgs[2]['content'][:80]}"
    )
    assert "Write tests" in system_msgs[2]["content"]
    # stale-goal warning must be absent
    all_content = " ".join(m["content"] for m in system_msgs)
    assert "goal may be stale" not in all_content, (
        "Stale warning should not appear when provider says cleared"
    )

def test_system_message_prefix_order_with_stale_warning(monkeypatch) -> None:
    """Stale-goal warning appears after ROLE → session → task context, never before."""
    import agent_backend.app.agent.context as ctx_mod

    captured: list[dict] = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    # Patch is_goal_likely_stale on the context module so the loop always sees True.
    # The loop does `from .context import is_goal_likely_stale` on each call,
    # so patching the module attribute is the correct intercept point.
    monkeypatch.setattr(ctx_mod, "is_goal_likely_stale", lambda *_a, **_kw: True)

    agent_prompt: str = "ROLE\nYou are a helpful agent.\nCORE RULES\nBe safe."
    session_ctx: dict = {"project": "nexus"}
    task_ctx: dict = {"goal": "Write tests"}

    run_agent_loop(
        prompt="do work",
        history=[{"role": "user", "content": "do work"}],
        agent_prompt=agent_prompt,
        session_context=session_ctx,
        task_context=task_ctx,
        # provider returning False = warning NOT cleared → will be shown
        stale_goal_warning_state_provider=lambda: False,
    )

    assert captured, "completion() was never called"
    messages = captured[0]["messages"]
    system_msgs: list = [m for m in messages if m.get("role") == "system"]

    assert len(system_msgs) >= 4, (
        f"Expected >=4 system messages (ROLE+session+task+stale), got {len(system_msgs)}: "
        f"{[m['content'][:60] for m in system_msgs]}"
    )
    # Ordering: ROLE first
    assert "ROLE" in system_msgs[0]["content"], (
        f"ROLE expected at [0]: {system_msgs[0]['content'][:80]}"
    )
    # Session second
    assert "Structured session context" in system_msgs[1]["content"], (
        f"session ctx expected at [1]: {system_msgs[1]['content'][:80]}"
    )
    # Task third
    assert "Structured task context" in system_msgs[2]["content"], (
        f"task ctx expected at [2]: {system_msgs[2]['content'][:80]}"
    )
    # Stale warning last — must never precede the structural messages
    assert "goal may be stale" in system_msgs[3]["content"], (
        f"stale warning expected at [3]: {system_msgs[3]['content'][:80]}"
    )

def test_request_keeps_latest_update_task_context_pair(monkeypatch) -> None:
    """The newest context patch and matching result stay paired in history."""
    requests: list[dict] = []
    calls: int = 0

    def fake_completion(**kwargs) -> dict:
        """Fake completion."""
        nonlocal calls
        calls += 1
        requests.append(kwargs)
        if calls == 1:
            # First turn: model calls update_task_context via invoke_tool
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "ctx-1",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps(
                                            {
                                                "tool_name": "update_task_context",
                                                "arguments": {
                                                    "content": {
                                                        "project_facts": [
                                                            "11 commits ahead of origin/main",
                                                            "The application uses Flask",
                                                        ]
                                                    }
                                                },
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        # Second turn: return plain text to end the loop
        return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="sync context",
        history=[{"role": "user", "content": "sync context"}],
        is_parent_agent=True,
        mode="multiagent",
    )

    assert result["status"] == "completed"
    assert len(requests) == 2, f"Expected 2 requests, got {len(requests)}"

    second_messages: list[dict] = requests[1]["messages"]

    # 1. Structured task context must be in the system prompt of request 2
    assert any(
        m.get("role") == "system"
        and "Structured task context" in str(m.get("content", ""))
        for m in second_messages
    ), "Structured task context missing from second request system prompt"

    assert any(
        call.get("id") == "ctx-1"
        for msg in second_messages
        for call in msg.get("tool_calls") or []
    )
    assert any(
        m.get("role") == "tool" and m.get("tool_call_id") == "ctx-1"
        for m in second_messages
    )

def test_request_keeps_direct_update_task_context_pair(monkeypatch) -> None:
    """Direct update_task_context calls retain their matching tool result."""
    requests: list[dict] = []
    calls: int = 0

    def fake_completion(**kwargs) -> dict:
        """Fake completion."""
        nonlocal calls
        calls += 1
        requests.append(kwargs)
        if calls == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "ctx-direct",
                                    "type": "function",
                                    "function": {
                                        "name": "update_task_context",
                                        "arguments": json.dumps(
                                            {"content": {"decisions": ["use SQLite"]}}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="make decisions",
        history=[{"role": "user", "content": "make decisions"}],
    )

    assert result["status"] == "completed"
    second_messages: list[dict] = requests[1]["messages"]

    assert any(
        m.get("role") == "system"
        and "Structured task context" in str(m.get("content", ""))
        for m in second_messages
    ), "Structured task context missing from second request"

    assert any(
        call.get("id") == "ctx-direct"
        for msg in second_messages
        for call in msg.get("tool_calls") or []
    )
    assert any(
        m.get("role") == "tool" and m.get("tool_call_id") == "ctx-direct"
        for m in second_messages
    )

def test_strip_internal_meta_tool_turns_drops_content_when_only_update_task_context() -> (
    None
):
    """Assistant turn with only update_task_context + text content must be dropped entirely.

    Regression for the mutation bug where _strip_internal_meta_tool_turns
    kept plain-text narration from a turn whose only tool call was
    update_task_context.  That created malformed history: an assistant
    message with text but no tool_calls, while the matching tool result
    was stripped -- violating the assistant→tool pairing contract.
    """
    messages: list[dict] = [
        {"role": "user", "content": "update context please"},
        {
            "role": "assistant",
            "content": "Updating task context now.",
            "tool_calls": [
                {
                    "id": "ctx-1",
                    "type": "function",
                    "function": {
                        "name": "update_task_context",
                        "arguments": json.dumps(
                            {"content": {"goal": "finish feature"}}
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "ctx-1", "content": '{"status": "updated"}'},
        {"role": "user", "content": "ok"},
    ]

    stripped = loop._strip_internal_meta_tool_turns(messages)

    assert [m["role"] for m in stripped] == ["user", "assistant", "tool", "user"]
    assert stripped[1]["tool_calls"][0]["id"] == "ctx-1"
    assert stripped[2]["tool_call_id"] == "ctx-1"

def test_strip_internal_meta_tool_turns_keeps_mixed_calls() -> None:
    """Regression: non-internal tool calls must survive stripping.

    When a turn mixes update_task_context with other tools, the
    non-internal calls (and their matching results) must be preserved.
    """
    messages: list[dict] = [
        {"role": "user", "content": "do something"},
        {
            "role": "assistant",
            "content": "Reading a file and updating context.",
            "tool_calls": [
                {
                    "id": "read-1",
                    "type": "function",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {"tool_name": "read_files", "arguments": {}}
                        ),
                    },
                },
                {
                    "id": "ctx-mix",
                    "type": "function",
                    "function": {
                        "name": "update_task_context",
                        "arguments": json.dumps(
                            {"content": {"decisions": ["use SQLite"]}}
                        ),
                    },
                },
            ],
        },
        {"role": "tool", "tool_call_id": "read-1", "content": "file contents"},
        {"role": "tool", "tool_call_id": "ctx-mix", "content": '{"status": "updated"}'},
    ]

    stripped = loop._strip_internal_meta_tool_turns(messages)

    # The assistant turn and both matching results must survive.
    assistant_turns: list = [m for m in stripped if m["role"] == "assistant"]
    assert len(assistant_turns) == 1, (
        f"Expected exactly one assistant turn, got: {assistant_turns}"
    )
    remaining_calls = assistant_turns[0]["tool_calls"]
    assert {call["id"] for call in remaining_calls} == {"read-1", "ctx-mix"}

    # Results for both read_files and update_task_context must survive.
    tool_ids: list = [m["tool_call_id"] for m in stripped if m.get("role") == "tool"]
    assert "read-1" in tool_ids, "read_files tool result missing after strip"
    assert "ctx-mix" in tool_ids, "update_task_context result missing"

def test_strip_internal_meta_tool_turns_prunes_older_context_pairs() -> None:
    """Only the most recent context call and its result remain in model history."""
    messages = [
        {"role": "user", "content": "update context"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "ctx-old", "type": "function", "function": {"name": "update_task_context", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "ctx-old", "content": "old result"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "ctx-new", "type": "function", "function": {"name": "update_task_context", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "ctx-new", "content": "new result"},
    ]
    kept = loop._strip_internal_meta_tool_turns(messages)
    assert any(call.get("id") == "ctx-new" for msg in kept for call in msg.get("tool_calls", []))
    assert any(msg.get("tool_call_id") == "ctx-new" for msg in kept)
    assert not any(call.get("id") == "ctx-old" for msg in kept for call in msg.get("tool_calls", []))
    assert not any(msg.get("tool_call_id") == "ctx-old" for msg in kept)

def test_final_report_emitted_after_update_task_context_roundtrip(
    monkeypatch,
) -> None:
    """The loop must NOT short-circuit when the only tool call is
    update_task_context.  It must continue for a second model turn so the
    model can produce its real completion report.

    Turn 1: assistant emits placeholder text + update_task_context call.
    Turn 2: assistant emits the actual completion report (no tool calls).
    The result output must be the turn-2 report, not the turn-1 placeholder.
    """
    calls: int = 0

    def fake_completion(**kwargs) -> dict:
        """Fake completion."""
        nonlocal calls
        calls += 1
        if calls == 1:
            # Turn 1: placeholder + update_task_context
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "All done. Let me record the completion state.",
                            "tool_calls": [
                                {
                                    "id": "ctx-final",
                                    "type": "function",
                                    "function": {
                                        "name": "update_task_context",
                                        "arguments": "",
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        if calls == 2:
            # Turn 2: real completion report after tool result arrives
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                "Task complete. Committed abc1234. "
                                "Changed: src/foo.py. Tests passed. No risks."
                            ),
                        }
                    }
                ]
            }
        raise AssertionError(f"Should not reach model request #{calls}")

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="done",
        history=[{"role": "user", "content": "done"}],
    )

    assert result["status"] == "completed", (
        f"Expected completed, got: {result['status']}"
    )
    assert calls == 2, f"Expected exactly 2 model requests, got: {calls}"
    expected_output: str = (
        "Task complete. Committed abc1234. Changed: src/foo.py. Tests passed. No risks."
    )
    assert result["output"] == expected_output, (
        f"Output must be the turn-2 completion report, got: {result['output']!r}"
    )
    # Placeholder text from turn 1 must NOT be the final output
    assert result["output"] != "All done. Let me record the completion state.", (
        "Fast-path regression: loop returned turn-1 placeholder as final output"
    )
    # Final history message must be the turn-2 assistant report
    final_msg = result["history"][-1]
    assert final_msg["role"] == "assistant"
    assert final_msg["content"] == expected_output

def test_no_early_return_when_mixed_tool_calls_present(monkeypatch) -> None:
    """The fast-path must NOT fire when one or more non-internal tools are
    also called in the same turn.  The loop must continue normally.
    """
    calls: int = 0

    def fake_completion(**kwargs) -> dict:
        """Fake completion."""
        nonlocal calls
        calls += 1
        if calls == 1:
            # Mixed turn: update_task_context + a real tool call + content
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Reading a file.",
                            "tool_calls": [
                                {
                                    "id": "ctx-first",
                                    "type": "function",
                                    "function": {
                                        "name": "update_task_context",
                                        "arguments": "",
                                    },
                                },
                                {
                                    "id": "read-2",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": "",
                                    },
                                },
                            ],
                        }
                    }
                ]
            }
        # Second turn: return plain text to finish
        return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="read file",
        history=[{"role": "user", "content": "read file"}],
    )

    assert result["status"] == "completed"
    assert result["output"] == "done", (
        f"Expected 'done' from second turn, got: {result['output']}"
    )
    assert calls == 2, f"Expected 2 model requests for mixed tool turn, got: {calls}"

# ---------------------------------------------------------------------------
# Tests for compaction trigger, overflow retry, and effective_request_limit
# ---------------------------------------------------------------------------

def test_compact_if_needed_called_with_effective_request_limit(monkeypatch) -> None:
    """compact_if_needed receives effective_request_limit derived from the provider entry."""
    from agent_backend.app.agent import context as ctx_module

    captured: dict = {}

    _original_compact = ctx_module.compact_if_needed

    def _spy_compact(**kwargs):
        """Spy compact function."""
        captured.update(kwargs)
        return _original_compact(**kwargs)

    monkeypatch.setattr(ctx_module, "compact_if_needed", _spy_compact)

    monkeypatch.setattr(
        loop,
        "completion",
        lambda **_kw: {"choices": [{"message": {"content": "done"}}]},
    )

    run_agent_loop(
        prompt="hello",
        history=[{"role": "user", "content": "hello"}],
        llm_providers=[
            {
                "id": "m1",
                "model": "gpt-4o-mini",
                "provider": "openai",
                "context_window_tokens": 32000,
            }
        ],
        context_budget_tokens=20000,
        compaction_trigger_ratio=0.7,
    )

    # effective_request_limit should be min(context_window_tokens=32000, budget=20000)=20000
    assert "effective_request_limit" in captured
    assert captured["effective_request_limit"] == 20000
    assert captured["compaction_trigger_ratio"] == 0.7

def test_overflow_exception_triggers_compaction_and_retry(monkeypatch) -> None:
    """A context overflow error from the provider causes one compaction+retry."""
    from agent_backend.app.agent import context as ctx_module

    compaction_calls: list[int] = []
    _original_compact = ctx_module.compact_if_needed

    def _spy_compact(**kwargs):
        """Spy compact function."""
        compaction_calls.append(1)
        return _original_compact(**kwargs)

    monkeypatch.setattr(ctx_module, "compact_if_needed", _spy_compact)

    call_count: list[int] = [0]

    def _fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        call_count[0] += 1
        if call_count[0] == 1:
            # First real completion attempt: simulate overflow error
            raise RuntimeError("context length exceeded the model maximum")
        # Retry succeeds
        return {"choices": [{"message": {"content": "recovered"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    result = run_agent_loop(
        prompt="hello",
        history=[{"role": "user", "content": "hello"}],
        llm_providers=[
            {
                "id": "m1",
                "model": "gpt-4o-mini",
                "provider": "openai",
                "context_window_tokens": 8000,
            }
        ],
        context_budget_tokens=8000,
        overflow_compaction_retries=1,
    )

    assert result["status"] == "completed"
    assert result["output"] == "recovered"
    # Initial pre-loop compaction (1) + overflow-triggered compaction (1) = 2
    assert len(compaction_calls) == 2
    # completion() was called twice: overflow on first, success on second
    assert call_count[0] == 2

def test_no_overflow_retry_when_retries_zero(monkeypatch) -> None:
    """When overflow_compaction_retries=0, context overflow propagates to provider fallback."""
    from agent_backend.app.agent import context as ctx_module

    _original_compact = ctx_module.compact_if_needed
    monkeypatch.setattr(ctx_module, "compact_if_needed", _original_compact)

    call_count: list[int] = [0]

    def _fake_completion(**kwargs) -> None:
        """Fake completion function."""
        call_count[0] += 1
        raise RuntimeError("context length exceeded the model maximum")

    monkeypatch.setattr(loop, "completion", _fake_completion)

    result = run_agent_loop(
        prompt="hello",
        history=[{"role": "user", "content": "hello"}],
        llm_providers=[
            {
                "id": "m1",
                "model": "gpt-4o-mini",
                "provider": "openai",
                "context_window_tokens": 8000,
            }
        ],
        context_budget_tokens=8000,
        overflow_compaction_retries=0,
    )

    # With retries=0 the overflow propagates; all providers fail → loop returns failed
    assert result["status"] == "failed"
    # completion was called exactly once (no retry)
    assert call_count[0] == 1

def test_git_state_requires_valid_structured_snapshot_and_marks_failures_stale() -> None:
    """Git snapshots preserve structured fields and become stale on failures."""
    snapshot = {
        "head": "abc123", "ahead": 3, "behind": 1,
        "working_tree_clean": False, "modified_files": ["src/app.py"],
        "branch": "feature/x", "last_verified_at": "2026-11-27T10:00:00Z",
    }
    mapped = loop._maybe_auto_record_context(
        "git_manage", {"git_state": snapshot}, {}, failed=False,
        tool_arguments={"action": "status"},
    )
    assert mapped["git_state"] == snapshot
    old_state = dict(snapshot, head="old")
    failed = loop._maybe_auto_record_context(
        "git_manage", {"error": "operation failed"}, {"git_state": old_state},
        failed=True, tool_arguments={"action": "commit"},
    )
    assert failed["git_state"] == {**old_state, "stale": True}

def test_strip_internal_meta_tool_turns_drops_unmatched_newer_context_call() -> None:
    """A newer incomplete update cannot displace the latest complete pair."""
    messages = [
        {"role": "user", "content": "update"},
        {"role": "assistant", "tool_calls": [{"id": "paired", "type": "function", "function": {"name": "update_task_context", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "paired", "content": "saved"},
        {"role": "assistant", "tool_calls": [{"id": "orphan", "type": "function", "function": {"name": "update_task_context", "arguments": "{}"}}]},
    ]
    kept = loop._strip_internal_meta_tool_turns(messages)
    ids = [call.get("id") for msg in kept for call in msg.get("tool_calls", [])]
    assert ids == ["paired"]
    assert any(msg.get("tool_call_id") == "paired" for msg in kept)
    assert not any(msg.get("tool_call_id") == "orphan" for msg in kept)

def test_long_history_substantive_steering_suppresses_stale_warning(monkeypatch) -> None:
    captured: list[dict] = []

    def fake_completion(**kwargs) -> dict:
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    history = [
        {"role": "user" if index % 2 == 0 else "assistant", "content": f"turn {index}"}
        for index in range(12)
    ]

    result = run_agent_loop(
        prompt="old objective",
        history=history,
        agent_prompt="ROLE\nCORE RULES\nBe safe.",
        task_context={"goal": "old objective"},
        steering_message_consumer=lambda _history: [
            {"role": "user", "content": "implement the current objective"}
        ],
        task_context_provider=lambda: ({"goal": "implement the current objective"}, 0),
        stale_goal_warning_state_provider=lambda: False,
    )

    assert result["status"] == "completed"
    system_content = " ".join(
        message["content"]
        for message in captured[0]["messages"]
        if message.get("role") == "system"
    )
    assert "goal may be stale" not in system_content

def test_long_history_unchanged_goal_still_warns(monkeypatch) -> None:
    captured: list[dict] = []

    def fake_completion(**kwargs) -> dict:
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    history = [
        {"role": "user" if index % 2 == 0 else "assistant", "content": f"turn {index}"}
        for index in range(12)
    ]
    result = run_agent_loop(
        prompt="old objective",
        history=history,
        agent_prompt="ROLE\nCORE RULES\nBe safe.",
        task_context={"goal": "old objective"},
    )

    assert result["status"] == "completed"
    system_content = " ".join(
        message["content"]
        for message in captured[0]["messages"]
        if message.get("role") == "system"
    )
    assert "goal may be stale" in system_content
