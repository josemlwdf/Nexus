"""Regression coverage for persisted tool outcome history."""

import json

from agent_backend.app.agent import loop
from agent_backend.app.agent.loop import run_agent_loop

# update_task_context unlocks only after a task tool has returned; resumed
# conversations that already contain such an outcome start unlocked.
PRIOR_TASK_OUTCOME = {
    "role": "system",
    "system_type": "tool_usage",
    "events": [{"name": "read_files"}],
}

def test_five_tool_pipeline_persists_distinct_outcomes_and_keeps_results_for_model(
    monkeypatch,
) -> None:
    """A five-call turn keeps one event per ID, including identical-looking calls."""
    observed_requests: list[dict] = []
    tool_calls: list = [
        ("capabilities", "get_capabilities", {}),
        ("details", "get_tool_details", {"tool_name": "terminal_exec"}),
        ("terminal-error", "terminal_exec", {"command": "pwd", "cwd": "/tmp/project"}),
        ("terminal-ok", "terminal_exec", {"command": "pwd", "cwd": "/tmp/project"}),
        (
            "terminal-tests",
            "terminal_exec",
            {"command": "pytest -q", "cwd": "/tmp/project"},
        ),
    ]

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        observed_requests.append(kwargs)
        if len(observed_requests) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps(
                                            {"tool_name": name, "arguments": args}
                                        ),
                                    },
                                }
                                for call_id, name, args in tool_calls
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
                        "content": "All five checks completed.",
                    }
                }
            ]
        }

    executed: list[tuple[str, dict]] = []

    def execute(name: str, arguments: dict) -> dict:
        """Execute function."""
        effective_name = arguments["tool_name"]
        effective_args = arguments["arguments"]
        executed.append((effective_name, effective_args))
        if effective_args.get("command") == "pwd" and len(executed) == 3:
            # A nonempty error_code alone must classify this result as ERROR.
            return {"error_code": "command_failed", "stderr": "PRIVATE failure output"}
        return {"output": f"PRIVATE result {len(executed)}"}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="Check capabilities and run the project commands.",
        history=[
            {
                "role": "user",
                "content": "Check capabilities and run the project commands.",
            }
        ],
        mcp_tools=["invoke_tool"],
        tool_executor=execute,
    )

    assert result["status"] == "completed"
    assert executed == [(name, args) for _call_id, name, args in tool_calls]

    history = result["history"]
    groups: list = [
        item
        for item in history
        if item.get("role") == "system" and item.get("system_type") == "tool_usage"
    ]
    assert len(groups) == 1
    events = groups[0]["events"]
    assert [event["tool_call_id"] for event in events] == [
        item[0] for item in tool_calls
    ]
    assert [event["name"] for event in events] == [item[1] for item in tool_calls]
    assert [event["arguments"] for event in events] == [item[2] for item in tool_calls]
    assert [event["status"] for event in events] == [
        "SUCCESS",
        "SUCCESS",
        "ERROR",
        "SUCCESS",
        "SUCCESS",
    ]

    # These two calls have the same user-facing tool label and arguments, but
    # keep separate outcome events because their call IDs and results differ.
    assert events[2]["arguments"] == events[3]["arguments"]
    assert events[2]["tool_call_id"] != events[3]["tool_call_id"]
    assert events[2]["status"] != events[3]["status"]
    assert "PRIVATE" not in json.dumps(groups)

    tool_results: list = [item for item in history if item.get("role") == "tool"]
    assert [item["tool_call_id"] for item in tool_results] == [
        item[0] for item in tool_calls
    ]
    assert "PRIVATE failure output" in tool_results[2]["content"]

    # UI metadata is excluded from the next provider request while the five
    # assistant calls and their five model-visible tool results are retained.
    next_messages = observed_requests[1]["messages"]
    assert not any(item.get("system_type") == "tool_usage" for item in next_messages)
    assert [
        item["tool_call_id"] for item in next_messages if item.get("role") == "tool"
    ] == [item[0] for item in tool_calls]
    assert all(
        "PRIVATE" in item["content"]
        for item in next_messages
        if item.get("role") == "tool"
    )

def test_discovery_reconciles_only_explicit_git_blocker_before_next_request(
    monkeypatch,
) -> None:
    """Test discovery reconciles only explicit git blocker before next request function."""
    requests: list[dict] = []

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
                                    "id": "caps",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps(
                                            {
                                                "tool_name": "get_capabilities",
                                                "arguments": {},
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        if len(requests) == 2:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "revise-work",
                                    "type": "function",
                                    "function": {
                                        "name": "update_task_context",
                                        "arguments": json.dumps(
                                            {
                                                "content": {
                                                    "pending_work": [
                                                        "Use git_manage for Git operations"
                                                    ],
                                                }
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Ready."}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    run_agent_loop(
        prompt="Inspect available tools",
        history=[PRIOR_TASK_OUTCOME, {"role": "user", "content": "Inspect available tools"}],
        mcp_tools=["invoke_tool"],
        tool_executor=lambda *_: {"capabilities": ["git_management"]},
        task_context={
            "blockers": [
                "git_management unavailable",
                "git_manage unavailable",
                "directory listing unavailable",
            ],
            "pending_work": ["Use shell to commit changes"],
        },
    )

    first_followup_context = next(
        item["content"]
        for item in requests[1]["messages"]
        if item.get("role") in ("system", "user")
        and "Structured task context" in item.get("content", "")
    )
    discovered_context = json.loads(first_followup_context.split(": ", 1)[1])
    assert discovered_context["blockers"] == ["directory listing unavailable"]
    assert discovered_context["pending_work"] == ["Use shell to commit changes"]

    revised_context_message = next(
        item["content"]
        for item in requests[2]["messages"]
        if item.get("role") in ("system", "user")
        and "Structured task context" in item.get("content", "")
    )
    revised_context = json.loads(revised_context_message.split(": ", 1)[1])
    assert revised_context["blockers"] == ["directory listing unavailable"]
    assert revised_context["pending_work"] == ["Use git_manage for Git operations"]

def test_successful_invocation_clears_invocation_blocker_and_persists_revised_work(
    monkeypatch,
) -> None:
    """Test successful invocation clears invocation blocker and persists revised work function."""
    requests: list[dict] = []
    calls: list = [
        ("git_manage", {"operation": "status"}),
    ]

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
                                    "id": "git",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps(
                                            {"tool_name": name, "arguments": args}
                                        ),
                                    },
                                }
                                for name, args in calls
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Ready."}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    run_agent_loop(
        prompt="Check Git status",
        history=[{"role": "user", "content": "Check Git status"}],
        mcp_tools=["invoke_tool"],
        tool_executor=lambda *_: {"status": "clean"},
        task_context={
            "blockers": ["invoke_tool unavailable", "directory listing unavailable"],
            "pending_work": ["Use git_manage for Git operations"],
        },
    )

    task_context_message = next(
        item["content"]
        for item in requests[1]["messages"]
        if item.get("role") in ("system", "user")
        and "Structured task context" in item.get("content", "")
    )
    context = json.loads(task_context_message.split(": ", 1)[1])
    assert context["blockers"] == ["directory listing unavailable"]
    assert context["pending_work"] == ["Use git_manage for Git operations"]

def test_git_commit_file_change_clean_tree_and_test_outcomes_create_only_supported_facts(
    monkeypatch,
) -> None:
    """Test git commit file change clean tree and test outcomes create only supported facts function."""
    from agent_backend.app.agent.loop import (
        _maybe_auto_record_context,
        _verification_item_supported,
        evaluate_commit_cleanliness,
    )

    # 1. Clean tree verification from commit
    clean_commit_result: dict = {
        "exit_code": 0,
        "commit": "abc1234",
        "uncommitted_changes": {"staged": [], "unstaged": [], "untracked_files": []},
    }
    assert evaluate_commit_cleanliness(clean_commit_result) == "clean"
    evidence_clean: list = [
        ("git_manage", {"action": "commit"}, json.dumps(clean_commit_result))
    ]
    assert _verification_item_supported("Working tree is clean", evidence_clean) is True
    assert _verification_item_supported("Commit created", evidence_clean) is True

    # Dirty or incomplete commit cannot establish clean tree
    dirty_commit_result: dict = {
        "exit_code": 0,
        "commit": "abc1234",
        "uncommitted_changes": {
            "staged": ["modified.py"],
            "unstaged": [],
            "untracked_files": [],
        },
    }
    assert evaluate_commit_cleanliness(dirty_commit_result) == "dirty"
    evidence_dirty: list = [
        ("git_manage", {"action": "commit"}, json.dumps(dirty_commit_result))
    ]
    assert (
        _verification_item_supported("Working tree is clean", evidence_dirty) is False
    )

    # 2. Test outcome verification
    evidence_tests_pass: list = [("run_tests", {}, "3 passed in 0.12s")]
    assert _verification_item_supported("All tests passed", evidence_tests_pass) is True
    assert _verification_item_supported("Clean worktree", evidence_tests_pass) is False

    # 3. File change auto-recording on write/create/move tool
    ctx: dict = {"files_changed": ["existing.py"]}
    patch = _maybe_auto_record_context(
        "file_write",
        {"path": "new_feature.py", "status": "written"},
        ctx,
        failed=False,
    )
    assert patch is not None
    assert "new_feature.py" in patch["files_changed"]
    assert "existing.py" in patch["files_changed"]

    # Read tool does NOT create file change facts
    read_patch = _maybe_auto_record_context(
        "file_read",
        {"content": "file contents of other.py"},
        ctx,
        failed=False,
    )
    assert read_patch is None

def test_git_manage_commit_auto_populates_files_changed_without_manual_update(
    monkeypatch,
) -> None:
    """git_manage(action='commit') auto-populates files_changed in next model request.

    Regression: before the fix, files_changed stayed [] unless the model manually
    called update_task_context.  The evaluator (second model request) must see the
    committed file paths even when the model omits update_task_context.
    """
    requests: list[dict] = []

    commit_result: dict = {
        "exit_code": 0,
        "commit": "abc1234",
        "staged_diff_summary": {
            "files": ["prompts/prompts.md", "README.md"],
        },
    }

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        requests.append(kwargs)
        if len(requests) == 1:
            # First turn: model calls git_manage(action="commit") via invoke_tool
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "commit_1",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps(
                                            {
                                                "tool_name": "git_manage",
                                                "arguments": {
                                                    "action": "commit",
                                                    "message": "update prompts",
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
        # Second turn: model responds with plain text – no update_task_context
        return {"choices": [{"message": {"role": "assistant", "content": "Done."}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)

    # Use a non-simple commit request so the agent loop proceeds to the evaluator
    # (second model request). A bare "commit all" style turn is short-circuited by
    # the verified-commit fast path and never reaches the second request.
    result = run_agent_loop(
        prompt="Commit the changes and summarize the diff for the release notes",
        history=[
            {
                "role": "user",
                "content": "Commit the changes and summarize the diff for the release notes",
            }
        ],
        mcp_tools=["invoke_tool"],
        tool_executor=lambda name, args: commit_result,
        task_context={"files_changed": []},
    )

    assert result["status"] == "completed"
    assert len(requests) == 2, "Expected exactly two model requests"

    # The second request's structured context must contain the committed files
    # without the model having called update_task_context.
    ctx_msg = next(
        m["content"]
        for m in requests[1]["messages"]
        if m.get("role") in ("system", "user")
        and "Structured task context" in m.get("content", "")
    )
    ctx = json.loads(ctx_msg.split(": ", 1)[1])
    assert "prompts/prompts.md" in ctx["files_changed"], (
        f"Expected prompts/prompts.md in files_changed, got: {ctx['files_changed']}"
    )
    assert "README.md" in ctx["files_changed"], (
        f"Expected README.md in files_changed, got: {ctx['files_changed']}"
    )

def test_explicit_context_updates_override_or_extend_automatic_facts(
    monkeypatch,
) -> None:
    """Test explicit context updates override or extend automatic facts function."""
    requests: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        requests.append(kwargs)
        if len(requests) == 1:
            # First tool call writes a file (triggering auto_patch for files_changed)
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "write_1",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps(
                                            {
                                                "tool_name": "file_write",
                                                "arguments": {"path": "auto_file.py"},
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        if len(requests) == 2:
            # Second tool call explicitly updates task context to override/extend facts
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "update_ctx",
                                    "type": "function",
                                    "function": {
                                        "name": "update_task_context",
                                        "arguments": json.dumps(
                                            {
                                                "content": {
                                                    "files_changed": [
                                                        "explicit_override.py"
                                                    ],
                                                    "blockers": [
                                                        "Custom explicit blocker"
                                                    ],
                                                }
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)

    result = run_agent_loop(
        prompt="Write file and update context",
        history=[{"role": "user", "content": "Write file and update context"}],
        mcp_tools=["invoke_tool"],
        tool_executor=lambda name, args: {"path": "auto_file.py", "bytes_written": 42},
        task_context={"files_changed": ["initial.py"], "blockers": ["auto blocker"]},
    )

    assert result["status"] == "completed"
    # Turn 2 has the auto-recorded fact
    turn2_ctx_msg = next(
        m["content"]
        for m in requests[1]["messages"]
        if m.get("role") in ("system", "user")
        and "Structured task context" in m.get("content", "")
    )
    turn2_ctx = json.loads(turn2_ctx_msg.split(": ", 1)[1])
    assert "auto_file.py" in turn2_ctx["files_changed"]

    # Turn 3 has the explicit context update that overrode files_changed and blockers
    turn3_ctx_msg = next(
        m["content"]
        for m in requests[2]["messages"]
        if m.get("role") in ("system", "user")
        and "Structured task context" in m.get("content", "")
    )
    turn3_ctx = json.loads(turn3_ctx_msg.split(": ", 1)[1])
    assert turn3_ctx["files_changed"] == ["explicit_override.py"]
    assert turn3_ctx["blockers"] == ["Custom explicit blocker"]
