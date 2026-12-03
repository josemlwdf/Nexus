"""Tests for conversation history integrity and interaction-aware pruning."""

from __future__ import annotations

import json
from typing import Any
import pytest

from agent_backend.app.agent import context as agent_context
from agent_backend.app.agent import loop
from agent_backend.app.agent.loop import (
    ConversationIntegrityError,
    _interaction_aware_window,
    _partition_interaction_groups,
    _prune_duplicate_tool_calls,
    _prune_superseded_tool_attempts,
    _messages_within_context_limit,
    run_agent_loop,
    validate_conversation_history,
)


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _tool_turn(call_id: str, name: str, args: dict[str, Any], result_content: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [_tool_call(call_id, name, args)],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": result_content,
        },
    ]


class TestValidateConversationHistory:
    """Test invariants enforced by validate_conversation_history."""

    def test_valid_basic_conversation(self) -> None:
        messages = [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
        ]
        # Should not raise
        validate_conversation_history(messages)

    def test_valid_tool_conversation(self) -> None:
        messages = [
            {"role": "user", "content": "Read the file"},
            *_tool_turn("call_1", "read_file", {"path": "test.txt"}, "file contents"),
            {"role": "assistant", "content": "Done"},
        ]
        validate_conversation_history(messages)

    def test_orphaned_tool_message_raises_error(self) -> None:
        messages = [
            {"role": "user", "content": "Read file"},
            {"role": "tool", "tool_call_id": "orphan_call_99", "content": "contents"},
        ]
        with pytest.raises(ConversationIntegrityError, match="Orphaned tool response at index 1"):
            validate_conversation_history(messages)

    def test_duplicate_tool_response_raises_error(self) -> None:
        messages = [
            {"role": "user", "content": "Read file"},
            {"role": "assistant", "tool_calls": [_tool_call("c1", "test", {})]},
            {"role": "tool", "tool_call_id": "c1", "content": "res1"},
            {"role": "tool", "tool_call_id": "c1", "content": "res2"},
        ]
        with pytest.raises(ConversationIntegrityError, match="Duplicate tool response at index 3"):
            validate_conversation_history(messages)

    def test_missing_tool_call_id_raises_error(self) -> None:
        messages = [
            {"role": "user", "content": "Read file"},
            {"role": "assistant", "tool_calls": [_tool_call("c1", "test", {})]},
            {"role": "tool", "content": "res1"},
        ]
        with pytest.raises(ConversationIntegrityError, match="missing tool_call_id"):
            validate_conversation_history(messages)

    def test_unfulfilled_tool_calls_disallowed_by_default(self) -> None:
        messages = [
            {"role": "user", "content": "Run tool"},
            {"role": "assistant", "tool_calls": [_tool_call("c1", "test", {})]},
        ]
        with pytest.raises(ConversationIntegrityError, match="Assistant tool calls have missing results"):
            validate_conversation_history(messages, allow_pending=False)

    def test_pending_tool_calls_allowed_at_tail_when_flagged(self) -> None:
        messages = [
            {"role": "user", "content": "Run tool"},
            {"role": "assistant", "tool_calls": [_tool_call("c1", "test", {})]},
        ]
        # Should not raise when allow_pending is True and call is at tail
        validate_conversation_history(messages, allow_pending=True)

    def test_pending_tool_calls_not_at_tail_raises_error_even_when_allow_pending(self) -> None:
        messages = [
            {"role": "user", "content": "Run tool"},
            {"role": "assistant", "tool_calls": [_tool_call("c1", "test", {})]},
            {"role": "user", "content": "Nevermind, stop"},
        ]
        with pytest.raises(ConversationIntegrityError, match="follows unfulfilled tool calls"):
            validate_conversation_history(messages, allow_pending=True)

    def test_missing_user_objective_raises_error(self) -> None:
        messages = [
            {"role": "assistant", "content": "Hello there"},
        ]
        with pytest.raises(ConversationIntegrityError, match="Request contains no user objective"):
            validate_conversation_history(messages)

    def test_user_objective_satisfied_by_task_context_goal(self) -> None:
        messages = [
            {"role": "assistant", "content": "Continuing task"},
        ]
        task_context = {"goal": "Accomplish user objective"}
        # Should not raise because task_context goal is present
        validate_conversation_history(messages, task_context=task_context)

    def test_empty_user_message_and_empty_goal_raises_error(self) -> None:
        messages = [
            {"role": "user", "content": "   "},
            {"role": "assistant", "content": "Hello"},
        ]
        task_context = {"goal": "   "}
        with pytest.raises(ConversationIntegrityError, match="Request contains no user objective"):
            validate_conversation_history(messages, task_context=task_context)


class TestInteractionAwareWindow:
    """Test atomic interaction group partitioning and sliding window behavior."""

    def test_partition_interaction_groups_structure(self) -> None:
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "user", "content": "another prompt"},
            *_tool_turn("c1", "tool_a", {}, "out_a"),
            {"role": "assistant", "content": "Interim response"},
            {"role": "assistant", "tool_calls": [_tool_call("c2", "t2", {}), _tool_call("c3", "t3", {})]},
            {"role": "tool", "tool_call_id": "c2", "content": "out2"},
            {"role": "tool", "tool_call_id": "c3", "content": "out3"},
        ]
        groups = _partition_interaction_groups(messages)
        assert len(groups) == 4
        # Group 0: Consecutive user messages
        assert len(groups[0]) == 2
        assert groups[0][0]["content"] == "hello"
        assert groups[0][1]["content"] == "another prompt"
        # Group 1: Single tool call + result
        assert len(groups[1]) == 2
        assert groups[1][0]["tool_calls"][0]["id"] == "c1"
        assert groups[1][1]["tool_call_id"] == "c1"
        # Group 2: Assistant text turn
        assert len(groups[2]) == 1
        assert groups[2][0]["content"] == "Interim response"
        # Group 3: Multi-tool call + results
        assert len(groups[3]) == 3
        assert len(groups[3][0]["tool_calls"]) == 2
        assert groups[3][1]["tool_call_id"] == "c2"
        assert groups[3][2]["tool_call_id"] == "c3"

    def test_sliding_window_never_orphans_tool_results_with_consecutive_tool_calls(self) -> None:
        """Reproduce scenario with 5 consecutive tool calls where arbitrary slicing trimmed assistant call."""
        messages: list[dict[str, Any]] = [{"role": "user", "content": "Initial user goal"}]
        for i in range(1, 6):
            messages.extend(_tool_turn(f"call_{i}", f"tool_{i}", {"step": i}, f"result_{i}"))

        # Total messages = 1 (user) + 5 * 2 (tool turns) = 11 messages.
        # With target_recent=8:
        # A simple messages[-8:] would start at index 3 (messages[3]), which is a role: tool message!
        # _interaction_aware_window must select complete groups and never slice between assistant and tool.
        window = _interaction_aware_window(messages, checkpoint=0, target_recent=8)

        # Validate invariants on the resulting window
        validate_conversation_history(window)

        # Window must include the user objective
        assert window[0]["role"] == "user"
        assert window[0]["content"] == "Initial user goal"

        # Every tool message in window has its assistant message in window
        tool_call_ids = {
            call["id"]
            for m in window
            if m.get("role") == "assistant"
            for call in (m.get("tool_calls") or [])
        }
        tool_result_ids = {
            m["tool_call_id"]
            for m in window
            if m.get("role") == "tool"
        }
        assert tool_call_ids == tool_result_ids
        # Retains the recent tool calls (e.g., call_2 through call_5)
        assert "call_5" in tool_call_ids
        assert "call_4" in tool_call_ids
        assert "call_3" in tool_call_ids
        assert "call_2" in tool_call_ids

    def test_sliding_window_preserves_user_objective_from_prior_history(self) -> None:
        """When history exceeds window limit and checkpoint has advanced, user goal is still preserved."""
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Original task prompt"},
            {"role": "assistant", "content": "Understood, starting work."},
        ]
        for i in range(1, 8):
            messages.extend(_tool_turn(f"c_{i}", f"tool_{i}", {}, f"res_{i}"))

        # checkpoint=2 means messages[:2] were compacted into context
        task_context = {"goal": "Original task prompt"}
        window = _interaction_aware_window(
            messages,
            checkpoint=2,
            target_recent=8,
            task_context=task_context,
        )

        validate_conversation_history(window, task_context=task_context)
        # Verify the user prompt was retained from prior history
        assert window[0]["role"] == "user"
        assert window[0]["content"] == "Original task prompt"

    def test_multi_tool_calls_retained_atomically(self) -> None:
        """Parallel tool calls in one assistant message are kept together."""
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Run both tools"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    _tool_call("p1", "first", {}),
                    _tool_call("p2", "second", {}),
                    _tool_call("p3", "third", {}),
                ],
            },
            {"role": "tool", "tool_call_id": "p1", "content": "out1"},
            {"role": "tool", "tool_call_id": "p2", "content": "out2"},
            {"role": "tool", "tool_call_id": "p3", "content": "out3"},
            *_tool_turn("single", "after", {}, "out_after"),
        ]

        # target_recent=4: reversed accumulation gets 'single' turn (2 msgs), then parallel turn (4 msgs)
        window = _interaction_aware_window(messages, target_recent=4)
        validate_conversation_history(window)

        # All 3 parallel tool results and their declaring assistant message must be present
        result_ids = [m.get("tool_call_id") for m in window if m.get("role") == "tool"]
        assert "p1" in result_ids
        assert "p2" in result_ids
        assert "p3" in result_ids
        assert "single" in result_ids

    def test_window_keeps_user_and_assistant_reply_together(self) -> None:
        messages = [
            {"role": "user", "content": "Keep this objective"},
            {"role": "assistant", "content": "Here is the answer"},
            {"role": "user", "content": "A later question"},
            {"role": "assistant", "content": "Later answer"},
        ]
        window = _interaction_aware_window(messages, target_recent=1)
        assert window == messages[-2:]

    def test_context_limit_removes_complete_user_reply_groups(self, monkeypatch) -> None:
        messages = [
            {"role": "user", "content": "Old objective"},
            {"role": "assistant", "content": "Old reply"},
            {"role": "user", "content": "Current objective"},
            {"role": "assistant", "content": "Current reply"},
        ]
        tc = lambda **kwargs: len(kwargs["messages"])
        monkeypatch.setattr(loop, "token_counter", tc)
        monkeypatch.setattr(agent_context, "token_counter", tc)
        trimmed = _messages_within_context_limit(
            model="test", messages=messages, limit=2
        )
        assert trimmed == messages[-2:]


class TestToolAttemptPruning:
    def test_failed_call_stays_in_window_until_matching_success(self) -> None:
        from agent_backend.app.agent.loop import _interaction_aware_window

        messages = [
            {"role": "user", "content": "Fix the file"},
            {"role": "assistant", "tool_calls": [_tool_call("failed", "read_files", {"path": "x"})]},
            {"role": "tool", "tool_call_id": "failed", "content": '{"error_code":"not_found"}'},
            {"role": "assistant", "tool_calls": [_tool_call("other", "list_dir", {})]},
            {"role": "tool", "tool_call_id": "other", "content": "ok"},
        ]
        window = _interaction_aware_window(messages, target_recent=1)
        assert any(m.get("tool_call_id") == "failed" for m in window)
        assert any(m.get("role") == "assistant" and any(
            call.get("id") == "failed" for call in m.get("tool_calls", [])
        ) for m in window)

        messages.extend([
            {"role": "assistant", "tool_calls": [_tool_call("success", "read_files", {"path": "x"})]},
            {"role": "tool", "tool_call_id": "success", "content": "ok"},
        ])
        window = _interaction_aware_window(messages, target_recent=1)
        from agent_backend.app.agent.loop import _prune_superseded_tool_attempts
        window = _prune_superseded_tool_attempts(window)
        assert all(m.get("tool_call_id") != "failed" for m in window)

    def test_superseded_narrated_call_drops_message_and_result(self) -> None:
        messages = [
            {"role": "user", "content": "Retry this"},
            {"role": "assistant", "content": "Trying the first approach", "tool_calls": [_tool_call("old", "search", {"q": "x"})]},
            {"role": "tool", "tool_call_id": "old", "content": "error: failed"},
            {"role": "assistant", "content": "Trying the corrected approach", "tool_calls": [_tool_call("new", "search", {"q": "x"})]},
            {"role": "tool", "tool_call_id": "new", "content": "ok"},
        ]
        pruned = _prune_superseded_tool_attempts(messages)
        assert all(m.get("tool_call_id") != "old" for m in pruned)
        assert all("first approach" not in str(m.get("content")) for m in pruned)
        assert any(m.get("tool_call_id") == "new" for m in pruned)

    def test_duplicate_narrated_call_drops_message_and_result(self) -> None:
        messages = [
            {"role": "user", "content": "Do this"},
            {"role": "assistant", "content": "Earlier narration", "tool_calls": [_tool_call("old", "search", {"q": "x"})]},
            {"role": "tool", "tool_call_id": "old", "content": "old result"},
            {"role": "assistant", "content": "Current narration", "tool_calls": [_tool_call("new", "search", {"q": "x"})]},
            {"role": "tool", "tool_call_id": "new", "content": "new result"},
        ]
        pruned = _prune_duplicate_tool_calls(messages)
        assert all(m.get("tool_call_id") != "old" for m in pruned)
        assert all("Earlier narration" not in str(m.get("content")) for m in pruned)
        assert any(m.get("tool_call_id") == "new" for m in pruned)

    def test_mixed_tool_message_keeps_remaining_call_paired(self) -> None:
        messages = [
            {"role": "user", "content": "Search twice"},
            {"role": "assistant", "content": "Narration", "tool_calls": [
                _tool_call("old", "search", {"q": "x"}),
                _tool_call("keep", "lookup", {"id": 2}),
            ]},
            {"role": "tool", "tool_call_id": "old", "content": "error: failed"},
            {"role": "tool", "tool_call_id": "keep", "content": "kept result"},
            {"role": "assistant", "tool_calls": [_tool_call("new", "search", {"q": "x"})]},
            {"role": "tool", "tool_call_id": "new", "content": "ok"},
        ]
        pruned = _prune_superseded_tool_attempts(messages)
        retained = next(m for m in pruned if m.get("role") == "assistant" and m.get("tool_calls"))
        assert [call["id"] for call in retained["tool_calls"]] == ["keep"]
        assert any(m.get("tool_call_id") == "keep" for m in pruned)
        assert all(m.get("tool_call_id") != "old" for m in pruned)

    def test_pruned_request_snapshot_keeps_objective_without_dangling_history(self) -> None:
        messages = [
            {"role": "user", "content": "Find the current value"},
            {"role": "assistant", "content": "First attempt", "tool_calls": [_tool_call("old", "search", {"q": "value"})]},
            {"role": "tool", "tool_call_id": "old", "content": "error: failed"},
            {"role": "assistant", "content": "Retrying", "tool_calls": [_tool_call("new", "search", {"q": "value"})]},
            {"role": "tool", "tool_call_id": "new", "content": "found"},
            {"role": "assistant", "content": "The value is 42."},
        ]
        snapshot = _prune_duplicate_tool_calls(
            _prune_superseded_tool_attempts(
                _interaction_aware_window(messages, target_recent=8)
            )
        )
        validate_conversation_history(snapshot)
        assert any(m.get("role") == "user" and m.get("content") == "Find the current value" for m in snapshot)
        assert all("First attempt" not in str(m.get("content")) for m in snapshot)
        call_ids = {
            call["id"] for m in snapshot for call in (m.get("tool_calls") or [])
        }
        result_ids = {m["tool_call_id"] for m in snapshot if m.get("role") == "tool"}
        assert result_ids == call_ids == {"new"}


class TestEndToEndIntegrity:
    """Test run_agent_loop with multi-turn tool execution."""

    def test_run_agent_loop_records_valid_conversation_history(self, monkeypatch) -> None:
        """Verify that every LLM completion request during multi-turn tool execution is strictly valid."""
        recorded_requests: list[dict[str, Any]] = []

        turn_count = 0

        def fake_completion(**kwargs: Any) -> dict[str, Any]:
            nonlocal turn_count
            turn_count += 1
            if turn_count <= 4:
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    _tool_call(f"call_{turn_count}", "echo", {"msg": f"step {turn_count}"})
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
                            "content": f"Final answer after {turn_count - 1} steps",
                        }
                    }
                ]
            }

        def fake_recorder(payload: dict[str, Any]) -> str:
            recorded_requests.append(payload)
            return f"req_{len(recorded_requests)}"

        monkeypatch.setattr(loop, "completion", fake_completion)

        def mock_tool_call(name: str, args: dict[str, Any]) -> str:
            return f"Executed {name} with {args}"

        result = run_agent_loop(
            prompt="Perform multi-step task",
            history=[],
            llm_providers=[{"provider": "openai", "model": "gpt-test"}],
            tool_executor=mock_tool_call,
            model_request_recorder=fake_recorder,
        )

        assert result["status"] == "completed"
        assert "Final answer" in result["output"]
        assert len(recorded_requests) == 5

        # Every single request dispatched to the LLM must pass validate_conversation_history
        for req_idx, req in enumerate(recorded_requests):
            req_messages = req["messages"]
            # Validate integrity of every request snapshot
            validate_conversation_history(req_messages)
            # Ensure no orphaned tool results
            tool_call_ids = {
                call["id"]
                for m in req_messages
                if m.get("role") == "assistant"
                for call in (m.get("tool_calls") or [])
            }
            tool_result_ids = {
                m["tool_call_id"]
                for m in req_messages
                if m.get("role") == "tool"
            }
            assert tool_result_ids.issubset(tool_call_ids), f"Request {req_idx} had orphaned tool results!"

    def test_huge_tool_result_is_bounded_at_ingestion_and_recoverable_from_scratchpad(self, monkeypatch, tmp_path) -> None:
        observed_requests: list[dict[str, Any]] = []
        turn = 0

        huge_content = "BIG_DATA_" + ("Z" * 30000) + "_END_DATA"

        def fake_completion(**kwargs):
            nonlocal turn
            turn += 1
            observed_requests.append(kwargs)
            if turn == 1:
                # First turn: call a tool that returns huge content
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    _tool_call("huge_call_1", "mcp_nexus_native_fetch_huge", {})
                                ],
                            }
                        }
                    ]
                }
            if turn == 2:
                # Second turn: call a small tool so huge result moves to history
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    _tool_call("small_call_2", "mcp_nexus_native_fetch_small", {})
                                ],
                            }
                        }
                    ]
                }
            return {"choices": [{"message": {"role": "assistant", "content": "Done with huge data"}}]}

        monkeypatch.setattr(loop, "completion", fake_completion)

        result = run_agent_loop(
            prompt="Fetch huge data and analyze",
            history=[],
            mcp_tools=["fetch_huge", "fetch_small"],
            tool_executor=lambda name, args: huge_content if name == "fetch_huge" else "small_result",
            tool_result_preview_chars=2000,
            session_context={"session_workspace": str(tmp_path)},
        )

        assert result["status"] == "completed"
        # 1. Bounded ingestion: the tool message persisted in history never carries
        # the full 30 KB payload; it is truncated at ingestion with a scratchpad ref.
        tool_messages = [m for m in result["history"] if m.get("role") == "tool"]
        huge_msgs = [m for m in tool_messages if m.get("tool_call_id") == "huge_call_1"]
        assert len(huge_msgs) == 1
        bounded_content = huge_msgs[0]["content"]
        assert len(bounded_content) < 10000
        assert "tool output truncated at ingestion" in bounded_content
        assert huge_content not in bounded_content

        # 2. The full output is recoverable from the scratchpad file.
        scratchpad = tmp_path / "scratchpads" / "huge_call_1.txt"
        assert scratchpad.exists()
        assert scratchpad.read_text(encoding="utf-8") == huge_content
        assert f"scratchpads/huge_call_1.txt" in bounded_content

        # 2. Provider messages mirror the already-bounded persisted content
        # (ingestion bounds once; provider serialization never re-truncates).
        assert len(observed_requests) == 3
        provider_tool_msgs = [m for m in observed_requests[2]["messages"] if m.get("role") == "tool"]
        old_huge_msgs = [m for m in provider_tool_msgs if m.get("tool_call_id") == "huge_call_1"]
        assert len(old_huge_msgs) == 1
        assert old_huge_msgs[0]["content"] == bounded_content
        assert len(old_huge_msgs[0]["content"]) <= 8 * 1024 + 200
        assert "tool output truncated at ingestion" in old_huge_msgs[0]["content"]

    def test_main_agent_requests_remain_below_configured_token_budget(self, monkeypatch) -> None:
        observed_requests = []
        turn = 0

        def fake_completion(**kwargs):
            nonlocal turn
            turn += 1
            observed_requests.append(kwargs)
            if turn < 3:
                return {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "tool_calls": [_tool_call(f"call_{turn}", "invoke_tool", {"tool_name": "echo", "arguments": {"idx": turn}})],
                        }
                    }]
                }
            return {"choices": [{"message": {"role": "assistant", "content": "Finished"}}]}

        monkeypatch.setattr(loop, "completion", fake_completion)

        # Budget must be larger than the base system-prompt cost (~3k tokens).
        # We use 5000 to give room for a few turns while still verifying capping.
        result = run_agent_loop(
            prompt="Stay below token budget across multiple turns",
            history=[],
            llm_providers=[{"provider": "openai", "model": "gpt-budget-test", "context_window_tokens": 5000}],
            context_budget_tokens=5000,
            tool_executor=lambda name, args: "Short tool output",
        )

        assert result["status"] == "completed"
        for req in observed_requests:
            messages = req["messages"]
            from agent_backend.app.agent.context import estimate_tokens
            tokens = estimate_tokens(messages, model="gpt-budget-test", tools=req.get("tools"))
            assert tokens <= 5000

    def test_latest_user_objective_and_tool_call_result_pairing_survive_trimming(self) -> None:
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Initial prompt from user"},
            {"role": "assistant", "content": "Understood, starting work."},
        ]
        for i in range(1, 10):
            messages.extend(_tool_turn(f"c_{i}", f"tool_{i}", {"step": i}, f"result_{i}"))

        # Under heavy trimming (target_recent=3)
        window = _interaction_aware_window(messages, target_recent=3)
        validate_conversation_history(window, allow_pending=True)

        # Must retain the user message
        assert any(m.get("role") == "user" for m in window)
        user_msgs = [m for m in window if m.get("role") == "user"]
        assert user_msgs[0]["content"] == "Initial prompt from user"

        # Tool calls and results in window must remain paired
        tool_call_ids = {
            call["id"]
            for m in window
            if m.get("role") == "assistant"
            for call in (m.get("tool_calls") or [])
        }
        tool_result_ids = {
            m["tool_call_id"]
            for m in window
            if m.get("role") == "tool"
        }
        assert tool_call_ids == tool_result_ids

    def test_existing_tool_history_integrity_tests_continue_to_reject_orphaned_or_duplicated_tool_results(self) -> None:
        # Orphaned tool result
        orphaned = [
            {"role": "user", "content": "Do task"},
            {"role": "tool", "tool_call_id": "nonexistent_call", "content": "orphan"},
        ]
        with pytest.raises(ConversationIntegrityError, match="Orphaned tool response"):
            validate_conversation_history(orphaned)

        # Duplicate tool result
        duplicated = [
            {"role": "user", "content": "Do task"},
            {"role": "assistant", "tool_calls": [_tool_call("dup_call", "action", {})]},
            {"role": "tool", "tool_call_id": "dup_call", "content": "first result"},
            {"role": "tool", "tool_call_id": "dup_call", "content": "second result"},
        ]
        with pytest.raises(ConversationIntegrityError, match="Duplicate tool response"):
            validate_conversation_history(duplicated)

