"""Tests for conversation history integrity and interaction-aware pruning."""

from __future__ import annotations

import json
from typing import Any
import pytest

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
        monkeypatch.setattr(loop, "token_counter", lambda **kwargs: len(kwargs["messages"]))
        trimmed = _messages_within_context_limit(
            model="test", messages=messages, limit=2
        )
        assert trimmed == messages[-2:]


class TestToolAttemptPruning:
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
