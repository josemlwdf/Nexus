"""Unit tests for context window auto-adjustment functions.

Covers:
- get_model_max_context (model capacity lookup)
- auto_adjust_context_window (config persistence & validation)
- summarize_interaction_groups (conversation summarization)
- select_middle_groups_for_removal (middle-out pruning selection)
- inject_summary_message (summary injection into message history)
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pytest

from agent_backend.app.agent.context_recovery import (
    inject_summary_message,
    select_middle_groups_for_removal,
    summarize_interaction_groups,
)
from agent_backend.app.llm import (
    auto_adjust_context_window,
    get_model_max_context,
)


# =====================================================================
# 1. Tests for get_model_max_context
# =====================================================================
class TestContextLimitIsConfigOwned:
    """Context limits come ONLY from config.json; the runtime never guesses."""

    def test_get_model_max_context_never_invents_a_limit(self) -> None:
        # Deprecated table lookup always returns None so a configured limit is
        # never silently raised above what the user set.
        for model in ("gpt-4o", "claude-3-opus", "gemini-1.5-pro", "unknown"):
            assert get_model_max_context(model) is None


class TestAutoAdjustContextWindow:
    """Unit tests for auto_adjust_context_window."""

    @pytest.fixture
    def sample_config_path(self, tmp_path: Path) -> Path:
        """Create a temporary config.json with a sample LLM entry."""
        config_file = tmp_path / "config.json"
        content = {
            "llm": [
                {
                    "id": "gpt-4o",
                    "model": "gpt-4o",
                    "provider": "openai",
                    "context_window_tokens": 16000,
                },
                {
                    "id": "custom-claude",
                    "model": "claude-3-5-sonnet",
                    "provider": "anthropic",
                    "context_window_tokens": 32000,
                },
            ]
        }
        config_file.write_text(json.dumps(content, indent=2), encoding="utf-8")
        return config_file

    def test_successfully_updates_config_with_new_limit(
        self, sample_config_path: Path
    ) -> None:
        """Verify context_window_tokens is updated in config.json and persisted."""
        result = auto_adjust_context_window(
            str(sample_config_path),
            model_id="gpt-4o",
            new_limit=64000,
        )
        assert result is True

        # Verify persisted JSON
        saved = json.loads(sample_config_path.read_text(encoding="utf-8"))
        entry = next(e for e in saved["llm"] if e["id"] == "gpt-4o")
        assert entry["context_window_tokens"] == 64000

        # Verify other models remain untouched
        other = next(e for e in saved["llm"] if e["id"] == "custom-claude")
        assert other["context_window_tokens"] == 32000

    def test_updates_by_model_name_if_id_differs(
        self, sample_config_path: Path
    ) -> None:
        """Verify lookup matches on 'model' attribute as well as 'id'."""
        result = auto_adjust_context_window(
            str(sample_config_path),
            model_id="claude-3-5-sonnet",
            new_limit=100000,
        )
        assert result is True

        saved = json.loads(sample_config_path.read_text(encoding="utf-8"))
        entry = next(e for e in saved["llm"] if e["id"] == "custom-claude")
        assert entry["context_window_tokens"] == 100000

    def test_raises_to_requested_value_without_external_model_cap(
        self, sample_config_path: Path
    ) -> None:
        """Config is the single source of truth: a larger requested limit is
        honored rather than capped by a guessed model table value."""
        assert auto_adjust_context_window(
            str(sample_config_path), model_id="gpt-4o", new_limit=200000
        ) is True
        saved = json.loads(sample_config_path.read_text(encoding="utf-8"))
        entry = next(e for e in saved["llm"] if e["id"] == "gpt-4o")
        assert entry["context_window_tokens"] == 200000

    def test_validates_new_limit_greater_than_current_limit(
        self, sample_config_path: Path
    ) -> None:
        """Verify update is rejected if new_limit <= current limit."""
        # Initial is 16000
        # Equal to current limit -> rejected
        assert (
            auto_adjust_context_window(
                str(sample_config_path),
                model_id="gpt-4o",
                new_limit=16000,
            )
            is False
        )

        # Less than current limit -> rejected
        assert (
            auto_adjust_context_window(
                str(sample_config_path),
                model_id="gpt-4o",
                new_limit=10000,
            )
            is False
        )

        # Zero or negative -> rejected
        assert (
            auto_adjust_context_window(
                str(sample_config_path),
                model_id="gpt-4o",
                new_limit=0,
            )
            is False
        )
        assert (
            auto_adjust_context_window(
                str(sample_config_path),
                model_id="gpt-4o",
                new_limit=-5000,
            )
            is False
        )

    def test_handles_missing_config_file_gracefully(self, tmp_path: Path) -> None:
        """Verify returns False when config file does not exist."""
        nonexistent = tmp_path / "does_not_exist.json"
        assert (
            auto_adjust_context_window(
                str(nonexistent),
                model_id="gpt-4o",
                new_limit=32000,
            )
            is False
        )
        assert auto_adjust_context_window("", model_id="gpt-4o", new_limit=32000) is False

    def test_handles_missing_model_entry_gracefully(
        self, sample_config_path: Path
    ) -> None:
        """Verify returns False when model_id does not exist in config.json."""
        assert (
            auto_adjust_context_window(
                str(sample_config_path),
                model_id="non-existent-model",
                new_limit=32000,
            )
            is False
        )
        assert (
            auto_adjust_context_window(
                str(sample_config_path),
                model_id="",
                new_limit=32000,
            )
            is False
        )

    def test_handles_corrupt_json_gracefully(self, tmp_path: Path) -> None:
        """Verify returns False when config file contains invalid JSON."""
        corrupt_file = tmp_path / "corrupt_config.json"
        corrupt_file.write_text("{invalid json here", encoding="utf-8")
        assert (
            auto_adjust_context_window(
                str(corrupt_file),
                model_id="gpt-4o",
                new_limit=32000,
            )
            is False
        )

    def test_handles_missing_llm_section_gracefully(self, tmp_path: Path) -> None:
        """Verify returns False when config JSON has no valid 'llm' list."""
        invalid_structure = tmp_path / "no_llm.json"
        invalid_structure.write_text(json.dumps({"other_key": 123}), encoding="utf-8")
        assert (
            auto_adjust_context_window(
                str(invalid_structure),
                model_id="gpt-4o",
                new_limit=32000,
            )
            is False
        )

    def test_thread_safe_concurrent_calls(self, sample_config_path: Path) -> None:
        """Verify concurrent calls do not corrupt config and maintain JSON integrity."""
        # Run 20 concurrent update requests with progressively increasing limits
        limits = [20000 + i * 2000 for i in range(20)]

        def worker(limit: int) -> bool:
            return auto_adjust_context_window(
                str(sample_config_path),
                model_id="gpt-4o",
                new_limit=limit,
            )

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(worker, lim) for lim in limits]
            results = [f.result() for f in as_completed(futures)]

        # At least one update must succeed
        assert any(results)

        # Config must still be valid JSON and readable
        saved = json.loads(sample_config_path.read_text(encoding="utf-8"))
        entry = next(e for e in saved["llm"] if e["id"] == "gpt-4o")
        # Final value must be within the expected range
        assert 20000 <= entry["context_window_tokens"] <= 128000


# =====================================================================
# 3. Tests for summarize_interaction_groups
# =====================================================================
class TestSummarizeInteractionGroups:
    """Unit tests for summarize_interaction_groups."""

    def test_generates_summary_with_token_count_smaller_than_original(self) -> None:
        """Verify summarized text length is significantly smaller than lengthy raw groups."""
        # Create verbose interaction group
        long_user_query = "Please analyze this large codebase: " + ("word " * 500)
        long_assistant_reply = "I have reviewed your request carefully: " + ("decision " * 500)
        long_tool_result = "File contents: " + ("line of data from tool " * 200)

        groups = [
            [
                {"role": "user", "content": long_user_query},
                {
                    "role": "assistant",
                    "content": long_assistant_reply,
                    "tool_calls": [
                        {
                            "id": "tc1",
                            "type": "function",
                            "function": {"name": "read_large_file", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "content": long_tool_result, "tool_call_id": "tc1"},
            ]
        ]

        summary = summarize_interaction_groups(groups)

        assert isinstance(summary, str)
        assert len(summary) > 0
        total_original_chars = len(long_user_query) + len(long_assistant_reply) + len(long_tool_result)
        # Summary should be substantially shorter (capped around 800 chars per group)
        assert len(summary) < total_original_chars // 2
        assert len(summary) <= 800

    def test_extracts_key_information(self) -> None:
        """Verify summary extracts user prompt, assistant key decision, tool call name, and errors."""
        groups = [
            [
                {"role": "user", "content": "Fetch the database records and calculate metrics."},
                {
                    "role": "assistant",
                    "content": "Executing query to get database records.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "execute_query", "arguments": '{"q": "SELECT 1"}'},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "content": "Database query error: connection timeout occurred",
                    "tool_call_id": "call_1",
                },
            ]
        ]

        summary = summarize_interaction_groups(groups)

        # Check turn heading
        assert "Interaction Summary (Turn 1)" in summary
        # Check user intent extracted
        assert "Fetch the database records" in summary
        # Check assistant decision extracted
        assert "Executing query" in summary
        # Check tool called extracted
        assert "called execute_query" in summary
        # Check error captured
        assert "error" in summary.lower()

    def test_handles_empty_groups_gracefully(self) -> None:
        """Verify empty groups return empty string without raising exceptions."""
        assert summarize_interaction_groups([]) == ""
        assert summarize_interaction_groups([[]]) == ""
        assert summarize_interaction_groups([[], []]) == ""

    def test_handles_groups_with_only_system_messages(self) -> None:
        """Verify groups containing only system messages are handled gracefully."""
        groups = [
            [
                {"role": "system", "content": "You are a helpful coding assistant with access to tools."}
            ]
        ]
        summary = summarize_interaction_groups(groups)
        assert isinstance(summary, str)
        assert "Interaction Summary (Turn 1)" in summary
        assert "system info: You are a helpful coding assistant" in summary

    def test_handles_multimodal_content_blocks(self) -> None:
        """Verify content structured as a list of text blocks is parsed correctly."""
        groups = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Analyze the log snippet."},
                        {"type": "text", "text": "Look for 500 errors."},
                    ],
                }
            ]
        ]
        summary = summarize_interaction_groups(groups)
        assert "Analyze the log snippet" in summary
        assert "Look for 500 errors" in summary


# =====================================================================
# 4. Tests for select_middle_groups_for_removal
# =====================================================================
class TestSelectMiddleGroupsForRemoval:
    """Unit tests for select_middle_groups_for_removal."""

    def test_preserves_first_two_and_last_three_groups_by_default(self) -> None:
        """Verify default preservation preserves first 2 groups and last 3 groups."""
        # Total 5 groups: preserve_start(2) + preserve_end(3) = 5.
        # No middle groups available for removal.
        five_groups: list[Any] = [["g0"], ["g1"], ["g2"], ["g3"], ["g4"]]
        assert select_middle_groups_for_removal(five_groups, tokens_to_remove=100) == []

        # Total 6 groups: middle group is index 2 (between [0,1] and [3,4,5])
        six_groups: list[Any] = [["g0"], ["g1"], ["g2"], ["g3"], ["g4"], ["g5"]]
        removed = select_middle_groups_for_removal(six_groups, tokens_to_remove=10)
        assert removed == [2]

    def test_selects_middle_groups_from_oldest_to_newest(self) -> None:
        """Verify selection starts from index preserve_start and proceeds forward."""
        # 8 groups: indices 0, 1 preserved at start; 5, 6, 7 preserved at end.
        # Removable middle candidate indices: 2, 3, 4.
        eight_groups = [["g" + str(i)] for i in range(8)]
        group_tokens = [100] * 8

        # Need 150 tokens: should pick index 2 (100) and index 3 (100) -> total 200 >= 150
        removed = select_middle_groups_for_removal(
            eight_groups,
            tokens_to_remove=150,
            group_tokens=group_tokens,
        )
        assert removed == [2, 3]

    def test_returns_correct_indices_for_removal_until_budget_satisfied(self) -> None:
        """Verify selection stops as soon as tokens_to_remove is satisfied."""
        groups = [["g" + str(i)] for i in range(9)]
        # preserve_start=2, preserve_end=3 -> candidate indices: 2, 3, 4, 5
        group_tokens = [50, 50, 100, 200, 300, 400, 50, 50, 50]

        # Need 250 tokens:
        # idx 2: 100 tokens (accum = 100 < 250)
        # idx 3: 200 tokens (accum = 300 >= 250) -> stop
        removed = select_middle_groups_for_removal(
            groups,
            tokens_to_remove=250,
            group_tokens=group_tokens,
        )
        assert removed == [2, 3]

    def test_edge_case_only_protected_groups_remain(self) -> None:
        """Verify returns empty list when total groups <= preserve_start + preserve_end."""
        for count in [0, 1, 2, 3, 4, 5]:
            groups = [["g" + str(i)] for i in range(count)]
            assert select_middle_groups_for_removal(groups, tokens_to_remove=500) == []

    def test_edge_case_tokens_to_remove_zero_or_negative(self) -> None:
        """Verify returns empty list when tokens_to_remove <= 0."""
        groups = [["g" + str(i)] for i in range(10)]
        assert select_middle_groups_for_removal(groups, tokens_to_remove=0) == []
        assert select_middle_groups_for_removal(groups, tokens_to_remove=-100) == []

    def test_custom_preserve_start_and_end(self) -> None:
        """Verify custom preserve_start and preserve_end values are respected."""
        # 6 groups, preserve_start=1, preserve_end=4 (preserves last 4)
        groups = [["g" + str(i)] for i in range(6)]
        # Removable is index 1 only (start_idx=1, end_idx=2)
        removed = select_middle_groups_for_removal(
            groups,
            tokens_to_remove=10,
            preserve_start=1,
            preserve_end=4,
        )
        assert removed == [1]


# =====================================================================
# 5. Tests for inject_summary_message
# =====================================================================
class TestInjectSummaryMessage:
    """Unit tests for inject_summary_message."""

    def test_inserts_synthetic_system_message_at_correct_position(self) -> None:
        """Verify summary message is inserted at insertion_index with role='system'."""
        messages = [
            {"role": "system", "content": "System prompt."},
            {"role": "user", "content": "Question 1."},
            {"role": "assistant", "content": "Answer 1."},
        ]
        summary = "User asked for info and assistant provided it."

        result = inject_summary_message(messages, summary, insertion_index=1)

        assert len(result) == 4
        # Original system message still at index 0
        assert result[0] == messages[0]
        # Summary message inserted at index 1
        assert result[1]["role"] == "system"
        assert "[Context Recovery Summary of Previous Turns]" in result[1]["content"]
        assert summary in result[1]["content"]
        # Subsequent messages shifted
        assert result[2] == messages[1]
        assert result[3] == messages[2]

    def test_preserves_message_order_around_insertion(self) -> None:
        """Verify message order before and after insertion point is strictly preserved."""
        messages = [
            {"role": "user", "content": f"msg_{i}"} for i in range(5)
        ]
        result = inject_summary_message(messages, "Summary text", insertion_index=2)

        assert len(result) == 6
        assert result[0]["content"] == "msg_0"
        assert result[1]["content"] == "msg_1"
        assert result[2]["role"] == "system"
        assert result[3]["content"] == "msg_2"
        assert result[4]["content"] == "msg_3"
        assert result[5]["content"] == "msg_4"

    def test_handles_insertion_at_start(self) -> None:
        """Verify insertion at index 0 places summary at the very beginning."""
        messages = [{"role": "user", "content": "First message"}]
        result = inject_summary_message(messages, "Summary", insertion_index=0)

        assert len(result) == 2
        assert result[0]["role"] == "system"
        assert result[1]["content"] == "First message"

    def test_handles_insertion_at_end(self) -> None:
        """Verify insertion at index >= len appends the summary message to the end."""
        messages = [{"role": "user", "content": "First message"}]
        result = inject_summary_message(messages, "Summary", insertion_index=99)

        assert len(result) == 2
        assert result[0]["content"] == "First message"
        assert result[1]["role"] == "system"

    def test_handles_negative_insertion_index(self) -> None:
        """Verify negative insertion index is clamped to 0 (inserted at start)."""
        messages = [{"role": "user", "content": "First message"}]
        result = inject_summary_message(messages, "Summary", insertion_index=-5)

        assert len(result) == 2
        assert result[0]["role"] == "system"
        assert result[1]["content"] == "First message"

    def test_handles_empty_summary_gracefully(self) -> None:
        """Verify empty summary returns messages unchanged without inserting anything."""
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        result = inject_summary_message(messages, "", insertion_index=1)
        assert result == messages
        assert len(result) == 2
