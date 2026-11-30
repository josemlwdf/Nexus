"""Preservation property tests for context window auto-adjustment.

IMPORTANT: Follow observation-first methodology.

These tests observe behavior on UNFIXED code for non-buggy inputs (cases where
existing pruning succeeds) and verify that the FIXED code preserves this
behavior exactly.

Property 2: Preservation - Existing Pruning Behavior

For all message histories fitting within limit after group pruning, output must
equal original pruning logic output.

EXPECTED OUTCOME on both UNFIXED and FIXED code: Tests PASS
This confirms baseline behavior to preserve and validates no regressions.
"""

import copy
import pytest
from agent_backend.app.agent.loop import _messages_within_context_limit


def _create_message(role: str, content: str, estimated_tokens: int) -> dict:
    """Create a message with content sized to approximate the token count.
    
    Creates varied content that tokenizes more realistically than repeated characters.
    Uses a mix of words, punctuation, and structure to approximate natural text tokenization.
    """
    # Generate varied content that tokenizes closer to 1 token per 4 chars
    # Use realistic text patterns instead of repeated 'x'
    words = [
        "implement", "function", "system", "process", "data", "request", "response",
        "configuration", "parameter", "variable", "execute", "validate", "transform",
        "analyze", "optimize", "integrate", "deployment", "monitoring", "testing",
        "documentation", "interface", "component", "service", "endpoint", "authentication",
        "authorization", "encryption", "performance", "scalability", "reliability",
        "maintainability", "extensibility", "compatibility", "interoperability",
        "requirements", "specifications", "architecture", "infrastructure", "database",
        "repository", "framework", "library", "module", "package", "dependency",
        "refactoring", "debugging", "profiling", "benchmarking", "continuous",
        "integration", "delivery", "orchestration", "containerization", "virtualization"
    ]
    
    # Build content by repeating varied words
    # Aim for approximately 1.3 tokens per word (average for English)
    target_words = int(estimated_tokens / 1.3)
    generated_words = []
    
    for i in range(target_words):
        generated_words.append(words[i % len(words)])
        if (i + 1) % 10 == 0:
            generated_words.append(".")  # Add punctuation
    
    generated_content = " ".join(generated_words)
    return {"role": role, "content": content + " " + generated_content}


def _create_system_message(tokens: int) -> dict:
    """Create a system message with approximately the specified token count."""
    return _create_message("system", "System prompt: ", tokens)


def _create_user_message(tokens: int) -> dict:
    """Create a user message with approximately the specified token count."""
    return _create_message("user", "User request: ", tokens)


def _create_assistant_message(tokens: int) -> dict:
    """Create an assistant message with approximately the specified token count."""
    return _create_message("assistant", "Assistant response: ", tokens)


def _create_tool_result_message(tool_call_id: str, tokens: int) -> dict:
    """Create a tool result message with approximately the specified token count."""
    msg = _create_message("tool", f"Tool result for {tool_call_id}: ", tokens)
    msg["tool_call_id"] = tool_call_id
    return msg


def _create_assistant_with_tool_call(tool_call_id: str, tokens: int = 100) -> dict:
    """Create an assistant message with a tool call."""
    # Tool calls add structure, so less content needed
    words = ["Calling", "tool", "to", "process", "the", "request", "and", "gather", "information"]
    content_words = words * (tokens // len(words) + 1)
    content = " ".join(content_words[:tokens // 2])  # Rough approximation
    
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": tool_call_id,
                "type": "function",
                "function": {"name": "example_tool", "arguments": "{}"},
            }
        ],
    }


def _estimate_tokens_simple(messages: list[dict], model: str = "gpt-4o") -> int:
    """Simple token estimation for testing purposes."""
    from agent_backend.app.agent.context import estimate_tokens
    return estimate_tokens(messages, model=model, tools=None)


class TestPreservationNormalPruning:
    """Test that normal pruning behavior is preserved when messages exceed limit.
    
    These tests create scenarios where messages exceed the limit but can be successfully
    pruned by removing complete interaction groups. The behavior must remain identical
    between original and fixed code.
    """

    def test_normal_pruning_at_80_percent(self):
        """Normal pruning: Messages at 80% of limit → groups removed, fit achieved.
        
        Create a conversation with multiple complete interaction groups where the
        total tokens are ~80% over the limit. Verify that groups are removed and
        the result fits within the limit.
        
        Expected: Pruning removes oldest groups, preserves system messages and
        final interaction, returns message list that fits within limit.
        """
        limit = 10000
        
        # Create conversation with ~18K tokens (180% of limit = 80% over)
        # This requires removing some groups but not all
        messages = [
            _create_system_message(2000),  # Protected: system message
            # Group 1: Removable (complete)
            _create_user_message(1000),
            _create_assistant_message(1000),
            # Group 2: Removable (complete)
            _create_user_message(1000),
            _create_assistant_with_tool_call("call_1", 100),
            _create_tool_result_message("call_1", 2000),
            _create_assistant_message(1000),
            # Group 3: Removable (complete)
            _create_user_message(1000),
            _create_assistant_message(1000),
            # Group 4: Protected (last/final interaction)
            _create_user_message(2000),
            _create_assistant_message(2000),
        ]
        
        # Verify total exceeds limit before pruning
        total_tokens = _estimate_tokens_simple(messages)
        assert total_tokens > limit, f"Test setup: messages should exceed limit (got {total_tokens}, limit {limit})"
        
        # Apply pruning
        result = _messages_within_context_limit(
            model="gpt-4o",
            messages=messages,
            limit=limit,
        )
        
        # Verify result fits within limit
        result_tokens = _estimate_tokens_simple(result)
        assert result_tokens <= limit, f"Result must fit within limit: {result_tokens} tokens vs {limit} limit"
        
        # Verify system message preserved
        assert any(msg.get("role") == "system" for msg in result), "System message must be preserved"
        
        # Verify final interaction preserved (last user and assistant messages)
        assert result[-1].get("role") == "assistant", "Final assistant message must be preserved"
        assert any(
            msg.get("role") == "user" and msg.get("content", "").startswith("User request: ")
            for msg in result[-3:]  # Check last few messages
        ), "Final user message must be preserved"
        
        # Verify some groups were removed
        assert len(result) < len(messages), "Some messages must have been removed"

    def test_normal_pruning_multiple_groups_removed(self):
        """Test pruning when multiple groups need to be removed.
        
        Create a conversation with many groups where several must be removed
        to fit within the limit.
        """
        limit = 15000
        
        messages = [
            _create_system_message(3000),  # Protected
            # Group 1: Removable
            _create_user_message(2000),
            _create_assistant_message(2000),
            # Group 2: Removable
            _create_user_message(2000),
            _create_assistant_message(2000),
            # Group 3: Removable
            _create_user_message(2000),
            _create_assistant_message(2000),
            # Group 4: Removable
            _create_user_message(2000),
            _create_assistant_message(2000),
            # Group 5: Protected (last)
            _create_user_message(3000),
            _create_assistant_message(3000),
        ]
        
        result = _messages_within_context_limit(
            model="gpt-4o",
            messages=messages,
            limit=limit,
        )
        
        # Verify result fits
        result_tokens = _estimate_tokens_simple(result)
        assert result_tokens <= limit, f"Result must fit: {result_tokens} vs {limit}"
        
        # Verify protected messages present
        assert any(msg.get("role") == "system" for msg in result), "System preserved"
        assert len([msg for msg in result if msg.get("role") == "user"]) >= 1, "At least final user preserved"
        
        # Verify pruning occurred
        assert len(result) < len(messages), "Messages were pruned"


class TestPreservationNoPruning:
    """Test that messages are returned unchanged when already within limit.
    
    Property: For all message histories under limit without pruning, messages
    returned unchanged.
    """

    def test_no_pruning_at_50_percent(self):
        """No pruning needed: Messages at 50% of limit → returned unchanged.
        
        Create a conversation that's well under the limit. Verify that the
        returned messages are identical to the input.
        """
        limit = 20000
        
        # Create conversation with ~10K tokens (50% of limit)
        messages = [
            _create_system_message(2000),
            _create_user_message(2000),
            _create_assistant_message(2000),
            _create_user_message(2000),
            _create_assistant_message(2000),
        ]
        
        # Verify under limit
        total_tokens = _estimate_tokens_simple(messages)
        assert total_tokens < limit, f"Test setup: messages should be under limit (got {total_tokens}, limit {limit})"
        
        # Make a deep copy for comparison
        messages_copy = copy.deepcopy(messages)
        
        # Apply pruning (should be a no-op)
        result = _messages_within_context_limit(
            model="gpt-4o",
            messages=messages,
            limit=limit,
        )
        
        # Verify result is unchanged
        assert len(result) == len(messages_copy), "Length must be unchanged"
        
        # Verify content is identical
        for i, (original, returned) in enumerate(zip(messages_copy, result)):
            assert original.get("role") == returned.get("role"), f"Message {i} role must match"
            assert original.get("content") == returned.get("content"), f"Message {i} content must match"

    def test_no_pruning_minimal_conversation(self):
        """Test minimal conversation well under limit stays unchanged."""
        limit = 50000
        
        messages = [
            _create_system_message(1000),
            _create_user_message(500),
            _create_assistant_message(500),
        ]
        
        total_tokens = _estimate_tokens_simple(messages)
        assert total_tokens < limit
        
        messages_copy = copy.deepcopy(messages)
        
        result = _messages_within_context_limit(
            model="gpt-4o",
            messages=messages,
            limit=limit,
        )
        
        # Verify completely unchanged
        assert result == messages_copy or len(result) == len(messages_copy)
        for orig, res in zip(messages_copy, result):
            assert orig.get("role") == res.get("role")
            # Content comparison (handle minor variations)
            assert orig.get("content") == res.get("content")


class TestPreservationProtectedMessages:
    """Test that protected messages are always preserved during pruning.
    
    Property: For all pruning operations, system messages and final interaction
    group never removed.
    """

    def test_system_messages_always_preserved(self):
        """Protected messages: System messages preserved during pruning.
        
        Create a conversation with multiple system messages and verify they're
        all preserved even when aggressive pruning is needed.
        """
        limit = 10000
        
        messages = [
            _create_system_message(2000),  # System 1
            _create_system_message(1000),  # System 2
            # Group 1: Removable
            _create_user_message(2000),
            _create_assistant_message(2000),
            # Group 2: Removable
            _create_user_message(2000),
            _create_assistant_message(2000),
            # Group 3: Protected (last)
            _create_user_message(2000),
            _create_assistant_message(2000),
        ]
        
        result = _messages_within_context_limit(
            model="gpt-4o",
            messages=messages,
            limit=limit,
        )
        
        # Count system messages in original and result
        original_system_count = sum(1 for msg in messages if msg.get("role") == "system")
        result_system_count = sum(1 for msg in result if msg.get("role") == "system")
        
        # All system messages must be preserved
        assert result_system_count == original_system_count, \
            f"All {original_system_count} system messages must be preserved, got {result_system_count}"

    def test_final_interaction_always_preserved(self):
        """Protected messages: Final interaction preserved during pruning.
        
        Create a conversation with many groups and verify the last interaction
        (last user message + assistant response) is always preserved.
        """
        limit = 8000
        
        # Create many removable groups
        messages = [
            _create_system_message(1000),
            # Group 1-5: Removable
            _create_user_message(1000),
            _create_assistant_message(1000),
            _create_user_message(1000),
            _create_assistant_message(1000),
            _create_user_message(1000),
            _create_assistant_message(1000),
            # Last group: Protected (must be preserved)
            _create_user_message(2000),
            _create_assistant_message(2000),
        ]
        
        # Find last user and assistant messages in original
        last_user = None
        last_assistant = None
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and last_assistant is None:
                last_assistant = msg
            if msg.get("role") == "user" and last_user is None:
                last_user = msg
            if last_user and last_assistant:
                break
        
        result = _messages_within_context_limit(
            model="gpt-4o",
            messages=messages,
            limit=limit,
        )
        
        # Find last user and assistant in result
        result_last_user = None
        result_last_assistant = None
        for msg in reversed(result):
            if msg.get("role") == "assistant" and result_last_assistant is None:
                result_last_assistant = msg
            if msg.get("role") == "user" and result_last_user is None:
                result_last_user = msg
            if result_last_user and result_last_assistant:
                break
        
        # Verify last interaction preserved
        assert result_last_user is not None, "Final user message must be preserved"
        assert result_last_assistant is not None, "Final assistant message must be preserved"
        
        # Verify content matches (the last messages from original should be in result)
        assert last_user.get("content") == result_last_user.get("content"), \
            "Final user message content must match"
        assert last_assistant.get("content") == result_last_assistant.get("content"), \
            "Final assistant message content must match"


class TestPreservationToolCallPairing:
    """Test that tool call/result pairs remain intact during pruning.
    
    Property: For all pruning operations, tool call/result message pairs remain
    together. Groups with tool activity are only removed when complete (all
    calls have matching results).
    """

    def test_complete_tool_groups_removable(self):
        """Tool call pairing: Complete groups (calls match results) can be removed.
        
        Create conversation with complete tool call groups and verify they can
        be removed as units during pruning.
        """
        limit = 8000
        
        messages = [
            _create_system_message(1000),
            # Group 1: Complete tool interaction (removable)
            _create_user_message(1000),
            _create_assistant_with_tool_call("call_1", 100),
            _create_tool_result_message("call_1", 1000),
            _create_assistant_message(1000),
            # Group 2: Complete tool interaction (removable)
            _create_user_message(1000),
            _create_assistant_with_tool_call("call_2", 100),
            _create_tool_result_message("call_2", 1000),
            _create_assistant_message(1000),
            # Group 3: Protected (last)
            _create_user_message(1500),
            _create_assistant_message(1500),
        ]
        
        result = _messages_within_context_limit(
            model="gpt-4o",
            messages=messages,
            limit=limit,
        )
        
        # Verify pruning occurred
        result_tokens = _estimate_tokens_simple(result)
        assert result_tokens <= limit, f"Result must fit: {result_tokens} vs {limit}"
        assert len(result) < len(messages), "Some groups should be removed"
        
        # Verify any tool calls in result have matching results
        result_tool_calls = set()
        result_tool_results = set()
        
        for msg in result:
            if msg.get("tool_calls"):
                for call in msg["tool_calls"]:
                    result_tool_calls.add(call["id"])
            if msg.get("tool_call_id"):
                result_tool_results.add(msg["tool_call_id"])
        
        # All tool calls in result must have matching results
        # (Note: results without calls are okay - that's the final group being protected)
        for call_id in result_tool_calls:
            assert call_id in result_tool_results, \
                f"Tool call {call_id} in result must have matching result"

    def test_incomplete_tool_groups_protected(self):
        """Tool call pairing: Incomplete groups (pending calls) are not removed.
        
        Create a conversation where the final group has tool calls without
        results (incomplete) and verify it's preserved.
        """
        limit = 8000
        
        messages = [
            _create_system_message(1000),
            # Group 1: Removable
            _create_user_message(1000),
            _create_assistant_message(1000),
            # Group 2: Removable
            _create_user_message(1000),
            _create_assistant_message(1000),
            # Group 3: Incomplete (tool call without result) - must be protected
            _create_user_message(1500),
            _create_assistant_with_tool_call("call_pending", 100),
            # No tool result yet - incomplete group
        ]
        
        result = _messages_within_context_limit(
            model="gpt-4o",
            messages=messages,
            limit=limit,
        )
        
        # Verify the incomplete tool call is preserved
        result_has_pending_call = any(
            msg.get("tool_calls") and 
            any(call.get("id") == "call_pending" for call in msg.get("tool_calls", []))
            for msg in result
        )
        assert result_has_pending_call, "Incomplete tool call must be preserved"

    def test_multiple_tool_calls_in_group_preserved(self):
        """Tool call pairing: Groups with multiple tool calls preserve all pairs.
        
        Create a group with multiple tool calls and results, verify they stay
        together when the group is preserved.
        """
        limit = 15000
        
        messages = [
            _create_system_message(1000),
            # Group 1: Removable
            _create_user_message(1000),
            _create_assistant_message(1000),
            # Group 2: Multiple tool calls (removable if complete)
            _create_user_message(1000),
            _create_assistant_with_tool_call("call_a", 100),
            _create_tool_result_message("call_a", 1500),
            _create_assistant_with_tool_call("call_b", 100),
            _create_tool_result_message("call_b", 1500),
            _create_assistant_with_tool_call("call_c", 100),
            _create_tool_result_message("call_c", 1500),
            _create_assistant_message(1000),
            # Group 3: Protected (last)
            _create_user_message(2000),
            _create_assistant_message(2000),
        ]
        
        # This should fit without removing the multi-tool group
        result = _messages_within_context_limit(
            model="gpt-4o",
            messages=messages,
            limit=limit,
        )
        
        # Count tool interactions
        result_tool_calls = []
        result_tool_results = []
        
        for msg in result:
            if msg.get("tool_calls"):
                for call in msg["tool_calls"]:
                    result_tool_calls.append(call["id"])
            if msg.get("tool_call_id"):
                result_tool_results.append(msg["tool_call_id"])
        
        # Verify all tool calls have results (pairing preserved)
        for call_id in result_tool_calls:
            assert call_id in result_tool_results, \
                f"Tool call {call_id} must have matching result"


class TestPreservationEdgeCases:
    """Test edge cases in preservation behavior."""

    def test_empty_messages_list(self):
        """Test that empty message list is handled correctly."""
        limit = 10000
        messages = []
        
        result = _messages_within_context_limit(
            model="gpt-4o",
            messages=messages,
            limit=limit,
        )
        
        assert result == [], "Empty input should return empty output"

    def test_only_system_messages(self):
        """Test conversation with only system messages (no groups to remove)."""
        limit = 10000
        
        messages = [
            _create_system_message(2000),
            _create_system_message(1000),
        ]
        
        # These fit within limit
        result = _messages_within_context_limit(
            model="gpt-4o",
            messages=messages,
            limit=limit,
        )
        
        # Verify all preserved
        assert len(result) == len(messages), "All system messages preserved"
        assert all(msg.get("role") == "system" for msg in result), "All are system messages"

    def test_single_complete_group(self):
        """Test with just one complete interaction group (protected as last)."""
        limit = 10000
        
        messages = [
            _create_system_message(1000),
            _create_user_message(2000),
            _create_assistant_message(2000),
        ]
        
        result = _messages_within_context_limit(
            model="gpt-4o",
            messages=messages,
            limit=limit,
        )
        
        # Single group should be preserved (it's the last group)
        assert len(result) == len(messages), "Single group preserved as last interaction"


if __name__ == "__main__":
    # Run the preservation tests
    print("=" * 70)
    print("Preservation Property Tests")
    print("=" * 70)
    print("\nThese tests verify that existing pruning behavior is preserved.")
    print("Tests SHOULD PASS on both UNFIXED and FIXED code.")
    print("\nRunning tests...\n")
    
    pytest.main([__file__, "-v", "--tb=short"])
