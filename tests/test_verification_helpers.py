"""
Unit tests for verification helper functions.

Tests the helper functions used for evidence matching and state reconciliation:
- _normalize_numbers(): Convert word numbers to digits
- _are_semantically_equivalent(): Check semantic equivalence with synonyms
- _find_confirmation_evidence(): Detect multi-tool confirmation sequences

These tests provide comprehensive coverage of the helper logic including
edge cases, malformed input, and various data formats.
"""

import json
import pytest
from agent_backend.app.agent.loop import (
    _normalize_numbers,
    _are_semantically_equivalent,
    _verification_item_supported,
)
from agent_backend.app.agent.goals import _find_confirmation_evidence


class TestNumberNormalization:
    """Test _normalize_numbers() helper function."""

    @pytest.mark.parametrize(
        "input_text,expected",
        [
            # Basic word numbers
            ("zero commits", "0 commits"),
            ("one file", "1 file"),
            ("two changes", "2 changes"),
            ("three ahead", "3 ahead"),
            ("four behind", "4 behind"),
            ("five tests", "5 tests"),
            ("six items", "6 items"),
            ("seven files", "7 files"),
            ("eight commits", "8 commits"),
            ("nine changes", "9 changes"),
            ("ten tests", "10 tests"),
            ("eleven files", "11 files"),
            ("twelve commits", "12 commits"),
            ("thirteen changes", "13 changes"),
            ("fourteen tests", "14 tests"),
            ("fifteen files", "15 files"),
            ("sixteen commits", "16 commits"),
            ("seventeen changes", "17 changes"),
            ("eighteen tests", "18 tests"),
            ("nineteen files", "19 files"),
            ("twenty commits", "20 commits"),
            # Case insensitivity
            ("Eight commits", "8 commits"),
            ("EIGHT commits", "8 commits"),
            ("EiGhT commits", "8 commits"),
            ("THREE files", "3 files"),
            # Multiple numbers
            ("three files and eight commits", "3 files and 8 commits"),
            ("one two three", "1 2 3"),
            # Edge cases
            ("", ""),
            ("no numbers here", "no numbers here"),
            ("already has 8 commits", "already has 8 commits"),
            # Word boundaries (should not match within words)
            ("heighten the value", "heighten the value"),  # "eight" in "heighten"
            ("contestant won", "contestant won"),  # "one" in "contestant"
        ],
    )
    def test_word_number_normalization(self, input_text, expected):
        """Test that word numbers are correctly converted to digits."""
        assert _normalize_numbers(input_text) == expected

    def test_mixed_formats_normalize_to_same(self):
        """Test that 'eight commits' and '8 commits' normalize to same result."""
        result1 = _normalize_numbers("eight commits")
        result2 = _normalize_numbers("8 commits")
        assert result1 == result2 == "8 commits"

    def test_empty_string(self):
        """Test that empty string is handled gracefully."""
        assert _normalize_numbers("") == ""

    def test_no_numbers(self):
        """Test text without numbers returns unchanged."""
        text = "some text without any numbers"
        assert _normalize_numbers(text) == text

    def test_multiple_numbers_in_sequence(self):
        """Test that multiple numbers are all converted."""
        assert _normalize_numbers("one two three four five") == "1 2 3 4 5"


class TestSemanticEquivalence:
    """Test _are_semantically_equivalent() helper function."""

    @pytest.mark.parametrize(
        "claim,fact,expected",
        [
            # Clean worktree synonyms
            ("clean", "nothing to commit", True),
            ("clean", "no changes", True),
            ("nothing to commit", "clean", True),
            ("no changes", "nothing to commit", True),
            ("working tree is clean", "nothing to commit", True),
            ("no uncommitted changes", "clean", True),
            # Branch tracking synonyms
            ("ahead of origin", "ahead of origin/main", True),
            ("ahead of origin", "ahead of origin/master", True),
            ("ahead of origin/main", "ahead of origin", True),
            ("behind origin", "behind origin/main", True),
            ("behind origin/master", "behind origin", True),
            # Test result synonyms
            ("tests passed", "tests passing", True),
            ("tests passed", "all tests pass", True),
            ("all tests pass", "tests completed", True),
            ("tests passing", "tests completed", True),
            # With number normalization
            ("eight commits", "8 commits", True),
            ("ahead by three", "ahead by 3", True),
            ("twenty tests passed", "20 tests passed", True),
            # Case insensitivity
            ("Clean", "NOTHING TO COMMIT", True),
            ("AHEAD OF ORIGIN", "ahead of origin/main", True),
            ("Tests Passed", "tests passing", True),
            # Non-matching cases
            ("clean", "dirty", False),
            ("tests failed", "tests passed", False),
            ("ahead of origin", "behind origin", False),
            ("unrelated text", "completely different", False),
            # Exact substring matches
            ("this exact text", "contains this exact text in it", True),
            ("substring", "this contains substring here", True),
        ],
    )
    def test_semantic_equivalence(self, claim, fact, expected):
        """Test semantic equivalence detection for various claim/fact pairs."""
        assert _are_semantically_equivalent(claim, fact) == expected

    def test_number_normalization_applied(self):
        """Test that number normalization is applied before comparison."""
        assert _are_semantically_equivalent("eight commits", "8 commits")
        assert _are_semantically_equivalent("three files", "3 files")

    def test_non_matching_returns_false(self):
        """Test that non-matching cases correctly return False."""
        assert not _are_semantically_equivalent("random text", "unrelated content")
        assert not _are_semantically_equivalent("failed", "passed")


class TestCommitHashExtraction:
    """Test commit hash extraction and matching in _verification_item_supported()."""

    @pytest.mark.parametrize(
        "hash_length",
        [7, 8, 12, 40],
    )
    def test_various_hash_lengths(self, hash_length):
        """Test that commit hashes of various lengths are matched."""
        commit_hash = "a" * hash_length
        claim = f"Commit created: {commit_hash}"
        evidence = [
            (
                "git_manage",
                {"action": "log"},
                json.dumps({"commits": [{"hash": commit_hash}]}),
            )
        ]
        assert _verification_item_supported(claim, evidence)

    def test_multiple_hashes_in_claim_and_result(self):
        """Test matching when multiple hashes present."""
        claim = "Commits abc1234 and def5678 created"
        evidence = [
            (
                "git_manage",
                {"action": "log"},
                json.dumps(
                    {"commits": [{"hash": "abc1234"}, {"hash": "def5678"}]}
                ),
            )
        ]
        assert _verification_item_supported(claim, evidence)

    def test_json_format_log_output(self):
        """Test JSON format git log output."""
        claim = "Commit 97c8dec created"
        evidence = [
            (
                "git_manage",
                {"action": "log"},
                json.dumps(
                    {
                        "commits": [
                            {
                                "hash": "97c8dec",
                                "message": "Add feature",
                                "author": "test",
                            }
                        ]
                    }
                ),
            )
        ]
        assert _verification_item_supported(claim, evidence)

    def test_text_format_log_output(self):
        """Test text format git log output."""
        claim = "Commit abc1234 created"
        evidence = [
            (
                "git_manage",
                {"action": "log"},
                "commit abc1234567890\nAuthor: test\nDate: 2024-01-01\n\nAdd feature",
            )
        ]
        assert _verification_item_supported(claim, evidence)

    def test_partial_hash_matching(self):
        """Test that 7 char prefix matches 40 char hash."""
        short_hash = "abc1234"
        full_hash = "abc1234567890abcdef1234567890abcdef12345"
        
        # Short hash in claim, full hash in result
        claim = f"Commit {short_hash} created"
        evidence = [
            (
                "git_manage",
                {"action": "log"},
                json.dumps({"commits": [{"hash": full_hash}]}),
            )
        ]
        assert _verification_item_supported(claim, evidence)

    def test_invalid_hashes_not_matched(self):
        """Test that non-hex strings are not matched as hashes."""
        claim = "Commit zzz9999 created"  # Not valid hex
        evidence = [
            (
                "git_manage",
                {"action": "log"},
                json.dumps({"commits": [{"hash": "abc1234"}]}),
            )
        ]
        assert not _verification_item_supported(claim, evidence)


class TestBranchTrackingParsing:
    """Test branch tracking parsing and matching in _verification_item_supported()."""

    @pytest.mark.parametrize(
        "claim,ahead,behind,expected",
        [
            # Ahead only with digit
            ("Branch ahead by 3", 3, 0, True),
            ("ahead by 8 commits", 8, 0, True),
            # Ahead only with word number
            ("ahead by three", 3, 0, True),
            ("ahead by eight commits", 8, 0, True),
            # Behind only with digit
            ("Branch behind by 2", 0, 2, True),
            ("behind by 5 commits", 0, 5, True),
            # Behind only with word number
            ("behind by two", 0, 2, True),
            ("behind by five commits", 0, 5, True),
            # Fuzzy matching (±1 tolerance)
            ("ahead by 7", 8, 0, True),  # 7 is within ±1 of 8
            ("ahead by 9", 8, 0, True),  # 9 is within ±1 of 8
            ("behind by 3", 0, 4, True),  # 3 is within ±1 of 4
            # Non-matching
            ("ahead by 10", 3, 0, False),  # 10 is not within ±1 of 3
            ("behind by 15", 0, 5, False),  # 15 is not within ±1 of 5
        ],
    )
    def test_ahead_behind_matching(self, claim, ahead, behind, expected):
        """Test ahead/behind count matching with fuzzy tolerance."""
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                json.dumps({"branch": "main", "ahead": ahead, "behind": behind}),
            )
        ]
        assert _verification_item_supported(claim, evidence) == expected

    def test_diverged_branch(self):
        """Test diverged branch state (both ahead and behind)."""
        claim = "Branch ahead by 1 and behind by 2"
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                json.dumps({"branch": "main", "ahead": 1, "behind": 2}),
            )
        ]
        assert _verification_item_supported(claim, evidence)

    def test_various_phrasings(self):
        """Test various phrasings of branch tracking info."""
        test_cases = [
            "ahead of origin/main by 8 commits",
            "branch is ahead by eight",
            "8 commits ahead of origin",
            "ahead by 8",
        ]
        
        for claim in test_cases:
            evidence = [
                (
                    "git_manage",
                    {"action": "status"},
                    json.dumps({"branch": "main", "ahead": 8, "behind": 0}),
                )
            ]
            assert _verification_item_supported(
                claim, evidence
            ), f"Failed for claim: {claim}"

    def test_json_format_status_output(self):
        """Test JSON format git status output."""
        claim = "Branch ahead of origin by 8 commits"
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                json.dumps(
                    {
                        "branch": "main",
                        "tracking": "origin/main",
                        "ahead": 8,
                        "behind": 0,
                        "clean": True,
                    }
                ),
            )
        ]
        assert _verification_item_supported(claim, evidence)

    def test_text_format_status_output(self):
        """Test text format git status output."""
        claim = "ahead by 8 commits"
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                "On branch main\nYour branch is ahead of 'origin/main' by 8 commits.\nnothing to commit, working tree clean",
            )
        ]
        assert _verification_item_supported(claim, evidence)


class TestConfirmationEvidence:
    """Test _find_confirmation_evidence() helper function."""

    def test_commit_timeout_status_clean_confirmed(self):
        """Test commit timeout confirmed by clean status."""
        failed_call = {
            "tool": "git_manage",
            "args": {"action": "commit", "message": "Add feature"},
            "error": "timeout",
        }
        
        later_calls = [
            {
                "tool": "git_manage",
                "args": {"action": "status"},
                "output": json.dumps({"clean": True, "changes": []}),
            }
        ]
        
        result = _find_confirmation_evidence(failed_call, later_calls)
        assert result is not None
        assert result == later_calls[0]

    def test_commit_timeout_log_has_commit_confirmed(self):
        """Test commit timeout confirmed by log showing commit."""
        failed_call = {
            "tool": "git_manage",
            "args": {"action": "commit", "message": "Add feature"},
            "error": "timeout",
        }
        
        later_calls = [
            {
                "tool": "git_manage",
                "args": {"action": "log"},
                "output": json.dumps(
                    {"commits": [{"hash": "abc123", "message": "Add feature"}]}
                ),
            }
        ]
        
        result = _find_confirmation_evidence(failed_call, later_calls)
        assert result is not None
        assert result == later_calls[0]

    def test_commit_error_status_clean_confirmed(self):
        """Test commit error confirmed by clean status."""
        failed_call = {
            "tool": "git_manage",
            "args": {"action": "commit", "message": "Fix bug"},
            "error": "some error occurred",
        }
        
        later_calls = [
            {
                "tool": "git_manage",
                "args": {"action": "status"},
                "output": "On branch main\nnothing to commit, working tree clean",
            }
        ]
        
        result = _find_confirmation_evidence(failed_call, later_calls)
        assert result is not None

    def test_push_failure_status_shows_tracking_confirmed(self):
        """Test push failure confirmed by status showing tracking."""
        failed_call = {
            "tool": "git_manage",
            "args": {"action": "push", "branch": "main"},
            "error": "push failed",
        }
        
        later_calls = [
            {
                "tool": "git_manage",
                "args": {"action": "status"},
                "output": json.dumps(
                    {"branch": "main", "tracking": "origin/main", "ahead": 0}
                ),
            }
        ]
        
        result = _find_confirmation_evidence(failed_call, later_calls)
        assert result is not None

    def test_failed_call_without_confirmation_returns_none(self):
        """Test failed call without confirmation returns None."""
        failed_call = {
            "tool": "git_manage",
            "args": {"action": "commit", "message": "Add feature"},
            "error": "timeout",
        }
        
        later_calls = [
            {
                "tool": "file_read",
                "args": {"path": "README.md"},
                "output": "# Project\n\nDescription here",
            }
        ]
        
        result = _find_confirmation_evidence(failed_call, later_calls)
        assert result is None

    def test_multiple_later_calls_finds_first_confirmation(self):
        """Test that first confirmation is found among multiple later calls."""
        failed_call = {
            "tool": "git_manage",
            "args": {"action": "commit", "message": "Add feature"},
            "error": "timeout",
        }
        
        later_calls = [
            {
                "tool": "file_read",
                "args": {"path": "test.txt"},
                "output": "test content",
            },
            {
                "tool": "git_manage",
                "args": {"action": "status"},
                "output": json.dumps({"clean": True}),
            },
            {
                "tool": "git_manage",
                "args": {"action": "log"},
                "output": json.dumps({"commits": [{"message": "Add feature"}]}),
            },
        ]
        
        result = _find_confirmation_evidence(failed_call, later_calls)
        assert result is not None
        assert result == later_calls[1]  # First confirmation (status)


class TestEdgeCases:
    """Test edge cases and malformed input handling."""

    def test_empty_evidence_list(self):
        """Test verification with empty evidence list."""
        claim = "Some claim"
        evidence = []
        assert not _verification_item_supported(claim, evidence)

    def test_malformed_json_in_tool_results(self):
        """Test that malformed JSON is handled gracefully."""
        claim = "Commit abc1234 created"
        evidence = [
            (
                "git_manage",
                {"action": "log"},
                '{"commits": [invalid json here',  # Malformed JSON
            )
        ]
        # Should not crash, should handle as text format
        result = _verification_item_supported(claim, evidence)
        # May or may not match depending on text content, but should not crash
        assert isinstance(result, bool)

    def test_missing_fields_in_tool_result_dicts(self):
        """Test tool results with missing expected fields."""
        claim = "Branch ahead by 3"
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                json.dumps({"branch": "main"}),  # Missing ahead/behind
            )
        ]
        # Should not crash, should return False for unmatched
        assert not _verification_item_supported(claim, evidence)

    def test_very_long_claims(self):
        """Test that very long claims are handled."""
        claim = "This is a very long claim " * 100  # ~2600 chars
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                json.dumps({"clean": True}),
            )
        ]
        result = _verification_item_supported(claim, evidence)
        assert isinstance(result, bool)

    def test_very_long_results(self):
        """Test that very long results are handled."""
        result_text = "Some output " * 1000  # ~12000 chars
        claim = "Some output"
        evidence = [("tool_name", {}, result_text)]
        result = _verification_item_supported(claim, evidence)
        assert isinstance(result, bool)

    def test_special_characters_in_claims(self):
        """Test claims with special regex characters."""
        special_chars = r".*+?[]{}()|\^$"
        claim = f"Commit with special chars {special_chars}"
        evidence = [
            ("git_manage", {"action": "log"}, json.dumps({"commits": []}))
        ]
        # Should not crash from regex issues
        result = _verification_item_supported(claim, evidence)
        assert isinstance(result, bool)

    def test_none_values_handled_gracefully(self):
        """Test that None values in data structures are handled."""
        claim = "Some claim"
        evidence = [
            (
                "git_manage",
                {"action": None},  # None action
                json.dumps({"commits": None}),  # None commits
            )
        ]
        result = _verification_item_supported(claim, evidence)
        assert isinstance(result, bool)

    def test_empty_strings(self):
        """Test empty strings in various positions."""
        # Empty claim
        assert not _verification_item_supported("", [("tool", {}, "result")])
        
        # Empty result
        assert not _verification_item_supported("claim", [("tool", {}, "")])
        
        # Empty tool name
        assert not _verification_item_supported("claim", [("", {}, "result")])

    def test_unicode_characters(self):
        """Test that unicode characters are handled correctly."""
        claim = "Commit with émojis 🎉 created"
        evidence = [
            (
                "git_manage",
                {"action": "log"},
                json.dumps({"commits": [{"message": "émojis 🎉"}]}),
            )
        ]
        result = _verification_item_supported(claim, evidence)
        assert isinstance(result, bool)

    def test_nested_json_structures(self):
        """Test deeply nested JSON structures."""
        claim = "Some nested data"
        evidence = [
            (
                "tool",
                {},
                json.dumps(
                    {
                        "level1": {
                            "level2": {
                                "level3": {"data": "nested value"}
                            }
                        }
                    }
                ),
            )
        ]
        result = _verification_item_supported(claim, evidence)
        assert isinstance(result, bool)

    def test_confirmation_with_empty_later_calls(self):
        """Test confirmation evidence with empty later calls list."""
        failed_call = {
            "tool": "git_manage",
            "args": {"action": "commit"},
            "error": "timeout",
        }
        result = _find_confirmation_evidence(failed_call, [])
        assert result is None

    def test_confirmation_with_malformed_calls(self):
        """Test confirmation evidence with malformed call dictionaries."""
        failed_call = {
            "tool": "git_manage",
            "args": {"action": "commit"},
            "error": "timeout",
        }
        later_calls = [
            {},  # Empty dict
            {"tool": None},  # None tool
            {"args": None},  # None args
        ]
        result = _find_confirmation_evidence(failed_call, later_calls)
        assert result is None


class TestIntegration:
    """Integration tests combining multiple helper functions."""

    def test_full_git_workflow_with_normalization(self):
        """Test full workflow: commit hash + branch tracking with number normalization."""
        # Test that both evidence types work together
        claim1 = "Commit abc1234 created"
        claim2 = "Branch ahead of origin by eight commits"
        
        evidence = [
            (
                "git_manage",
                {"action": "log"},
                json.dumps({"commits": [{"hash": "abc1234567890"}]}),
            ),
            (
                "git_manage",
                {"action": "status"},
                json.dumps({"branch": "main", "ahead": 8, "behind": 0}),
            ),
        ]
        
        assert _verification_item_supported(claim1, evidence)
        assert _verification_item_supported(claim2, evidence)

    def test_semantic_equivalence_with_normalization(self):
        """Test that semantic equivalence uses number normalization."""
        # "eight" should be normalized to "8" before equivalence check
        assert _are_semantically_equivalent(
            "ahead of origin by eight",
            "ahead of origin by 8"
        )

    def test_confirmation_then_verification(self):
        """Test that confirmed operation supports verification."""
        # Simulating: commit timeout → status clean → verify
        failed_call = {
            "tool": "git_manage",
            "args": {"action": "commit", "message": "Add feature"},
            "error": "timeout",
        }
        
        later_calls = [
            {
                "tool": "git_manage",
                "args": {"action": "status"},
                "output": json.dumps({"clean": True}),
            },
            {
                "tool": "git_manage",
                "args": {"action": "log"},
                "output": json.dumps(
                    {"commits": [{"hash": "abc1234", "message": "Add feature"}]}
                ),
            },
        ]
        
        # Confirmation evidence found
        confirmation = _find_confirmation_evidence(failed_call, later_calls)
        assert confirmation is not None
        
        # Verification claim supported by log evidence
        claim = "Commit abc1234 created"
        log_evidence = [
            (
                "git_manage",
                {"action": "log"},
                later_calls[1]["output"],
            )
        ]
        assert _verification_item_supported(claim, log_evidence)
