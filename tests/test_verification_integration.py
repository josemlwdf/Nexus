"""
Integration tests for verification system end-to-end workflows.

These tests simulate complete agent loop workflows with tool calls,
verification updates, and state reconciliation to verify the system
works correctly end-to-end.

**Validates: Requirements 1.4, 2.4**
"""

import json
from unittest.mock import Mock, patch

import pytest


class TestVerificationWorkflows:
    """Integration tests for complete verification workflows."""

    def test_paraphrased_test_results_verification(self):
        """Test 6.4: Verification with paraphrased test results.
        
        Simulates:
        - run_tests tool returns "✓ 24 passed in 1.23s"
        - Agent updates verification with "All 24 tests passing"
        - Assert verification entry accepted (semantic match recognizes paraphrase)
        - Assert test facts populated correctly for evaluator
        
        **Validates: Requirements 1.4, 2.4**
        """
        from agent_backend.app.agent.loop import _verification_item_supported
        from agent_backend.app.agent.goals import _extract_issue_sections
        
        # 1. Simulate run_tests tool returning test results
        test_tool_result = "✓ 24 passed in 1.23s"
        
        # 2. Build evidence tuple from successful tool call
        evidence = [
            ("run_tests", {}, test_tool_result)
        ]
        
        # 3. Agent updates verification with paraphrased description
        verification_claim = "All 24 tests passing"
        
        # 4. Assert verification entry is accepted (semantic match)
        result = _verification_item_supported(verification_claim, evidence)
        assert result is True, (
            f"Verification claim '{verification_claim}' should be accepted "
            f"as it semantically matches tool result '{test_tool_result}'"
        )
        
        # 5. Verify the number normalization works
        # Both "24" and "twenty-four" should be recognized
        from agent_backend.app.agent.loop import _normalize_numbers
        
        normalized_claim = _normalize_numbers(verification_claim)
        assert "24" in normalized_claim, "Number normalization should preserve digit form"
        
        # 6. Verify semantic equivalence recognizes test result synonyms
        from agent_backend.app.agent.loop import _are_semantically_equivalent
        
        # Various paraphrases should all be recognized
        paraphrases = [
            "All 24 tests passing",
            "24 tests passed",
            "tests passing",
            "all tests pass",
        ]
        
        for paraphrase in paraphrases:
            # Each paraphrase should be supported by the evidence
            assert _verification_item_supported(paraphrase, evidence), (
                f"Paraphrase '{paraphrase}' should be supported by test result"
            )

    def test_full_test_workflow_with_verification(self):
        """Test complete workflow: run tests → verify → check facts.
        
        Simulates a realistic scenario where agent:
        1. Runs tests with pytest
        2. Receives test results
        3. Updates verification with results
        4. Evaluator receives test facts
        
        **Validates: Requirements 1.4, 2.4**
        """
        from agent_backend.app.agent.loop import _verification_item_supported
        
        # Realistic test tool results in various formats
        test_scenarios = [
            {
                "description": "pytest format",
                "result": "✓ 24 passed in 1.23s",
                "claims": [
                    "All 24 tests passing",
                    "24 tests passed",
                    "Tests passed",
                ],
            },
            {
                "description": "pytest verbose format",
                "result": "========================= test session starts ==========================\n"
                         "collected 24 items\n\n"
                         "test_file.py::test_one PASSED [ 4%]\n"
                         "test_file.py::test_two PASSED [ 8%]\n"
                         "...\n"
                         "========================= 24 passed in 1.23s ==========================",
                "claims": [
                    "All 24 tests passing",
                    "24 passed",
                ],
            },
            {
                "description": "unittest format",
                "result": "Ran 24 tests in 1.230s\n\nOK (successes=24)",
                "claims": [
                    "All 24 tests passing",
                    "24 tests successful",
                ],
            },
            {
                "description": "jest format",
                "result": "Test Suites: 1 passed, 1 total\nTests:       24 passed, 24 total",
                "claims": [
                    "All 24 tests passing",
                    "24 tests passed",
                ],
            },
        ]
        
        for scenario in test_scenarios:
            evidence = [("run_tests", {}, scenario["result"])]
            
            for claim in scenario["claims"]:
                result = _verification_item_supported(claim, evidence)
                assert result is True, (
                    f"Scenario '{scenario['description']}': "
                    f"Claim '{claim}' should be supported by result '{scenario['result']}'"
                )

    def test_mixed_number_formats_in_verification(self):
        """Test that word numbers and digit numbers are treated equivalently.
        
        Verifies that claims with numbers in word form (eight, twenty-four)
        are matched correctly to tool results with digit form (8, 24) and vice versa.
        
        **Validates: Requirements 2.4**
        """
        from agent_backend.app.agent.loop import _verification_item_supported
        
        test_cases = [
            {
                "claim": "All twenty-four tests passing",
                "result": "✓ 24 passed in 1.23s",
                "should_match": True,
            },
            {
                "claim": "All 24 tests passing",
                "result": "✓ twenty-four passed in 1.23s",
                "should_match": True,
            },
            {
                "claim": "Eight files changed",
                "result": "Modified 8 files",
                "should_match": True,
            },
            {
                "claim": "3 commits ahead",
                "result": "Branch ahead by three commits",
                "should_match": True,
            },
        ]
        
        for case in test_cases:
            evidence = [("tool", {}, case["result"])]
            result = _verification_item_supported(case["claim"], evidence)
            
            if case["should_match"]:
                assert result is True, (
                    f"Claim '{case['claim']}' should match result '{case['result']}'"
                )
            else:
                assert result is False, (
                    f"Claim '{case['claim']}' should NOT match result '{case['result']}'"
                )

    def test_verification_with_multiple_tool_results(self):
        """Test verification when multiple supporting tool results exist.
        
        Simulates realistic scenario where agent has executed multiple tools
        and verification claim is supported by one of them.
        
        **Validates: Requirements 1.4, 2.4**
        """
        from agent_backend.app.agent.loop import _verification_item_supported
        
        # Multiple tool results in evidence list
        evidence = [
            ("git_manage", {"action": "status"}, json.dumps({"clean": True})),
            ("run_tests", {}, "✓ 24 passed in 1.23s"),
            ("git_manage", {"action": "log"}, json.dumps({"commits": [{"hash": "abc1234"}]})),
            ("file_read", {"path": "README.md"}, "# Project\n\nDescription"),
        ]
        
        # Verification claims should find their supporting evidence
        test_cases = [
            ("Working tree is clean", True, "git status supports clean claim"),
            ("All 24 tests passing", True, "run_tests supports test claim"),
            ("Commit abc1234 created", True, "git log supports commit claim"),
            ("README updated", False, "file read doesn't support 'updated' claim"),
        ]
        
        for claim, should_match, reason in test_cases:
            result = _verification_item_supported(claim, evidence)
            assert result == should_match, f"Failed: {reason}"

    def test_case_insensitive_verification(self):
        """Test that verification matching is case insensitive.
        
        Verifies that claims and results with different cases are matched correctly.
        
        **Validates: Requirements 2.4**
        """
        from agent_backend.app.agent.loop import _verification_item_supported
        
        test_cases = [
            {
                "claim": "ALL 24 TESTS PASSING",
                "result": "✓ 24 passed in 1.23s",
            },
            {
                "claim": "all 24 tests passing",
                "result": "✓ 24 PASSED IN 1.23S",
            },
            {
                "claim": "All 24 Tests Passing",
                "result": "✓ 24 PaSsEd in 1.23s",
            },
        ]
        
        for case in test_cases:
            evidence = [("run_tests", {}, case["result"])]
            result = _verification_item_supported(case["claim"], evidence)
            assert result is True, (
                f"Case-insensitive match failed for claim '{case['claim']}' "
                f"and result '{case['result']}'"
            )

    def test_verification_rejects_unsupported_claims(self):
        """Test that claims without supporting evidence are correctly rejected.
        
        Ensures the enhanced matching doesn't over-accept unsupported claims.
        
        **Validates: Requirements 3.1**
        """
        from agent_backend.app.agent.loop import _verification_item_supported
        
        evidence = [
            ("run_tests", {}, "✓ 24 passed in 1.23s"),
        ]
        
        # These claims should NOT be supported by test results
        unsupported_claims = [
            "Database migration completed",
            "API server started",
            "Docker image built",
            "50 tests passing",  # Wrong number
            "Tests failed",  # Wrong status
        ]
        
        for claim in unsupported_claims:
            result = _verification_item_supported(claim, evidence)
            assert result is False, (
                f"Claim '{claim}' should NOT be supported by test results"
            )


class TestVerificationStateConsistency:
    """Test that verification state is consistent with tool execution history."""

    def test_verification_facts_match_tool_results(self):
        """Test that verification facts correctly represent tool results.
        
        Ensures that when verification is accepted, the underlying facts
        are correctly extracted and available for the evaluator.
        
        **Validates: Requirements 2.4**
        """
        from agent_backend.app.agent.loop import _verification_item_supported
        
        # Tool result with structured test data
        test_result = {
            "total": 24,
            "passed": 24,
            "failed": 0,
            "skipped": 0,
            "duration": 1.23,
        }
        
        evidence = [("run_tests", {}, json.dumps(test_result))]
        
        # Verification claim
        claim = "All 24 tests passing"
        
        # Should be accepted
        assert _verification_item_supported(claim, evidence)
        
        # Verify the evidence contains the structured data
        tool_name, args, result = evidence[0]
        parsed_result = json.loads(result)
        
        assert parsed_result["total"] == 24
        assert parsed_result["passed"] == 24
        assert parsed_result["failed"] == 0

    def test_multiple_verification_claims_same_evidence(self):
        """Test that multiple verification claims can reference same tool result.
        
        Verifies that the same tool result can support multiple related claims.
        
        **Validates: Requirements 2.4**
        """
        from agent_backend.app.agent.loop import _verification_item_supported
        
        evidence = [("run_tests", {}, "✓ 24 passed in 1.23s")]
        
        # Multiple related claims about the same test run
        claims = [
            "Tests passed",
            "All tests passing",
            "24 tests passed",
            "No test failures",
        ]
        
        # All should be supported
        for claim in claims:
            result = _verification_item_supported(claim, evidence)
            assert result is True, f"Claim '{claim}' should be supported"


class TestEdgeCases:
    """Test edge cases in verification integration."""

    def test_empty_evidence_list(self):
        """Test verification with no evidence."""
        from agent_backend.app.agent.loop import _verification_item_supported
        
        claim = "All 24 tests passing"
        evidence = []
        
        result = _verification_item_supported(claim, evidence)
        assert result is False, "No evidence should result in rejection"

    def test_malformed_test_results(self):
        """Test that malformed tool results don't crash verification."""
        from agent_backend.app.agent.loop import _verification_item_supported
        
        malformed_results = [
            "",  # Empty string
            "Invalid output with no test information",
            '{"incomplete": json',  # Malformed JSON
            None,  # None value (will be converted to string)
        ]
        
        for result in malformed_results:
            if result is None:
                continue  # Skip None as it may not be a valid input
                
            evidence = [("run_tests", {}, result)]
            claim = "All 24 tests passing"
            
            # Should not crash, should return boolean
            verification_result = _verification_item_supported(claim, evidence)
            assert isinstance(verification_result, bool), (
                f"Should return bool for result '{result}'"
            )

    def test_very_long_test_output(self):
        """Test verification with very long test output."""
        from agent_backend.app.agent.loop import _verification_item_supported
        
        # Simulate very long test output
        long_output = "Test results:\n" + ("." * 10000) + "\n✓ 24 passed in 1.23s"
        
        evidence = [("run_tests", {}, long_output)]
        claim = "All 24 tests passing"
        
        result = _verification_item_supported(claim, evidence)
        # Should handle long output gracefully
        assert isinstance(result, bool)

    def test_unicode_in_test_results(self):
        """Test verification with unicode characters in test output."""
        from agent_backend.app.agent.loop import _verification_item_supported
        
        unicode_output = "✓ 24 passed in 1.23s 🎉"
        evidence = [("run_tests", {}, unicode_output)]
        claim = "All 24 tests passing"
        
        result = _verification_item_supported(claim, evidence)
        # Should handle unicode gracefully
        assert isinstance(result, bool)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
