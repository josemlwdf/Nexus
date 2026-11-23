"""Preservation property tests for verification evidence recognition.

IMPORTANT: These tests verify existing correct behavior must be preserved.
These tests should PASS on UNFIXED code and continue to PASS on FIXED code.

The tests capture baseline functionality that must remain unchanged:
- Clean worktree verification
- Test result verification
- Exact substring matching
- Unsupported claim rejection
- Failed operations without recovery as blockers

**Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5**
"""

import json

import pytest
from agent_backend.app.agent.goals import _extract_issue_sections
from agent_backend.app.agent.loop import _verification_item_supported


class TestCleanWorktreeVerificationPreserved:
    """Test 2.1: Clean worktree verification continues to work.
    
    **Property**: For clean worktree claim with clean status/commit result,
    function returns True.
    
    **Expected on UNFIXED code**: PASS (baseline behavior works)
    **Expected on FIXED code**: PASS (behavior preserved)
    
    **Validates: Requirements 3.3**
    """

    def test_clean_worktree_with_status_json(self):
        """Clean worktree claim supported by git status JSON showing clean."""
        claim = "Working tree is clean"
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                json.dumps({
                    "branch": "main",
                    "clean": True,
                    "changes": [],
                    "uncommitted_changes": 0
                })
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (existing behavior)
        assert result is True, (
            "Clean worktree claim should be supported by git status showing clean. "
            "This is existing correct behavior that must be preserved."
        )

    def test_clean_worktree_with_status_text(self):
        """Clean worktree claim supported by git status text showing clean."""
        claim = "Working tree clean"
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                """On branch main
Your branch is up to date with 'origin/main'.

nothing to commit, working tree clean
"""
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (existing behavior)
        assert result is True, (
            "Clean worktree claim should be supported by text status showing "
            "'working tree clean'. This is existing correct behavior."
        )

    def test_clean_worktree_with_commit_result(self):
        """Clean worktree claim supported by commit result showing clean."""
        claim = "Working tree is clean"
        evidence = [
            (
                "git_manage",
                {"action": "commit", "message": "Test commit"},
                json.dumps({
                    "exit_code": 0,
                    "uncommitted_changes": {
                        "staged": [],
                        "unstaged": [],
                        "untracked_files": []
                    }
                })
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (existing behavior)
        assert result is True, (
            "Clean worktree claim should be supported by commit result showing "
            "clean state. This is existing correct behavior."
        )

    def test_nothing_to_commit_phrase(self):
        """'Nothing to commit' phrase should be recognized."""
        claim = "working tree clean"
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                "nothing to commit, working tree clean"
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (existing behavior)
        assert result is True, (
            "'Nothing to commit' phrase should support clean worktree claim. "
            "This is existing correct behavior."
        )


class TestTestResultVerificationPreserved:
    """Test 2.2: Test result verification continues to work.
    
    **Property**: For test pass claim with test result containing
    "passed"/"pass"/"success", function returns True.
    
    **Expected on UNFIXED code**: PASS (baseline behavior works)
    **Expected on FIXED code**: PASS (behavior preserved)
    
    **Validates: Requirements 3.4**
    """

    def test_pytest_passed_result(self):
        """Test claim supported by pytest result showing passed."""
        claim = "Tests passed"
        evidence = [
            (
                "run_tests",
                {},
                "============================= test session starts ==============================\n"
                "collected 24 items\n\n"
                "tests/test_example.py::test_one PASSED\n"
                "============================== 24 passed in 1.23s =============================="
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (existing behavior)
        assert result is True, (
            "Test claim should be supported by pytest output containing 'passed'. "
            "This is existing correct behavior."
        )

    def test_test_success_indicator(self):
        """Test claim supported by result with 'success' indicator."""
        claim = "All tests passed"
        evidence = [
            (
                "pytest",
                {"path": "tests/"},
                "Test suite completed successfully\n24 tests passed, 0 failed"
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (existing behavior)
        assert result is True, (
            "Test claim should be supported by result containing 'success'. "
            "This is existing correct behavior."
        )

    def test_zero_failed_indicator(self):
        """Test claim supported by '0 failed' indicator."""
        claim = "Tests passed"
        evidence = [
            (
                "run_tests",
                {},
                "24 passed, 0 failed in 1.5s"
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (existing behavior)
        assert result is True, (
            "Test claim should be supported by '0 failed' indicator. "
            "This is existing correct behavior."
        )

    def test_test_keyword_in_claim_and_tool(self):
        """Test verification works when both claim and tool contain 'test'."""
        claim = "pytest tests completed"
        evidence = [
            (
                "run_tests",
                {},
                "✓ All tests passed successfully"
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (existing behavior)
        assert result is True, (
            "Test-related claim should be supported by test tool with pass indicator. "
            "This is existing correct behavior."
        )


class TestExactSubstringMatchPreserved:
    """Test 2.3: Exact substring matches continue to work.
    
    **Property**: For claim with exact 8+ char substring match in result,
    function returns True.
    
    **Expected on UNFIXED code**: PASS (baseline behavior works)
    **Expected on FIXED code**: PASS (behavior preserved)
    
    **Validates: Requirements 3.5**
    """

    def test_exact_8_char_substring(self):
        """Exact 8+ character substring should be matched."""
        claim = "File updated successfully"  # 24 chars
        evidence = [
            (
                "edit_file",
                {"path": "example.py"},
                "Operation completed. File updated successfully. Changes saved."
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (existing behavior)
        assert result is True, (
            "Claim with exact 8+ char substring in result should be supported. "
            "This is existing correct behavior."
        )

    def test_exact_substring_case_insensitive(self):
        """Exact substring matching should be case insensitive."""
        claim = "command executed"  # 16 chars
        evidence = [
            (
                "execute_bash",
                {"command": "ls -la"},
                "Command Executed successfully\ntotal 48\ndrwxr-xr-x 10 user group 4096"
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (existing behavior)
        assert result is True, (
            "Exact substring matching should be case insensitive. "
            "This is existing correct behavior."
        )

    def test_exact_long_substring(self):
        """Long exact substring should be matched."""
        claim = "Successfully installed 5 packages"
        evidence = [
            (
                "execute_bash",
                {"command": "pip install -r requirements.txt"},
                "Collecting requests\nCollecting numpy\nSuccessfully installed 5 packages"
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (existing behavior)
        assert result is True, (
            "Long exact substring should be matched. "
            "This is existing correct behavior."
        )

    def test_exact_substring_with_special_chars(self):
        """Exact substring with special characters should be matched."""
        claim = "exit code: 0"  # 12 chars
        evidence = [
            (
                "execute_bash",
                {"command": "echo 'test'"},
                "test\nexit code: 0\n"
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (existing behavior)
        assert result is True, (
            "Exact substring with special characters should be matched. "
            "This is existing correct behavior."
        )


class TestUnsupportedClaimsRejectionPreserved:
    """Test 2.4: Unsupported claims continue to be rejected.
    
    **Property**: For claim with no supporting evidence, function returns False.
    
    **Expected on UNFIXED code**: PASS (baseline behavior works)
    **Expected on FIXED code**: PASS (behavior preserved)
    
    **Validates: Requirements 3.1**
    """

    def test_claim_without_any_evidence(self):
        """Claim without any matching tool evidence should be rejected."""
        claim = "Database migration completed"
        evidence = [
            (
                "execute_bash",
                {"command": "echo 'hello'"},
                "hello\n"
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (correctly rejects)
        assert result is False, (
            "Claim without supporting evidence should be rejected. "
            "This is existing correct behavior."
        )

    def test_claim_with_empty_evidence(self):
        """Claim with empty evidence list should be rejected."""
        claim = "Files successfully deleted"
        evidence = []
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (correctly rejects)
        assert result is False, (
            "Claim with no evidence should be rejected. "
            "This is existing correct behavior."
        )

    def test_claim_with_no_pass_indicators(self):
        """Claim about tests passing should be rejected when no pass indicators present."""
        claim = "All tests completed successfully"
        evidence = [
            (
                "run_tests",
                {},
                "Test run completed"
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (correctly rejects)
        # The claim doesn't match because "tests completed successfully" is not
        # an exact substring and there's no "passed"/"pass"/"success" in result
        assert result is False, (
            "Claim should be rejected when test result lacks pass indicators. "
            "This is existing correct behavior."
        )

    def test_future_work_claim_unsupported(self):
        """Future work claims should be rejected as unsupported."""
        claim = "Will implement feature X next week"
        evidence = [
            (
                "edit_file",
                {"path": "TODO.md"},
                "# TODO\n- Implement feature X\n"
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (correctly rejects)
        # Note: might pass if substring match is long enough, but typically these
        # are different phrasing
        assert result is False, (
            "Future work claims should not be supported by TODO file. "
            "This is existing correct behavior."
        )

    def test_short_substring_not_matched(self):
        """Short substring (< 8 chars) should not be matched."""
        claim = "success"  # 7 chars
        evidence = [
            (
                "execute_bash",
                {"command": "echo 'test'"},
                "Operation completed with success"
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # Should PASS on unfixed code (correctly rejects short match)
        assert result is False, (
            "Substring shorter than 8 characters should not be matched. "
            "This is existing correct behavior."
        )


class TestFailedOperationsAsBlockersPreserved:
    """Test 2.5: Failed operations without recovery continue as blockers.
    
    **Property**: For failed call without recovery sequence, call appears in
    active_blockers.
    
    **Expected on UNFIXED code**: PASS (baseline behavior works)
    **Expected on FIXED code**: PASS (behavior preserved)
    
    **Validates: Requirements 3.2**
    """

    def test_failed_tool_call_without_recovery(self):
        """Failed tool call without recovery should be in active_blockers."""
        contract = {"blockers": [], "pending_work": []}
        task_context = None
        
        tool_results = [
            {
                "tool": "execute_bash",
                "args": {"command": "make build"},
                "output": json.dumps({
                    "exit_code": 1,
                    "error": "Build failed: syntax error"
                }),
                "call_status": "ERROR",
                "_call_batch": 1
            }
        ]
        
        sections = _extract_issue_sections(contract, task_context, tool_results)
        
        blocker_issues = [item["issue"] for item in sections["active_blockers"]]
        
        # Should PASS on unfixed code (failed call in blockers)
        assert len(blocker_issues) == 1, (
            "Failed tool call without recovery should be in active_blockers. "
            "This is existing correct behavior."
        )
        assert "execute_bash" in blocker_issues[0], (
            "Blocker should reference the failed tool. "
            "This is existing correct behavior."
        )

    def test_timeout_without_confirmation(self):
        """Timeout without confirmation should remain in active_blockers."""
        contract = {"blockers": [], "pending_work": []}
        task_context = None
        
        tool_results = [
            {
                "tool": "git_manage",
                "args": {"action": "push"},
                "output": json.dumps({
                    "status": "timeout",
                    "error": "Push timed out after 120 seconds"
                }),
                "call_status": "ERROR",
                "_call_batch": 1
            },
            # No follow-up status or confirmation - timeout should remain blocker
        ]
        
        sections = _extract_issue_sections(contract, task_context, tool_results)
        
        blocker_issues = [item["issue"] for item in sections["active_blockers"]]
        
        # Should PASS on unfixed code (timeout in blockers)
        assert len(blocker_issues) == 1, (
            "Timeout without confirmation should remain in active_blockers. "
            "This is existing correct behavior."
        )
        assert "git_manage" in blocker_issues[0], (
            "Blocker should reference git_manage. "
            "This is existing correct behavior."
        )

    def test_same_tool_retry_recovery_still_works(self):
        """Same-tool retry recovery should continue working."""
        contract = {"blockers": [], "pending_work": []}
        task_context = None
        
        # Failed call followed by same tool success in later batch
        tool_results = [
            {
                "tool": "execute_bash",
                "args": {"command": "npm install"},
                "output": "Error: network timeout",
                "call_status": "ERROR",
                "_call_batch": 1
            },
            {
                "tool": "execute_bash",
                "args": {"command": "npm install"},
                "output": "Successfully installed 42 packages",
                "call_status": "SUCCESS",
                "_call_batch": 2
            }
        ]
        
        sections = _extract_issue_sections(contract, task_context, tool_results)
        
        blocker_issues = [item["issue"] for item in sections["active_blockers"]]
        resolved_issues = [item["issue"] for item in sections["resolved_issues"]]
        
        # Should PASS on unfixed code (existing same-tool recovery works)
        assert len(blocker_issues) == 0, (
            "Same-tool retry recovery should move issue to resolved_issues. "
            "This is existing correct behavior that must be preserved."
        )
        assert len(resolved_issues) == 1, (
            "Failed call with same-tool retry should be in resolved_issues. "
            "This is existing correct behavior."
        )

    def test_multiple_unrecovered_failures(self):
        """Multiple unrecovered failures should all be in active_blockers."""
        contract = {"blockers": [], "pending_work": []}
        task_context = None
        
        tool_results = [
            {
                "tool": "execute_bash",
                "args": {"command": "make test"},
                "output": "Error: tests failed",
                "call_status": "ERROR",
                "_call_batch": 1
            },
            {
                "tool": "execute_bash",
                "args": {"command": "make lint"},
                "output": "Error: linting failed",
                "call_status": "ERROR",
                "_call_batch": 2
            }
        ]
        
        sections = _extract_issue_sections(contract, task_context, tool_results)
        
        blocker_issues = [item["issue"] for item in sections["active_blockers"]]
        
        # Should PASS on unfixed code (both failures in blockers)
        assert len(blocker_issues) == 2, (
            "Multiple unrecovered failures should all be in active_blockers. "
            "This is existing correct behavior."
        )

    def test_contract_blockers_preserved(self):
        """Blockers from contract should be preserved in active_blockers."""
        contract = {
            "blockers": ["Existing blocker from contract"],
            "pending_work": []
        }
        task_context = None
        tool_results = []
        
        sections = _extract_issue_sections(contract, task_context, tool_results)
        
        blocker_issues = [item["issue"] for item in sections["active_blockers"]]
        
        # Should PASS on unfixed code (contract blockers preserved)
        assert len(blocker_issues) == 1, (
            "Blockers from contract should be preserved. "
            "This is existing correct behavior."
        )
        assert "Existing blocker from contract" in blocker_issues[0], (
            "Contract blocker should appear in active_blockers. "
            "This is existing correct behavior."
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
