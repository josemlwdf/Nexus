"""Bug condition exploration tests for verification evidence recognition.

CRITICAL: These tests are designed to FAIL on unfixed code. This is EXPECTED behavior.
When these tests fail, they confirm the bugs exist and provide counterexamples.
DO NOT attempt to fix the tests or the code when they fail.

These tests encode the expected behavior after the fix is implemented.
They will pass once the verification evidence matching is enhanced.

**Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5**
"""

import json

import pytest
from agent_backend.app.agent.goals import _extract_issue_sections
from agent_backend.app.agent.loop import _verification_item_supported


class TestGitLogCommitHashEvidence:
    """Test 1.1: Git log commit hash evidence is rejected despite being present.
    
    **Property**: For commit hash in claim and git log result, 
    _verification_item_supported returns True.
    
    **Expected on UNFIXED code**: FAILURE (function returns False incorrectly)
    **Expected on FIXED code**: PASS (function returns True)
    
    **Validates: Requirements 1.1, 2.1**
    """

    def test_commit_hash_in_log_json_format(self):
        """Commit hash claim should be supported by git log JSON output."""
        claim = "Commit created: 97c8dec"
        evidence = [
            (
                "git_manage",
                {"action": "log"},
                json.dumps({
                    "commits": [
                        {
                            "hash": "97c8dec1a3b2f4e5d6c7a8b9c0d1e2f3a4b5c6d7",
                            "message": "Add feature",
                            "author": "Test User",
                            "timestamp": "2024-01-15 10:30:00"
                        }
                    ]
                })
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # This will FAIL on unfixed code (returns False)
        # This should PASS on fixed code (returns True)
        assert result is True, (
            "Git commit hash in claim should be supported by git log output "
            "containing that hash. EXPECTED TO FAIL ON UNFIXED CODE."
        )

    def test_commit_hash_in_log_text_format(self):
        """Commit hash claim should be supported by git log text output."""
        claim = "Commit abc1234 created"
        evidence = [
            (
                "git_manage",
                {"action": "log"},
                """commit abc1234567890abcdef1234567890abcdef12
Author: Test User <test@example.com>
Date:   Mon Jan 15 10:30:00 2024 -0500

    Add feature
"""
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # This will FAIL on unfixed code (returns False)
        # This should PASS on fixed code (returns True)
        assert result is True, (
            "Git commit hash in claim should be supported by git log text output "
            "containing that hash. EXPECTED TO FAIL ON UNFIXED CODE."
        )

    def test_short_commit_hash_matches_full_hash(self):
        """Short commit hash (7 chars) should match full hash in log output."""
        claim = "Commit 97c8dec created"
        evidence = [
            (
                "git_manage",
                {"action": "log"},
                json.dumps({
                    "commits": [
                        {
                            "hash": "97c8dec1a3b2f4e5d6c7a8b9c0d1e2f3a4b5c6d7",
                            "message": "Add feature"
                        }
                    ]
                })
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # This will FAIL on unfixed code (returns False)
        # This should PASS on fixed code (returns True)
        assert result is True, (
            "Short commit hash should match prefix of full hash in log output. "
            "EXPECTED TO FAIL ON UNFIXED CODE."
        )


class TestGitStatusBranchTrackingEvidence:
    """Test 1.2: Git status branch tracking evidence is rejected despite being present.
    
    **Property**: For branch tracking info in claim and git status result,
    _verification_item_supported returns True.
    
    **Expected on UNFIXED code**: FAILURE (function returns False incorrectly)
    **Expected on FIXED code**: PASS (function returns True)
    
    **Validates: Requirements 1.2, 2.2**
    """

    def test_branch_ahead_word_number_json_format(self):
        """Branch ahead claim with word number should be supported by status JSON."""
        claim = "Branch ahead of origin by eight commits"
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                json.dumps({
                    "branch": "main",
                    "tracking": "origin/main",
                    "ahead": 8,
                    "behind": 0,
                    "clean": True
                })
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # This will FAIL on unfixed code (returns False)
        # This should PASS on fixed code (returns True)
        assert result is True, (
            "Branch ahead claim with word number 'eight' should be supported by "
            "git status showing ahead=8. EXPECTED TO FAIL ON UNFIXED CODE."
        )

    def test_branch_ahead_digit_number_json_format(self):
        """Branch ahead claim with digit should be supported by status JSON."""
        claim = "Branch ahead of origin by 8 commits"
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                json.dumps({
                    "branch": "main",
                    "tracking": "origin/main",
                    "ahead": 8,
                    "behind": 0
                })
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # This will FAIL on unfixed code (returns False)
        # This should PASS on fixed code (returns True)
        assert result is True, (
            "Branch ahead claim with digit '8' should be supported by "
            "git status showing ahead=8. EXPECTED TO FAIL ON UNFIXED CODE."
        )

    def test_branch_ahead_text_format(self):
        """Branch ahead claim should be supported by status text output."""
        claim = "Branch ahead of origin/main by 3 commits"
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                """On branch main
Your branch is ahead of 'origin/main' by 3 commits.
  (use "git push" to publish your local commits)

nothing to commit, working tree clean
"""
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # This will FAIL on unfixed code (returns False)
        # This should PASS on fixed code (returns True)
        assert result is True, (
            "Branch ahead claim should be supported by git status text output "
            "showing branch tracking. EXPECTED TO FAIL ON UNFIXED CODE."
        )

    def test_branch_behind_word_number(self):
        """Branch behind claim with word number should be supported by status."""
        claim = "Branch behind origin by three commits"
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                json.dumps({
                    "branch": "feature",
                    "tracking": "origin/feature",
                    "ahead": 0,
                    "behind": 3
                })
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # This will FAIL on unfixed code (returns False)
        # This should PASS on fixed code (returns True)
        assert result is True, (
            "Branch behind claim with word number 'three' should be supported by "
            "git status showing behind=3. EXPECTED TO FAIL ON UNFIXED CODE."
        )


class TestTimeoutRecoverySequence:
    """Test 1.3: Timeout operations remain as blockers after confirmation.
    
    **Property**: For failed commit → status=clean → log=has_commit sequence,
    timeout moves to resolved_issues.
    
    **Expected on UNFIXED code**: FAILURE (timeout remains in active_blockers)
    **Expected on FIXED code**: PASS (timeout in resolved_issues)
    
    **Validates: Requirements 1.3, 2.3, 2.5**
    """

    def test_commit_timeout_recovered_by_status_and_log(self):
        """Commit timeout should be resolved when status shows clean and log shows commit."""
        contract = {"blockers": [], "pending_work": []}
        task_context = None
        
        # Sequence: commit timeout → status shows clean → log shows commit
        tool_results = [
            {
                "tool": "git_manage",
                "args": {"action": "commit", "message": "Add feature"},
                "output": json.dumps({
                    "status": "timeout",
                    "error": "Command timed out after 120 seconds"
                }),
                "call_status": "ERROR",
                "_call_batch": 1
            },
            {
                "tool": "git_manage",
                "args": {"action": "status"},
                "output": json.dumps({
                    "branch": "main",
                    "clean": True,
                    "changes": [],
                    "uncommitted_changes": 0
                }),
                "call_status": "SUCCESS",
                "_call_batch": 2
            },
            {
                "tool": "git_manage",
                "args": {"action": "log"},
                "output": json.dumps({
                    "commits": [
                        {
                            "hash": "abc1234567890abcdef",
                            "message": "Add feature",
                            "timestamp": "2024-01-15 10:30:00"
                        }
                    ]
                }),
                "call_status": "SUCCESS",
                "_call_batch": 3
            }
        ]
        
        sections = _extract_issue_sections(contract, task_context, tool_results)
        
        # On unfixed code: timeout will be in active_blockers
        # On fixed code: timeout should be in resolved_issues
        blocker_issues = [item["issue"] for item in sections["active_blockers"]]
        resolved_issues = [item["issue"] for item in sections["resolved_issues"]]
        
        # This will FAIL on unfixed code (timeout in active_blockers)
        # This should PASS on fixed code (timeout in resolved_issues)
        assert len(blocker_issues) == 0, (
            f"Commit timeout should be resolved when git status shows clean and "
            f"git log shows commit. Found active_blockers: {blocker_issues}. "
            f"EXPECTED TO FAIL ON UNFIXED CODE."
        )
        
        assert any("git_manage" in issue and ("timeout" in issue.lower() or "timed out" in issue.lower())
                   for issue in resolved_issues), (
            f"Commit timeout should appear in resolved_issues. "
            f"Found resolved_issues: {resolved_issues}. "
            f"EXPECTED TO FAIL ON UNFIXED CODE."
        )

    def test_commit_timeout_recovered_by_status_clean_only(self):
        """Commit timeout should be resolved when status shows clean tree."""
        contract = {"blockers": [], "pending_work": []}
        task_context = None
        
        # Sequence: commit timeout → status shows clean (no uncommitted changes)
        tool_results = [
            {
                "tool": "git_manage",
                "args": {"action": "commit", "message": "Fix bug"},
                "output": json.dumps({
                    "status": "timeout",
                    "error": "Operation timed out"
                }),
                "call_status": "ERROR",
                "_call_batch": 1
            },
            {
                "tool": "git_manage",
                "args": {"action": "status"},
                "output": """On branch main
Your branch is up to date with 'origin/main'.

nothing to commit, working tree clean
""",
                "call_status": "SUCCESS",
                "_call_batch": 2
            }
        ]
        
        sections = _extract_issue_sections(contract, task_context, tool_results)
        
        blocker_issues = [item["issue"] for item in sections["active_blockers"]]
        resolved_issues = [item["issue"] for item in sections["resolved_issues"]]
        
        # This will FAIL on unfixed code (timeout in active_blockers)
        # This should PASS on fixed code (timeout in resolved_issues)
        assert len(blocker_issues) == 0, (
            f"Commit timeout should be resolved when git status shows clean tree. "
            f"Clean tree means commit completed. Found active_blockers: {blocker_issues}. "
            f"EXPECTED TO FAIL ON UNFIXED CODE."
        )
        
        assert any("git_manage" in issue and ("timeout" in issue.lower() or "timed out" in issue.lower())
                   for issue in resolved_issues), (
            f"Commit timeout should appear in resolved_issues. "
            f"Found resolved_issues: {resolved_issues}. "
            f"EXPECTED TO FAIL ON UNFIXED CODE."
        )


class TestParaphrasedDescriptions:
    """Test 1.4: Paraphrased descriptions are rejected despite semantic equivalence.
    
    **Property**: For semantically equivalent claim and tool result,
    _verification_item_supported returns True.
    
    **Expected on UNFIXED code**: FAILURE (paraphrase not recognized)
    **Expected on FIXED code**: PASS (semantic equivalence recognized)
    
    **Validates: Requirements 1.4, 2.4**
    """

    def test_test_count_paraphrase(self):
        """'All 24 tests passing' should match '✓ 24 passed'."""
        claim = "All 24 tests passing"
        evidence = [
            (
                "run_tests",
                {},
                "✓ 24 passed in 1.23s"
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # This will FAIL on unfixed code (returns False)
        # This should PASS on fixed code (returns True)
        assert result is True, (
            "Paraphrased test result 'All 24 tests passing' should be supported by "
            "'✓ 24 passed'. Semantic meaning is equivalent. "
            "EXPECTED TO FAIL ON UNFIXED CODE."
        )

    def test_clean_worktree_synonym(self):
        """'No uncommitted changes' should match 'working tree clean'."""
        claim = "No uncommitted changes"
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                """On branch main
nothing to commit, working tree clean
"""
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # This MAY PASS on unfixed code if exact substring logic catches it
        # But testing semantic equivalence of synonyms
        assert result is True, (
            "Paraphrased status 'No uncommitted changes' should be supported by "
            "'working tree clean'. These are semantic synonyms. "
            "EXPECTED TO FAIL ON UNFIXED CODE."
        )

    def test_number_word_to_digit_normalization(self):
        """'Three files changed' should match '3 files changed'."""
        claim = "Three files changed"
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                json.dumps({
                    "modified": ["file1.py", "file2.py", "file3.py"],
                    "staged": 3
                })
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # This will FAIL on unfixed code (returns False)
        # This should PASS on fixed code (returns True)
        assert result is True, (
            "Word number 'Three' should be normalized to digit '3' for matching. "
            "EXPECTED TO FAIL ON UNFIXED CODE."
        )

    def test_branch_ahead_paraphrase_variations(self):
        """Paraphrased branch status should match."""
        claim = "Ahead of origin/main by 5 commits"
        evidence = [
            (
                "git_manage",
                {"action": "status"},
                """On branch feature
Your branch is ahead of 'origin/main' by 5 commits.

nothing to commit, working tree clean
"""
            )
        ]
        
        result = _verification_item_supported(claim, evidence)
        
        # The claim "ahead of origin/main by 5 commits" is 34 chars
        # It's NOT an exact substring of the result (result has "Your branch is ahead")
        # This will FAIL on unfixed code (returns False)
        # This should PASS on fixed code (returns True)
        assert result is True, (
            "Paraphrased branch status should be semantically matched. "
            "EXPECTED TO FAIL ON UNFIXED CODE."
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
