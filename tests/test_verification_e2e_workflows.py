"""
End-to-end integration tests for verification evidence bug fixes.

These tests simulate complete agent loop workflows with tool calls,
verification updates, state reconciliation, and evaluator input generation.
They mock tool results and verify the complete pipeline works correctly.

Tests cover:
- Full Git workflow with commit timeout recovery
- Verification with branch tracking after push
- Multiple recovery scenarios in single conversation
- Verification with paraphrased test results

**Validates: Requirements 1.2, 1.3, 1.4, 2.2, 2.3, 2.4, 2.5**
"""

import json
from unittest.mock import Mock, patch

import pytest


class TestFullGitWorkflowIntegration:
    """Test complete Git workflows with timeout recovery and verification.
    
    **Validates: Requirements 1.3, 2.3, 2.5**
    """

    def test_git_workflow_with_commit_timeout_recovery(self):
        """Test 6.1: Full Git workflow with commit timeout recovery.
        
        Simulates agent loop:
        1. git add → success
        2. git commit → timeout
        3. git status → clean worktree (confirms commit completed)
        4. git log → shows commit hash (confirms commit exists)
        5. Agent updates verification with commit hash and clean status
        
        Asserts:
        - Verification entries are kept (not omitted)
        - Timeout appears in resolved_issues (not active_blockers)
        - Evaluator receives correct state (empty blockers, populated Git facts)
        
        **Validates: Requirements 1.3, 2.3, 2.5**
        """
        from agent_backend.app.agent.loop import _verification_item_supported
        from agent_backend.app.agent.goals import _extract_issue_sections
        
        # 1. Simulate git add → success
        git_add_result = {
            "tool": "git_manage",
            "args": {"action": "add", "files": ["file.py"]},
            "output": json.dumps({"success": True, "staged": ["file.py"]}),
            "call_status": "SUCCESS",
            "_call_batch": 1,
        }
        
        # 2. Simulate git commit → timeout (120s)
        git_commit_timeout = {
            "tool": "git_manage",
            "args": {"action": "commit", "message": "Add feature X"},
            "output": "Error: Command timed out after 120 seconds",
            "call_status": "ERROR",
            "_call_batch": 2,
        }
        
        # 3. Simulate git status → clean (commit actually completed)
        git_status_clean = {
            "tool": "git_manage",
            "args": {"action": "status"},
            "output": json.dumps({
                "clean": True,
                "branch": "main",
                "changes": [],
                "modified": [],
            }),
            "call_status": "SUCCESS",
            "_call_batch": 3,
        }
        
        # 4. Simulate git log → shows commit
        git_log_result = {
            "tool": "git_manage",
            "args": {"action": "log"},
            "output": json.dumps({
                "commits": [
                    {
                        "hash": "97c8dec",
                        "message": "Add feature X",
                        "author": "Agent",
                        "timestamp": "2024-01-15T10:30:00Z",
                    }
                ]
            }),
            "call_status": "SUCCESS",
            "_call_batch": 4,
        }
        
        # Build tool results history
        tool_results = [
            git_add_result,
            git_commit_timeout,
            git_status_clean,
            git_log_result,
        ]
        
        # 5. Test state reconciliation
        issue_sections = _extract_issue_sections(
            contract={},
            task_context=None,
            tool_results=tool_results,
        )
        
        # Assert timeout is in resolved_issues, not active_blockers
        assert len(issue_sections["active_blockers"]) == 0, (
            "Timeout should not be in active_blockers after recovery confirmation"
        )
        
        assert len(issue_sections["resolved_issues"]) > 0, (
            "Timeout should be in resolved_issues after status/log confirm success"
        )
        
        # Find the resolved timeout issue
        timeout_resolved = None
        for issue in issue_sections["resolved_issues"]:
            if "timed out" in issue["issue"].lower():
                timeout_resolved = issue
                break
        
        assert timeout_resolved is not None, "Timeout issue should be marked as resolved"
        
        # Verify recovery type is multi-tool confirmation
        evidence = timeout_resolved.get("supporting_evidence", {})
        assert evidence.get("recovery_type") == "multi_tool_confirmation", (
            "Recovery should be marked as multi_tool_confirmation"
        )
        
        # Verify confirmation call is either status or log
        confirmation_call = evidence.get("confirmation_call", {})
        confirmation_tool = confirmation_call.get("tool", "")
        assert confirmation_tool == "git_manage", "Confirmation should be git_manage"
        
        # 6. Test verification entries are accepted
        # Build evidence from successful tool calls (not the timeout)
        verification_evidence = [
            ("git_manage", {"action": "status"}, git_status_clean["output"]),
            ("git_manage", {"action": "log"}, git_log_result["output"]),
        ]
        
        # Agent updates verification with commit hash
        commit_hash_claim = "Commit created: 97c8dec"
        assert _verification_item_supported(commit_hash_claim, verification_evidence), (
            "Commit hash claim should be supported by git log output"
        )
        
        # Agent updates verification with clean status
        clean_claim = "Working tree is clean"
        assert _verification_item_supported(clean_claim, verification_evidence), (
            "Clean worktree claim should be supported by git status output"
        )
        
        # 7. Verify evaluator would receive correct state
        # Active blockers should be empty
        # Git facts should be populated from successful operations
        assert len(issue_sections["active_blockers"]) == 0, (
            "Evaluator should receive empty active_blockers"
        )
        
        # The resolved issue should reference the confirming operations
        assert confirmation_call.get("output"), (
            "Evaluator should have access to confirmation evidence"
        )

    def test_git_workflow_timeout_without_recovery(self):
        """Test that timeout remains a blocker if no confirmation found.
        
        Simulates:
        1. git commit → timeout
        2. No subsequent status or log to confirm
        
        Asserts:
        - Timeout remains in active_blockers
        - Not moved to resolved_issues
        
        **Validates: Requirements 3.2**
        """
        from agent_backend.app.agent.goals import _extract_issue_sections
        
        # git commit → timeout
        git_commit_timeout = {
            "tool": "git_manage",
            "args": {"action": "commit", "message": "Add feature X"},
            "output": "Error: Command timed out after 120 seconds",
            "call_status": "ERROR",
            "_call_batch": 1,
        }
        
        tool_results = [git_commit_timeout]
        
        issue_sections = _extract_issue_sections(
            contract={},
            task_context=None,
            tool_results=tool_results,
        )
        
        # Assert timeout remains a blocker
        assert len(issue_sections["active_blockers"]) == 1, (
            "Timeout without recovery should remain in active_blockers"
        )
        
        assert len(issue_sections["resolved_issues"]) == 0, (
            "Timeout without recovery should NOT be in resolved_issues"
        )
        
        blocker = issue_sections["active_blockers"][0]
        assert "timed out" in blocker["issue"].lower(), (
            "Blocker should reference the timeout"
        )


class TestBranchTrackingIntegration:
    """Test verification with branch tracking after push.
    
    **Validates: Requirements 1.2, 2.2**
    """

    def test_verification_with_branch_tracking_after_push(self):
        """Test 6.2: Verification with branch tracking after push.
        
        Simulates:
        1. git commit → success
        2. git push → success
        3. git status → shows "ahead by N commits"
        4. Agent updates verification with branch tracking info
        
        Asserts:
        - Verification entry accepted
        - Git facts populated correctly for evaluator
        
        **Validates: Requirements 1.2, 2.2**
        """
        from agent_backend.app.agent.loop import _verification_item_supported
        
        # 1. git commit → success
        git_commit_result = {
            "tool": "git_manage",
            "args": {"action": "commit", "message": "Add feature"},
            "output": json.dumps({"hash": "abc1234", "success": True}),
            "call_status": "SUCCESS",
        }
        
        # 2. git push → success
        git_push_result = {
            "tool": "git_manage",
            "args": {"action": "push", "branch": "feature-branch"},
            "output": json.dumps({"success": True, "pushed": "feature-branch"}),
            "call_status": "SUCCESS",
        }
        
        # 3. git status → shows tracking info
        git_status_tracking = {
            "tool": "git_manage",
            "args": {"action": "status"},
            "output": json.dumps({
                "branch": "feature-branch",
                "tracking": "origin/feature-branch",
                "ahead": 8,
                "behind": 0,
                "clean": True,
            }),
            "call_status": "SUCCESS",
        }
        
        # Build evidence
        evidence = [
            ("git_manage", {"action": "commit"}, git_commit_result["output"]),
            ("git_manage", {"action": "push"}, git_push_result["output"]),
            ("git_manage", {"action": "status"}, git_status_tracking["output"]),
        ]
        
        # 4. Test verification claims with various phrasings
        tracking_claims = [
            "Branch ahead of origin by eight commits",
            "Branch ahead of origin by 8 commits",
            "Branch tracking origin/feature-branch, ahead by 8",
            "8 commits ahead of origin",
        ]
        
        for claim in tracking_claims:
            result = _verification_item_supported(claim, evidence)
            assert result is True, (
                f"Claim '{claim}' should be supported by git status tracking output"
            )
        
        # Test with wrong numbers should not match
        wrong_claims = [
            "Branch ahead of origin by 3 commits",  # Wrong count
            "Branch ahead of origin by 15 commits",  # Wrong count
        ]
        
        for claim in wrong_claims:
            result = _verification_item_supported(claim, evidence)
            # Note: fuzzy matching allows ±1, so 7 or 9 would match, but 3 or 15 should not
            assert result is False, (
                f"Claim '{claim}' should NOT be supported (wrong commit count)"
            )

    def test_branch_tracking_text_format(self):
        """Test branch tracking verification with text format status output.
        
        Simulates git status returning text format instead of JSON.
        
        **Validates: Requirements 1.2, 2.2**
        """
        from agent_backend.app.agent.loop import _verification_item_supported
        
        # git status → text format
        git_status_text = {
            "tool": "git_manage",
            "args": {"action": "status"},
            "output": """On branch feature-branch
Your branch is ahead of 'origin/feature-branch' by 8 commits.
  (use "git push" to publish your local commits)

nothing to commit, working tree clean""",
            "call_status": "SUCCESS",
        }
        
        evidence = [
            ("git_manage", {"action": "status"}, git_status_text["output"]),
        ]
        
        # Test various claims
        claims = [
            "Branch ahead of origin by eight commits",
            "Branch ahead of origin by 8 commits",
            "ahead of origin/feature-branch by 8 commits",
        ]
        
        for claim in claims:
            result = _verification_item_supported(claim, evidence)
            assert result is True, (
                f"Claim '{claim}' should be supported by text format git status"
            )

    def test_branch_tracking_behind(self):
        """Test branch tracking when branch is behind origin.
        
        **Validates: Requirements 1.2, 2.2**
        """
        from agent_backend.app.agent.loop import _verification_item_supported
        
        git_status_behind = {
            "tool": "git_manage",
            "args": {"action": "status"},
            "output": json.dumps({
                "branch": "main",
                "tracking": "origin/main",
                "ahead": 0,
                "behind": 5,
                "clean": True,
            }),
            "call_status": "SUCCESS",
        }
        
        evidence = [
            ("git_manage", {"action": "status"}, git_status_behind["output"]),
        ]
        
        # Test "behind" claims
        behind_claims = [
            "Branch behind origin by 5 commits",
            "Branch behind origin by five commits",
            "5 commits behind origin/main",
        ]
        
        for claim in behind_claims:
            result = _verification_item_supported(claim, evidence)
            assert result is True, (
                f"Claim '{claim}' should be supported for 'behind' tracking"
            )
        
        # "ahead" claims should not match when branch is behind
        ahead_claim = "Branch ahead of origin by 5 commits"
        result = _verification_item_supported(ahead_claim, evidence)
        assert result is False, (
            "Ahead claim should not match when branch is behind"
        )


class TestMultipleRecoveryScenarios:
    """Test multiple recovery scenarios in single conversation.
    
    **Validates: Requirements 2.3, 2.5**
    """

    def test_multiple_recovery_scenarios_in_conversation(self):
        """Test 6.3: Multiple recovery scenarios in single conversation.
        
        Simulates complex sequence:
        1. commit timeout → add retry → status confirms → log confirms
        2. push error → status confirms tracking established
        
        Asserts:
        - All recovered failures in resolved_issues
        - Only unrecovered failures in active_blockers
        - No contradictory state sent to evaluator
        
        **Validates: Requirements 2.3, 2.5**
        """
        from agent_backend.app.agent.goals import _extract_issue_sections
        
        # Scenario 1: Commit timeout with recovery
        commit_timeout = {
            "tool": "git_manage",
            "args": {"action": "commit", "message": "Feature A"},
            "output": "Error: Command timed out after 120 seconds",
            "call_status": "ERROR",
            "_call_batch": 1,
        }
        
        add_retry = {
            "tool": "git_manage",
            "args": {"action": "add", "files": ["file.py"]},
            "output": json.dumps({"success": True}),
            "call_status": "SUCCESS",
            "_call_batch": 2,
        }
        
        status_clean = {
            "tool": "git_manage",
            "args": {"action": "status"},
            "output": json.dumps({"clean": True, "changes": []}),
            "call_status": "SUCCESS",
            "_call_batch": 3,
        }
        
        log_confirms = {
            "tool": "git_manage",
            "args": {"action": "log"},
            "output": json.dumps({
                "commits": [{"hash": "abc123", "message": "Feature A"}]
            }),
            "call_status": "SUCCESS",
            "_call_batch": 4,
        }
        
        # Scenario 2: Push error with recovery
        push_error = {
            "tool": "git_manage",
            "args": {"action": "push", "branch": "main"},
            "output": "Error: failed to push some refs",
            "call_status": "ERROR",
            "_call_batch": 5,
        }
        
        status_tracking = {
            "tool": "git_manage",
            "args": {"action": "status"},
            "output": json.dumps({
                "branch": "main",
                "tracking": "origin/main",
                "ahead": 0,
                "behind": 0,
            }),
            "call_status": "SUCCESS",
            "_call_batch": 6,
        }
        
        # Scenario 3: Unrecovered file operation failure
        file_error = {
            "tool": "file_read",
            "args": {"path": "nonexistent.txt"},
            "output": "Error: File not found",
            "call_status": "ERROR",
            "_call_batch": 7,
        }
        
        # Build complete tool history
        tool_results = [
            commit_timeout,
            add_retry,
            status_clean,
            log_confirms,
            push_error,
            status_tracking,
            file_error,
        ]
        
        # Extract issue sections
        issue_sections = _extract_issue_sections(
            contract={},
            task_context=None,
            tool_results=tool_results,
        )
        
        # Assert recovered issues
        resolved = issue_sections["resolved_issues"]
        active = issue_sections["active_blockers"]
        
        # Commit timeout should be resolved
        commit_resolved = any(
            "timed out" in issue["issue"].lower() and "commit" in issue["issue"].lower()
            for issue in resolved
        )
        assert commit_resolved, "Commit timeout should be in resolved_issues"
        
        # Push error should be resolved
        push_resolved = any(
            "push" in issue["issue"].lower() for issue in resolved
        )
        assert push_resolved, "Push error should be in resolved_issues"
        
        # File error should remain active
        file_active = any(
            "file_read" in issue["issue"].lower() for issue in active
        )
        assert file_active, "File error should remain in active_blockers"
        
        # Verify no contradictory state
        # Commit and push should NOT be in active blockers
        commit_active = any(
            "timed out" in issue["issue"].lower() and "commit" in issue["issue"].lower()
            for issue in active
        )
        assert not commit_active, "Commit timeout should NOT be in active_blockers"
        
        push_active = any(
            "push" in issue["issue"].lower() and "failed to push" in issue["issue"].lower()
            for issue in active
        )
        assert not push_active, "Push error should NOT be in active_blockers"
        
        # Verify evidence structure
        for issue in resolved:
            if "commit" in issue["issue"].lower() or "push" in issue["issue"].lower():
                evidence = issue.get("supporting_evidence", {})
                assert evidence.get("recovery_type") == "multi_tool_confirmation", (
                    f"Resolved issue should have recovery_type: {issue['issue']}"
                )
                assert evidence.get("confirmation_call"), (
                    f"Resolved issue should have confirmation_call: {issue['issue']}"
                )

    def test_partial_recovery_sequence(self):
        """Test recovery when only some operations are confirmed.
        
        Simulates:
        1. Operation A fails → recovered
        2. Operation B fails → not recovered
        
        **Validates: Requirements 2.3, 3.2**
        """
        from agent_backend.app.agent.goals import _extract_issue_sections
        
        # Operation A: commit fails but recovered
        commit_fail = {
            "tool": "git_manage",
            "args": {"action": "commit", "message": "Fix bug"},
            "output": "Error: timeout",
            "call_status": "ERROR",
            "_call_batch": 1,
        }
        
        status_confirms_a = {
            "tool": "git_manage",
            "args": {"action": "status"},
            "output": json.dumps({"clean": True}),
            "call_status": "SUCCESS",
            "_call_batch": 2,
        }
        
        # Operation B: push fails, not recovered
        push_fail = {
            "tool": "git_manage",
            "args": {"action": "push"},
            "output": "Error: rejected",
            "call_status": "ERROR",
            "_call_batch": 3,
        }
        
        tool_results = [commit_fail, status_confirms_a, push_fail]
        
        issue_sections = _extract_issue_sections(
            contract={},
            task_context=None,
            tool_results=tool_results,
        )
        
        # Commit should be resolved
        assert any(
            "commit" in issue["issue"].lower()
            for issue in issue_sections["resolved_issues"]
        ), "Commit should be in resolved_issues"
        
        # Push should be active blocker
        assert any(
            "push" in issue["issue"].lower()
            for issue in issue_sections["active_blockers"]
        ), "Push should be in active_blockers"


class TestParaphrasedTestResults:
    """Test verification with paraphrased test results.
    
    **Validates: Requirements 1.4, 2.4**
    """

    def test_paraphrased_test_results_verification(self):
        """Test 6.4: Verification with paraphrased test results.
        
        Simulates:
        - run_tests returns "✓ 24 passed in 1.23s"
        - Agent updates verification with "All 24 tests passing"
        
        Asserts:
        - Verification entry accepted (semantic match)
        - Test facts populated for evaluator
        
        **Validates: Requirements 1.4, 2.4**
        """
        from agent_backend.app.agent.loop import _verification_item_supported
        
        # run_tests tool result
        test_result = {
            "tool": "run_tests",
            "args": {},
            "output": "✓ 24 passed in 1.23s",
            "call_status": "SUCCESS",
        }
        
        evidence = [
            ("run_tests", {}, test_result["output"]),
        ]
        
        # Various paraphrased claims
        paraphrased_claims = [
            "All 24 tests passing",
            "24 tests passed",
            "Tests passed (24 total)",
            "All twenty-four tests passing",
            "Test suite passed with 24 tests",
        ]
        
        for claim in paraphrased_claims:
            result = _verification_item_supported(claim, evidence)
            assert result is True, (
                f"Paraphrased claim '{claim}' should be accepted"
            )
        
        # Claims with wrong information should not match
        wrong_claims = [
            "All 30 tests passing",  # Wrong count
            "Tests failed",  # Wrong status
            "50% tests passing",  # Wrong metric
        ]
        
        for claim in wrong_claims:
            result = _verification_item_supported(claim, evidence)
            assert result is False, (
                f"Incorrect claim '{claim}' should NOT be accepted"
            )

    def test_multiple_test_formats(self):
        """Test paraphrased verification works with various test output formats.
        
        **Validates: Requirements 1.4, 2.4**
        """
        from agent_backend.app.agent.loop import _verification_item_supported
        
        test_formats = [
            {
                "format": "pytest",
                "output": "========================= 24 passed in 1.23s =========================",
                "claims": [
                    "All 24 tests passing",
                    "Tests passed",
                    "24 tests successful",
                ],
            },
            {
                "format": "unittest",
                "output": "Ran 24 tests in 1.230s\n\nOK",
                "claims": [
                    "All 24 tests passing",
                    "Tests OK",
                    "24 tests completed successfully",
                ],
            },
            {
                "format": "jest",
                "output": "Tests:       24 passed, 24 total\nTime:        1.23s",
                "claims": [
                    "All 24 tests passing",
                    "24/24 tests passed",
                ],
            },
            {
                "format": "go test",
                "output": "PASS\nok      package    1.230s\n24 tests",
                "claims": [
                    "All tests passing",
                    "Tests passed",
                ],
            },
        ]
        
        for scenario in test_formats:
            evidence = [("run_tests", {}, scenario["output"])]
            
            for claim in scenario["claims"]:
                result = _verification_item_supported(claim, evidence)
                assert result is True, (
                    f"Format '{scenario['format']}': "
                    f"Claim '{claim}' should be supported by output '{scenario['output']}'"
                )

    def test_word_numbers_in_test_results(self):
        """Test that word numbers are correctly normalized in test results.
        
        **Validates: Requirements 2.4**
        """
        from agent_backend.app.agent.loop import (
            _verification_item_supported,
            _normalize_numbers,
        )
        
        # Test number normalization helper
        test_cases = [
            ("eight commits", "8 commits"),
            ("twenty-four tests", "24 tests"),
            ("three files", "3 files"),
            ("one test", "1 test"),
            ("zero failures", "0 failures"),
        ]
        
        for input_text, expected in test_cases:
            normalized = _normalize_numbers(input_text)
            assert expected in normalized or expected.replace(" ", "") in normalized.replace(" ", ""), (
                f"Normalization failed: '{input_text}' should contain '{expected}'"
            )
        
        # Test verification with word numbers
        evidence = [("run_tests", {}, "✓ 24 passed in 1.23s")]
        
        word_number_claims = [
            "All twenty-four tests passing",
            "twenty-four tests passed",
        ]
        
        for claim in word_number_claims:
            result = _verification_item_supported(claim, evidence)
            assert result is True, (
                f"Claim with word numbers '{claim}' should be accepted"
            )


class TestEndToEndVerificationPipeline:
    """Test complete verification pipeline from tool execution to evaluator input.
    
    **Validates: Requirements 2.3, 2.4, 2.5**
    """

    def test_complete_pipeline_with_verification_and_state(self):
        """Test complete pipeline: tools → verification → state → evaluator.
        
        Simulates realistic agent workflow:
        1. Execute multiple tools (some fail, some succeed)
        2. Update verification with results
        3. State reconciliation identifies recoveries
        4. Evaluator receives consistent state
        
        **Validates: Requirements 2.3, 2.4, 2.5**
        """
        from agent_backend.app.agent.loop import _verification_item_supported
        from agent_backend.app.agent.goals import _extract_issue_sections
        
        # Build realistic tool execution history
        tool_results = [
            # Initial commit fails
            {
                "tool": "git_manage",
                "args": {"action": "commit", "message": "Implement feature"},
                "output": "Error: timeout after 120s",
                "call_status": "ERROR",
                "_call_batch": 1,
            },
            # Status confirms commit completed
            {
                "tool": "git_manage",
                "args": {"action": "status"},
                "output": json.dumps({"clean": True, "branch": "main"}),
                "call_status": "SUCCESS",
                "_call_batch": 2,
            },
            # Log shows commit
            {
                "tool": "git_manage",
                "args": {"action": "log"},
                "output": json.dumps({
                    "commits": [
                        {"hash": "abc1234", "message": "Implement feature"}
                    ]
                }),
                "call_status": "SUCCESS",
                "_call_batch": 3,
            },
            # Run tests
            {
                "tool": "run_tests",
                "args": {},
                "output": "✓ 24 passed in 1.23s",
                "call_status": "SUCCESS",
                "_call_batch": 4,
            },
        ]
        
        # Extract state
        issue_sections = _extract_issue_sections(
            contract={},
            task_context=None,
            tool_results=tool_results,
        )
        
        # Verify state reconciliation
        assert len(issue_sections["active_blockers"]) == 0, (
            "No active blockers after recovery"
        )
        assert len(issue_sections["resolved_issues"]) > 0, (
            "Timeout should be in resolved_issues"
        )
        
        # Build verification evidence (only successful operations)
        verification_evidence = [
            ("git_manage", {"action": "status"}, tool_results[1]["output"]),
            ("git_manage", {"action": "log"}, tool_results[2]["output"]),
            ("run_tests", {}, tool_results[3]["output"]),
        ]
        
        # Test verification claims
        verification_claims = [
            ("Working tree is clean", True),
            ("Commit abc1234 created", True),
            ("All 24 tests passing", True),
            ("Database migration completed", False),  # Unsupported
        ]
        
        for claim, should_match in verification_claims:
            result = _verification_item_supported(claim, verification_evidence)
            assert result == should_match, (
                f"Claim '{claim}' should {'be supported' if should_match else 'NOT be supported'}"
            )
        
        # Verify evaluator receives consistent state
        # - Empty blockers
        # - Verification supported by Git/test facts
        # - Resolved issues documented
        assert len(issue_sections["active_blockers"]) == 0
        assert len(issue_sections["resolved_issues"]) > 0
        
        # Verify evidence structure for resolved issues
        for issue in issue_sections["resolved_issues"]:
            evidence = issue.get("supporting_evidence", {})
            if evidence.get("recovery_type") == "multi_tool_confirmation":
                assert evidence.get("confirmation_call"), (
                    "Resolved issue should have confirmation_call"
                )
                assert evidence.get("failed_call"), (
                    "Resolved issue should reference failed_call"
                )

    def test_evaluator_receives_no_contradictory_state(self):
        """Test that evaluator never receives contradictory state.
        
        Verifies:
        - If verification claims Git facts, blockers should be empty
        - If blockers contain Git errors, verification should not claim success
        - Resolved issues should not appear in active blockers
        
        **Validates: Requirements 2.5**
        """
        from agent_backend.app.agent.goals import _extract_issue_sections
        
        # Scenario: Commit timeout recovered
        tool_results = [
            {
                "tool": "git_manage",
                "args": {"action": "commit"},
                "output": "Error: timeout",
                "call_status": "ERROR",
                "_call_batch": 1,
            },
            {
                "tool": "git_manage",
                "args": {"action": "status"},
                "output": json.dumps({"clean": True}),
                "call_status": "SUCCESS",
                "_call_batch": 2,
            },
        ]
        
        issue_sections = _extract_issue_sections(
            contract={},
            task_context=None,
            tool_results=tool_results,
        )
        
        # Extract all issue texts
        active_issues = [
            issue["issue"].lower() for issue in issue_sections["active_blockers"]
        ]
        resolved_issues = [
            issue["issue"].lower() for issue in issue_sections["resolved_issues"]
        ]
        
        # No issue should appear in both lists
        for active in active_issues:
            assert active not in resolved_issues, (
                f"Issue should not be in both active and resolved: {active}"
            )
        
        # If commit timeout is resolved, it should not be in active
        commit_timeout_in_active = any(
            "commit" in issue and "timeout" in issue for issue in active_issues
        )
        commit_timeout_in_resolved = any(
            "commit" in issue and "timeout" in issue for issue in resolved_issues
        )
        
        if commit_timeout_in_resolved:
            assert not commit_timeout_in_active, (
                "Commit timeout should not be in active_blockers if resolved"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
