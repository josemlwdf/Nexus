#!/usr/bin/env python3
"""Simple test runner to verify bug exploration tests fail on unfixed code."""

import json
import sys

# Add the project to the path
sys.path.insert(0, '.')

from agent_backend.app.agent.loop import _verification_item_supported
from agent_backend.app.agent.goals import _extract_issue_sections

def test_1_1_git_log_commit_hash():
    """Test 1.1: Git log commit hash evidence is rejected."""
    print("\n=== Test 1.1: Git Log Commit Hash Evidence ===")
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
    print(f"Claim: {claim}")
    print(f"Result: {result}")
    print(f"Expected on UNFIXED code: False (bug exists)")
    print(f"Expected on FIXED code: True (bug fixed)")
    
    if result is False:
        print("✓ Test FAILED as expected - confirms bug exists!")
        return "FAILED_AS_EXPECTED"
    else:
        print("✗ Test PASSED unexpectedly - bug may already be fixed")
        return "PASSED_UNEXPECTEDLY"

def test_1_2_git_status_branch_tracking():
    """Test 1.2: Git status branch tracking evidence is rejected."""
    print("\n=== Test 1.2: Git Status Branch Tracking Evidence ===")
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
    print(f"Claim: {claim}")
    print(f"Result: {result}")
    print(f"Expected on UNFIXED code: False (bug exists)")
    print(f"Expected on FIXED code: True (bug fixed)")
    
    if result is False:
        print("✓ Test FAILED as expected - confirms bug exists!")
        return "FAILED_AS_EXPECTED"
    else:
        print("✗ Test PASSED unexpectedly - bug may already be fixed")
        return "PASSED_UNEXPECTEDLY"

def test_1_3_timeout_recovery():
    """Test 1.3: Timeout operations remain as blockers after confirmation."""
    print("\n=== Test 1.3: Timeout Recovery Sequence ===")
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
    
    blocker_issues = [item["issue"] for item in sections["active_blockers"]]
    resolved_issues = [item["issue"] for item in sections["resolved_issues"]]
    
    print(f"Active blockers: {blocker_issues}")
    print(f"Resolved issues: {resolved_issues}")
    print(f"Expected on UNFIXED code: timeout in active_blockers (bug exists)")
    print(f"Expected on FIXED code: timeout in resolved_issues (bug fixed)")
    
    has_timeout_blocker = any("timeout" in issue.lower() for issue in blocker_issues)
    has_timeout_resolved = any("timeout" in issue.lower() for issue in resolved_issues)
    
    if has_timeout_blocker and not has_timeout_resolved:
        print("✓ Test FAILED as expected - timeout remains as blocker (bug exists)!")
        return "FAILED_AS_EXPECTED"
    elif not has_timeout_blocker and has_timeout_resolved:
        print("✗ Test PASSED unexpectedly - timeout is resolved (bug may be fixed)")
        return "PASSED_UNEXPECTEDLY"
    else:
        print(f"? Unexpected state: blocker={has_timeout_blocker}, resolved={has_timeout_resolved}")
        return "UNEXPECTED_STATE"

def test_1_4_paraphrased_descriptions():
    """Test 1.4: Paraphrased descriptions are rejected."""
    print("\n=== Test 1.4: Paraphrased Descriptions ===")
    claim = "All 24 tests passing"
    evidence = [
        (
            "run_tests",
            {},
            "✓ 24 passed in 1.23s"
        )
    ]
    
    result = _verification_item_supported(claim, evidence)
    print(f"Claim: {claim}")
    print(f"Result: {result}")
    print(f"Expected on UNFIXED code: False (bug exists)")
    print(f"Expected on FIXED code: True (bug fixed)")
    
    if result is False:
        print("✓ Test FAILED as expected - paraphrase not recognized (bug exists)!")
        return "FAILED_AS_EXPECTED"
    else:
        print("✗ Test PASSED unexpectedly - paraphrase recognized (bug may be fixed)")
        return "PASSED_UNEXPECTEDLY"

if __name__ == "__main__":
    print("=" * 70)
    print("BUG EXPLORATION TESTS")
    print("Running tests on UNFIXED code to confirm bugs exist")
    print("=" * 70)
    
    results = []
    results.append(("Test 1.1 - Git Log Hash", test_1_1_git_log_commit_hash()))
    results.append(("Test 1.2 - Git Status Tracking", test_1_2_git_status_branch_tracking()))
    results.append(("Test 1.3 - Timeout Recovery", test_1_3_timeout_recovery()))
    results.append(("Test 1.4 - Paraphrased Descriptions", test_1_4_paraphrased_descriptions()))
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    for name, result in results:
        print(f"{name}: {result}")
    
    failed_as_expected = sum(1 for _, r in results if r == "FAILED_AS_EXPECTED")
    passed_unexpectedly = sum(1 for _, r in results if r == "PASSED_UNEXPECTEDLY")
    
    print(f"\nTests failed as expected: {failed_as_expected}/4")
    print(f"Tests passed unexpectedly: {passed_unexpectedly}/4")
    
    if failed_as_expected == 4:
        print("\n✓ ALL TESTS FAILED AS EXPECTED - BUGS CONFIRMED!")
        print("These failures provide counterexamples demonstrating the bugs.")
        sys.exit(0)  # Success - bugs confirmed
    else:
        print("\n⚠ Some tests passed unexpectedly - investigate")
        sys.exit(1)
