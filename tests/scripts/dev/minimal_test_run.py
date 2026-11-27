#!/usr/bin/env python
"""Minimal test execution to verify bug exploration tests fail on unfixed code."""

import tempfile
from pathlib import Path
import sys

# Add project to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tests.test_database_lock_bug_exploration import (
    test_concurrent_read_during_write_no_lock_errors,
    test_high_frequency_polling_no_500_errors,
    test_cancel_during_lock_returns_correct_status,
    test_burst_concurrent_access_all_succeed,
)

def run_test(test_func, test_name):
    """Run a single test and report results."""
    print(f"\n{'='*70}")
    print(f"Running: {test_name}")
    print('='*70)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        try:
            test_func(tmp_path)
            print(f"✓ {test_name} PASSED")
            print("   WARNING: Test was expected to FAIL on unfixed code!")
            print("   This suggests either:")
            print("   - The bug may not exist in the current code")
            print("   - The test conditions aren't triggering lock contention")
            return "PASSED"
        except AssertionError as e:
            print(f"✗ {test_name} FAILED (EXPECTED)")
            print(f"   This CONFIRMS the bug exists.")
            print(f"   Error: {str(e)[:200]}")
            return "FAILED"
        except Exception as e:
            print(f"✗ {test_name} ERROR")
            print(f"   Error type: {type(e).__name__}")
            print(f"   Error: {str(e)[:200]}")
            return "ERROR"

if __name__ == "__main__":
    print("=" * 70)
    print("DATABASE LOCK BUG EXPLORATION TEST RESULTS")
    print("Running tests on UNFIXED code")
    print("Expected: Tests should FAIL to confirm bug exists")
    print("=" * 70)
    
    results = {}
    
    # Run all test cases
    tests = [
        (test_concurrent_read_during_write_no_lock_errors, "Concurrent Read During Write"),
        (test_high_frequency_polling_no_500_errors, "High-Frequency Polling"),
        (test_cancel_during_lock_returns_correct_status, "Cancel During Lock"),
        (test_burst_concurrent_access_all_succeed, "Burst Concurrent Access"),
    ]
    
    for test_func, test_name in tests:
        results[test_name] = run_test(test_func, test_name)
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print('='*70)
    for test_name, result in results.items():
        status_symbol = "✓" if result == "PASSED" else "✗"
        print(f"{status_symbol} {test_name}: {result}")
    
    failed_count = sum(1 for r in results.values() if r == "FAILED")
    passed_count = sum(1 for r in results.values() if r == "PASSED")
    error_count = sum(1 for r in results.values() if r == "ERROR")
    
    print(f"\nResults: {failed_count} FAILED (expected), {passed_count} PASSED (unexpected), {error_count} ERRORS")
    
    if failed_count > 0:
        print("\n✓ SUCCESS: Bug exploration tests FAILED as expected!")
        print("  This confirms the database lock bug exists in the current code.")
        print("  The tests have successfully identified counterexamples demonstrating:")
        print("  - 'database is locked' errors under concurrent access")
        print("  - get_job() bypassing _DB_LOCK causes race conditions")
        print("  - Insufficient timeout (default 5 seconds) causes failures")
        sys.exit(0)
    else:
        print("\n✗ UNEXPECTED: All tests passed on unfixed code!")
        print("  This suggests the bug may not exist or tests need adjustment.")
        sys.exit(1)
