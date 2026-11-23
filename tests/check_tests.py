#!/usr/bin/env python
"""Check if the test file can be imported and analyzed."""

import sys
import os

# Add the project root to the path
sys.path.insert(0, os.path.dirname(__file__))

try:
    # Try importing the test module
    import tests.test_verification_e2e_workflows as test_module
    
    print("✓ Test module imported successfully")
    
    # List all test classes
    test_classes = [
        name for name in dir(test_module) 
        if name.startswith('Test') and not name.startswith('Test_')
    ]
    
    print(f"\n✓ Found {len(test_classes)} test classes:")
    for cls_name in test_classes:
        cls = getattr(test_module, cls_name)
        methods = [m for m in dir(cls) if m.startswith('test_')]
        print(f"  - {cls_name}: {len(methods)} test methods")
        for method in methods:
            print(f"    • {method}")
    
    # Check for the specific required tests
    required_tests = [
        ("TestFullGitWorkflowIntegration", "test_git_workflow_with_commit_timeout_recovery"),
        ("TestBranchTrackingIntegration", "test_verification_with_branch_tracking_after_push"),
        ("TestMultipleRecoveryScenarios", "test_multiple_recovery_scenarios_in_conversation"),
        ("TestParaphrasedTestResults", "test_paraphrased_test_results_verification"),
    ]
    
    print("\n✓ Checking required tests from task 6:")
    all_found = True
    for class_name, method_name in required_tests:
        if class_name in test_classes:
            cls = getattr(test_module, class_name)
            if hasattr(cls, method_name):
                print(f"  ✓ 6.{required_tests.index((class_name, method_name)) + 1}: {class_name}.{method_name}")
            else:
                print(f"  ✗ 6.{required_tests.index((class_name, method_name)) + 1}: {class_name}.{method_name} - NOT FOUND")
                all_found = False
        else:
            print(f"  ✗ {class_name} - CLASS NOT FOUND")
            all_found = False
    
    if all_found:
        print("\n✅ All required tests for task 6 are present!")
    else:
        print("\n❌ Some required tests are missing!")
        sys.exit(1)
        
except ImportError as e:
    print(f"✗ Failed to import test module: {e}")
    sys.exit(1)
except Exception as e:
    print(f"✗ Error during analysis: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
