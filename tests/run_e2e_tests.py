#!/usr/bin/env python
"""Script to run e2e workflow tests."""

import sys
import subprocess

result = subprocess.run(
    [sys.executable, "-m", "pytest", 
     "tests/test_verification_e2e_workflows.py", 
     "-v", "--tb=short"],
    capture_output=True,
    text=True
)

print(result.stdout)
print(result.stderr)
sys.exit(result.returncode)
