#!/usr/bin/env python
"""Script to run database lock bug exploration tests."""

import sys
import subprocess

if __name__ == "__main__":
    result = subprocess.run(
        [sys.executable, "-m", "pytest", 
         "tests/test_database_lock_bug_exploration.py", 
         "-v", "--tb=short", "-x"],
        capture_output=True,
        text=True
    )

    print(result.stdout)
    print(result.stderr)
    sys.exit(result.returncode)
