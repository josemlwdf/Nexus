#!/usr/bin/env python
"""Direct test runner for database lock bug exploration."""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Import pytest and run
import pytest

# Run the tests
exit_code = pytest.main([
    "tests/test_database_lock_bug_exploration.py",
    "-v",
    "--tb=short",
    "-x",  # Stop on first failure
    "--no-header",
])

sys.exit(exit_code)
