# This empty conftest.py prevents pytest from loading the heavy backend conftest
# in tests/conftest.py when running TUI tests. The backend conftest imports
# agent_backend.app at module load time, triggering slow litellm imports (10-30s)
# that cause TUI tests to timeout before they even run.
