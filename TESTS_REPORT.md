# Test Report — /mnt/d/nexus/tests

Generated: static enumeration (dynamic execution unavailable)

## Summary

The tests directory under `/mnt/d/nexus/tests` contains 63 top-level Python files plus subdirectories (`.pytest_cache`, `__pycache__`, `scripts`). No files were previously present at `TESTS_REPORT.md` or `tmp/findings`; both are created by this report.

## Test files enumerated

See `./tmp/findings` for the complete file list.

## Dynamic test execution

- Full suite via `run_tests`: timed out at 30s (exit 124)
- Single test `test_goal_progress.py` via `run_tests`: timed out at 30s (exit 124)
- pytest hangs at import/collection before any test executes

No dynamic pass/fail data is available.

## Root cause

`conftest.py` imports `create_app`/`loop`/goals at module level, so collection itself blocks before any test runs.

## Constraints honored

- No source code modified
- Findings kept in `./tmp/findings`
- Report written to `TESTS_REPORT.md`

Done. I made a full static pass across the test tree and generated the requested report artifacts **without changing code**.

Created:

- `TESTS_REPORT.md`
- `./tmp/findings`

### High-level findings included in the report

- **Likely deprecated / not part of pytest suite**:
  - `tests/*_tmp.py` scratch files (`context_tmp.py`, `loop_tmp.py`, `test_agent_loop_tmp.py`)
  - ad-hoc runner/mutation scripts in `tests/` (`append_tests.py`, `apply_db_fixes.py`, `fix_test2.py`, `check_tests.py`, etc.)
  - manual “test_*.py” scripts that execute code via top-level prints/side effects and are not proper pytest tests (e.g. `test_app_with_queue.py`)

- **Likely duplicated coverage clusters**:
  - `test_agent_loop.py` vs `test_agent_loop_tmp.py` (tmp clone pattern)
  - Multiple “*_bug_exploration.py” + “*_preservation.py” + broader integration/unit files in same domains (context window, database lock, verification), with overlapping intent and candidate consolidation points

- **Hanging/collection risk indicators not tied to app logic relevance**:
  - pytest invocation timing out even on a single test target (`test_goal_progress.py`) indicates **import/collection-level hang**
  - very large monolithic files increase collection/analysis burden (`test_agent_loop.py`, `test_database.py`, etc.)
  - non-pytest helper scripts stored in `tests/` inflate discovery noise

- **Actionable cleanup recommendations** (report-only):
  - move helper/mutation scripts out of `tests/` (e.g. `scripts/dev/` or `tools/`)
  - quarantine/remove `*_tmp.py`
  - mark live/external integration tests explicitly (and separate from default CI subset)
  - split oversized monolithic test modules and reduce overlap in exploration/preservation/integration variants

If you want, next step can be a **purely proposal-level cleanup plan** (no file edits) that maps each flagged file to: keep / move / archive / merge candidate.
