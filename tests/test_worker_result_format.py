"""Tests for standardized worker result schema, extraction, and validation."""

from __future__ import annotations

import json
from agent_backend.app.agent.worker_result import (
    extract_json_candidate,
    is_structured_worker_result,
    normalize_worker_result,
    parse_worker_result,
)


def test_parse_valid_raw_worker_result() -> None:
    raw = json.dumps({
        "status": "completed",
        "objective": "Commit all repository changes",
        "result": {
            "commit_hash": "352d8f0f4fea3d85d61e5b333a519acf37d14cd0",
            "commit_message": "chore: update repository files",
            "files_changed": 4,
            "insertions": 49,
            "deletions": 55,
        },
        "verification": {
            "commit_exists": True,
            "head_matches_commit": True,
            "working_tree_clean": True,
        },
        "remaining_work": [],
        "blockers": [],
    })

    parsed = parse_worker_result(raw)
    assert parsed is not None
    assert parsed["status"] == "completed"
    assert parsed["objective"] == "Commit all repository changes"
    assert parsed["result"]["commit_hash"] == "352d8f0f4fea3d85d61e5b333a519acf37d14cd0"
    assert parsed["result"]["files_changed"] == 4
    assert parsed["verification"]["commit_exists"] is True
    assert parsed["remaining_work"] == []
    assert parsed["blockers"] == []


def test_parse_markdown_fenced_worker_result() -> None:
    content = """I have completed the task.

```json
{
  "status": "completed",
  "objective": "Build and verify package",
  "result": {
    "wheel_file": "dist/nexus-1.0.whl",
    "exit_code": 0
  },
  "verification": {
    "wheel_exists": true,
    "tests_passed": true
  },
  "remaining_work": [],
  "blockers": []
}
```

Everything looks solid.
"""
    parsed = parse_worker_result(content)
    assert parsed is not None
    assert parsed["status"] == "completed"
    assert parsed["result"]["wheel_file"] == "dist/nexus-1.0.whl"
    assert parsed["verification"]["tests_passed"] is True


def test_parse_partially_completed_with_remaining_work() -> None:
    payload = {
        "status": "partially_completed",
        "objective": "Refactor database migrations",
        "result": {
            "migrated_tables": ["users", "sessions"],
        },
        "verification": {
            "users_migrated": True,
            "sessions_migrated": True,
        },
        "remaining_work": ["migrate audit_logs table"],
        "blockers": [],
    }

    parsed = parse_worker_result(json.dumps(payload))
    assert parsed is not None
    assert parsed["status"] == "partially_completed"
    assert parsed["remaining_work"] == ["migrate audit_logs table"]
    assert parsed["blockers"] == []


def test_parse_failed_with_blockers() -> None:
    payload = {
        "status": "failed",
        "objective": "Connect to external service",
        "result": {},
        "verification": {
            "connection_established": False,
        },
        "remaining_work": ["retry connection with updated credentials"],
        "blockers": ["connection timed out after 30s"],
    }

    parsed = parse_worker_result(json.dumps(payload))
    assert parsed is not None
    assert parsed["status"] == "failed"
    assert parsed["blockers"] == ["connection timed out after 30s"]


def test_reject_unstructured_or_invalid_worker_results() -> None:
    # Freeform natural language string
    assert parse_worker_result("I did everything requested.") is None

    # Missing required keys
    assert parse_worker_result(json.dumps({"status": "completed", "objective": "test"})) is None

    # Invalid status
    assert parse_worker_result(json.dumps({
        "status": "unknown_status",
        "objective": "test",
        "result": {},
        "verification": {},
        "remaining_work": [],
        "blockers": [],
    })) is None

    # Result is not a dict
    assert parse_worker_result(json.dumps({
        "status": "completed",
        "objective": "test",
        "result": "not a dict",
        "verification": {},
        "remaining_work": [],
        "blockers": [],
    })) is None

    # None / empty input
    assert parse_worker_result(None) is None
    assert parse_worker_result("") is None
