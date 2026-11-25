"""Preservation property tests for database lock handling fix.

**Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8**

This test suite observes and validates behavior on UNFIXED code for
non-buggy inputs (single-threaded access, no lock contention). These tests
establish the baseline behavior that must be preserved after the fix.

CRITICAL: These tests MUST PASS on unfixed code - they confirm what to preserve.

The tests document expected behavior for:
- Single-threaded database operations
- API response structures
- Error handling (404, validation errors)
- Transaction semantics
- Performance characteristics

After the fix is implemented, these same tests should still pass,
confirming no regressions in non-concurrent scenarios.
"""

import json
import time
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings, strategies as st

from agent_backend.app.database import (
    create_job,
    get_job,
    init_db,
    update_job,
)


def test_single_threaded_get_job_returns_complete_structure(tmp_path: Path) -> None:
    """Test that get_job() returns complete job structure in single-threaded access.
    
    **Validates: Requirements 3.1, 3.2, 3.3**
    
    This test observes the baseline behavior: get_job() should return a complete
    job dictionary with all expected fields when called without concurrent access.
    
    **Observation Goal**: Document the exact structure returned by get_job() so
    we can verify it remains unchanged after the fix.
    
    Expected to PASS on unfixed code.
    """
    db_path = str(tmp_path / "single_threaded.db")
    init_db(db_path)
    
    # Create a job with known data
    job = create_job(db_path, prompt="test single-threaded access")
    job_id = job["id"]
    
    # Retrieve the job (single-threaded, no lock contention)
    result = get_job(db_path, job_id)
    
    # Verify complete structure is returned
    assert result is not None, "get_job() should return a job dict, not None"
    
    # Document all expected fields (baseline behavior to preserve)
    expected_fields = {
        "id", "status", "prompt", "history", "output", "error",
        "pending_question", "pending_tool_call_id", "task_context",
        "context_checkpoint", "thinking_level", "thinking_level_overridden",
        "mode", "parent_job_id", "parent_status", "outstanding_jobs",
        "selected_categories", "working_path", "workspace_root",
        "goal_contract", "session_context", "active_task", "task_history",
        "created_at", "updated_at", "latest_request_tokens", "latest_request_estimated",
        "total_tokens", "usage_estimated"
    }
    
    actual_fields = set(result.keys())
    assert expected_fields.issubset(actual_fields), (
        f"get_job() missing expected fields. "
        f"Missing: {expected_fields - actual_fields}"
    )
    
    # Verify field types and values match what was created
    assert result["id"] == job_id
    assert result["status"] == "queued"
    assert result["prompt"] == "test single-threaded access"
    assert isinstance(result["history"], list)
    assert len(result["history"]) == 1
    assert result["history"][0]["role"] == "user"
    assert result["history"][0]["content"] == "test single-threaded access"
    assert result["output"] is None
    assert result["error"] is None
    assert isinstance(result["task_context"], dict)
    assert isinstance(result["goal_contract"], dict)
    assert isinstance(result["session_context"], dict)
    assert isinstance(result["active_task"], dict)
    assert isinstance(result["task_history"], list)
    assert isinstance(result["outstanding_jobs"], list)


def test_get_job_with_invalid_id_returns_none(tmp_path: Path) -> None:
    """Test that get_job() with invalid ID returns None (404 behavior).
    
    **Validates: Requirements 3.3, 3.4**
    
    Baseline behavior: calling get_job() with a non-existent job ID should
    return None, allowing routes to return 404.
    
    Expected to PASS on unfixed code.
    """
    db_path = str(tmp_path / "invalid_id.db")
    init_db(db_path)
    
    # Try to get a job that doesn't exist
    result = get_job(db_path, "nonexistent-job-id-12345")
    
    # Should return None, not raise an exception
    assert result is None, "get_job() with invalid ID should return None"


def test_update_job_commits_changes_read_back_correctly(tmp_path: Path) -> None:
    """Test that update_job() commits changes and they can be read back.
    
    **Validates: Requirements 3.1, 3.2, 3.5, 3.6**
    
    Baseline behavior: write operations should commit changes atomically,
    and subsequent reads should see the committed data.
    
    Expected to PASS on unfixed code.
    """
    db_path = str(tmp_path / "write_semantics.db")
    init_db(db_path)
    
    # Create a job
    job = create_job(db_path, prompt="test write operations")
    job_id = job["id"]
    
    # Update the job status
    update_job(
        db_path,
        job_id,
        status="running",
        history=[
            {"role": "user", "content": "test write operations"},
            {"role": "assistant", "content": "working on it"},
        ],
    )
    
    # Read back the job
    result = get_job(db_path, job_id)
    
    # Verify the update was committed
    assert result is not None
    assert result["status"] == "running", "Status update should be committed"
    assert len(result["history"]) == 2, "History update should be committed"
    assert result["history"][1]["role"] == "assistant"
    assert result["history"][1]["content"] == "working on it"


def test_multiple_sequential_updates_preserve_order(tmp_path: Path) -> None:
    """Test that multiple sequential updates maintain correct order.
    
    **Validates: Requirements 3.5, 3.6, 3.7**
    
    Baseline behavior: sequential write operations should maintain order
    and each should see the previous operation's committed state.
    
    Expected to PASS on unfixed code.
    """
    db_path = str(tmp_path / "sequential.db")
    init_db(db_path)
    
    job = create_job(db_path, prompt="test sequential updates")
    job_id = job["id"]
    
    # Perform multiple sequential updates
    for i in range(5):
        update_job(
            db_path,
            job_id,
            status="running",
            history=[
                {"role": "user", "content": "test sequential updates"},
                {"role": "assistant", "content": f"iteration {i}"},
            ],
        )
        
        # Read back after each update
        result = get_job(db_path, job_id)
        assert result is not None
        assert result["status"] == "running"
        assert result["history"][-1]["content"] == f"iteration {i}"


@given(
    prompt=st.text(min_size=1, max_size=200),
    num_updates=st.integers(min_value=0, max_value=10),
)
@settings(max_examples=20, deadline=2000)
def test_property_single_threaded_operations_deterministic(
    tmp_path_factory: Any, prompt: str, num_updates: int
) -> None:
    """Property test: Single-threaded operations produce deterministic results.
    
    **Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8**
    
    Property: For ANY single-threaded sequence of operations (no concurrent access),
    the results should be deterministic and reproducible.
    
    This establishes the baseline behavior to preserve. After the fix,
    single-threaded operations should produce identical results.
    
    Expected to PASS on unfixed code.
    """
    tmp_path = tmp_path_factory.mktemp("property_single")
    db_path = str(tmp_path / "property_single.db")
    init_db(db_path)
    
    # Create a job
    job = create_job(db_path, prompt=prompt)
    job_id = job["id"]
    
    # Verify creation
    result = get_job(db_path, job_id)
    assert result is not None
    assert result["prompt"] == prompt
    assert result["status"] == "queued"
    
    # Perform updates
    for i in range(num_updates):
        update_job(
            db_path,
            job_id,
            status="running",
            history=[
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": f"update {i}"},
            ],
        )
    
    # Read final state
    final = get_job(db_path, job_id)
    assert final is not None
    
    if num_updates > 0:
        assert final["status"] == "running"
        assert len(final["history"]) == 2
        assert final["history"][-1]["content"] == f"update {num_updates - 1}"
    else:
        assert final["status"] == "queued"


@given(
    job_id=st.text(min_size=1, max_size=100).filter(lambda x: x not in {"", " "}),
)
@settings(max_examples=20, deadline=1000)
def test_property_invalid_job_ids_always_return_none(
    tmp_path_factory: Any, job_id: str
) -> None:
    """Property test: get_job() with any invalid ID returns None.
    
    **Validates: Requirements 3.3, 3.4**
    
    Property: For ANY invalid job ID (not in database), get_job() should
    return None consistently, not raise exceptions or return partial data.
    
    Expected to PASS on unfixed code.
    """
    tmp_path = tmp_path_factory.mktemp("property_invalid")
    db_path = str(tmp_path / "property_invalid.db")
    init_db(db_path)
    
    # Don't create any jobs - all IDs are invalid
    result = get_job(db_path, job_id)
    
    # Should always return None for invalid IDs
    assert result is None, f"get_job() should return None for invalid ID '{job_id}'"


def test_performance_baseline_single_threaded_read(tmp_path: Path) -> None:
    """Measure baseline performance for single-threaded read operations.
    
    **Validates: Requirements 3.7, 3.8**
    
    This test establishes a performance baseline. After the fix, single-threaded
    operations should not have significantly degraded performance.
    
    Expected to PASS on unfixed code.
    """
    db_path = str(tmp_path / "performance.db")
    init_db(db_path)
    
    # Create a job
    job = create_job(db_path, prompt="performance test")
    job_id = job["id"]
    
    # Measure read performance (should be fast)
    start_time = time.perf_counter()
    for _ in range(100):
        result = get_job(db_path, job_id)
        assert result is not None
    end_time = time.perf_counter()
    
    elapsed = end_time - start_time
    avg_latency = elapsed / 100
    
    # Baseline: 100 reads should complete in under 1 second (10ms average)
    # This is a very generous threshold - actual performance is typically much better
    assert elapsed < 1.0, (
        f"Performance regression detected: 100 single-threaded reads took {elapsed:.3f}s "
        f"(avg {avg_latency*1000:.2f}ms per read). Expected < 1.0s total."
    )


def test_transaction_semantics_all_or_nothing(tmp_path: Path) -> None:
    """Test that database operations maintain transactional integrity.
    
    **Validates: Requirements 3.5, 3.6**
    
    Baseline behavior: operations should be atomic - either fully committed
    or fully rolled back, never partial updates.
    
    Expected to PASS on unfixed code.
    """
    db_path = str(tmp_path / "transactions.db")
    init_db(db_path)
    
    # Create a job
    job = create_job(db_path, prompt="transaction test")
    job_id = job["id"]
    
    # Update with large data
    large_history = [
        {"role": "user", "content": "transaction test"},
        {"role": "assistant", "content": "x" * 10000},  # Large content
    ]
    
    update_job(db_path, job_id, status="completed", history=large_history)
    
    # Read back - should see complete update or nothing
    result = get_job(db_path, job_id)
    assert result is not None
    
    # Either the full update succeeded, or we see the original state
    # We should NOT see partial updates
    if result["status"] == "completed":
        # Full update was committed
        assert len(result["history"]) == 2
        assert len(result["history"][1]["content"]) == 10000
    else:
        # Update didn't commit - should see original state
        assert result["status"] == "queued"
        assert len(result["history"]) == 1


@given(
    status=st.sampled_from(["queued", "running", "completed", "failed", "cancelled"]),
)
@settings(max_examples=10, deadline=1000)
def test_property_status_transitions_work_correctly(
    tmp_path_factory: Any, status: str
) -> None:
    """Property test: Status transitions work for all valid statuses.
    
    **Validates: Requirements 3.2, 3.5, 3.6**
    
    Property: For ANY valid status value, update_job() should accept it
    and get_job() should return it correctly.
    
    Expected to PASS on unfixed code.
    """
    tmp_path = tmp_path_factory.mktemp("property_status")
    db_path = str(tmp_path / "property_status.db")
    init_db(db_path)
    
    job = create_job(db_path, prompt="status test")
    job_id = job["id"]
    
    # Update to the generated status
    update_job(
        db_path,
        job_id,
        status=status,
        history=[
            {"role": "user", "content": "status test"},
            {"role": "assistant", "content": f"transitioning to {status}"},
        ],
    )
    
    # Read back and verify
    result = get_job(db_path, job_id)
    assert result is not None
    assert result["status"] == status, f"Status should be '{status}'"


def test_create_multiple_jobs_all_accessible(tmp_path: Path) -> None:
    """Test that multiple jobs can be created and each is independently accessible.
    
    **Validates: Requirements 3.1, 3.2, 3.3**
    
    Baseline behavior: creating multiple jobs should work correctly, and
    each job should be independently retrievable with correct data.
    
    Expected to PASS on unfixed code.
    """
    db_path = str(tmp_path / "multiple_jobs.db")
    init_db(db_path)
    
    # Create multiple jobs
    job_ids = []
    for i in range(10):
        job = create_job(db_path, prompt=f"job {i}")
        job_ids.append(job["id"])
    
    # Verify each job is accessible and has correct data
    for i, job_id in enumerate(job_ids):
        result = get_job(db_path, job_id)
        assert result is not None
        assert result["id"] == job_id
        assert result["prompt"] == f"job {i}"
        assert result["status"] == "queued"


def test_empty_history_handled_correctly(tmp_path: Path) -> None:
    """Test that jobs with empty or minimal history are handled correctly.
    
    **Validates: Requirements 3.1, 3.2, 3.4**
    
    Baseline behavior: edge cases like empty content should not cause errors.
    
    Expected to PASS on unfixed code.
    """
    db_path = str(tmp_path / "empty_history.db")
    init_db(db_path)
    
    # Create job with minimal prompt
    job = create_job(db_path, prompt="x")
    job_id = job["id"]
    
    # Should be retrievable
    result = get_job(db_path, job_id)
    assert result is not None
    assert result["prompt"] == "x"
    assert len(result["history"]) == 1


def test_job_context_fields_preserved(tmp_path: Path) -> None:
    """Test that all job context fields are preserved across operations.
    
    **Validates: Requirements 3.1, 3.2, 3.6, 3.7**
    
    Baseline behavior: complex nested structures (task_context, goal_contract,
    session_context, etc.) should be preserved exactly.
    
    Expected to PASS on unfixed code.
    """
    db_path = str(tmp_path / "context.db")
    init_db(db_path)
    
    # Create a job
    job = create_job(db_path, prompt="context test", workspace_root="/test/workspace")
    job_id = job["id"]
    
    # Retrieve and verify context structures
    result = get_job(db_path, job_id)
    assert result is not None
    
    # Verify all context fields are dicts/lists as expected
    assert isinstance(result["task_context"], dict)
    assert isinstance(result["goal_contract"], dict)
    assert isinstance(result["session_context"], dict)
    assert isinstance(result["active_task"], dict)
    assert isinstance(result["task_history"], list)
    
    # Verify workspace is preserved
    assert result["workspace_root"] == "/test/workspace"
    assert result["session_context"].get("workspace") == "/test/workspace"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
