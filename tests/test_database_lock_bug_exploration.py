"""Bug condition exploration test for database lock handling.

**Validates: Requirements 1.1, 1.2, 1.3, 1.4, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8**

This test explores the bug condition where concurrent database operations
cause lock contention and cascading failures. It is designed to FAIL on
unfixed code to confirm the bug exists.

CRITICAL: This test MUST FAIL on unfixed code - failure confirms the bug exists.
DO NOT attempt to fix the test or the code when it fails.

The test encodes the EXPECTED behavior (what SHOULD happen after the fix):
- Operations should wait and retry gracefully
- No "database is locked" errors should be raised
- Concurrent reads during writes should succeed

When run on UNFIXED code, these assertions will FAIL, proving the bug exists.
"""

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from hypothesis import given, settings, strategies as st

from agent_backend.app.database import (
    create_job,
    get_job,
    init_db,
    update_job,
)


def test_concurrent_read_during_write_no_lock_errors(tmp_path: Path) -> None:
    """Test concurrent reads during write operations succeed without lock errors.
    
    **Validates: Requirements 1.1, 1.2, 1.3, 2.1, 2.2, 2.3, 2.7, 2.8**
    
    This test simulates concurrent get_job() calls while a write operation
    holds _DB_LOCK. On unfixed code, this will FAIL with "database is locked"
    errors because:
    - get_job() bypasses _DB_LOCK
    - db_connection() uses default 5-second timeout
    - No retry mechanism exists
    
    Expected behavior (after fix): All operations should succeed.
    """
    db_path = str(tmp_path / "concurrent.db")
    init_db(db_path)
    
    # Create a job to query
    job = create_job(db_path, prompt="test concurrent access")
    job_id = job["id"]
    
    errors: list[Exception] = []
    success_count = 0
    lock = threading.Lock()
    
    def long_write_operation() -> None:
        """Simulate a write operation that holds the database lock."""
        try:
            # This holds _DB_LOCK and keeps a write transaction open
            update_job(
                db_path,
                job_id,
                status="running",
                history=[
                    {"role": "user", "content": "test"},
                    {"role": "assistant", "content": "working" * 1000},  # Large update
                ],
            )
            time.sleep(0.5)  # Hold the lock for a bit
        except Exception as e:
            with lock:
                errors.append(e)
    
    def concurrent_read() -> None:
        """Attempt to read the job while write is in progress."""
        nonlocal success_count
        try:
            # On unfixed code: this will raise OperationalError("database is locked")
            # because get_job() bypasses _DB_LOCK and tries direct database access
            result = get_job(db_path, job_id)
            if result is not None:
                with lock:
                    success_count += 1
        except sqlite3.OperationalError as e:
            if "database is locked" in str(e):
                with lock:
                    errors.append(e)
            else:
                raise
        except Exception as e:
            with lock:
                errors.append(e)
    
    # Start write operation in background
    write_thread = threading.Thread(target=long_write_operation)
    write_thread.start()
    
    # Give write a moment to acquire lock
    time.sleep(0.1)
    
    # Spawn 10 concurrent read threads
    read_threads = []
    for _ in range(10):
        t = threading.Thread(target=concurrent_read)
        t.start()
        read_threads.append(t)
    
    # Wait for all operations to complete
    write_thread.join(timeout=5.0)
    for t in read_threads:
        t.join(timeout=5.0)
    
    # On UNFIXED code: errors list will contain OperationalError("database is locked")
    # On FIXED code: all reads should succeed without errors
    assert len(errors) == 0, (
        f"Expected no database lock errors, but got {len(errors)} errors. "
        f"This CONFIRMS the bug exists. Errors: {[str(e) for e in errors[:3]]}"
    )
    assert success_count == 10, (
        f"Expected 10 successful reads, got {success_count}. "
        "Some operations may have failed with lock errors."
    )


def test_high_frequency_polling_no_500_errors(tmp_path: Path) -> None:
    """Test high-frequency polling during write operations doesn't cause 500 errors.
    
    **Validates: Requirements 1.1, 1.2, 1.4, 2.1, 2.2, 2.4, 2.6**
    
    Simulates aggressive polling (every 10ms) while job is processing.
    On unfixed code: will FAIL with OperationalError, confirming the bug.
    Expected behavior: All reads should succeed or wait gracefully.
    """
    db_path = str(tmp_path / "polling.db")
    init_db(db_path)
    
    job = create_job(db_path, prompt="test polling")
    job_id = job["id"]
    
    errors: list[Exception] = []
    lock = threading.Lock()
    stop_polling = threading.Event()
    
    def simulate_job_processing() -> None:
        """Simulate continuous job updates (write operations)."""
        try:
            for i in range(20):
                update_job(
                    db_path,
                    job_id,
                    status="running",
                    history=[
                        {"role": "user", "content": "test"},
                        {"role": "assistant", "content": f"iteration {i}"},
                    ],
                )
                time.sleep(0.05)  # 50ms between updates
        except Exception as e:
            with lock:
                errors.append(e)
        finally:
            stop_polling.set()
    
    def high_frequency_polling() -> None:
        """Poll job status every 10ms."""
        while not stop_polling.is_set():
            try:
                result = get_job(db_path, job_id)
                # On unfixed code: this will raise OperationalError
                if result is None:
                    with lock:
                        errors.append(ValueError("get_job returned None"))
            except sqlite3.OperationalError as e:
                if "database is locked" in str(e):
                    with lock:
                        errors.append(e)
                else:
                    raise
            except Exception as e:
                with lock:
                    errors.append(e)
            time.sleep(0.01)  # 10ms polling interval
    
    # Start both threads
    processing_thread = threading.Thread(target=simulate_job_processing)
    polling_thread = threading.Thread(target=high_frequency_polling)
    
    processing_thread.start()
    polling_thread.start()
    
    processing_thread.join(timeout=5.0)
    stop_polling.set()
    polling_thread.join(timeout=2.0)
    
    # On UNFIXED code: errors will contain "database is locked" OperationalErrors
    assert len(errors) == 0, (
        f"Expected no errors during high-frequency polling, but got {len(errors)}. "
        f"Sample errors: {[str(e) for e in errors[:5]]}"
    )


def test_cancel_during_lock_returns_correct_status(tmp_path: Path) -> None:
    """Test cancel operation during lock contention returns correct status.
    
    **Validates: Requirements 1.4, 1.5, 2.4, 2.5, 2.6**
    
    When cancel is called while update_job_status() is running and holding
    the lock, the cancel operation attempts to call get_job() which fails
    with "database is locked", causing misdiagnosis as "job_not_running".
    
    On unfixed code: This will FAIL because get_job() will raise OperationalError.
    Expected behavior: Should retry and return correct status (200 or 503, NOT 409).
    """
    db_path = str(tmp_path / "cancel.db")
    init_db(db_path)
    
    job = create_job(db_path, prompt="test cancel")
    job_id = job["id"]
    
    # Set job to running status
    update_job(db_path, job_id, status="running")
    
    errors: list[Exception] = []
    lock = threading.Lock()
    
    def long_update_operation() -> None:
        """Simulate a long update that holds the lock."""
        try:
            update_job(
                db_path,
                job_id,
                status="running",
                history=[
                    {"role": "user", "content": "test"},
                    {"role": "assistant", "content": "x" * 10000},
                ],
            )
            time.sleep(0.3)
        except Exception as e:
            with lock:
                errors.append(e)
    
    def attempt_to_check_status() -> None:
        """Attempt to check job status during lock (simulates cancel endpoint logic)."""
        try:
            # This is what the cancel endpoint would do first
            result = get_job(db_path, job_id)
            # On unfixed code: raises OperationalError("database is locked")
            # On fixed code: should wait and succeed
            if result is None:
                with lock:
                    errors.append(ValueError("get_job returned None for existing job"))
            elif result["status"] != "running":
                with lock:
                    errors.append(
                        ValueError(f"Expected status 'running', got '{result['status']}'")
                    )
        except sqlite3.OperationalError as e:
            if "database is locked" in str(e):
                with lock:
                    errors.append(e)
            else:
                raise
        except Exception as e:
            with lock:
                errors.append(e)
    
    # Start long update
    update_thread = threading.Thread(target=long_update_operation)
    update_thread.start()
    
    # Give it time to acquire lock
    time.sleep(0.1)
    
    # Try to check status (what cancel endpoint does)
    status_thread = threading.Thread(target=attempt_to_check_status)
    status_thread.start()
    
    update_thread.join(timeout=5.0)
    status_thread.join(timeout=5.0)
    
    # On UNFIXED code: will have OperationalError
    assert len(errors) == 0, (
        f"Expected status check to succeed, but got {len(errors)} errors. "
        f"Errors: {[str(e) for e in errors]}"
    )


def test_burst_concurrent_access_all_succeed(tmp_path: Path) -> None:
    """Test burst of concurrent get_job() calls all succeed or timeout gracefully.
    
    **Validates: Requirements 1.1, 1.2, 1.3, 2.1, 2.2, 2.3, 2.7, 2.8**
    
    Spawn 20 simultaneous get_job() calls for the same job_id.
    On unfixed code: Many will FAIL with "database is locked".
    Expected behavior: All should succeed or gracefully wait.
    """
    db_path = str(tmp_path / "burst.db")
    init_db(db_path)
    
    job = create_job(db_path, prompt="test burst access")
    job_id = job["id"]
    
    errors: list[Exception] = []
    success_count = 0
    lock = threading.Lock()
    
    def concurrent_access() -> None:
        """Attempt to access the job."""
        nonlocal success_count
        try:
            result = get_job(db_path, job_id)
            if result is not None:
                with lock:
                    success_count += 1
        except sqlite3.OperationalError as e:
            if "database is locked" in str(e):
                with lock:
                    errors.append(e)
            else:
                raise
        except Exception as e:
            with lock:
                errors.append(e)
    
    # Spawn 20 threads simultaneously
    threads = []
    for _ in range(20):
        t = threading.Thread(target=concurrent_access)
        threads.append(t)
    
    # Start all threads at once
    for t in threads:
        t.start()
    
    # Wait for all to complete
    for t in threads:
        t.join(timeout=5.0)
    
    # On UNFIXED code: errors will contain multiple "database is locked" failures
    assert len(errors) == 0, (
        f"Expected no lock errors from burst access, but got {len(errors)}. "
        f"Sample errors: {[str(e) for e in errors[:3]]}"
    )
    assert success_count == 20, (
        f"Expected 20 successful accesses, got {success_count}. "
        f"This suggests lock contention prevented some operations."
    )


@given(
    concurrent_access_count=st.integers(min_value=2, max_value=10),
    write_delay=st.floats(min_value=0.05, max_value=0.3),
)
@settings(max_examples=10, deadline=5000)
def test_property_concurrent_operations_succeed(
    tmp_path_factory: Any, concurrent_access_count: int, write_delay: float
) -> None:
    """Property test: Concurrent database operations succeed under various conditions.
    
    **Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.7, 2.8**
    
    Property: For ANY configuration where concurrent_access_count >= 2,
    database operations SHOULD succeed or retry gracefully, NOT fail
    immediately with "database is locked" errors.
    
    On UNFIXED code: This will find counterexamples demonstrating the bug.
    Expected behavior: All concurrent operations should succeed.
    """
    tmp_path = tmp_path_factory.mktemp("property_test")
    db_path = str(tmp_path / "property.db")
    init_db(db_path)
    
    job = create_job(db_path, prompt="property test")
    job_id = job["id"]
    
    errors: list[Exception] = []
    success_count = 0
    lock = threading.Lock()
    
    def write_operation() -> None:
        """Perform a write operation."""
        try:
            update_job(
                db_path,
                job_id,
                status="running",
                history=[{"role": "user", "content": "test"}],
            )
            time.sleep(write_delay)
        except Exception as e:
            with lock:
                errors.append(e)
    
    def read_operation() -> None:
        """Perform a read operation."""
        nonlocal success_count
        try:
            result = get_job(db_path, job_id)
            if result is not None:
                with lock:
                    success_count += 1
        except sqlite3.OperationalError as e:
            if "database is locked" in str(e):
                with lock:
                    errors.append(e)
            else:
                raise
        except Exception as e:
            with lock:
                errors.append(e)
    
    # Start write in background
    write_thread = threading.Thread(target=write_operation)
    write_thread.start()
    time.sleep(0.05)  # Let write acquire lock
    
    # Spawn concurrent reads
    read_threads = []
    for _ in range(concurrent_access_count):
        t = threading.Thread(target=read_operation)
        t.start()
        read_threads.append(t)
    
    write_thread.join(timeout=5.0)
    for t in read_threads:
        t.join(timeout=5.0)
    
    # Property assertion: NO lock errors should occur
    assert len(errors) == 0, (
        f"Property violated: {len(errors)} lock errors occurred with "
        f"concurrent_access_count={concurrent_access_count}, write_delay={write_delay}. "
        f"Errors: {[str(e) for e in errors[:3]]}"
    )
