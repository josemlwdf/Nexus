"""Database operation queue for eliminating SQLite lock contention.

This module implements a dedicated queue worker that serializes all database
operations, eliminating the "database is locked" errors that occur when
multiple threads compete for SQLite access.

Architecture:
- Single worker thread processes operations from a priority queue
- Callers submit operations and receive futures that resolve with results
- Operations are prioritized: critical (status checks) > standard (updates) > bulk (history)
- SQLite WAL mode enables better read concurrency
- Single long-lived connection per worker eliminates connection overhead
"""

from __future__ import annotations

import logging
import queue
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable
from concurrent.futures import Future
from pathlib import Path

logger = logging.getLogger(__name__)

# Priority levels for database operations
# These control the order in which operations are executed from the queue.
# Lower numbers = higher priority (processed first)
PRIORITY_STOP = -1     # Immediate stop/cancel operations (highest priority)
                       # Use for: User-initiated job cancellation
                       # Goal: Ensure stop requests feel instantaneous
PRIORITY_CRITICAL = 0  # Blocking user operations (get_job, status checks)
                       # Use for: Operations that block the UI or user workflow
                       # Goal: Minimize perceived latency for interactive operations
PRIORITY_STANDARD = 1  # Regular operations (updates, creates, event appends)
                       # Use for: Normal job lifecycle updates and data modifications
                       # Goal: Balance throughput with responsiveness
PRIORITY_BULK = 2      # Background/batch operations (list, history sync, event loading)
                       # Use for: Operations that don't require immediate response
                       # Goal: Maximize throughput without blocking critical work


@dataclass(order=True)
class DatabaseOperation:
    """A prioritized database operation with result tracking.
    
    Operations are ordered first by priority (lower = more urgent),
    then by submission timestamp (FIFO within same priority).
    """
    priority: int
    timestamp: float = field(compare=True)
    callable: Callable[[], Any] = field(compare=False)
    future: Future[Any] = field(compare=False)
    timeout: float = field(compare=False)
    operation_name: str = field(default="unknown", compare=False)


class DatabaseQueueWorker:
    """Dedicated worker thread that serializes all database operations.
    
    This eliminates lock contention by ensuring only one thread ever accesses
    the database at a time. All database operations are submitted to a priority
    queue and executed sequentially by this worker.
    
    Usage:
        worker = DatabaseQueueWorker(db_path="agent.db")
        worker.start()
        
        # Submit an operation and wait for result
        future = worker.submit_operation(
            lambda conn: conn.execute("SELECT * FROM jobs").fetchall(),
            priority=PRIORITY_CRITICAL,
            timeout=5.0
        )
        result = future.result(timeout=5.0)
        
        worker.stop()
    """
    
    def __init__(self, db_path: str, enable_wal: bool = True):
        """Initialize the queue worker.
        
        Args:
            db_path: Path to SQLite database file
            enable_wal: Enable Write-Ahead Logging mode for better concurrency
        """
        self.db_path = db_path
        self.enable_wal = enable_wal
        self._queue: queue.PriorityQueue[DatabaseOperation] = queue.PriorityQueue()
        self._worker_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._conn: sqlite3.Connection | None = None
        
        # Metrics
        self._operations_submitted = 0
        self._operations_completed = 0
        self._operations_failed = 0
        self._operations_timed_out = 0
        self._metrics_lock = threading.Lock()
        self._operation_latencies: list[float] = []  # Rolling window
        self._max_latency_samples = 1000
        
    def start(self) -> None:
        """Start the worker thread and initialize database connection."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            logger.warning("Database queue worker already running")
            return
            
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="database-queue-worker",
            daemon=True
        )
        self._worker_thread.start()
        logger.info("Database queue worker started for %s", self.db_path)
        
    def stop(self, timeout: float = 30.0) -> None:
        """Stop the worker thread gracefully.
        
        Args:
            timeout: Maximum time to wait for pending operations to complete
        """
        if self._worker_thread is None or not self._worker_thread.is_alive():
            logger.warning("Database queue worker not running")
            return
            
        logger.info("Stopping database queue worker...")
        self._stop_event.set()
        
        # Wait for worker to finish current operation and exit
        self._worker_thread.join(timeout=timeout)
        
        if self._worker_thread.is_alive():
            logger.warning(
                "Database queue worker did not stop within %s seconds", 
                timeout
            )
        else:
            logger.info("Database queue worker stopped")
            
        # Fail any remaining queued operations
        remaining = 0
        while not self._queue.empty():
            try:
                operation = self._queue.get_nowait()
                operation.future.set_exception(
                    RuntimeError("Database queue worker stopped before operation could execute")
                )
                remaining += 1
            except queue.Empty:
                break
                
        if remaining > 0:
            logger.warning("Failed %d pending operations during shutdown", remaining)
            
    def submit_operation(
        self, 
        callable: Callable[[sqlite3.Connection], Any],
        priority: int = PRIORITY_STANDARD,
        timeout: float = 30.0,
        operation_name: str = "unknown"
    ) -> Future[Any]:
        """Submit a database operation to the queue.
        
        Args:
            callable: Function that accepts a sqlite3.Connection and returns a result
            priority: Operation priority (PRIORITY_CRITICAL, PRIORITY_STANDARD, PRIORITY_BULK)
            timeout: Maximum execution time in seconds
            operation_name: Name for logging and metrics
            
        Returns:
            Future that will resolve with the operation result
        """
        if self._stop_event.is_set():
            future: Future[Any] = Future()
            future.set_exception(RuntimeError("Database queue worker is stopped"))
            return future
            
        future = Future()
        operation = DatabaseOperation(
            priority=priority,
            timestamp=time.time(),
            callable=callable,
            future=future,
            timeout=timeout,
            operation_name=operation_name
        )
        
        self._queue.put(operation)
        
        with self._metrics_lock:
            self._operations_submitted += 1
            
        return future
        
    def get_metrics(self) -> dict[str, Any]:
        """Get current queue metrics for monitoring.
        
        Returns:
            Dictionary with queue statistics
        """
        with self._metrics_lock:
            latencies = self._operation_latencies[-100:]  # Last 100 operations
            
            if latencies:
                sorted_latencies = sorted(latencies)
                p50_idx = len(sorted_latencies) // 2
                p95_idx = int(len(sorted_latencies) * 0.95)
                p99_idx = int(len(sorted_latencies) * 0.99)
                
                latency_stats = {
                    "p50": sorted_latencies[p50_idx],
                    "p95": sorted_latencies[p95_idx] if p95_idx < len(sorted_latencies) else sorted_latencies[-1],
                    "p99": sorted_latencies[p99_idx] if p99_idx < len(sorted_latencies) else sorted_latencies[-1],
                    "max": max(latencies),
                    "mean": sum(latencies) / len(latencies)
                }
            else:
                latency_stats = {
                    "p50": 0.0,
                    "p95": 0.0,
                    "p99": 0.0,
                    "max": 0.0,
                    "mean": 0.0
                }
            
            return {
                "queue_depth": self._queue.qsize(),
                "operations_submitted": self._operations_submitted,
                "operations_completed": self._operations_completed,
                "operations_failed": self._operations_failed,
                "operations_timed_out": self._operations_timed_out,
                "latency_seconds": latency_stats,
                "worker_alive": self._worker_thread.is_alive() if self._worker_thread else False
            }
            
    def _worker_loop(self) -> None:
        """Main worker loop - processes operations from queue."""
        try:
            # Initialize database connection with optimized settings
            self._conn = self._init_connection()
            
            logger.info("Database queue worker initialized, entering processing loop")
            
            while not self._stop_event.is_set():
                try:
                    # Get next operation with timeout so we can check stop_event
                    operation = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                    
                # Execute the operation
                self._execute_operation(operation)
                
        except Exception as exc:
            logger.exception("Database queue worker crashed: %s", exc)
        finally:
            # Clean up connection
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception as exc:
                    logger.error("Error closing database connection: %s", exc)
                self._conn = None
                
            logger.info("Database queue worker loop exited")
            
    def _init_connection(self) -> sqlite3.Connection:
        """Initialize SQLite connection with optimized settings.
        
        Returns:
            Configured SQLite connection
        """
        # Ensure database directory exists
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Create connection with extended timeout (we're the only writer now)
        conn = sqlite3.connect(
            self.db_path,
            timeout=30.0,
            check_same_thread=False
        )
        conn.row_factory = sqlite3.Row
        
        # Enable Write-Ahead Logging for better read concurrency
        if self.enable_wal:
            conn.execute("PRAGMA journal_mode=WAL")
            logger.info("Enabled WAL mode for database")
            
        # Optimize SQLite settings for our workload
        conn.execute("PRAGMA busy_timeout=5000")  # 5 second busy timeout
        conn.execute("PRAGMA synchronous=NORMAL")  # Faster than FULL, still safe with WAL
        conn.execute("PRAGMA cache_size=-64000")   # 64MB cache
        conn.execute("PRAGMA temp_store=MEMORY")   # Keep temp tables in memory
        
        logger.info("Database connection initialized with optimizations")
        return conn
        
    def _execute_operation(self, operation: DatabaseOperation) -> None:
        """Execute a single database operation and set its future result.
        
        Args:
            operation: The operation to execute
        """
        start_time = time.time()
        queue_wait_time = start_time - operation.timestamp
        
        try:
            # Check if operation has already timed out while waiting in queue
            if queue_wait_time > operation.timeout:
                operation.future.set_exception(
                    TimeoutError(
                        f"Operation '{operation.operation_name}' timed out "
                        f"after {queue_wait_time:.3f}s in queue (timeout={operation.timeout}s)"
                    )
                )
                with self._metrics_lock:
                    self._operations_timed_out += 1
                logger.warning(
                    "Operation '%s' timed out in queue after %.3fs",
                    operation.operation_name,
                    queue_wait_time
                )
                return
                
            # Execute the operation with the shared connection
            if self._conn is None:
                raise RuntimeError("Database connection not initialized")
                
            result = operation.callable(self._conn)
            
            # Commit the transaction
            self._conn.commit()
            
            # Set the result on the future
            operation.future.set_result(result)
            
            # Update metrics
            execution_time = time.time() - start_time
            with self._metrics_lock:
                self._operations_completed += 1
                self._operation_latencies.append(execution_time)
                if len(self._operation_latencies) > self._max_latency_samples:
                    self._operation_latencies = self._operation_latencies[-self._max_latency_samples:]
                    
            # Log slow operations
            if execution_time > 0.1:  # 100ms threshold
                logger.warning(
                    "Slow operation '%s' took %.3fs (queued %.3fs, priority %d)",
                    operation.operation_name,
                    execution_time,
                    queue_wait_time,
                    operation.priority
                )
            else:
                logger.debug(
                    "Operation '%s' completed in %.3fs (queued %.3fs)",
                    operation.operation_name,
                    execution_time,
                    queue_wait_time
                )
                
        except Exception as exc:
            # Set exception on future
            operation.future.set_exception(exc)
            
            # Update metrics
            with self._metrics_lock:
                self._operations_failed += 1
                
            # Rollback on error
            if self._conn is not None:
                try:
                    self._conn.rollback()
                except Exception as rollback_exc:
                    logger.error("Error during rollback: %s", rollback_exc)
                    
            logger.error(
                "Operation '%s' failed after %.3fs: %s",
                operation.operation_name,
                time.time() - start_time,
                exc,
                exc_info=True
            )
            
    def get_queue_snapshot(self) -> list[dict[str, Any]]:
        """Get a snapshot of pending operations for debugging.
        
        Returns:
            List of operation descriptions sorted by priority
        """
        # This is not thread-safe and may miss operations, but it's good enough for debugging
        snapshot: list[dict[str, Any]] = []
        temp_ops: list[DatabaseOperation] = []
        
        # Drain queue temporarily
        while not self._queue.empty():
            try:
                op = self._queue.get_nowait()
                temp_ops.append(op)
                snapshot.append({
                    "priority": op.priority,
                    "operation_name": op.operation_name,
                    "queued_seconds": time.time() - op.timestamp,
                    "timeout": op.timeout
                })
            except queue.Empty:
                break
                
        # Put operations back
        for op in temp_ops:
            self._queue.put(op)
            
        return sorted(snapshot, key=lambda x: (x["priority"], -x["queued_seconds"]))
