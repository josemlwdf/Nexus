"""Tests for the database queue worker."""

import os
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path

from agent_backend.app.database_queue import (
    DatabaseQueueWorker,
    PRIORITY_STOP,
    PRIORITY_CRITICAL,
    PRIORITY_STANDARD,
    PRIORITY_BULK,
)


class TestDatabaseQueueWorker(unittest.TestCase):
    """Test suite for DatabaseQueueWorker."""
    
    def setUp(self):
        """Set up test database."""
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test.db")
        
        # Create a test table
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE test_data (
                id INTEGER PRIMARY KEY,
                value TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        conn.close()
        
    def tearDown(self):
        """Clean up test database."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        
    def test_worker_starts_and_stops(self):
        """Test that worker starts and stops cleanly."""
        worker = DatabaseQueueWorker(self.db_path)
        worker.start()
        
        # Verify worker is alive
        self.assertTrue(worker._worker_thread.is_alive())
        
        # Stop worker
        worker.stop(timeout=5.0)
        
        # Verify worker stopped
        self.assertFalse(worker._worker_thread.is_alive())
        
    def test_simple_operation_execution(self):
        """Test that a simple operation executes and returns a result."""
        worker = DatabaseQueueWorker(self.db_path)
        worker.start()
        
        try:
            # Submit an operation
            def insert_data(conn):
                conn.execute("INSERT INTO test_data (id, value) VALUES (?, ?)", (1, "test"))
                return conn.execute("SELECT * FROM test_data WHERE id = 1").fetchone()
            
            future = worker.submit_operation(
                insert_data,
                priority=PRIORITY_STANDARD,
                operation_name="test_insert"
            )
            
            result = future.result(timeout=5.0)
            
            # Verify result
            self.assertIsNotNone(result)
            self.assertEqual(result["id"], 1)
            self.assertEqual(result["value"], "test")
            
        finally:
            worker.stop()
            
    def test_priority_ordering(self):
        """Test that operations execute in priority order."""
        worker = DatabaseQueueWorker(self.db_path)
        worker.start()
        
        try:
            execution_order = []
            lock = threading.Lock()
            
            def make_operation(name, delay=0.0):
                def op(conn):
                    if delay > 0:
                        time.sleep(delay)
                    with lock:
                        execution_order.append(name)
                    return name
                return op
            
            # Submit operations in reverse priority order
            # First, submit a slow BULK operation to block the queue
            bulk_future = worker.submit_operation(
                make_operation("bulk", delay=0.5),
                priority=PRIORITY_BULK,
                operation_name="bulk_op"
            )
            
            # Give it time to start executing
            time.sleep(0.1)
            
            # Now submit operations in reverse priority order
            standard_future = worker.submit_operation(
                make_operation("standard"),
                priority=PRIORITY_STANDARD,
                operation_name="standard_op"
            )
            
            critical_future = worker.submit_operation(
                make_operation("critical"),
                priority=PRIORITY_CRITICAL,
                operation_name="critical_op"
            )
            
            # Submit PRIORITY_STOP (highest priority)
            stop_future = worker.submit_operation(
                make_operation("stop"),
                priority=PRIORITY_STOP,
                operation_name="stop_op"
            )
            
            # Wait for all to complete
            bulk_future.result(timeout=5.0)
            standard_future.result(timeout=5.0)
            critical_future.result(timeout=5.0)
            stop_future.result(timeout=5.0)
            
            # Verify priority ordering (bulk started first, then stop (highest), critical, then standard)
            self.assertEqual(execution_order, ["bulk", "stop", "critical", "standard"])
            
        finally:
            worker.stop()
            
    def test_stop_operation_priority(self):
        """Test that stop/cancel operations jump to the front of the queue."""
        worker = DatabaseQueueWorker(self.db_path)
        worker.start()
        
        try:
            execution_order = []
            lock = threading.Lock()
            
            def make_operation(name, delay=0.0):
                def op(conn):
                    if delay > 0:
                        time.sleep(delay)
                    with lock:
                        execution_order.append(name)
                    conn.execute("INSERT INTO test_data (value) VALUES (?)", (name,))
                    return name
                return op
            
            # Simulate a busy queue with multiple standard operations
            # First operation will block for a bit
            blocking_future = worker.submit_operation(
                make_operation("blocking", delay=0.3),
                priority=PRIORITY_STANDARD,
                operation_name="blocking_op"
            )
            
            # Give it time to start
            time.sleep(0.05)
            
            # Queue up several standard operations
            standard_futures = []
            for i in range(5):
                future = worker.submit_operation(
                    make_operation(f"standard_{i}"),
                    priority=PRIORITY_STANDARD,
                    operation_name=f"standard_op_{i}"
                )
                standard_futures.append(future)
            
            # Now submit a STOP operation - this should jump ahead of all queued standard ops
            stop_future = worker.submit_operation(
                make_operation("STOP"),
                priority=PRIORITY_STOP,
                operation_name="stop_cancel"
            )
            
            # Wait for stop to complete
            stop_result = stop_future.result(timeout=5.0)
            
            # At this point, stop should have executed before most standard operations
            # (except the blocking one that was already running)
            with lock:
                # Stop should be executed right after the blocking op
                self.assertEqual(execution_order[0], "blocking")
                self.assertEqual(execution_order[1], "STOP")
            
            # Wait for remaining operations
            blocking_future.result(timeout=5.0)
            for future in standard_futures:
                future.result(timeout=5.0)
                
        finally:
            worker.stop()
            
    def test_operation_timeout(self):
        """Test that operations timeout correctly."""
        worker = DatabaseQueueWorker(self.db_path)
        worker.start()
        
        try:
            # Submit many slow operations to fill the queue
            for i in range(5):
                worker.submit_operation(
                    lambda conn: time.sleep(1.0),
                    priority=PRIORITY_BULK,
                    operation_name=f"slow_op_{i}"
                )
            
            # Submit an operation with very short timeout, same priority so it
            # waits behind all slow ops and exceeds its 0.1s timeout in queue
            future = worker.submit_operation(
                lambda conn: "should timeout",
                priority=PRIORITY_BULK,
                timeout=0.1,
                operation_name="timeout_test"
            )
            
            # This should timeout while waiting in queue
            with self.assertRaises(TimeoutError):
                future.result(timeout=5.0)
                
        finally:
            worker.stop()
            
    def test_exception_propagation(self):
        """Test that exceptions from operations are propagated to callers."""
        worker = DatabaseQueueWorker(self.db_path)
        worker.start()
        
        try:
            def failing_operation(conn):
                raise ValueError("Test error")
            
            future = worker.submit_operation(
                failing_operation,
                priority=PRIORITY_STANDARD,
                operation_name="failing_op"
            )
            
            # Expect exception to be propagated
            with self.assertRaises(ValueError) as context:
                future.result(timeout=5.0)
                
            self.assertEqual(str(context.exception), "Test error")
            
        finally:
            worker.stop()
            
    def test_metrics_collection(self):
        """Test that metrics are collected correctly."""
        worker = DatabaseQueueWorker(self.db_path)
        worker.start()
        
        try:
            # Submit several operations
            futures = []
            for i in range(10):
                future = worker.submit_operation(
                    lambda conn: conn.execute("SELECT 1").fetchone(),
                    priority=PRIORITY_STANDARD,
                    operation_name=f"metrics_test_{i}"
                )
                futures.append(future)
            
            # Wait for all to complete
            for future in futures:
                future.result(timeout=5.0)
            
            # Check metrics
            metrics = worker.get_metrics()
            
            self.assertGreaterEqual(metrics["operations_submitted"], 10)
            self.assertGreaterEqual(metrics["operations_completed"], 10)
            self.assertEqual(metrics["operations_failed"], 0)
            self.assertTrue(metrics["worker_alive"])
            
            # Latency stats should be available
            self.assertGreater(metrics["latency_seconds"]["mean"], 0)
            
        finally:
            worker.stop()
            
    def test_wal_mode_enabled(self):
        """Test that WAL mode is enabled when configured."""
        worker = DatabaseQueueWorker(self.db_path, enable_wal=True)
        worker.start()
        
        try:
            def check_wal_mode(conn):
                result = conn.execute("PRAGMA journal_mode").fetchone()
                return result[0] if result else None
            
            future = worker.submit_operation(
                check_wal_mode,
                priority=PRIORITY_STANDARD,
                operation_name="check_wal"
            )
            
            journal_mode = future.result(timeout=5.0)
            
            # Should be WAL mode
            self.assertEqual(journal_mode.lower(), "wal")
            
        finally:
            worker.stop()
            
    def test_concurrent_operations(self):
        """Test that multiple threads can submit operations concurrently."""
        worker = DatabaseQueueWorker(self.db_path)
        worker.start()
        
        try:
            results = []
            lock = threading.Lock()
            
            def submit_operations(thread_id, count):
                for i in range(count):
                    def op(conn, tid=thread_id, idx=i):
                        conn.execute("INSERT INTO test_data (value) VALUES (?)", (f"thread_{tid}_op_{idx}",))
                        return tid, idx
                    
                    future = worker.submit_operation(
                        op,
                        priority=PRIORITY_STANDARD,
                        operation_name=f"thread_{thread_id}_op_{i}"
                    )
                    
                    result = future.result(timeout=5.0)
                    with lock:
                        results.append(result)
            
            # Create multiple threads submitting operations
            threads = []
            for tid in range(5):
                thread = threading.Thread(target=submit_operations, args=(tid, 10))
                thread.start()
                threads.append(thread)
            
            # Wait for all threads to complete
            for thread in threads:
                thread.join(timeout=10.0)
            
            # Verify all operations completed
            self.assertEqual(len(results), 50)  # 5 threads * 10 operations
            
            # Verify all data was inserted
            conn = sqlite3.connect(self.db_path)
            count = conn.execute("SELECT COUNT(*) FROM test_data").fetchone()[0]
            conn.close()
            
            self.assertEqual(count, 50)
            
        finally:
            worker.stop()


if __name__ == "__main__":
    unittest.main()
