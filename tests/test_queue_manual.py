"""Manual test for database queue."""

import os
import sqlite3
import tempfile
from agent_backend.app.database_queue import DatabaseQueueWorker, PRIORITY_CRITICAL, PRIORITY_STANDARD

# Create temp database
temp_dir = tempfile.mkdtemp()
db_path = os.path.join(temp_dir, "test.db")

conn = sqlite3.connect(db_path)
conn.execute("CREATE TABLE test (id INTEGER, value TEXT)")
conn.commit()
conn.close()

print("Starting worker...")
worker = DatabaseQueueWorker(db_path)
worker.start()

print("Submitting operations...")

# Test 1: Simple insert
def insert_op(conn):
    conn.execute("INSERT INTO test VALUES (1, 'hello')")
    return "inserted"

future1 = worker.submit_operation(insert_op, PRIORITY_STANDARD, operation_name="insert")
result1 = future1.result(timeout=5.0)
print(f"Test 1: {result1}")

# Test 2: Query
def query_op(conn):
    return conn.execute("SELECT * FROM test").fetchall()

future2 = worker.submit_operation(query_op, PRIORITY_CRITICAL, operation_name="query")
result2 = future2.result(timeout=5.0)
print(f"Test 2: {result2}")

# Test 3: Metrics
metrics = worker.get_metrics()
print(f"Test 3 Metrics: submitted={metrics['operations_submitted']}, completed={metrics['operations_completed']}")

print("Stopping worker...")
worker.stop()

print("All tests passed!")

# Cleanup
import shutil
shutil.rmtree(temp_dir)
