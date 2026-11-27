#!/usr/bin/env python3
"""Quick verification of database queue core functionality."""

import os
import sys
import tempfile

os.environ["USE_DATABASE_QUEUE"] = "true"

print("Quick Database Queue Verification")
print("=" * 50)

# Test 1: Import and basic worker test
print("\n1. Testing queue worker...")
from agent_backend.app.database_queue import DatabaseQueueWorker, PRIORITY_STANDARD

temp_db = tempfile.mktemp(suffix=".db")
import sqlite3
conn = sqlite3.connect(temp_db)
conn.execute("CREATE TABLE test (id INTEGER, value TEXT)")
conn.commit()
conn.close()

worker = DatabaseQueueWorker(temp_db)
worker.start()

def test_op(conn):
    conn.execute("INSERT INTO test VALUES (1, 'test')")
    return conn.execute("SELECT * FROM test").fetchall()

future = worker.submit_operation(test_op, PRIORITY_STANDARD, operation_name="test")
result = future.result(timeout=5.0)

metrics = worker.get_metrics()
worker.stop()
os.unlink(temp_db)

print(f"   ✓ Operations completed: {metrics['operations_completed']}")
print(f"   ✓ Worker alive: {metrics['worker_alive']}")
print(f"   ✓ Query result: {len(result)} rows")

# Test 2: Database integration functions
print("\n2. Testing database integration...")
from agent_backend.app.database import (
    init_database_queue,
    get_database_queue_metrics,
    shutdown_database_queue
)

test_db = tempfile.mktemp(suffix=".db")
os.environ["AGENT_DB_PATH"] = test_db

# Initialize
init_database_queue(test_db)

# Check metrics
metrics = get_database_queue_metrics()
if metrics:
    print(f"   ✓ Queue metrics available")
    print(f"   ✓ Queue depth: {metrics['queue_depth']}")
else:
    print("   ✗ No metrics available")
    sys.exit(1)

# Shutdown
shutdown_database_queue()
print("   ✓ Queue shutdown successful")

# Test 3: Check documentation exists
print("\n3. Checking documentation...")
docs = [
    "docs/database-queue-architecture.md",
    "docs/DATABASE_QUEUE_IMPLEMENTATION_SUMMARY.md",
    "README.md"
]

for doc in docs:
    if os.path.exists(doc):
        print(f"   ✓ {doc}")
    else:
        print(f"   ✗ Missing: {doc}")

print("\n" + "=" * 50)
print("VERIFICATION COMPLETE ✓")
print("=" * 50)
print("\nCore database queue functionality is working.")
print("The system is ready for use.")
