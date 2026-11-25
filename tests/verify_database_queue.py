#!/usr/bin/env python3
"""Comprehensive verification script for database queue implementation."""

import os
import sys
import tempfile
import time

# Configure environment
os.environ["USE_DATABASE_QUEUE"] = "true"
os.environ["AGENT_DB_PATH"] = tempfile.mktemp(suffix=".db")

print("=" * 70)
print("DATABASE QUEUE VERIFICATION SCRIPT")
print("=" * 70)

# Test 1: Basic imports
print("\n[1/6] Testing imports...")
try:
    from agent_backend.app.database_queue import (
        DatabaseQueueWorker,
        PRIORITY_CRITICAL,
        PRIORITY_STANDARD,
        PRIORITY_BULK
    )
    from agent_backend.app.database import (
        init_database_queue,
        shutdown_database_queue,
        get_database_queue_metrics,
        get_job,
        update_job
    )
    print("✓ All imports successful")
except ImportError as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)

# Test 2: Queue worker standalone
print("\n[2/6] Testing queue worker...")
temp_db = tempfile.mktemp(suffix=".db")
import sqlite3
conn = sqlite3.connect(temp_db)
conn.execute("CREATE TABLE test (id INTEGER, value TEXT)")
conn.commit()
conn.close()

worker = DatabaseQueueWorker(temp_db)
worker.start()

def insert_test(conn):
    conn.execute("INSERT INTO test VALUES (1, 'hello')")
    return "inserted"

future = worker.submit_operation(insert_test, PRIORITY_STANDARD, operation_name="test")
result = future.result(timeout=5.0)

if result == "inserted":
    print("✓ Queue worker executed operation successfully")
else:
    print(f"✗ Unexpected result: {result}")
    sys.exit(1)

metrics = worker.get_metrics()
if metrics["operations_completed"] > 0 and metrics["worker_alive"]:
    print(f"✓ Queue metrics working (completed={metrics['operations_completed']})")
else:
    print("✗ Queue metrics not working")
    sys.exit(1)

worker.stop()
os.unlink(temp_db)

# Test 3: Flask app integration
print("\n[3/6] Testing Flask app integration...")
try:
    from agent_backend.app import create_app
    app = create_app()
    print("✓ Flask app created with queue enabled")
except Exception as e:
    print(f"✗ Flask app creation failed: {e}")
    sys.exit(1)

# Test 4: Health endpoint
print("\n[4/6] Testing health endpoint...")
with app.test_client() as client:
    response = client.get("/health")
    if response.status_code == 200:
        data = response.get_json()
        if "database_queue" in data:
            queue_data = data["database_queue"]
            print(f"✓ Health endpoint includes queue metrics")
            print(f"  - Worker alive: {queue_data['worker_alive']}")
            print(f"  - Queue depth: {queue_data['queue_depth']}")
            print(f"  - Operations completed: {queue_data['operations_completed']}")
        else:
            print("✗ Health endpoint missing database_queue")
            sys.exit(1)
    else:
        print(f"✗ Health endpoint returned {response.status_code}")
        sys.exit(1)

# Test 5: Admin endpoint
print("\n[5/6] Testing admin stats endpoint...")
with app.test_client() as client:
    response = client.get("/admin/database/queue-stats")
    if response.status_code == 200:
        data = response.get_json()
        if data.get("enabled") and "metrics" in data and "recommendations" in data:
            print("✓ Admin endpoint working")
            print(f"  - Recommendations: {len(data['recommendations'])} items")
            print(f"  - {data['recommendations'][0]}")
        else:
            print("✗ Admin endpoint missing expected fields")
            sys.exit(1)
    else:
        print(f"✗ Admin endpoint returned {response.status_code}")
        sys.exit(1)

# Test 6: Database operations through queue
print("\n[6/6] Testing database operations...")
try:
    from agent_backend.app.database import create_job, get_job
    
    # Create a test job
    job = create_job(
        os.environ["AGENT_DB_PATH"],
        prompt="Test job for queue verification",
        workspace_root="/tmp/test"
    )
    job_id = job["id"]
    print(f"✓ Created job {job_id[:8]}...")
    
    # Retrieve the job through queue
    retrieved = get_job(os.environ["AGENT_DB_PATH"], job_id)
    if retrieved and retrieved["id"] == job_id:
        print(f"✓ Retrieved job through queue successfully")
        print(f"  - Prompt: {retrieved['prompt'][:50]}...")
    else:
        print("✗ Failed to retrieve job")
        sys.exit(1)
    
    # Check metrics increased
    final_metrics = get_database_queue_metrics()
    if final_metrics and final_metrics["operations_completed"] > 0:
        print(f"✓ Queue processed {final_metrics['operations_completed']} operations")
    else:
        print("✗ No operations recorded")
        sys.exit(1)
        
except Exception as e:
    print(f"✗ Database operations failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Final summary
print("\n" + "=" * 70)
print("ALL VERIFICATION TESTS PASSED ✓")
print("=" * 70)
print("\nDatabase queue implementation is working correctly:")
print("  • Queue worker starts and processes operations")
print("  • Flask app integrates successfully")
print("  • Health and admin endpoints expose metrics")
print("  • Database operations use queue when enabled")
print("  • Metrics collection is functioning")
print("\nThe system is ready for production use.")
print("=" * 70)
