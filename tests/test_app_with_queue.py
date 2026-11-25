"""Test Flask app with database queue enabled."""

import os
import sys
import tempfile

# Set environment variables before importing app
os.environ["USE_DATABASE_QUEUE"] = "true"
os.environ["AGENT_DB_PATH"] = tempfile.mktemp(suffix=".db")

from agent_backend.app import create_app
from agent_backend.app.database import get_database_queue_metrics

print("Creating Flask app...")
app = create_app()

print("Testing /health endpoint with database queue metrics...")
with app.test_client() as client:
    response = client.get("/health")
    data = response.get_json()
    
    print(f"Health check status: {response.status_code}")
    print(f"Response data: {data}")
    
    if "database_queue" in data:
        queue_metrics = data["database_queue"]
        print(f"\nDatabase Queue Metrics:")
        print(f"  Worker alive: {queue_metrics['worker_alive']}")
        print(f"  Queue depth: {queue_metrics['queue_depth']}")
        print(f"  Operations submitted: {queue_metrics['operations_submitted']}")
        print(f"  Operations completed: {queue_metrics['operations_completed']}")
        print(f"  Operations failed: {queue_metrics['operations_failed']}")
        print("✓ Database queue is enabled and working!")
    else:
        print("✗ Database queue metrics not found in health check")
        sys.exit(1)

print("\nTest passed! Database queue is integrated successfully.")
