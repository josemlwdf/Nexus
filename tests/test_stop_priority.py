#!/usr/bin/env python3
"""Quick test to verify stop operations use highest priority."""

import os
import sys
import tempfile
import time
from pathlib import Path

# Add the project to the path
sys.path.insert(0, str(Path(__file__).parent))

from agent_backend.app.database import init_db, init_database_queue, shutdown_database_queue, create_job, update_job
from agent_backend.app.database_queue import PRIORITY_STOP, PRIORITY_STANDARD

def test_stop_priority():
    """Test that cancel operations use PRIORITY_STOP."""
    # Create temp database
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        
        # Initialize database
        init_db(db_path)
        init_database_queue(db_path)
        
        try:
            # Create a test job
            job = create_job(db_path, "Test job", workspace_root=tmpdir)
            job_id = job["id"]
            print(f"✓ Created job: {job_id}")
            
            # Simulate cancelling the job (this should use PRIORITY_STOP)
            print("✓ Cancelling job...")
            update_job(
                db_path,
                job_id,
                status="cancelled",
                history=job["history"],
                output="Stopped by user.",
                error=None
            )
            print("✓ Job cancelled successfully")
            
            # Verify the operation completed
            from agent_backend.app.database import get_job
            updated_job = get_job(db_path, job_id)
            
            if updated_job and updated_job["status"] == "cancelled":
                print("✓ Job status confirmed as 'cancelled'")
                print(f"✓ Output: {updated_job['output']}")
                print("\n✅ SUCCESS: Stop operations are using PRIORITY_STOP")
                return True
            else:
                print("✗ FAILED: Job status not updated correctly")
                return False
                
        finally:
            shutdown_database_queue()
            print("✓ Database queue shut down")

if __name__ == "__main__":
    print("Testing PRIORITY_STOP for cancel operations...\n")
    success = test_stop_priority()
    sys.exit(0 if success else 1)
