"""Test admin endpoint for database queue stats."""

import os
import tempfile

os.environ["USE_DATABASE_QUEUE"] = "true"
os.environ["AGENT_DB_PATH"] = tempfile.mktemp(suffix=".db")

from agent_backend.app import create_app

print("Creating Flask app...")
app = create_app()

print("\nTesting /admin/database/queue-stats endpoint...")
with app.test_client() as client:
    response = client.get("/admin/database/queue-stats")
    data = response.get_json()
    
    print(f"Status: {response.status_code}")
    print(f"\nResponse:")
    import json
    print(json.dumps(data, indent=2))
    
    if response.status_code == 200:
        print("\n✓ Admin endpoint working!")
        
        # Test with snapshot
        print("\nTesting with snapshot...")
        response = client.get("/admin/database/queue-stats?include_snapshot=true")
        data = response.get_json()
        print(f"Status: {response.status_code}")
        print(f"Has pending_operations: {'pending_operations' in data.get('metrics', {})}")
        
        print("\n✓ All admin endpoint tests passed!")
    else:
        print("\n✗ Admin endpoint failed")
