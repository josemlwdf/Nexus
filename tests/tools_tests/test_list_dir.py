"""Backend integration test for the list_dir native tool."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop_module

from tests.tools_tests.conftest import get_tool_messages, parse_tool_result, tool_completion, wait_job


def test_list_dir_through_backend(backend, monkeypatch, tmp_path):
    """list_dir invoked through the backend returns the workspace files."""
    app, client = backend

    marker = "nexus_list_dir_marker.txt"
    (tmp_path / marker).write_text("marker content", encoding="utf-8")

    monkeypatch.setattr(loop_module, "completion", tool_completion("list_dir", {"path": "."}))

    resp = client.post("/jobs", json={"prompt": "List the workspace", "working_directory": str(tmp_path)})
    assert resp.status_code == 202
    job_id = resp.get_json()["job_id"]

    job = wait_job(client, job_id)
    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job status={job['status']}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), f"Expected dict result, got: {result!r}"
    files = result.get("files", [])
    assert any(marker in f for f in files), (
        f"Marker '{marker}' not found in result files: {files}"
    )
