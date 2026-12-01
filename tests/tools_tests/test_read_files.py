"""Backend integration test for the read_files native tool."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop_module

from tests.tools_tests.conftest import get_tool_messages, parse_tool_result, tool_completion, wait_job


def test_read_files_through_backend(backend, monkeypatch, tmp_path):
    """read_files invoked through the backend returns the file content."""
    app, client = backend

    marker_content = "NEXUS_READ_FILES_UNIQUE_MARKER_12345"
    target = "marker.txt"
    (tmp_path / target).write_text(marker_content, encoding="utf-8")

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("read_files", {"paths": [target]}),
    )

    resp = client.post("/jobs", json={"prompt": "Read the file", "working_directory": str(tmp_path)})
    assert resp.status_code == 202
    job_id = resp.get_json()["job_id"]

    job = wait_job(client, job_id)
    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job status={job['status']}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), f"Expected dict result, got: {result!r}"
    assert "files" in result, f"Expected 'files' key in result: {result}"
    assert result["files"], f"Expected non-empty files list: {result}"
    file_entry = result["files"][0]
    assert marker_content in file_entry.get("content", ""), (
        f"Marker not found in file content: {file_entry}"
    )
