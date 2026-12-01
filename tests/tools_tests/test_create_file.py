"""Backend integration test for the create_file native tool."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop_module

from tests.tools_tests.conftest import get_tool_messages, parse_tool_result, tool_completion, wait_job


def test_create_file_through_backend(backend, monkeypatch, tmp_path):
    """create_file invoked through the backend creates the file on disk."""
    app, client = backend

    target = "hello.txt"
    content = "world_marker_content"

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("create_file", {
            "path": target,
            "content": content,
            "summary": "Create test file for backend integration test",
        }),
    )

    resp = client.post("/jobs", json={"prompt": "Create a file", "working_directory": str(tmp_path)})
    assert resp.status_code == 202
    job_id = resp.get_json()["job_id"]

    job = wait_job(client, job_id)
    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job status={job['status']}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), f"Expected dict result, got: {result!r}"
    assert result.get("created") is True, f"Expected created=True, got: {result}"
    assert "error_code" not in result, f"Tool returned error: {result}"

    written = tmp_path / target
    assert written.exists(), f"File was not created on disk at {written}"
    assert written.read_text(encoding="utf-8") == content
