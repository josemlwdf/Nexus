"""Backend integration test for the apply_edits native tool."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop_module

from tests.tools_tests.conftest import get_tool_messages, parse_tool_result, tool_completion, wait_job


def test_apply_edits_through_backend(backend, monkeypatch, tmp_path):
    """apply_edits invoked through the backend replaces text in a workspace file."""
    app, client = backend

    target = "edit_target.txt"
    (tmp_path / target).write_text("hello world", encoding="utf-8")

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("apply_edits", {
            "edits": [{"path": target, "pattern": "hello", "replacement": "goodbye"}],
            "summary": "Replace hello with goodbye in test file",
        }),
    )

    resp = client.post("/jobs", json={"prompt": "Edit a file", "working_directory": str(tmp_path)})
    assert resp.status_code == 202
    job_id = resp.get_json()["job_id"]

    job = wait_job(client, job_id)
    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job status={job['status']}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), f"Expected dict result, got: {result!r}"
    assert "error_code" not in result, f"Tool returned error: {result}"
    assert result.get("written_files") or result.get("dry_run") is False or result.get("edits"), (
        f"Expected successful edit result: {result}"
    )

    final_content = (tmp_path / target).read_text(encoding="utf-8")
    assert "goodbye" in final_content, f"Expected 'goodbye' in file content: {final_content!r}"
    assert "hello" not in final_content, f"Expected 'hello' to be replaced: {final_content!r}"
