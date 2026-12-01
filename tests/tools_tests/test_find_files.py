"""Backend integration test for the find_files native tool."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop_module

from tests.tools_tests.conftest import get_tool_messages, parse_tool_result, tool_completion, wait_job


def test_find_files_through_backend(backend, monkeypatch, tmp_path):
    """find_files invoked through the backend finds the right files by pattern."""
    app, client = backend

    (tmp_path / "unique_alpha_file.py").write_text("# python", encoding="utf-8")
    (tmp_path / "unique_beta_file.txt").write_text("text", encoding="utf-8")

    # glob_pattern matches substrings in names; "unique_alpha" is specific enough
    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("find_files", {"glob_pattern": "unique_alpha"}),
    )

    resp = client.post("/jobs", json={"prompt": "Find the file", "working_directory": str(tmp_path)})
    assert resp.status_code == 202
    job_id = resp.get_json()["job_id"]

    job = wait_job(client, job_id)
    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job status={job['status']}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), f"Expected dict result, got: {result!r}"
    files = result.get("files", [])
    assert any("unique_alpha_file.py" in f for f in files), (
        f"Expected unique_alpha_file.py in results, got: {files}"
    )
    assert not any("unique_beta_file.txt" in f for f in files), (
        f"unique_beta_file.txt should not appear in results, got: {files}"
    )
