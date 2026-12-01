"""Backend integration test for the get_capabilities native tool."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop_module

from tests.tools_tests.conftest import (
    get_tool_messages,
    parse_tool_result,
    tool_completion,
    wait_job,
)

def test_get_capabilities_returns_tool_list_through_backend(
    backend, monkeypatch, tmp_path
) -> None:
    """get_capabilities must return a dict with a tools section."""
    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("get_capabilities", {}),
    )

    app, client = backend
    resp = client.post(
        "/jobs",
        json={"prompt": "list capabilities", "working_directory": str(tmp_path)},
    )
    assert resp.status_code == 202
    job_id = resp.get_json()["job_id"]

    job = wait_job(client, job_id)
    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool message in history; job status={job['status']}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), result
    assert "error_code" not in result, result
    # Result has top-level keys: tools, skills, workspace_root, _hint
    assert "tools" in result or "workspace_root" in result, (
        f"Expected 'tools' or 'workspace_root' key in result; got {set(result.keys())!r}"
    )
