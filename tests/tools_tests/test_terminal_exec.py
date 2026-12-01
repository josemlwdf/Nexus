"""Backend integration test for the terminal_exec native tool."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop_module

from tests.tools_tests.conftest import (
    get_tool_messages,
    parse_tool_result,
    tool_completion,
    wait_job,
)


def test_terminal_exec_echo_through_backend(backend, monkeypatch, tmp_path):
    """terminal_exec must run a command and return stdout through the backend job."""
    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("terminal_exec", {"command": "echo hello"}),
    )

    app, client = backend
    resp = client.post(
        "/jobs",
        json={"prompt": "Run echo hello", "working_directory": str(tmp_path)},
    )
    assert resp.status_code == 202
    job = wait_job(client, resp.get_json()["job_id"])

    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job={job}"
    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), f"Expected dict, got: {result!r}"
    assert "stdout" in result, f"Missing 'stdout' key: {result!r}"
    assert "hello" in result["stdout"], f"Expected 'hello' in stdout: {result['stdout']!r}"
