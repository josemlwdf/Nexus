"""Backend integration test for the git_manage native tool."""

from __future__ import annotations

import subprocess

import agent_backend.app.agent.loop as loop_module

from tests.tools_tests.conftest import (
    get_tool_messages,
    parse_tool_result,
    tool_completion,
    wait_job,
)


def _init_repo(path) -> None:
    """Initialize a bare git repo suitable for status queries."""
    for cmd in (
        ["git", "init"],
        ["git", "config", "user.email", "test@test.com"],
        ["git", "config", "user.name", "Test"],
    ):
        subprocess.run(cmd, cwd=str(path), check=True, capture_output=True)


def test_git_manage_status_through_backend(backend, monkeypatch, tmp_path):
    """git_manage(action='status') must return status info through the backend job."""
    _init_repo(tmp_path)

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("git_manage", {"action": "status", "repo_path": str(tmp_path)}),
    )

    app, client = backend
    resp = client.post(
        "/jobs",
        json={"prompt": "Get git status", "working_directory": str(tmp_path)},
    )
    assert resp.status_code == 202
    job = wait_job(client, resp.get_json()["job_id"])

    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job={job}"
    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), f"Expected dict, got: {result!r}"
    assert "error_code" not in result, f"Tool returned error: {result!r}"
    # Status response includes branch or porcelain data
    assert any(k in result for k in ("branch", "files", "stdout", "staged", "unstaged", "clean")), (
        f"Unexpected status shape: {result!r}"
    )
