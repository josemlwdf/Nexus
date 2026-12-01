"""Backend integration test for the skills_manage native tool."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop_module

from tests.tools_tests.conftest import (
    get_tool_messages,
    parse_tool_result,
    tool_completion,
    wait_job,
)


def test_skills_manage_list_through_backend(backend, monkeypatch, tmp_path):
    """skills_manage(action='list') must return a dict through the backend job."""
    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("skills_manage", {"action": "list"}),
    )

    app, client = backend
    resp = client.post(
        "/jobs",
        json={"prompt": "List available skills", "working_directory": str(tmp_path)},
    )
    assert resp.status_code == 202
    job = wait_job(client, resp.get_json()["job_id"])

    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job={job}"
    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), f"Expected dict, got: {result!r}"
    # Must have some list-like field (skills, items, results, etc.)
    list_fields = [k for k, v in result.items() if isinstance(v, list)]
    assert list_fields or "skills" in result or "items" in result or "count" in result, (
        f"Expected a list-containing field in result: {result!r}"
    )
