"""Backend integration test for the get_tool_details native tool."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop_module

from tests.tools_tests.conftest import (
    get_tool_messages,
    parse_tool_result,
    tool_completion,
    wait_job,
)


def test_get_tool_details_returns_schema_for_list_dir_through_backend(
    backend, monkeypatch, tmp_path
) -> None:
    """get_tool_details must return schema information for a known tool name."""
    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("get_tool_details", {"tool_name": "list_dir"}),
    )

    app, client = backend
    resp = client.post(
        "/jobs",
        json={"prompt": "get list_dir tool details", "working_directory": str(tmp_path)},
    )
    assert resp.status_code == 202
    job_id = resp.get_json()["job_id"]

    job = wait_job(client, job_id)
    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool message in history; job status={job['status']}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), result
    assert "error_code" not in result, f"Tool returned error: {result}"

    # Result must include the tool name and some schema info
    result_text = str(result)
    assert "list_dir" in result_text, f"Tool name not found in result: {result}"
    # At least description or parameters should be present
    assert any(
        key in result for key in ("description", "parameters", "schema", "arguments", "brief")
    ), f"No schema info found in result: {result}"
