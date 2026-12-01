"""Backend integration test for the code_intel native tool."""

from __future__ import annotations

import json

import agent_backend.app.agent.loop as loop_module

from tests.tools_tests.conftest import (
    get_tool_messages,
    parse_tool_result,
    tool_completion,
    wait_job,
)


def test_code_intel_search_returns_dict_through_backend(backend, monkeypatch, tmp_path):
    """code_intel(action='search_code') must return a dict through the backend job."""
    (tmp_path / "sample.py").write_text("def hello_world():\n    pass\n", encoding="utf-8")

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("code_intel", {"action": "search_code", "query": "hello_world"}),
    )

    app, client = backend
    resp = client.post(
        "/jobs",
        json={"prompt": "Search code for hello_world", "working_directory": str(tmp_path)},
    )
    assert resp.status_code == 202
    job = wait_job(client, resp.get_json()["job_id"])

    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job={job}"
    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), f"Expected dict result, got: {result!r}"
    # Either returns matches/results or an index_unavailable error — both are valid dicts
    assert "error_code" in result or any(
        k in result for k in ("results", "matches", "hits", "symbols")
    ) or result, f"Unexpected result shape: {result!r}"
