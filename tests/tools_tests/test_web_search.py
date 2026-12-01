"""Tests for the web_search native tool — invoked through the nexus backend."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop_module
from tests.tools_tests.conftest import get_tool_messages, parse_tool_result, tool_completion, wait_job


def test_web_search_returns_structured_result(backend, monkeypatch, tmp_path):
    """web_search returns a dict with query, source, results, and result_count keys."""
    app, client = backend

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("web_search", {"query": "example.com"}),
    )

    resp = client.post("/jobs", json={"prompt": "search the web", "working_directory": str(tmp_path)})
    assert resp.status_code == 202
    job = wait_job(client, resp.get_json()["job_id"], timeout=60)

    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job={job}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), result
    assert "query" in result
    assert "results" in result
    assert isinstance(result["results"], list)
    assert "result_count" in result
    assert result["query"] == "example.com"


def test_web_search_fallback_flag(backend, monkeypatch, tmp_path):
    """web_search with fallback=True routes through the Bing fallback path."""
    app, client = backend

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("web_search", {"query": "example.com", "fallback": True}),
    )

    resp = client.post("/jobs", json={"prompt": "search the web", "working_directory": str(tmp_path)})
    assert resp.status_code == 202
    job = wait_job(client, resp.get_json()["job_id"], timeout=60)

    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job={job}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), result
    assert "results" in result
    assert isinstance(result["results"], list)
