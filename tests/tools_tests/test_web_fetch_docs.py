"""Tests for the web_fetch_docs native tool — invoked through the nexus backend."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop_module
from tests.tools_tests.conftest import get_tool_messages, parse_tool_result, tool_completion, wait_job


def test_web_fetch_docs_fetches_example_com(backend, monkeypatch, tmp_path):
    """web_fetch_docs fetches https://example.com and returns content with 'Example Domain'."""
    app, client = backend

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("web_fetch_docs", {"url": "https://example.com", "html2text": True}),
    )

    resp = client.post("/jobs", json={"prompt": "fetch docs", "working_directory": str(tmp_path)})
    assert resp.status_code == 202
    job = wait_job(client, resp.get_json()["job_id"], timeout=60)

    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job={job}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), result
    assert result.get("supported") is True, f"fetch failed: {result}"
    assert "content" in result
    assert "Example Domain" in result["content"], f"unexpected content: {result['content'][:200]}"


def test_web_fetch_docs_returns_http_status(backend, monkeypatch, tmp_path):
    """web_fetch_docs response includes http_status and final_url fields."""
    app, client = backend

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("web_fetch_docs", {"url": "https://example.com"}),
    )

    resp = client.post("/jobs", json={"prompt": "fetch docs", "working_directory": str(tmp_path)})
    assert resp.status_code == 202
    job = wait_job(client, resp.get_json()["job_id"], timeout=60)

    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job={job}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), result
    assert result.get("supported") is True
    assert result.get("http_status") == 200
    assert "final_url" in result


def test_web_fetch_docs_blocks_private_ip(backend, monkeypatch, tmp_path):
    """web_fetch_docs returns ssrf_blocked for private/local targets."""
    app, client = backend

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("web_fetch_docs", {"url": "http://127.0.0.1/secret"}),
    )

    resp = client.post("/jobs", json={"prompt": "fetch docs", "working_directory": str(tmp_path)})
    assert resp.status_code == 202
    job = wait_job(client, resp.get_json()["job_id"], timeout=30)

    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job={job}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), result
    assert result.get("supported") is False
    assert result.get("error_code") in {"ssrf_blocked", "invalid_url"}
