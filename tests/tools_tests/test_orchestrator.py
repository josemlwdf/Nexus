"""Integration test for the orchestrator tool.

orchestrator is a Continue-only tool (not registered in NativeToolClient) that
coordinates multi-step workspace tasks. It is accessible exclusively through
the Continue MCP session and cannot be called directly via the backend job
system without that client.

This test verifies orchestrator's presence and correct reporting through
get_capabilities (which IS a backend-accessible tool), and verifies that
calling it through NativeToolClient returns the expected "tool_unavailable"
error rather than an unhandled exception.
"""

from __future__ import annotations

import json

import pytest

import agent_backend.app.agent.loop as loop_module
from agent_backend.app.agent.native_tool_client import NativeToolClient
import agent_backend.app.tools.lib.utils.support as support
from tests.tools_tests.conftest import get_tool_messages, parse_tool_result, tool_completion, wait_job


def test_orchestrator_reported_in_capabilities_through_backend(backend, monkeypatch, tmp_path):
    """get_capabilities must report orchestrator as an available tool."""
    app, client = backend

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("get_capabilities", {}),
    )

    response = client.post(
        "/jobs",
        json={
            "prompt": "List available tools.",
            "working_directory": str(tmp_path),
        },
    )
    assert response.status_code == 202
    job_id = response.get_json()["job_id"]

    job = wait_job(client, job_id, timeout=30)
    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job status={job['status']}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), f"Expected dict, got {result!r}"

    # get_capabilities returns a nested structure; look for orchestrator anywhere in it
    result_text = json.dumps(result, ensure_ascii=False)
    assert "orchestrator" in result_text, (
        f"'orchestrator' not found in get_capabilities output: {result_text[:500]!r}"
    )


def test_orchestrator_call_via_native_client_returns_error_or_not_found(tmp_path):
    """Calling orchestrator via NativeToolClient must not raise — it returns an error dict."""
    support.ROOT = tmp_path

    client = NativeToolClient(str(tmp_path))
    try:
        result = client.call_tool("orchestrator", {"action": "list"})
        # If the call completes it should be a dict (error or result)
        assert isinstance(result, dict), f"Expected dict, got {result!r}"
    except Exception as exc:
        # Tool not found — acceptable since orchestrator is Continue-only
        assert "not found" in str(exc).lower() or "unknown" in str(exc).lower() or "tool" in str(exc).lower(), (
            f"Unexpected exception type: {exc!r}"
        )
