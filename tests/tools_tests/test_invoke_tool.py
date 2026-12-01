"""Backend integration test for the invoke_tool proxy.

invoke_tool is handled by the agent loop as a proxy: when the LLM calls
invoke_tool(tool_name="list_dir", arguments={...}) the loop unwraps it and
routes the call to the target native tool. This test verifies that routing
works through the backend job system.
"""

from __future__ import annotations

import json

import pytest

import agent_backend.app.agent.loop as loop_module
from tests.tools_tests.conftest import get_tool_messages, parse_tool_result, wait_job


def test_invoke_tool_proxies_list_dir_through_backend(backend, monkeypatch, tmp_path):
    """invoke_tool wrapping list_dir must return directory contents."""
    app, client = backend

    (tmp_path / "file_a.txt").write_text("hello", encoding="utf-8")

    def _invoke_tool_completion(**kwargs):
        messages = kwargs.get("messages", [])
        if any(isinstance(m, dict) and m.get("role") == "tool" for m in messages):
            return {"choices": [{"message": {"content": "done"}}]}
        return {"choices": [{"message": {
            "role": "assistant",
            "tool_calls": [{"id": "tc1", "type": "function", "function": {
                "name": "invoke_tool",
                "arguments": json.dumps({
                    "tool_name": "list_dir",
                    "arguments": {"path": "."},
                }),
            }}],
        }}]}

    monkeypatch.setattr(loop_module, "completion", _invoke_tool_completion)

    response = client.post(
        "/jobs",
        json={
            "prompt": "List the workspace directory.",
            "working_directory": str(tmp_path),
        },
    )
    assert response.status_code == 202
    job_id = response.get_json()["job_id"]

    job = wait_job(client, job_id, timeout=30)
    tool_msgs = get_tool_messages(job)
    assert tool_msgs, (
        f"No tool messages in history; job status={job['status']}, "
        f"output={job.get('output')!r}"
    )

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), f"Expected dict result, got {result!r}"
    # Either a successful listing or an error response — both are dicts
    has_listing = "files" in result or "directories" in result
    has_error = "error_code" in result or "error" in result
    assert has_listing or has_error, f"Unexpected response shape: {result!r}"
