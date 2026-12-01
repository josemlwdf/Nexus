"""Backend integration test for the capture_url_screenshot native tool.

Calls the tool through the nexus backend job system and verifies it returns
a valid response dict. gowitness may not be installed; setup_required or
error responses are acceptable — only the response shape is checked.
"""

from __future__ import annotations

import json

import pytest

import agent_backend.app.agent.loop as loop_module
from tests.tools_tests.conftest import get_tool_messages, parse_tool_result, tool_completion, wait_job


def test_capture_url_screenshot_returns_response_dict_through_backend(
    backend, monkeypatch, tmp_path
):
    """capture_url_screenshot must return a response dict through the backend job."""
    app, client = backend

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion(
            "capture_url_screenshot",
            {"url": "https://example.com", "timeout_seconds": 30},
        ),
    )

    response = client.post(
        "/jobs",
        json={
            "prompt": "Screenshot example.com",
            "working_directory": str(tmp_path),
        },
    )
    assert response.status_code == 202
    job_id = response.get_json()["job_id"]

    job = wait_job(client, job_id, timeout=120)
    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job status={job['status']}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), f"Expected dict, got {type(result)}: {result!r}"
    # ok=True with image_path, or ok=False with error_code — either is valid
    assert "ok" in result, f"Response missing 'ok' key: {result!r}"
