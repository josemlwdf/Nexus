"""Backend integration test for the inspect_image native tool.

Creates a minimal valid PNG in tmp_path and calls inspect_image through
the backend job system. When no vision model is configured the tool returns
status='unavailable' — that is accepted; only the response shape is checked.
"""

from __future__ import annotations

import json

import pytest

import agent_backend.app.agent.loop as loop_module
from tests.tools_tests.conftest import get_tool_messages, parse_tool_result, tool_completion, wait_job

# Minimal 1×1 white PNG (valid file signature and IDAT chunk)
_MINIMAL_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
    b"\x90wS\xde"
    b"\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def test_inspect_image_returns_response_dict_through_backend(backend, monkeypatch, tmp_path):
    """inspect_image must return a dict through the backend job system."""
    app, client = backend

    # Place the PNG inside tmp_path so the tool can find it workspace-relative
    img_file = tmp_path / "sample.png"
    img_file.write_bytes(_MINIMAL_PNG)

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion(
            "inspect_image",
            {"image_path": "sample.png", "prompt": "Describe this image.", "output_mode": "concise"},
        ),
    )

    response = client.post(
        "/jobs",
        json={
            "prompt": "Inspect the image.",
            "working_directory": str(tmp_path),
        },
    )
    assert response.status_code == 202
    job_id = response.get_json()["job_id"]

    job = wait_job(client, job_id, timeout=60)
    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job status={job['status']}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), f"Expected dict, got {type(result)}: {result!r}"
    # Acceptable: status='completed' with result, or status='unavailable' (no vision model)
    assert "status" in result or "error_code" in result, (
        f"Response missing 'status' or 'error_code': {result!r}"
    )
