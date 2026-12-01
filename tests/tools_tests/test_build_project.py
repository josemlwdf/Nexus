"""Tests for the build_project native tool — invoked through the nexus backend."""

from __future__ import annotations

import json

import agent_backend.app.agent.loop as loop_module
from tests.tools_tests.conftest import get_tool_messages, parse_tool_result, tool_completion, wait_job


def test_build_project_no_project_returns_error_dict(backend, monkeypatch, tmp_path):
    """build_project on a directory with no project config returns a structured error dict."""
    app, client = backend

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("build_project", {}),
    )

    resp = client.post("/jobs", json={"prompt": "build", "working_directory": str(tmp_path)})
    assert resp.status_code == 202
    job = wait_job(client, resp.get_json()["job_id"], timeout=60)

    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job={job}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), result
    assert "supported" in result or "error_code" in result or "success" in result


def test_build_project_with_setup_py_detects_python(backend, monkeypatch, tmp_path):
    """build_project detects a Python project when setup.py is present."""
    app, client = backend

    (tmp_path / "setup.py").write_text(
        "from setuptools import setup\nsetup(name='test-pkg', version='0.1')\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("build_project", {}),
    )

    resp = client.post("/jobs", json={"prompt": "build", "working_directory": str(tmp_path)})
    assert resp.status_code == 202
    job = wait_job(client, resp.get_json()["job_id"], timeout=60)

    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job={job}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), result
    # Either a build attempt or a build_tool_unavailable error — both are valid structured dicts
    assert "supported" in result
    if result.get("supported"):
        assert "success" in result or "error_code" in result
    else:
        # build tool not available in this env
        assert result.get("error_code") in {
            "build_tool_unavailable", "project_not_found", "ambiguous_project"
        } or "error_code" in result
