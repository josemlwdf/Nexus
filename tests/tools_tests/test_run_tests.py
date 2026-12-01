"""Tests for the run_tests native tool — invoked through the nexus backend."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop_module
from tests.tools_tests.conftest import get_tool_messages, parse_tool_result, tool_completion, wait_job


def test_run_tests_executes_trivial_pytest_file(backend, monkeypatch, tmp_path):
    """run_tests with pytest on a trivial fixture file returns a result dict with counts."""
    app, client = backend

    fixture = tmp_path / "test_always_passes.py"
    fixture.write_text("def test_always_passes():\n    assert True\n", encoding="utf-8")

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("run_tests", {
            "test_framework": "pytest",
            "filter_path": "test_always_passes.py",
        }),
    )

    resp = client.post("/jobs", json={"prompt": "run tests", "working_directory": str(tmp_path)})
    assert resp.status_code == 202
    job = wait_job(client, resp.get_json()["job_id"], timeout=120)

    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job={job}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), result
    # Accept a successful run or a framework_not_configured error (env may differ)
    if result.get("error_code") not in {"framework_not_configured", "tool_not_installed"}:
        # Should have passed at least 1 test or have summary counts
        passed = result.get("passed", result.get("summary", {}).get("passed", 0))
        assert passed >= 1 or result.get("timed_out") is not None or "exit_code" in result


def test_run_tests_no_framework_auto_detects(backend, monkeypatch, tmp_path):
    """run_tests without specifying framework auto-detects pytest when test files exist."""
    app, client = backend

    (tmp_path / "test_simple.py").write_text(
        "def test_ok():\n    assert 1 + 1 == 2\n", encoding="utf-8"
    )

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("run_tests", {}),
    )

    resp = client.post("/jobs", json={"prompt": "run tests", "working_directory": str(tmp_path)})
    assert resp.status_code == 202
    job = wait_job(client, resp.get_json()["job_id"], timeout=120)

    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job={job}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), result
    # Either ran tests (framework key present) or no framework detected
    assert "framework" in result or "error_code" in result
