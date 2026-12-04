"""Backend integration test for the code_polish native tool."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop_module

from tests.tools_tests.conftest import (
    get_tool_messages,
    parse_tool_result,
    tool_completion,
    wait_job,
)

_PYTHON_CONTENT = "def foo():\n    return 42\n"


def test_code_polish_runs_on_python_file_through_backend(
    backend, monkeypatch, tmp_path
) -> None:
    """code_polish must process a valid Python file without an error_code."""
    target = tmp_path / "sample.py"
    target.write_text(_PYTHON_CONTENT, encoding="utf-8")

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion(
            "code_polish",
            {"path": "sample.py"},
        ),
    )

    app, client = backend
    resp = client.post(
        "/jobs",
        json={"prompt": "polish sample.py", "working_directory": str(tmp_path)},
    )
    assert resp.status_code == 202
    job_id = resp.get_json()["job_id"]

    job = wait_job(client, job_id)
    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool message in history; job status={job['status']}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), result
    assert "error_code" not in result, f"Tool returned an error: {result}"
    # Result should reference the target path
    assert "sample.py" in str(result), f"Path not in result: {result}"
