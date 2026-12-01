"""Backend integration test for the code_get_diagnostics native tool."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop_module

from tests.tools_tests.conftest import (
    get_tool_messages,
    parse_tool_result,
    tool_completion,
    wait_job,
)

_PYTHON_CONTENT = "x = 1\ny = x + 2\n"


def test_code_get_diagnostics_returns_dict_through_backend(
    backend, monkeypatch, tmp_path
) -> None:
    """code_get_diagnostics must return a dict (even if no linter is installed)."""
    (tmp_path / "check_me.py").write_text(_PYTHON_CONTENT, encoding="utf-8")

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("code_get_diagnostics", {"path": "."}),
    )

    app, client = backend
    resp = client.post(
        "/jobs",
        json={"prompt": "run diagnostics", "working_directory": str(tmp_path)},
    )
    assert resp.status_code == 202
    job_id = resp.get_json()["job_id"]

    job = wait_job(client, job_id)
    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool message in history; job status={job['status']}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), f"Expected dict result, got: {result!r}"
    # May legitimately have no_linter_found when no linter is installed in the
    # tmp workspace, or return ok with findings — both are valid outcomes.
    # The test only asserts the tool was called and returned a structured dict.
    allowed_error_codes = {"no_linter_found", "not_found"}
    if "error_code" in result:
        assert result["error_code"] in allowed_error_codes, (
            f"Unexpected error_code: {result}"
        )
