"""Backend integration test for the search_text native tool."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop_module

from tests.tools_tests.conftest import (
    get_tool_messages,
    parse_tool_result,
    tool_completion,
    wait_job,
)


def test_search_text_finds_file_content_through_backend(
    backend, monkeypatch, tmp_path
) -> None:
    """search_text must locate a known literal string in a workspace file."""
    marker = "FINDME_UNIQUE_MARKER_XQ7Z"
    (tmp_path / "needle.txt").write_text(f"line before\n{marker}\nline after\n", encoding="utf-8")

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("search_text", {"query": marker, "is_regex": False}),
    )

    app, client = backend
    resp = client.post(
        "/jobs",
        json={"prompt": "find the marker text", "working_directory": str(tmp_path)},
    )
    assert resp.status_code == 202
    job_id = resp.get_json()["job_id"]

    job = wait_job(client, job_id)
    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool message in history; job status={job['status']}"

    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), result
    assert "error_code" not in result, result
    matches = result.get("matches", [])
    assert len(matches) >= 1, f"Expected >=1 match, got: {result}"
    first_match = matches[0]
    # match dict has: {"path": ..., "line": <int>, "text": <str>}
    assert marker in str(first_match.get("text", "") or first_match)
