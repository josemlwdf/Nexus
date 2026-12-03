"""Opt-in live test for Puter tool calling through the Nexus backend API.

Run with ``NEXUS_RUN_PUTER_TOOL_INTEGRATION=1 pytest -q
tests/test_puter_tool_integration.py``. This makes real requests to Puter.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path

import pytest

from agent_backend.app import create_app
from agent_backend.app.database import list_model_requests


def _assert_job_records_puter_tool_round(
    job: dict[str, object],
    requests: list[dict[str, object]],
    *,
    marker: str,
    expected_model: str,
) -> None:
    assert job.get("status") == "completed", job
    history = job.get("history")
    assert isinstance(history, list), history

    assistant_tool_turns = [
        message
        for message in history
        if isinstance(message, dict)
        and message.get("role") == "assistant"
        and message.get("tool_calls")
    ]
    assert assistant_tool_turns, f"assistant did not record a tool call: {history!r}"
    list_dir_calls = [
        call
        for turn in assistant_tool_turns
        for call in turn.get("tool_calls", [])
        if isinstance(call, dict)
        and call.get("function", {}).get("name", "").endswith("_list_dir")
    ]
    assert list_dir_calls, f"assistant did not call list_dir: {assistant_tool_turns!r}"

    tool_results = [
        message.get("content", "")
        for message in history
        if isinstance(message, dict) and message.get("role") == "tool"
    ]
    assert tool_results, f"no tool result was recorded: {history!r}"
    assert any(marker in str(result) for result in tool_results), (
        f"tool results did not contain marker {marker!r}: {tool_results!r}"
    )

    final_answer = str(job.get("output") or "")
    assert marker in final_answer, (
        f"final answer omitted marker {marker!r}: {final_answer!r}"
    )

    assert requests, "backend recorded no assistant model requests"
    assert all(item.get("model") == expected_model for item in requests), (
        "assistant turn used a model other than the configured Puter model: "
        f"{[item.get('model') for item in requests]!r}"
    )


def _valid_job_fixture(marker: str) -> tuple[dict[str, object], list[dict[str, object]]]:
    return (
        {
            "status": "completed",
            "history": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-list-dir",
                            "function": {
                                "name": "mcp_marker_filesystem_list_dir",
                                "arguments": "{}",
                            },
                        }
                    ],
                },
                {"role": "tool", "content": f'["{marker}"]'},
            ],
            "output": marker,
        },
        [{"model": "puter/deepseek/deepseek-v4-pro"}],
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("tool_call", "assistant did not record a tool call"),
        ("marker", "tool results did not contain marker"),
        ("model", "assistant turn used a model other than the configured Puter model"),
    ],
)
def test_transcript_assertions_reject_missing_evidence(
    mutation: str, message: str
) -> None:
    marker = "NEXUS_PUTER_TOOL_MARKER_TEST"
    job, requests = _valid_job_fixture(marker)
    if mutation == "tool_call":
        job["history"] = [{"role": "assistant", "content": "No tool call"}]
    elif mutation == "marker":
        job["history"] = [
            *job["history"][:1],
            {"role": "tool", "content": '["different-file"]'},
        ]
    else:
        requests[0]["model"] = "another-provider/another-model"

    with pytest.raises(AssertionError, match=message):
        _assert_job_records_puter_tool_round(
            job,
            requests,
            marker=marker,
            expected_model="puter/deepseek/deepseek-v4-pro",
        )


@pytest.mark.skipif(
    os.getenv("NEXUS_RUN_PUTER_TOOL_INTEGRATION") != "1",
    reason="set NEXUS_RUN_PUTER_TOOL_INTEGRATION=1 for a live Puter request",
)
def test_configured_puter_model_calls_list_dir_through_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path(__file__).resolve().parents[2]
    source_config_path = Path(
        os.getenv("NEXUS_CONFIG_PATH", root / "config.json")
    ).expanduser()
    if not source_config_path.exists():
        pytest.skip(f"config file not present: {source_config_path}")
    source_config = json.loads(source_config_path.read_text(encoding="utf-8"))
    matches = [
        item
        for item in source_config.get("llm", [])
        if item.get("provider") == "puter"
        and item.get("model") == "deepseek/deepseek-v4-pro"
    ]
    assert len(matches) == 1, (
        "expected exactly one configured Puter deepseek/deepseek-v4-pro entry"
    )
    provider = matches[0]
    provider_id = provider.get("id")
    assert isinstance(provider_id, str) and provider_id, "Puter entry needs a configured id"

    marker = f"NEXUS_PUTER_TOOL_MARKER_{uuid.uuid4().hex}"
    marker_dir = tmp_path / "marker-directory"
    marker_dir.mkdir()
    (marker_dir / marker).write_text("unique tool result", encoding="utf-8")

    server_script = tmp_path / "list_dir_server.py"
    server_script.write_text(
        "from pathlib import Path\n"
        "from mcp.server.mcpserver import MCPServer\n"
        "mcp = MCPServer(name='puter-list-dir-integration')\n"
        "@mcp.tool()\n"
        "def list_dir(path: str) -> list[str]:\n"
        "    return sorted(item.name for item in Path(path).iterdir())\n"
        "mcp.run(transport='stdio')\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "puter-integration.db"
    test_config = {
        "app": {"db_path": str(db_path), "worker_threads": 1},
        # Preserve all configured credentials and URL settings, and include no
        # other provider so the backend cannot route to a fallback model.
        "llm": [provider],
        "selected_model": provider_id,
        "mcp": [
            {
                "name": "marker-filesystem",
                "command": sys.executable,
                "args": [str(server_script)],
                "tools": ["list_dir"],
            }
        ],
        "extras": {},
    }
    config_path = tmp_path / "nexus-config.json"
    config_path.write_text(json.dumps(test_config), encoding="utf-8")
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir()
    (prompt_dir / "prompts.md").write_text(
        (root / "prompts" / "prompts.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    monkeypatch.setenv("NEXUS_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("AGENT_DB_PATH", str(db_path))
    monkeypatch.setenv("AGENT_WORKER_THREADS", "1")

    app = create_app()
    app.config["TESTING"] = True
    manager = app.extensions["agent_backend"]["mcp_client"]
    try:
        discovery_deadline = time.monotonic() + 30
        while time.monotonic() < discovery_deadline:
            if manager.list_tools() == ["list_dir"]:
                break
            time.sleep(0.1)
        assert manager.list_tools() == ["list_dir"], (
            f"local MCP server did not expose only list_dir: {manager.list_tools()!r}"
        )

        with app.test_client() as client:
            response = client.post(
                "/jobs",
                json={
                    "prompt": (
                        f"Call list_dir with path {str(marker_dir)!r}. "
                        f"Return the exact filename {marker} from the tool result."
                    ),
                    "working_directory": str(tmp_path),
                },
            )
            assert response.status_code == 202, response.get_json()
            job_id = response.get_json()["job_id"]

            deadline = time.monotonic() + 180
            job: dict[str, object] = {}
            while time.monotonic() < deadline:
                poll = client.get(f"/jobs/{job_id}")
                assert poll.status_code == 200, poll.get_json()
                job = poll.get_json()
                if job.get("status") in {"completed", "failed", "awaiting_input"}:
                    break
                time.sleep(0.25)

        requests = list_model_requests(str(db_path), str(job_id))
        _assert_job_records_puter_tool_round(
            job,
            requests,
            marker=marker,
            expected_model=f"puter/{provider['model']}",
        )
    finally:
        app.extensions["agent_backend"]["worker_manager"].stop()
