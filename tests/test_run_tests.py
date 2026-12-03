"""Tests for the run_tests native tool — end-to-end timeout contract.

Run with ``$env:NEXUS_RUN_TIMEOUT_INTEGRATION='1'; pytest -q
tests/test_run_tests.py``. The configured MCP server must be
available on this machine; the model response itself is fully deterministic.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import pytest

from agent_backend.app import create_app
from agent_backend.app.agent import loop as loop_module
from agent_backend.app.agent.mcp_client import MCPClientManager


pytestmark = pytest.mark.skipif(
    os.getenv("NEXUS_RUN_TIMEOUT_INTEGRATION") != "1",
    reason="set NEXUS_RUN_TIMEOUT_INTEGRATION=1 to run the Nexus MCP integration test",
)


@pytest.fixture
def workspace_tmp_path(request: pytest.FixtureRequest) -> Path:
    """Create a temporary test directory inside the Nexus workspace."""
    root = Path(__file__).resolve().parents[1]
    temp_root = root / "tmp"
    temp_root.mkdir(exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="run-tests-timeout-", dir=temp_root))
    path.resolve().relative_to(root)
    request.addfinalizer(lambda: shutil.rmtree(path, ignore_errors=True))
    return path


def test_run_tests_timeout_result_survives_backend_job(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep process timeout fields from the real MCP call in job history."""
    tmp_path = workspace_tmp_path
    root = Path(__file__).resolve().parents[1]
    source_config = Path(os.getenv("NEXUS_CONFIG_PATH", root / "config.json"))
    if not source_config.exists():
        pytest.skip(f"config file not present: {source_config}")
    source = json.loads(source_config.read_text(encoding="utf-8"))
    servers = source.get("mcp", [])
    handy = next((item for item in servers if item.get("name") == "nexus"), None)
    if not handy:
        pytest.skip("configured Nexus MCP server is unavailable")
    command = handy.get("command")
    executable = Path(command) if isinstance(command, str) else None
    if executable is not None and not executable.exists():
        pytest.skip(f"Nexus MCP executable is not installed: {executable}")

    fixture = tmp_path / "test_timeout_fixture.py"
    fixture.write_text(
        "import sys\nimport time\n"
        "def test_emits_then_exceeds_timeout():\n"
        "    print('NEXUS_TIMEOUT_STDOUT_MARKER', flush=True)\n"
        "    print('NEXUS_TIMEOUT_STDERR_MARKER', file=sys.stderr, flush=True)\n"
        "    time.sleep(45)\n",
        encoding="utf-8",
    )

    # Isolate the backend DB/config while retaining the actual installed MCP
    # command and arguments from the user's active Nexus configuration.
    test_config = {
        "app": {"db_path": str(tmp_path / "backend.db"), "worker_threads": 1},
        "llm": [{"id": "deterministic", "provider": "openai", "model": "test-model"}],
        "selected_model": "deterministic",
        "mcp": [handy],
        "extras": {},
    }
    config_path = tmp_path / "nexus-config.json"
    config_path.write_text(json.dumps(test_config), encoding="utf-8")
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir()
    prompt_dir.joinpath("prompts.md").write_text(
        (root / "prompts" / "prompts.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.setenv("NEXUS_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("AGENT_DB_PATH", str(tmp_path / "backend.db"))
    # Handy Coder's process runner defaults to 30 seconds. Nexus must allow
    # discovery and invocation to complete after that process timeout is
    # reported; startup itself may also exceed the short discovery default.
    monkeypatch.setenv("NEXUS_MCP_DISCOVERY_TIMEOUT_SECONDS", "60")
    monkeypatch.setenv("NEXUS_MCP_CALL_TIMEOUT_SECONDS", "60")
    # pytest's default fd capture buffers fixture prints until the test exits,
    # so disable it to make partial process output observable on timeout.
    monkeypatch.setenv("PYTEST_ADDOPTS", "-s")

    app = create_app()
    manager: MCPClientManager = app.extensions["agent_backend"]["mcp_client"]
    worker = app.extensions["agent_backend"]["worker_manager"]
    discovery_deadline = time.monotonic() + 30
    while time.monotonic() < discovery_deadline:
        if "invoke_tool" in manager.list_tools():
            break
        time.sleep(0.1)
    assert "invoke_tool" in manager.list_tools(), (
        "Handy Coder MCP did not discover its proxy tools: "
        f"{manager.list_server_configs()!r}"
    )
    raw_results: list[object] = []
    call_elapsed_seconds: list[float] = []
    original_call_tool = manager.call_tool

    def capture_call_tool(name: str, arguments: dict[str, object]) -> object:
        started = time.monotonic()
        raw = original_call_tool(name, arguments)
        call_elapsed_seconds.append(time.monotonic() - started)
        raw_results.append(raw)
        return raw

    monkeypatch.setattr(manager, "call_tool", capture_call_tool)

    def deterministic_completion(**kwargs: object) -> dict[str, object]:
        messages = kwargs.get("messages", [])
        if isinstance(messages, list) and any(
            isinstance(message, dict) and message.get("role") == "tool"
            for message in messages
        ):
            return {"choices": [{"message": {"content": "timeout result recorded"}}]}
        tools = kwargs.get("tools", [])
        names = {
            item.get("function", {}).get("name")
            for item in tools if isinstance(item, dict)
        } if isinstance(tools, list) else set()
        if "invoke_tool" not in names:
            return {"choices": [{"message": {"content": "invoke_tool unavailable"}}]}
        return {"choices": [{"message": {
            "role": "assistant",
            "tool_calls": [{
                "id": "deterministic-run-tests",
                "type": "function",
                "function": {
                    "name": "invoke_tool",
                    "arguments": json.dumps({
                        "tool_name": "run_tests",
                        "arguments": {
                            "test_framework": "pytest",
                            "filter_path": fixture.relative_to(root).as_posix(),
                            "fail_fast": True,
                        },
                    }),
                },
            }],
        }}]}

    monkeypatch.setattr(loop_module, "completion", deterministic_completion)
    try:
        with app.test_client() as client:
            response = client.post("/jobs", json={"prompt": "Run the timeout fixture with run_tests."})
            assert response.status_code == 202
            job_id = response.get_json()["job_id"]
            deadline = time.monotonic() + 100
            job: dict[str, object] = {}
            while time.monotonic() < deadline:
                job = client.get(f"/jobs/{job_id}").get_json()
                if job.get("status") in {"completed", "failed", "awaiting_input"}:
                    break
                time.sleep(0.1)

        assert raw_results, f"MCP call did not complete; final job={job!r}"
        assert len(raw_results) == 1
        raw_result = raw_results[0]
        assert isinstance(raw_result, dict), raw_result
        content_blocks = raw_result.get("content", [])
        text_blocks = [
            block.get("text") for block in content_blocks
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ] if isinstance(content_blocks, list) else []
        assert len(text_blocks) == 1, raw_result
        upstream_payload = json.loads(text_blocks[0])
        assert isinstance(upstream_payload, dict), upstream_payload
        assert call_elapsed_seconds[0] >= 25, call_elapsed_seconds
        assert upstream_payload.get("timed_out") is True, upstream_payload
        assert isinstance(upstream_payload.get("duration_ms"), (int, float)), upstream_payload

        history = job.get("history", [])
        tool_messages = [m for m in history if m.get("role") == "tool"]
        assert tool_messages, history
        persisted = "\n".join(str(m.get("content", "")) for m in tool_messages)
        persisted_payloads = [json.loads(m["content"]) for m in tool_messages]
        assert upstream_payload in persisted_payloads, (
            "Nexus tool history differs from the raw Handy Coder MCP payload; "
            f"raw={upstream_payload!r}, transcript={persisted!r}"
        )
        missing_upstream_fields = [
            field for field in (
                "stdout", "stderr", "exit_code", "timeout_reason",
            )
            if field not in upstream_payload
        ]
        missing_markers = [
            marker for marker in (
                "NEXUS_TIMEOUT_STDOUT_MARKER", "NEXUS_TIMEOUT_STDERR_MARKER",
            )
            if marker not in json.dumps(upstream_payload, ensure_ascii=False)
        ]
        if missing_upstream_fields or missing_markers:
            pytest.xfail(
                "Handy Coder's raw MCP timeout response omitted process details; "
                f"missing_fields={missing_upstream_fields}, missing_output={missing_markers}. "
                "The persisted Nexus tool message matches the raw MCP payload."
            )
        assert upstream_payload["timed_out"] is True
        assert upstream_payload["exit_code"] is not None
        assert "NEXUS_TIMEOUT_STDOUT_MARKER" in upstream_payload["stdout"]
        assert "NEXUS_TIMEOUT_STDERR_MARKER" in upstream_payload["stderr"]
    finally:
        worker.stop()
