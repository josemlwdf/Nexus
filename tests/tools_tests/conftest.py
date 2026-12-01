"""Shared fixtures for tools_tests backend integration tests."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from agent_backend.app import create_app
from agent_backend.app.database import shutdown_database_queue


@pytest.fixture
def backend(tmp_path, monkeypatch):
    """Create a backend app instance with a test config and yield (app, client)."""
    db_path = tmp_path / "test.db"
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({
            "app": {"db_path": str(db_path), "worker_threads": 1},
            "llm": [{"id": "test", "provider": "openai", "model": "test-model"}],
            "selected_model": "test",
            "mcp": [],
            "extras": {},
        }),
        encoding="utf-8",
    )
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    prompts_dir.joinpath("prompts.md").write_text(
        Path(__file__).resolve().parents[2].joinpath("prompts", "prompts.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    monkeypatch.setenv("NEXUS_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("AGENT_DB_PATH", str(db_path))

    app = create_app()
    app.config["TESTING"] = True

    with app.test_client() as client:
        yield app, client

    app.extensions["agent_backend"]["worker_manager"].stop()
    shutdown_database_queue()


def wait_job(client, job_id, timeout=30):
    """Poll until the job reaches a terminal state; raise on timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/jobs/{job_id}").get_json()
        if job["status"] in {"completed", "failed", "awaiting_input"}:
            return job
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not complete within {timeout}s")


def tool_completion(tool_name: str, tool_args: dict):
    """Return a deterministic completion stub that injects one tool call then finishes."""
    def _completion(**kwargs):
        messages = kwargs.get("messages", [])
        if any(isinstance(m, dict) and m.get("role") == "tool" for m in messages):
            return {"choices": [{"message": {"content": "done"}}]}
        return {"choices": [{"message": {
            "role": "assistant",
            "tool_calls": [{"id": "tc1", "type": "function", "function": {
                "name": tool_name,
                "arguments": json.dumps(tool_args),
            }}],
        }}]}
    return _completion


def two_step_completion(first_name: str, first_args: dict, second_name: str, second_args: dict):
    """Completion stub: first call → first_name, second call → second_name, third → done."""
    call_index = [0]

    def _completion(**kwargs):
        messages = kwargs.get("messages", [])
        tool_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]
        n = len(tool_msgs)
        if n == 0:
            return {"choices": [{"message": {
                "role": "assistant",
                "tool_calls": [{"id": "tc1", "type": "function", "function": {
                    "name": first_name,
                    "arguments": json.dumps(first_args),
                }}],
            }}]}
        if n == 1:
            return {"choices": [{"message": {
                "role": "assistant",
                "tool_calls": [{"id": "tc2", "type": "function", "function": {
                    "name": second_name,
                    "arguments": json.dumps(second_args),
                }}],
            }}]}
        return {"choices": [{"message": {"content": "done"}}]}

    return _completion


def get_tool_messages(job: dict) -> list[dict]:
    """Extract tool-role messages from job history."""
    return [m for m in job.get("history", []) if m.get("role") == "tool"]


def parse_tool_result(msg: dict):
    """Parse the content of a tool message as JSON (or return raw string)."""
    content = msg.get("content", "")
    if isinstance(content, str):
        try:
            return json.loads(content)
        except (json.JSONDecodeError, ValueError):
            return content
    return content
