"""Module documentation."""

import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_backend.app import create_app
from agent_backend.app.database import shutdown_database_queue
import agent_backend.app.agent.loop as loop
import agent_backend.app.agent.goals as goals
import agent_backend.app.agent.task_intake as task_intake


@pytest.fixture
def app_client(tmp_path, monkeypatch) -> None:
    """App client function."""
    # The Task Intent Compiler is a model call; tests never reach litellm.
    # Compilation is unavailable by default so ingest falls back to the
    # deterministic specification derived from the user text.
    def _unavailable_intake(**_kwargs):
        raise task_intake.IntakeError("compiler unavailable in tests")

    monkeypatch.setattr(task_intake, "compile_intake", _unavailable_intake)
    monkeypatch.setattr(goals, "evaluate_goal", lambda **kwargs: {
        "criteria": [{**item, "status": "passed", "evidence": "stubbed evaluator evidence"}
                     for item in kwargs["contract"].get("criteria", [])],
        "pending_work": [], "blockers": [], "complete": True,
    })
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **_kwargs: {"choices": [{"message": {"content": ""}}]},
    )
    db_path = tmp_path / "test.db"
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "app": {"db_path": str(db_path), "worker_threads": 1},
                "llm": [
                    {"id": "test-model", "provider": "openai", "model": "gpt-4o-mini"},
                    {"id": "test-alt", "provider": "anthropic", "model": "claude-test"},
                ],
                "selected_model": "test-model",
                "mcp": [],
                "extras": {},
            }
        ),
        encoding="utf-8",
    )
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir()
    prompt_dir.joinpath("prompts.md").write_text(
        Path(__file__).resolve().parents[1].joinpath("prompts", "prompts.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    monkeypatch.setenv("NEXUS_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("AGENT_DB_PATH", str(db_path))
    monkeypatch.setenv("AGENT_WORKER_THREADS", "1")
    monkeypatch.setenv("NEXUS_DEFAULT_WORKSPACE_ROOT", str(workspace_dir))

    app = create_app()
    app.config["TESTING"] = True

    with app.test_client() as client:
        yield app, client

    app.extensions["agent_backend"]["worker_manager"].stop()
    shutdown_database_queue()


@pytest.fixture
def wait_for_status():
    """Wait for status function."""

    def _wait_for_status(
        client, job_id, terminal_statuses, timeout_seconds: float = 3.0
    ):
        """Wait for status function."""
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            response = client.get(f"/jobs/{job_id}")
            if response.status_code == 200:
                payload = response.get_json()
                if payload["status"] in terminal_statuses:
                    return payload
            time.sleep(0.05)
        raise AssertionError(f"Job {job_id} did not reach {terminal_statuses} in time")

    return _wait_for_status
