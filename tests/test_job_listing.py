"""Tests for persisted job listing and TUI history display helpers."""

from __future__ import annotations

import getpass
from pathlib import Path

from agent_backend.app.database import create_job, init_db, list_jobs, update_job
from nexus_tui.app.app import NexusTUI
from nexus_tui.app.config import TUISettings


def _settings() -> TUISettings:
    """Build default test settings for NexusTUI."""
    return TUISettings(
        api_base_url="http://127.0.0.1:8000",
        poll_seconds=1.0,
        refresh_seconds=1.0,
        healthcheck_seconds=1.0,
        max_consecutive_failures_before_disconnect=3,
        theme=None,
        config_file=Path("nexus_tui/tui.json"),
    )


def test_list_jobs_returns_newest_first_with_history(tmp_path) -> None:
    """It should return stored jobs newest first with parsed history."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)

    first = create_job(db_path, prompt="first")
    second = create_job(db_path, prompt="second")
    update_job(
        db_path,
        first["id"],
        status="completed",
        history=[
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "done"},
        ],
    )

    jobs = list_jobs(db_path)

    assert [job["id"] for job in jobs] == [second["id"], first["id"]]
    assert jobs[1]["history"][-1] == {"role": "assistant", "content": "done"}


def test_list_jobs_respects_limit(tmp_path) -> None:
    """It should cap the number of returned jobs."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    for index in range(5):
        create_job(db_path, prompt=f"p{index}")

    assert len(list_jobs(db_path, limit=2)) == 2


def test_jobs_endpoint_lists_persisted_jobs(app_client, wait_for_status) -> None:
    """GET /jobs should expose stored conversations."""
    _, client = app_client

    created = client.post("/jobs", json={"prompt": "hello list"})
    job_id = created.get_json()["job_id"]
    wait_for_status(client, job_id, {"completed", "failed"})

    response = client.get("/jobs")

    assert response.status_code == 200
    jobs = response.get_json()["jobs"]
    assert [job["id"] for job in jobs] == [job_id]
    assert jobs[0]["history"][0] == {"role": "user", "content": "hello list"}


def test_jobs_endpoint_rejects_bad_limit(app_client) -> None:
    """GET /jobs should reject non-integer limits."""
    _, client = app_client

    assert client.get("/jobs?limit=abc").status_code == 400


def test_display_role_maps_user_and_assistant() -> None:
    """It should show the whoami user and nexus instead of raw roles."""
    app = NexusTUI(_settings())

    assert app._display_role("user") == getpass.getuser()
    assert app._display_role("assistant") == "nexus"
    assert app._display_role("tool") == "tool"