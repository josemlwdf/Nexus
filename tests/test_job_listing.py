"""Tests for persisted job listing and TUI history display helpers."""

from __future__ import annotations

import asyncio
import getpass
from pathlib import Path

from textual.widgets import Label

from agent_backend.app.database import create_job, init_db, list_jobs, update_job
from nexus_tui.app.app import NexusTUI
from nexus_tui.app.config import TUISettings
from nexus_tui.app.shared import JobState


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
    assert isinstance(jobs[0]["goal_contract"], dict)
    assert jobs[0]["goal_contract"]["objective"] == "second"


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
    assert isinstance(jobs[0]["goal"], dict)
    assert jobs[0]["goal"]["objective"] == "hello list"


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


def test_tui_cli_header_renders_only_goal_and_criteria(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())

        async def check_health() -> None:
            return None

        async def fetch_available_models() -> dict:
            return {"selected_model": None, "models": []}

        monkeypatch.setattr(app, "_check_health", check_health)
        monkeypatch.setattr(app, "_fetch_available_models", fetch_available_models)

        job = JobState(
            id="parent-12345678",
            status="running",
            prompt="coordinate",
            history=[],
            output=None,
            error=None,
            created_at=None,
            updated_at=None,
            goal={
                "objective": "Ship the layout update",
                "criteria": [{"status": "passed", "description": "Header updated"}],
                "pending_work": ["Should not appear"],
                "stop_reason": "decision_required",
            },
        )
        async with app.run_test():
            title = app.query_one("#cli-header", Label)
            assert title.styles.display == "none"

            app._render_job(job)
            rendered_title = str(title.render())
            assert title.styles.display == "block"
            assert "GOAL Ship the layout update" in rendered_title
            assert "CRITERIA 1/1 passed" in rendered_title

            job.goal = {}
            app._render_job(job)
            assert title.styles.display == "none"
            assert str(title.render()) == ""

    asyncio.run(run_test())


def test_to_job_state_handles_string_and_dict_goal() -> None:
    """TUI _to_job_state should normalize string, dict, or missing goal payloads."""
    app = NexusTUI(_settings())

    dict_state = app._to_job_state({"id": "1", "goal": {"objective": "dict-goal"}})
    assert dict_state.goal == {"objective": "dict-goal"}

    str_state = app._to_job_state({"id": "2", "goal": '{"objective": "str-goal"}'})
    assert str_state.goal == {"objective": "str-goal"}

    none_state = app._to_job_state({"id": "3", "goal": None})
    assert none_state.goal == {}

    invalid_state = app._to_job_state({"id": "4", "goal": "not-valid-json"})
    assert invalid_state.goal == {}

