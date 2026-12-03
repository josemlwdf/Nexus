"""Tests that /stop updates the TUI before the backend request completes."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from nexus_tui.app.app import NexusTUI
from nexus_tui.app.config import TUISettings
from nexus_tui.app.shared import JobState


def _settings() -> TUISettings:
    return TUISettings(
        api_base_url="http://127.0.0.1:8000",
        poll_seconds=1.0,
        refresh_seconds=1.0,
        healthcheck_seconds=1.0,
        max_consecutive_failures_before_disconnect=3,
        theme=None,
        config_file=Path("nexus_tui/tui.json"),
    )


def _job() -> JobState:
    return JobState(
        id="job-1",
        status="running",
        prompt="do work",
        history=[{"role": "user", "content": "do work"}],
        output="Working...",
        error=None,
        created_at=None,
        updated_at=None,
    )


def _app_with_job(job: JobState) -> NexusTUI:
    app = NexusTUI(_settings())
    app.jobs[job.id] = job
    app.job_order.append(job.id)
    app.active_job_id = job.id
    app._render_job = lambda _job: None  # type: ignore[method-assign]
    app._render_job_list = lambda: None  # type: ignore[method-assign]
    app._update_status_hints = lambda: None  # type: ignore[method-assign]
    return app


class _PendingResponse:
    status_code = 200

    def json(self) -> dict:
        return {
            "id": "job-1",
            "status": "cancelled",
            "prompt": "do work",
            "history": [],
            "output": "Stopped by user.",
        }

    def raise_for_status(self) -> None:
        return None


def test_stop_shows_cancelled_before_request_returns() -> None:
    job = _job()
    app = _app_with_job(job)
    observed: dict = {}

    async def post(_url: str):
        # The UI must already read Stopped before the request resolves.
        observed["status"] = app.jobs["job-1"].status
        return _PendingResponse()

    app.client = SimpleNamespace(post=post)  # type: ignore[assignment]
    asyncio.run(app._stop_active_job())

    assert observed["status"] == "cancelled"
    assert app.jobs["job-1"].status == "cancelled"
    assert "job-1" not in app._locally_stopped


def test_stop_restores_state_on_transport_failure() -> None:
    job = _job()
    app = _app_with_job(job)

    async def post(_url: str):
        raise RuntimeError("connection reset")

    app.client = SimpleNamespace(post=post)  # type: ignore[assignment]
    app.query_one = lambda *args, **kwargs: SimpleNamespace(  # type: ignore[method-assign]
        write=lambda *a, **k: None
    )
    asyncio.run(app._stop_active_job())

    assert app.jobs["job-1"].status == "running"
    assert "job-1" not in app._locally_stopped


def test_stale_running_snapshot_keeps_stopped_state() -> None:
    job = _job()
    app = _app_with_job(job)
    app._locally_stopped.add("job-1")
    app.jobs["job-1"] = replace(job, status="cancelled")

    async def get_job(_job_id: str) -> JobState:
        return replace(job, status="running")

    app._get_job = get_job  # type: ignore[method-assign]
    asyncio.run(app._fetch_and_store_job("job-1"))

    assert app.jobs["job-1"].status == "cancelled"
    assert "job-1" in app._locally_stopped
