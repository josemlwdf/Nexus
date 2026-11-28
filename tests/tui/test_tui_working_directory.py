"""TUI workspace root propagation tests."""

from __future__ import annotations

import asyncio
from pathlib import Path

from textual.widgets import Label

from nexus_tui.app.app import NexusTUI
from nexus_tui.app.config import TUISettings
from nexus_tui.app.shared import JobState


def test_new_conversation_sends_tui_startup_directory(monkeypatch, tmp_path) -> None:
    launch_dir = tmp_path / "launch"
    later_dir = tmp_path / "later"
    launch_dir.mkdir()
    later_dir.mkdir()
    monkeypatch.chdir(launch_dir)
    app = NexusTUI(TUISettings(
        api_base_url="http://127.0.0.1:8000", poll_seconds=1,
        refresh_seconds=1, healthcheck_seconds=1,
        max_consecutive_failures_before_disconnect=3,
        theme=None, config_file=Path("tui.json"),
    ))
    sent: list[dict] = []

    class Response:
        status_code = 202
        text = ""

        def json(self):
            return {"job_id": "new-job"}

    class Client:
        async def post(self, _path, *, json):  # noqa: ANN001
            sent.append(json)
            return Response()

    async def run_test() -> None:
        app.client = Client()
        monkeypatch.chdir(later_dir)
        assert await app._create_job("hello") == "new-job"
        app.client = None

    asyncio.run(run_test())
    assert sent == [{"prompt": "hello", "mode": "agent", "working_directory": str(launch_dir)}]


def test_topbar_working_directory_updates_for_session_and_resets_on_clear(
    monkeypatch, tmp_path
) -> None:
    launch_dir = tmp_path / "launch"
    session_dir = tmp_path / "session"
    launch_dir.mkdir()
    session_dir.mkdir()
    monkeypatch.chdir(launch_dir)
    app = NexusTUI(
        TUISettings(
            api_base_url="http://127.0.0.1:8000",
            poll_seconds=3600,
            refresh_seconds=3600,
            healthcheck_seconds=3600,
            max_consecutive_failures_before_disconnect=3,
            theme=None,
            config_file=Path("tui.json"),
        )
    )

    async def check_health() -> None:
        return None

    async def fetch_available_models() -> dict:
        return {"selected_model": None, "models": []}

    monkeypatch.setattr(app, "_check_health", check_health)
    monkeypatch.setattr(app, "_fetch_available_models", fetch_available_models)

    async def run_test() -> None:
        async with app.run_test():
            label = app.query_one("#working-dir", Label)
            assert str(launch_dir) in str(label.render())

            job = JobState(
                id="job-workdir",
                status="completed",
                prompt="hi",
                history=[],
                output="ok",
                error=None,
                created_at=None,
                updated_at=None,
                working_directory=str(session_dir),
            )
            app._render_job(job)
            assert str(session_dir) in str(label.render())

            app._clear_local_workspace_state()
            assert str(launch_dir) in str(label.render())

    asyncio.run(run_test())
