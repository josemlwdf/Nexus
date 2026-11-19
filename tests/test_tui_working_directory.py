"""TUI workspace root propagation tests."""

from __future__ import annotations

import asyncio
from pathlib import Path

from nexus_tui.app.app import NexusTUI
from nexus_tui.app.config import TUISettings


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
