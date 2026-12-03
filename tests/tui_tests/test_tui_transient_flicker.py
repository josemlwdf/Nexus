"""Regression tests: `/mcp` and `/help` output must not flicker.

Both commands write a one-shot "transient system message" into the
conversation log. Two faults used to cause visible flicker while that output
was displayed:

1. ``_write_system_message`` rendered the transcript once with the transient
   cleared and appended the output in a second draw.
2. ``_render_job`` forced ``should_scroll_to_bottom`` whenever a transient was
   present, defeating the ``skip_rebuild`` fast path, so every timer tick
   reloaded the whole ``ConversationLog`` buffer.

These tests pin the single-draw contract and the tick-stability contract by
counting ``ConversationLog.load_text`` calls.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from rich.text import Text
from textual.widgets import Label, ListView

from nexus_tui.app.app import NexusTUI
from nexus_tui.app.config import TUISettings
from nexus_tui.app.shared import JobState
from nexus_tui.app.ui.widgets import ConversationLog, JobItem


def _settings() -> TUISettings:
    """Long intervals keep the real timer tasks out of the test window."""
    return TUISettings(
        api_base_url="http://127.0.0.1:8000",
        poll_seconds=3600,
        refresh_seconds=3600,
        healthcheck_seconds=3600,
        max_consecutive_failures_before_disconnect=3,
        theme=None,
        config_file=Path("nexus_tui/tui.json"),
    )


def _disable_startup_requests(app: NexusTUI, monkeypatch) -> None:
    async def check_health() -> None:
        return None

    async def fetch_available_models() -> dict:
        return {"selected_model": None, "models": []}

    async def get_job(job_id: str) -> JobState | None:
        return app.jobs.get(job_id)

    monkeypatch.setattr(app, "_check_health", check_health)
    monkeypatch.setattr(app, "_fetch_available_models", fetch_available_models)
    monkeypatch.setattr(app, "_get_job", get_job)


class _CountedLog:
    """Patch helper: count ``ConversationLog.load_text`` calls and payloads."""

    def __init__(self) -> None:
        self.payloads: list[str] = []

    def __enter__(self) -> "_CountedLog":
        self._original = ConversationLog.load_text

        def _counting(self_log, text: str) -> None:
            counter.payloads.append(text)
            counter._original(self_log, text)

        counter = self
        ConversationLog.load_text = _counting  # type: ignore[assignment]
        return self

    def __exit__(self, *_exc: object) -> None:
        ConversationLog.load_text = self._original  # type: ignore[assignment]

    @property
    def count(self) -> int:
        return len(self.payloads)


def _running_job(app: NexusTUI, job_id: str = "flicker-job") -> JobState:
    job = app._to_job_state(
        {
            "id": job_id,
            "status": "running",
            "prompt": "Original prompt",
            "history": [
                {"role": "user", "content": "Original prompt"},
                {"role": "assistant", "content": "Older reply"},
            ],
        }
    )
    app.active_job_id = job.id
    app.jobs[job.id] = job
    return job


class _McpResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"servers": [], "native_tools": ["read_files"]}


class _McpClient:
    async def get(self, *_args: Any, **_kwargs: Any) -> _McpResponse:
        return _McpResponse()

    async def aclose(self) -> None:
        return None


async def _idle_ticks(app: NexusTUI) -> None:
    """Exercise every timer callback that runs while output is displayed."""
    await app._poll_active_job()
    await app._refresh_known_jobs()
    await app._check_health()
    app._animate_generating()
    await app._refresh_model_availability()


# ---------------------------------------------------------------------------
# /mcp
# ---------------------------------------------------------------------------


def test_mcp_output_renders_in_one_load_and_is_stable_across_ticks(monkeypatch) -> None:
    """`/mcp` draws once, and idle ticks never reload the transcript."""

    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        _running_job(app)

        async with app.run_test() as pilot:
            app.client = _McpClient()
            await pilot.pause()
            await app._refresh_known_jobs()  # let the initial render settle

            with _CountedLog() as log:
                await app._submit_text("/mcp")
                await pilot.pause()

            assert log.count == 1
            assert "MCP Servers" in log.payloads[0]
            log_view = app.query_one("#log-output", ConversationLog)
            stable_text = log_view.text

            with _CountedLog() as log:
                await _idle_ticks(app)
                await pilot.pause()

            assert log.count == 0
            assert log_view.text == stable_text
            app.client = None

    asyncio.run(run_test())


def test_mcp_output_text_present_in_single_load(monkeypatch) -> None:
    """The one load must already contain the command output (no empty frame)."""

    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        _running_job(app)

        async with app.run_test() as pilot:
            app.client = _McpClient()
            await pilot.pause()
            await app._refresh_known_jobs()

            with _CountedLog() as log:
                await app._submit_text("/mcp")
                await pilot.pause()

            assert log.count == 1
            assert "MCP Servers" in log.payloads[0]
            assert "Available Tools" in log.payloads[0]
            app.client = None

    asyncio.run(run_test())


# ---------------------------------------------------------------------------
# /help
# ---------------------------------------------------------------------------


def test_help_output_renders_in_one_load_and_is_stable_across_ticks(
    monkeypatch,
) -> None:
    """`/help` draws once, and idle ticks never reload the transcript."""

    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        _running_job(app)

        async with app.run_test() as pilot:
            await pilot.pause()
            await app._refresh_known_jobs()

            with _CountedLog() as log:
                await app._submit_text("/help")
                await pilot.pause()

            assert log.count == 1
            assert "Slash commands" in log.payloads[0]
            log_view = app.query_one("#log-output", ConversationLog)
            stable_text = log_view.text

            with _CountedLog() as log:
                await _idle_ticks(app)
                await pilot.pause()

            assert log.count == 0
            assert log_view.text == stable_text
            app.client = None

    asyncio.run(run_test())


# ---------------------------------------------------------------------------
# Change detection
# ---------------------------------------------------------------------------


def test_transient_rebuilds_once_when_content_changes(monkeypatch) -> None:
    """A new command output triggers exactly one rebuild, identical output none."""

    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = _running_job(app)

        async with app.run_test() as pilot:
            await pilot.pause()

            app._write_system_message(Text("First output"))
            await pilot.pause()

            # Identical ticks with unchanged output: no rebuild.
            with _CountedLog() as log:
                app._render_job(job)
                app._render_job(job)
                await pilot.pause()
            assert log.count == 0

            # New command output: exactly one rebuild containing the new text.
            with _CountedLog() as log:
                app._write_system_message(Text("Second output"))
                await pilot.pause()
            assert log.count == 1
            assert "Second output" in log.payloads[0]
            app.client = None

    asyncio.run(run_test())


def test_identical_renders_do_not_update_steady_labels(monkeypatch) -> None:
    """A repeat render of unchanged state must not refresh steady labels."""

    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = _running_job(app)

        async with app.run_test() as pilot:
            await pilot.pause()
            app._render_job(job)
            await pilot.pause()

            updated: list[str] = []
            original_update = Label.update

            def counting_update(self_label, content="", **kwargs):  # type: ignore[no-untyped-def]
                updated.append(str(getattr(content, "plain", content)))
                return original_update(self_label, content, **kwargs)

            monkeypatch.setattr(Label, "update", counting_update)

            app._render_job(job)

            # The generating indicator animates, which is intentional; every
            # other steady label (header, model, status hints, context) must
            # stay untouched on an identical render.
            allowed = {"Generating.", "Generating..", "Generating...", "Generating...."}
            assert all(text in allowed for text in updated), updated
            app.client = None

    asyncio.run(run_test())


# ---------------------------------------------------------------------------
# No active job
# ---------------------------------------------------------------------------


def test_mcp_without_active_job_is_single_load(monkeypatch) -> None:
    """With no active session, `/mcp` still renders in a single load."""

    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        async with app.run_test() as pilot:
            app.client = _McpClient()
            await pilot.pause()

            with _CountedLog() as log:
                await app._submit_text("/mcp")
                await pilot.pause()

            assert log.count == 1
            assert log.payloads[0]
            assert "MCP Servers" in log.payloads[0]
            app.client = None

    asyncio.run(run_test())


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def test_sidebar_labels_not_rewritten_when_unchanged(monkeypatch) -> None:
    """Re-rendering an unchanged sidebar must not rewrite job labels."""

    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        app.jobs = {
            "job-a": _running_job(app, "job-a"),
            "job-b": _running_job(app, "job-b"),
        }
        app.job_order = ["job-a", "job-b"]

        async with app.run_test() as pilot:
            app._render_job_list()
            await pilot.pause()
            job_list = app.query_one("#job-list", ListView)
            first_rows = list(job_list.children)

            rewrites: list[str] = []
            original_update = Label.update

            def counting_update(self_label, content="", **kwargs):  # type: ignore[no-untyped-def]
                if isinstance(self_label.parent, JobItem):
                    rewrites.append(str(getattr(content, "plain", content)))
                return original_update(self_label, content, **kwargs)

            monkeypatch.setattr(Label, "update", counting_update)

            app._render_job_list()
            await pilot.pause()

            assert list(job_list.children) == first_rows
            assert rewrites == []
            app.client = None

    asyncio.run(run_test())
