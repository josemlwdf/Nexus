"""Tests for the context window usage indicator in the prompt box."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

from textual.widgets import Label
from textual.color import Color

from nexus_tui.app.app import NexusTUI
from nexus_tui.app.config import TUISettings
from nexus_tui.app.shared import (
    ERROR_COLOR,
    GOLD_COLOR,
    MUTED_COLOR,
    STATUS_COLOR,
    JobState,
)


def _settings() -> TUISettings:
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

    monkeypatch.setattr(app, "_check_health", check_health)
    monkeypatch.setattr(app, "_fetch_available_models", fetch_available_models)


def test_context_indicator_hidden_when_no_job(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        async with app.run_test() as pilot:
            indicator = app.query_one("#context-indicator", Label)
            assert indicator.styles.display == "none"

            # Updating with None keeps it hidden
            app._update_context_indicator(None)
            assert indicator.styles.display == "none"

    asyncio.run(run_test())


def test_context_indicator_renders_token_usage_and_percentage(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        async with app.run_test():
            indicator = app.query_one("#context-indicator", Label)

            # Set model context window to 100,000
            app._selected_model_context_window = 100_000

            job = JobState(
                id="job-12345678",
                status="completed",
                prompt="Hello",
                history=[
                    {"role": "user", "content": "Hello there"},
                    {"role": "assistant", "content": "General Kenobi"},
                ],
                output="General Kenobi",
                error=None,
                created_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-01T00:00:01Z",
            )

            # Mock token estimation to return 10,000 tokens (10% of 100k)
            with patch.object(app, "_estimate_request_tokens", return_value=10_000):
                app._update_context_indicator(job)

            assert indicator.styles.display == "block"
            content = str(indicator.render())
            assert "ctx ~10k/100k 10%" in content
            session = app.query_one("#session-token-indicator", Label)
            assert "Total: ~10k tokens" in str(session.render())
            assert str(session.render().spans[0].style) == MUTED_COLOR

            # Mock 85,000 tokens (85% -> GOLD_COLOR, threshold is >= 80%)
            with patch.object(app, "_estimate_request_tokens", return_value=85_000):
                app._update_context_indicator(job)
            content = str(indicator.render())
            assert "ctx ~85k/100k 85%" in content
            assert str(session.render().spans[0].style) == GOLD_COLOR

            # Mock 96,000 tokens (96% -> ERROR_COLOR, threshold is >= 95%)
            with patch.object(app, "_estimate_request_tokens", return_value=96_000):
                app._update_context_indicator(job)
            content = str(indicator.render())
            assert "ctx ~96k/100k 96%" in content
            assert str(session.render().spans[0].style) == ERROR_COLOR

    asyncio.run(run_test())


def test_context_indicator_without_limit(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        async with app.run_test():
            indicator = app.query_one("#context-indicator", Label)
            app._selected_model_context_window = None

            job = JobState(
                id="job-12345678",
                status="completed",
                prompt="Hello",
                history=[{"role": "user", "content": "Hello there"}],
                output="Hi",
                error=None,
                created_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-01T00:00:01Z",
            )

            with patch.object(app, "_estimate_request_tokens", return_value=42_000):
                app._update_context_indicator(job)

            assert indicator.styles.display == "block"
            content = str(indicator.render())
            assert "ctx ~42k" in content
            assert "/" not in content
            assert "%" not in content

    asyncio.run(run_test())


def test_stop_slash_command_cancels_selected_job_without_shortcut(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        async with app.run_test() as pilot:
            assert not app.query("#stop-job")
            prompt = app.query_one("#command-input")
            submitted: list[str] = []
            app.submit_prompt_text = submitted.append
            prompt.focus()
            await pilot.press("a", "ctrl+j")
            assert prompt.text == "a"
            await pilot.press("enter")
            assert submitted == ["a"]

            app.active_job_id = "selected-job"
            with patch.object(app, "_stop_active_job") as stop:
                await pilot.press("ctrl+escape")
                await pilot.pause()
                stop.assert_not_awaited()

            app.submit_prompt_text = NexusTUI.submit_prompt_text.__get__(app)
            prompt.text = "/stop"
            with patch.object(app, "_stop_active_job") as stop:
                app.submit_prompt_text("/stop")
                await pilot.pause()
                stop.assert_awaited_once_with()

    asyncio.run(run_test())


def test_selected_session_shows_backend_cumulative_total(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        async with app.run_test():
            app._selected_model_context_window = 100_000
            job = JobState(
                id="selected-session",
                status="completed",
                prompt="Hello",
                history=[{"role": "user", "content": "Hello"}],
                output="Hi",
                error=None,
                created_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-01T00:00:01Z",
                latest_request_tokens=12,
                total_tokens=3456,
                usage_estimated=False,
            )
            app._update_context_indicator(job)

            context = app.query_one("#context-indicator", Label)
            total = app.query_one("#session-token-indicator", Label)
            assert context.styles.display == "block"
            assert "ctx 12/100k 0%" in str(context.render())
            assert total.styles.display == "block"
            assert "Total: 3.5k tokens" in str(total.render())

    asyncio.run(run_test())


def test_clear_workspace_hides_context_indicator(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        async with app.run_test():
            indicator = app.query_one("#context-indicator", Label)
            app._selected_model_context_window = 100_000

            job = JobState(
                id="job-12345678",
                status="completed",
                prompt="Hello",
                history=[{"role": "user", "content": "Hello"}],
                output="Hi",
                error=None,
                created_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-01T00:00:01Z",
            )
            app._render_job(job)
            assert indicator.styles.display == "block"

            # Clear workspace
            app._clear_local_workspace_state()
            assert indicator.styles.display == "none"

    asyncio.run(run_test())


def test_session_indicators_are_mounted_in_topbar_and_connection_status_is_minimal(
    monkeypatch,
) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())

        class Response:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {"workers": 2, "mcp_tools": ["tool_a"]}

        async def request_with_backoff(*_args, **_kwargs) -> Response:
            return Response()

        async def fetch_available_models() -> dict:
            return {"selected_model": None, "models": []}

        async def load_persisted_jobs() -> None:
            return None

        monkeypatch.setattr(app, "_request_with_backoff", request_with_backoff)
        monkeypatch.setattr(app, "_fetch_available_models", fetch_available_models)
        monkeypatch.setattr(app, "_load_persisted_jobs", load_persisted_jobs)

        async with app.run_test() as pilot:
            await pilot.pause(0.05)
            topbar = app.query_one("#topbar")
            prompt_box = app.query_one("#prompt-box")

            # answer-model is in #prompt-header (inside #prompt-box), not in #topbar
            # context-indicator, session-token-indicator, working-dir are in #prompt-footer
            for widget_id in (
                "#answer-model",
                "#context-indicator",
                "#session-token-indicator",
                "#working-dir",
            ):
                assert prompt_box.query_one(widget_id) is not None
                assert not topbar.query(widget_id)

            status_text = str(app.query_one("#connection-status", Label).render())
            assert "Connected" in status_text
            assert "Workers:" not in status_text
            assert "MCP tools:" not in status_text

    asyncio.run(run_test())
