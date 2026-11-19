"""Tests for TUI retry/backoff and disconnect-threshold behavior."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx

from nexus_tui.app.app import NexusTUI
from nexus_tui.app.config import TUISettings


def _settings(*, threshold: int | None) -> TUISettings:
    """Build test TUI settings."""
    return TUISettings(
        api_base_url="http://127.0.0.1:8000",
        poll_seconds=1.0,
        refresh_seconds=1.0,
        healthcheck_seconds=1.0,
        max_consecutive_failures_before_disconnect=threshold,
        theme=None,
        config_file=Path("nexus_tui/tui.json"),
    )


def test_report_connection_issue_waits_until_threshold() -> None:
    """It should avoid marking disconnected before threshold is reached."""
    app = NexusTUI(_settings(threshold=3))
    app._is_connected = True

    app._report_connection_issue("Backend unavailable", RuntimeError("boom"))

    assert app._consecutive_request_failures == 1
    assert app._is_connected is True
    assert app.sub_title == "Reconnecting (1/3)"


def test_report_connection_issue_disconnects_immediately_when_threshold_disabled() -> (
    None
):
    """It should disconnect on first failure when threshold is disabled."""
    app = NexusTUI(_settings(threshold=None))
    app._is_connected = False

    app._report_connection_issue("Backend unavailable", RuntimeError("boom"))

    assert app._consecutive_request_failures == 1
    assert app.sub_title == "Disconnected"
    assert app._is_connected is False


def test_jittered_backoff_grows_exponentially_and_caps() -> None:
    """Backoff delay should double by attempt and cap at max delay."""
    app = NexusTUI(_settings(threshold=3))

    first = app._jittered_backoff_delay(
        attempt=0,
        base_delay_seconds=0.2,
        max_delay_seconds=1.0,
        jitter_ratio=0.0,
    )
    second = app._jittered_backoff_delay(
        attempt=1,
        base_delay_seconds=0.2,
        max_delay_seconds=1.0,
        jitter_ratio=0.0,
    )
    capped = app._jittered_backoff_delay(
        attempt=10,
        base_delay_seconds=0.2,
        max_delay_seconds=1.0,
        jitter_ratio=0.0,
    )

    assert first == 0.2
    assert second == 0.4
    assert capped == 1.0


def test_model_update_suppresses_duplicate_requests() -> None:
    """It should ignore a second model choice while an update is in flight."""
    app = NexusTUI(_settings(threshold=3))
    app._model_update_in_progress = True

    asyncio.run(app._set_model("test-model"))

    assert app._model_update_in_progress is True


def test_stale_model_selection_refreshes_choices(monkeypatch) -> None:
    """It should refresh model choices when the backend rejects a stale ID."""
    app = NexusTUI(_settings(threshold=3))
    log_messages: list[str] = []
    refresh_calls: list[bool] = []

    class Log:
        def write(self, message: str, **_kwargs) -> None:
            log_messages.append(message)

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/llm/model"
        assert request.read() == b'{"id":"stale-model"}'
        return httpx.Response(400, json={"error": "unknown model ID"})

    async def refresh_models() -> None:
        refresh_calls.append(True)

    monkeypatch.setattr(app, "query_one", lambda *_args: Log())
    monkeypatch.setattr(app, "_show_available_models", refresh_models)

    async def update_model() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://backend",
        ) as client:
            app.client = client
            await app._set_model("stale-model")

    asyncio.run(update_model())

    assert refresh_calls == [True]
    assert any("no longer configured" in message for message in log_messages)
    assert app._model_update_in_progress is False


def test_stale_model_selection_handles_bom_prefixed_error(monkeypatch) -> None:
    """It should decode a BOM-prefixed backend error before refreshing choices."""
    app = NexusTUI(_settings(threshold=3))
    log_messages: list[str] = []
    refresh_calls: list[bool] = []

    class Log:
        def write(self, message: str, **_kwargs) -> None:
            log_messages.append(message)

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/llm/model"
        return httpx.Response(
            400,
            content=b'\xef\xbb\xbf{"error":"unknown model ID"}',
            headers={"content-type": "application/json"},
        )

    async def refresh_models() -> None:
        refresh_calls.append(True)

    monkeypatch.setattr(app, "query_one", lambda *_args: Log())
    monkeypatch.setattr(app, "_show_available_models", refresh_models)

    async def update_model() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://backend",
        ) as client:
            app.client = client
            await app._set_model("stale-model")

    asyncio.run(update_model())

    assert refresh_calls == [True]
    assert any("no longer configured" in message for message in log_messages)
    assert app._model_update_in_progress is False
