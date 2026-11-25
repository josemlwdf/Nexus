"""Tests for retry_failed_job, POST /jobs/<id>/retry, TUI auto-retry, and 'continue'."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from textual.widgets import RichLog

from agent_backend.app.database import (
    create_job,
    get_job,
    init_db,
    retry_failed_job,
    update_job,
)
from nexus_tui.app.app import MODEL_NOT_FOUND_ERROR_PREFIX, NexusTUI
from nexus_tui.app.config import TUISettings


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
        return

    async def fetch_available_models() -> dict:
        return {"selected_model": "test-model", "models": []}

    monkeypatch.setattr(app, "_check_health", check_health)
    monkeypatch.setattr(app, "_fetch_available_models", fetch_available_models)


# ---------------------------------------------------------------------------
# Task 1: Database retry_failed_job unit tests
# ---------------------------------------------------------------------------


def test_retry_failed_job_transitions_to_queued_and_preserves_history(tmp_path) -> None:
    db_path = str(tmp_path / "test.db")
    init_db(db_path)
    created = create_job(db_path, "initial prompt")
    job_id = created["id"]
    original_history = [
        {"role": "user", "content": "initial prompt"},
        {"role": "assistant", "content": "working on it"},
    ]
    update_job(
        db_path,
        job_id,
        status="failed",
        error="context_window_limit_exceeded: request still requires 5000 tokens",
        output="Failed due to context limit.",
        history=original_history,
    )

    retried = retry_failed_job(db_path, job_id)
    assert retried is not None
    assert retried["status"] == "queued"
    assert retried["error"] is None
    assert retried["output"] == "Retrying failed request."
    assert retried["history"] == original_history
    assert retried["active_task"] == created["active_task"]
    assert retried["task_context"] == created["task_context"]
    assert retried["goal_contract"] == created["goal_contract"]


def test_retry_failed_job_returns_none_for_missing_job(tmp_path) -> None:
    db_path = str(tmp_path / "test.db")
    init_db(db_path)
    assert retry_failed_job(db_path, "non-existent-id") is None


@pytest.mark.parametrize("status", ["queued", "running", "completed", "awaiting_input"])
def test_retry_failed_job_returns_none_for_non_failed_status(tmp_path, status: str) -> None:
    db_path = str(tmp_path / "test.db")
    init_db(db_path)
    job_id = create_job(db_path, "prompt")["id"]
    update_job(db_path, job_id, status=status)
    assert retry_failed_job(db_path, job_id) is None
    assert get_job(db_path, job_id)["status"] == status


# ---------------------------------------------------------------------------
# Task 2: API endpoint POST /jobs/<job_id>/retry integration tests
# ---------------------------------------------------------------------------


def test_retry_endpoint_retries_failed_job_and_worker_picks_up(
    app_client, wait_for_status
) -> None:
    app, client = app_client
    db_path = app.extensions["agent_backend"]["db_path"]

    job_id = create_job(db_path, "hello")["id"]
    update_job(
        db_path,
        job_id,
        status="failed",
        error="context_window_limit_exceeded: too many tokens",
        history=[{"role": "user", "content": "hello"}],
    )

    resp = client.post(f"/jobs/{job_id}/retry")
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["id"] == job_id
    assert payload["status"] == "queued"
    assert payload["error"] is None
    assert payload["history"] == [{"role": "user", "content": "hello"}]

    final_job = wait_for_status(client, job_id, {"completed", "failed"})
    assert final_job["status"] == "completed"


def test_retry_endpoint_returns_404_for_missing_job(app_client) -> None:
    _app, client = app_client
    resp = client.post("/jobs/does-not-exist/retry")
    assert resp.status_code == 404
    assert resp.get_json()["error"] == "job_not_found"


def test_retry_endpoint_returns_409_for_non_failed_job(app_client) -> None:
    app, client = app_client
    db_path = app.extensions["agent_backend"]["db_path"]
    job_id = create_job(db_path, "running job")["id"]
    update_job(db_path, job_id, status="running")

    resp = client.post(f"/jobs/{job_id}/retry")
    assert resp.status_code == 409
    assert resp.get_json()["error"] == "job_not_failed"


# ---------------------------------------------------------------------------
# Tasks 3, 4, 5, 6: TUI context-window detection, auto-retry, and 'continue'
# ---------------------------------------------------------------------------


def test_tui_context_window_error_sets_job_id_and_auto_retries_on_model_switch(
    monkeypatch,
) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        models_payload = {
            "selected_model": "small-model",
            "models": [
                {"id": "small-model", "model": "gpt-4", "provider": "openai", "context_window_tokens": 8192},
                {"id": "large-model", "model": "claude-sonnet-4-5", "provider": "anthropic", "context_window_tokens": 200000},
            ],
        }
        monkeypatch.setattr(app, "_fetch_available_models", AsyncMock(return_value=models_payload))

        post_calls: list[tuple[str, dict | None]] = []

        async def fake_post(url: str, json: dict | None = None):
            post_calls.append((url, json))
            req = httpx.Request("POST", f"http://127.0.0.1:8000{url}")
            if url == "/llm/model":
                return httpx.Response(200, json={"selected_model": json["id"]}, request=req)
            if url == "/jobs/job-ctx-1/retry":
                return httpx.Response(
                    200,
                    json={
                        "id": "job-ctx-1",
                        "prompt": "analyze codebase",
                        "status": "queued",
                        "output": "Retrying failed request.",
                        "error": None,
                        "history": [{"role": "user", "content": "analyze codebase"}],
                    },
                    request=req,
                )
            raise AssertionError(f"Unexpected POST {url}")

        started_listeners: list[str] = []
        monkeypatch.setattr(app, "_start_progress_listener", lambda jid: started_listeners.append(jid))
        monkeypatch.setattr(app, "push_screen", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Modal should not open")))

        failed_job = app._to_job_state(
            {
                "id": "job-ctx-1",
                "prompt": "analyze codebase",
                "status": "failed",
                "error": "context_window_limit_exceeded: request still requires 12000 tokens (limit 8192)",
                "history": [{"role": "user", "content": "analyze codebase"}],
            }
        )

        async with app.run_test() as pilot:
            await pilot.pause()
            app._upsert_job(failed_job)
            app.active_job_id = failed_job.id
            app.client = AsyncMock()
            app.client.post = fake_post
            await app._maybe_prompt_model_selection(failed_job)
            assert app._last_context_window_error_job_id == "job-ctx-1"
            assert app._last_failed_prompt is None

            await app._set_model("large-model")
            await pilot.pause(0.05)

            assert ("/llm/model", {"id": "large-model"}) in post_calls
            assert ("/jobs/job-ctx-1/retry", None) in post_calls
            assert app._last_context_window_error_job_id is None
            assert app.jobs["job-ctx-1"].status == "queued"
            assert "job-ctx-1" in started_listeners

    asyncio.run(run_test())


def test_tui_model_not_found_still_uses_confirmation_modal(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        models_payload = {
            "selected_model": "missing-model",
            "models": [
                {"id": "valid-model", "model": "gpt-4o", "provider": "openai", "context_window_tokens": 128000},
            ],
        }
        monkeypatch.setattr(app, "_fetch_available_models", AsyncMock(return_value=models_payload))

        async def fake_post(url: str, json: dict | None = None):
            req = httpx.Request("POST", f"http://127.0.0.1:8000{url}")
            if url == "/llm/model":
                return httpx.Response(200, json={"selected_model": json["id"]}, request=req)
            raise AssertionError(f"Unexpected POST {url}")

        app.client = AsyncMock()
        app.client.post = fake_post

        pushed_screens: list[object] = []
        monkeypatch.setattr(app, "push_screen", lambda screen, callback=None: pushed_screens.append((screen, callback)))

        failed_job = app._to_job_state(
            {
                "id": "job-mnf-1",
                "prompt": "hello world",
                "status": "failed",
                "error": f"{MODEL_NOT_FOUND_ERROR_PREFIX} model missing-model not found",
            }
        )

        async with app.run_test() as pilot:
            await pilot.pause()
            app._upsert_job(failed_job)
            app.client = AsyncMock()
            app.client.post = fake_post
            await app._maybe_prompt_model_selection(failed_job)
            assert app._last_failed_prompt == "hello world"
            assert app._last_context_window_error_job_id is None

            await app._set_model("valid-model")
            assert len(pushed_screens) == 1
            assert app._pending_retry_prompt == "hello world"

    asyncio.run(run_test())


def test_tui_normal_model_switch_without_error_does_not_retry(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        post_calls: list[str] = []

        async def fake_post(url: str, json: dict | None = None):
            post_calls.append(url)
            if url == "/llm/model":
                return httpx.Response(200, json={"selected_model": json["id"]})
            raise AssertionError(f"Unexpected POST {url}")

        app.client = AsyncMock()
        app.client.post = fake_post

        async with app.run_test() as pilot:
            await pilot.pause()
            app.client = AsyncMock()
            app.client.post = fake_post
            await app._set_model("test-alt")
            assert post_calls == ["/llm/model"]

    asyncio.run(run_test())


@pytest.mark.parametrize("continue_text", ["continue", "Continue", "  continue  "])
def test_tui_continue_retries_failed_job(monkeypatch, continue_text: str) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        post_calls: list[str] = []

        async def fake_post(url: str, json: dict | None = None):
            post_calls.append(url)
            req = httpx.Request("POST", f"http://127.0.0.1:8000{url}")
            if url == "/jobs/job-fail-1/retry":
                return httpx.Response(
                    200,
                    json={
                        "id": "job-fail-1",
                        "prompt": "original prompt",
                        "status": "queued",
                        "output": "Retrying failed request.",
                        "error": None,
                        "history": [{"role": "user", "content": "original prompt"}],
                    },
                    request=req,
                )
            raise AssertionError(f"Unexpected POST {url}")

        app.client = AsyncMock()
        app.client.post = fake_post
        monkeypatch.setattr(app, "_start_progress_listener", lambda jid: None)

        failed_job = app._to_job_state(
            {
                "id": "job-fail-1",
                "prompt": "original prompt",
                "status": "failed",
                "error": "some generic error",
                "history": [{"role": "user", "content": "original prompt"}],
            }
        )

        async with app.run_test() as pilot:
            await pilot.pause()
            app._upsert_job(failed_job)
            app.active_job_id = failed_job.id
            app.client = AsyncMock()
            app.client.post = fake_post
            await app._submit_text(continue_text)
            assert post_calls == ["/jobs/job-fail-1/retry"]
            assert app.jobs["job-fail-1"].status == "queued"

    asyncio.run(run_test())


def test_tui_continue_on_awaiting_input_responds_and_on_completed_creates_new_job(
    monkeypatch,
) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        respond_mock = AsyncMock(
            return_value=app._to_job_state(
                {"id": "job-await", "prompt": "p", "status": "queued"}
            )
        )
        create_mock = AsyncMock(return_value="job-new")
        monkeypatch.setattr(app, "_respond_to_job", respond_mock)
        monkeypatch.setattr(app, "_create_job", create_mock)
        monkeypatch.setattr(app, "_start_progress_listener", lambda jid: None)

        awaiting_job = app._to_job_state(
            {
                "id": "job-await",
                "prompt": "p",
                "status": "awaiting_input",
                "pending_question": {"question": "Proceed?", "options": ["Yes"]},
            }
        )
        completed_job = app._to_job_state(
            {"id": "job-done", "prompt": "p2", "status": "completed"}
        )

        async with app.run_test() as pilot:
            await pilot.pause()
            app._upsert_job(awaiting_job)
            app._upsert_job(completed_job)
            app.active_job_id = "job-await"
            await app._submit_text("continue")
            respond_mock.assert_awaited_once_with("job-await", "continue")
            create_mock.assert_not_awaited()

            app.active_job_id = None
            await app._submit_text("continue")
            create_mock.assert_awaited_once_with("continue")

    asyncio.run(run_test())


def test_tui_retry_failed_job_handles_404_and_prevents_concurrent_duplicate_retry(
    monkeypatch,
) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        call_count = 0

        async def slow_post(url: str, json: dict | None = None):
            nonlocal call_count
            call_count += 1
            await asyncio.sleep(0.05)
            return httpx.Response(404, json={"error": "job_not_found"})

        app.client = AsyncMock()
        app.client.post = slow_post

        async with app.run_test() as pilot:
            await pilot.pause()
            app.client = AsyncMock()
            app.client.post = slow_post
            await asyncio.gather(
                app._retry_failed_job("missing-job"),
                app._retry_failed_job("missing-job"),
            )
            assert call_count == 1
            assert "missing-job" not in app._retrying_job_ids

    asyncio.run(run_test())
