"""Tests for reusable inline text entry in the TUI."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

from textual import on
from textual.app import App, ComposeResult

from nexus_tui.app.app import NexusTUI
from nexus_tui.app.config import TUISettings
from nexus_tui.app.ui.widgets import InlineTextInputPanel, QuestionItem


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


def _question_job(app: NexusTUI):
    return app._to_job_state(
        {
            "id": "question-job",
            "status": "awaiting_input",
            "prompt": "Choose",
            "history": [],
            "pending_question": {
                "question": "Choose an option",
                "options": ["A", "B"],
                "recommended": "A",
            },
        }
    )


def _disable_startup_requests(app: NexusTUI, monkeypatch) -> None:
    async def check_health() -> None:
        return None

    async def fetch_available_models() -> dict:
        return {"selected_model": None, "models": []}

    monkeypatch.setattr(app, "_check_health", check_health)
    monkeypatch.setattr(app, "_fetch_available_models", fetch_available_models)


def test_inline_text_input_enter_emits_submitted_value() -> None:
    class InputHarness(App):
        def __init__(self) -> None:
            super().__init__()
            self.submitted_value: str | None = None

        def compose(self) -> ComposeResult:
            yield InlineTextInputPanel(id="inline-text-input")

        @on(InlineTextInputPanel.Submitted)
        def on_submitted(self, event: InlineTextInputPanel.Submitted) -> None:
            self.submitted_value = event.value

    async def run_test() -> None:
        app = InputHarness()
        async with app.run_test() as pilot:
            panel = app.query_one("#inline-text-input", InlineTextInputPanel)
            panel.configure("Your answer", "Type here")
            panel.query_one("#inline-input").focus()
            await pilot.press(*list("custom answer"), "enter")
            await pilot.pause()
            assert app.submitted_value == "custom answer"

    asyncio.run(run_test())


def test_inline_text_input_escape_returns_to_question_choices(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = _question_job(app)
        app.jobs = {job.id: job}

        async with app.run_test() as pilot:
            app._render_question_panel(job)
            await pilot.pause()
            choices = app.query_one("#question-list")

            await app._submit_question_choice(QuestionItem("Other", other=True))
            await pilot.pause()
            assert app.query_one("#inline-text-input").display
            assert not app.query_one("#question-panel").display

            await pilot.press("escape")
            await pilot.pause()
            assert not app.query_one("#inline-text-input").display
            assert app.query_one("#question-panel").display
            assert app.query_one("#question-list").has_focus
            app.client = None

    asyncio.run(run_test())


def test_inline_custom_answer_is_sent_on_enter(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = _question_job(app)
        app.jobs = {job.id: job}
        submitted: list[tuple[str, str]] = []

        async def send_question_answer(job_id: str, answer: str) -> None:
            submitted.append((job_id, answer))

        monkeypatch.setattr(app, "_send_question_answer", send_question_answer)

        async with app.run_test() as pilot:
            app._render_question_panel(job)
            await pilot.pause()
            await app._submit_question_choice(QuestionItem("Other", other=True))
            await pilot.pause()
            await pilot.press(*list("custom answer"), "enter")
            await pilot.pause()

            assert submitted == [("question-job", "custom answer")]
            assert not app.query_one("#inline-text-input").display
            assert app.query_one("#command-input").has_focus
            app.client = None

    asyncio.run(run_test())


def test_cancel_question_success_closes_panel_and_failure_preserves_it(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = _question_job(app)
        app.jobs = {job.id: job}
        calls: list[str] = []
        updated = replace(job, status="queued", pending_question=None)

        async def cancel(job_id: str):
            calls.append(job_id)
            return updated

        monkeypatch.setattr(app, "_cancel_question", cancel)
        async with app.run_test() as pilot:
            app._render_question_panel(job)
            await pilot.press("escape")
            await pilot.pause()
            assert calls == [job.id]
            assert not app.query_one("#question-panel").display

            app._render_question_panel(job)
            async def fail(_job_id: str):
                raise RuntimeError("network unavailable")
            monkeypatch.setattr(app, "_cancel_question", fail)
            await pilot.press("escape")
            await pilot.pause()
            assert app.query_one("#question-panel").display
            assert app.query_one("#question-list").has_focus
            app.client = None

    asyncio.run(run_test())


def test_long_question_wraps_and_choices_remain_reachable(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = _question_job(app)
        job = replace(job, pending_question={"question": "A long question " * 50, "options": ["A", "B"]})
        app.jobs = {job.id: job}
        async with app.run_test(size=(36, 18)) as pilot:
            app._render_question_panel(job)
            await pilot.pause()
            heading = app.query_one("#question-heading")
            assert heading.region.width < len("A long question " * 50)
            assert heading.region.height > 1
            choices = app.query_one("#question-list")
            assert len(choices.children) == 3
            choices.focus()
            await pilot.press("down", "down")
            assert choices.index == 2
            app.client = None

    asyncio.run(run_test())


def test_question_panel_is_hidden_by_default_on_startup(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        async with app.run_test() as pilot:
            await pilot.pause()
            panel = app.query_one("#question-panel")
            assert not panel.display
            assert app.query_one("#command-input").has_focus
            app.client = None

    asyncio.run(run_test())


def test_question_panel_escape_dismisses_when_no_pending_question(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        async with app.run_test() as pilot:
            await pilot.pause()
            panel = app.query_one("#question-panel")
            panel.display = True
            app._pending_question_job_id = None
            assert panel.display

            await pilot.press("escape")
            await pilot.pause()
            assert not panel.display
            assert app.query_one("#command-input").has_focus
            app.client = None

    asyncio.run(run_test())


def test_clear_local_workspace_state_resets_question_panel(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = _question_job(app)
        app.jobs = {job.id: job}
        async with app.run_test() as pilot:
            app._render_question_panel(job)
            await pilot.pause()
            panel = app.query_one("#question-panel")
            assert panel.display
            assert app._pending_question_job_id == job.id

            app._clear_local_workspace_state()
            assert not panel.display
            assert app._pending_question_job_id is None
            assert len(app.query_one("#question-list").children) == 0
            app.client = None

    asyncio.run(run_test())
