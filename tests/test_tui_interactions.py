"""Tests for TUI conversation scrolling and action focus."""

from __future__ import annotations

import asyncio
from pathlib import Path

from rich.text import Text
from textual.widgets import RichLog

from nexus_tui.app.app import NexusTUI
from nexus_tui.app.config import TUISettings
from nexus_tui.app.shared import HIGHLIGHT, STATUS_COLOR, TEXT_COLOR
from nexus_tui.app.ui.widgets import ConfirmationPanel, PromptTextArea, SelectablePanel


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


def _label_text(label) -> str:
    button_label = getattr(label, "label", None)
    if isinstance(button_label, str):
        return button_label
    if hasattr(button_label, "plain"):
        return button_label.plain
    if hasattr(label, "render"):
        rendered = label.render()
        if hasattr(rendered, "plain"):
            return str(rendered.plain)
        return str(rendered)
    content = getattr(label, "renderable", getattr(label, "_content", ""))
    return content.plain if hasattr(content, "plain") else str(content)


def _disable_startup_requests(app: NexusTUI, monkeypatch) -> None:
    async def check_health() -> None:
        return None

    async def fetch_available_models() -> dict:
        return {"selected_model": None, "models": []}

    monkeypatch.setattr(app, "_check_health", check_health)
    monkeypatch.setattr(app, "_fetch_available_models", fetch_available_models)


def test_startup_renders_before_backend_requests_finish(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        health_finished = asyncio.Event()
        models_finished = asyncio.Event()

        async def check_health() -> None:
            await asyncio.sleep(0.1)
            health_finished.set()

        async def fetch_available_models() -> dict:
            await asyncio.sleep(0.1)
            models_finished.set()
            return {"selected_model": None, "models": []}

        monkeypatch.setattr(app, "_check_health", check_health)
        monkeypatch.setattr(app, "_fetch_available_models", fetch_available_models)

        async with app.run_test() as pilot:
            assert not health_finished.is_set()
            assert not models_finished.is_set()
            assert app.query_one("#command-input").has_focus

            await pilot.pause(0.15)
            assert health_finished.is_set()
            assert models_finished.is_set()

    asyncio.run(run_test())


def test_mode_slash_command_updates_selected_and_pending_modes(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = app._to_job_state({
            "id": "mode-session", "status": "completed", "prompt": "old",
            "history": [], "mode": "agent",
        })
        app.jobs[job.id] = job
        app.active_job_id = job.id
        calls = []
        async def set_mode(job_id: str, mode: str):
            calls.append((job_id, mode))
            job.mode = mode
            return job
        monkeypatch.setattr(app, "_set_job_mode", set_mode)
        async with app.run_test() as pilot:
            await app._submit_text("/mode multiagent")
            await pilot.pause()
            assert calls == [(job.id, "multiagent")]
            assert job.mode == "multiagent"
            app.active_job_id = None
            await app._submit_text("/mode plan")
            await pilot.pause()
            assert app.pending_mode == "plan"
            assert ("/mode", "Change the conversation mode: agent, multiagent, plan") in app._slash_commands
            other_job = app._to_job_state({
                "id": "other-session", "status": "completed", "prompt": "other",
                "history": [], "mode": "agent",
            })
            app._render_job(other_job)
            await pilot.pause()
            assert app.pending_mode == "agent"
    asyncio.run(run_test())


def test_models_slash_command_is_not_routed_as_mode(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        calls = []

        async def show_models() -> None:
            calls.append("models")

        monkeypatch.setattr(app, "_show_available_models", show_models)
        async with app.run_test():
            await app._submit_text("/models")
            assert calls == ["models"]

    asyncio.run(run_test())


def test_mode_slash_command_requires_a_valid_mode(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        async with app.run_test():
            log = app.query_one("#log-output", RichLog)
            messages = []
            monkeypatch.setattr(log, "write", lambda message, **kwargs: messages.append(str(message)))

            for command in ("/mode", "/mode invalid"):
                await app._submit_text(command)

            usage = "Usage: /mode agent|multiagent|plan"
            assert len(messages) == 2
            assert all(usage in message for message in messages)

    asyncio.run(run_test())


def test_pending_mode_is_sent_when_creating_new_session(monkeypatch) -> None:
    class Response:
        status_code = 202
        text = ""
        def json(self):
            return {"job_id": "new-id"}
    class Client:
        def __init__(self):
            self.payload = None
        async def post(self, path, *, json):
            assert path == "/jobs"
            self.payload = json
            return Response()
    async def run_test() -> None:
        app = NexusTUI(_settings())
        client = Client()
        app.client = client
        app.pending_mode = "plan"
        assert await app._create_job("new task") == "new-id"
        assert client.payload["mode"] == "plan"
    asyncio.run(run_test())


def test_selected_model_appears_before_first_prompt_after_startup_retry(
    monkeypatch,
) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        health_checks = 0
        model_requests = 0

        async def check_health() -> None:
            nonlocal health_checks
            health_checks += 1

        async def fetch_available_models() -> dict:
            nonlocal model_requests
            model_requests += 1
            if model_requests == 1:
                raise RuntimeError("backend is starting")
            return {
                "selected_model": "model-id",
                "models": [
                    {
                        "id": "model-id",
                        "provider": "openai",
                        "model": "gpt-4o-mini",
                    }
                ],
            }

        monkeypatch.setattr(app, "_check_health", check_health)
        monkeypatch.setattr(app, "_fetch_available_models", fetch_available_models)

        async with app.run_test() as pilot:
            await pilot.pause(0.05)
            assert model_requests == 1

            await app._refresh_model_availability()

            label = app.query_one("#answer-model")
            assert _label_text(label) == " (gpt-4o-mini)"
            assert label.styles.display == "block"
            assert app.active_job_id is None
            assert health_checks == 1
            app.client = None

    asyncio.run(run_test())


def test_copy_picker_uses_inline_panel_and_returns_focus_to_prompt(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = app._to_job_state(
            {
                "id": "copy-job",
                "status": "completed",
                "prompt": "Hello",
                "history": [{"role": "user", "content": "Hello"}],
            }
        )
        app.active_job_id = job.id
        app.jobs[job.id] = job
        copied: list[str] = []
        monkeypatch.setattr(app, "copy_to_clipboard", copied.append)

        async with app.run_test() as pilot:
            app._open_copy_message_panel()
            await pilot.pause()

            panel = app.query_one("#copy-message-panel")
            message_list = app.query_one("#copy-message-list")
            assert panel.display
            assert message_list.has_focus

            await pilot.press("enter")
            await pilot.pause()

            assert copied == ["Hello"]
            assert not panel.display
            assert app.query_one("#command-input").has_focus
            app.client = None

    asyncio.run(run_test())


def test_escape_from_copy_picker_returns_focus_to_prompt(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = app._to_job_state(
            {
                "id": "copy-job",
                "status": "completed",
                "prompt": "Hello",
                "history": [{"role": "user", "content": "Hello"}],
            }
        )
        app.active_job_id = job.id
        app.jobs[job.id] = job

        async with app.run_test() as pilot:
            app._open_copy_message_panel()
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()

            assert not app.query_one("#copy-message-panel").display
            assert app.query_one("#command-input").has_focus
            app.client = None

    asyncio.run(run_test())


def test_transcript_refresh_preserves_position_until_message_is_added(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        history = [
            {"role": "assistant", "content": f"Message {index}: " + "content " * 70}
            for index in range(12)
        ]
        job = app._to_job_state(
            {
                "id": "scroll-job",
                "status": "running",
                "prompt": "Hello",
                "history": history,
            }
        )
        app.active_job_id = job.id
        app.jobs[job.id] = job

        async with app.run_test() as pilot:
            await pilot.pause()
            log = app.query_one("#log-output", RichLog)
            app._render_job(job)
            await pilot.pause()
            assert log.max_scroll_y > 0
            assert log.scroll_y == 0

            log.scroll_to(y=0, animate=False, force=True)
            await pilot.pause()
            assert log.scroll_y == 0

            app._animate_generating()
            await pilot.pause()
            assert log.scroll_y == 0

            job.history.append(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Internal reasoning " * 70,
                }
            )
            app._render_job(job)
            await pilot.pause()
            assert log.scroll_y == 0

            job.history.append(
                {"role": "assistant", "content": "Agent reply " + "content " * 70}
            )
            app._render_job(job)
            await pilot.pause()
            assert log.scroll_y == log.max_scroll_y

            log.scroll_to(y=0, animate=False, force=True)
            await pilot.pause()
            job.history.append(
                {"role": "user", "content": "Newest message " + "content " * 70}
            )
            app._render_job(job)
            await pilot.pause()

            assert log.scroll_y == log.max_scroll_y
            app.client = None

    asyncio.run(run_test())


def test_command_output_survives_refresh_and_clears_on_next_message(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = app._to_job_state(
            {
                "id": "command-output-job",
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
        rendered: list[str] = []
        write_log_message = app._write_log_message

        def capture_log_message(log, message, **kwargs) -> None:
            rendered.append(message.plain if isinstance(message, Text) else str(message))
            write_log_message(log, message, **kwargs)

        monkeypatch.setattr(app, "_write_log_message", capture_log_message)

        async with app.run_test() as pilot:
            app._render_job(job)
            await app._submit_text("/help")
            await pilot.pause()
            assert app._log_view_mode == "conversation"
            assert app._transient_command_output.plain.startswith("Slash commands")
            assert any("Older reply" in message for message in rendered)
            assert any("Slash commands" in message for message in rendered)

            app._animate_generating()
            await pilot.pause()
            assert app._transient_command_output.plain.startswith("Slash commands")

            job.history.append({"role": "assistant", "content": "A new reply"})
            app._render_job(job)
            await pilot.pause()
            assert app._transient_command_output is None

            app._write_system_message(Text("Command output before reasoning"))
            job.history.append(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Visible reasoning update",
                }
            )
            app._render_job(job)
            await pilot.pause()
            assert app._transient_command_output is None

            app._write_system_message(Text("Command output before tool call"))
            job.history.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "question-1",
                            "function": {
                                "name": "ask_question",
                                "arguments": '{"question": "Choose one"}',
                            },
                        }
                    ],
                }
            )
            app._render_job(job)
            await pilot.pause()
            assert app._transient_command_output is None

            app._write_system_message(Text("Another command output"))

            async def steer(_job_id: str, _text: str) -> None:
                return None

            monkeypatch.setattr(app, "_steer_active_job", steer)
            await app._submit_text("Next user prompt")
            assert app._transient_command_output is None
            app.client = None

    asyncio.run(run_test())


def test_mcp_output_is_shown_without_existing_conversation(monkeypatch) -> None:
    from agent_backend.app.agent.native_tool_registry import NATIVE_TOOL_REGISTRY

    native_tools = sorted(NATIVE_TOOL_REGISTRY)

    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"servers": [], "native_tools": native_tools}

    class Client:
        async def get(self, *_args, **_kwargs) -> Response:
            return Response()

    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        async with app.run_test() as pilot:
            app.client = Client()
            await app._submit_text("/mcp")
            await pilot.pause()
            assert app._transient_command_output is not None
            assert "MCP Servers" in app._transient_command_output.plain
            rendered = app._transient_command_output.plain
            for tool_name in native_tools:
                assert f"{tool_name} (Nexus)" in rendered
            assert app._log_view_mode == "conversation"
            app.client = None

    asyncio.run(run_test())


def test_submitting_prompt_scrolls_new_transcript_to_bottom(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = app._to_job_state(
            {
                "id": "prompt-scroll-job",
                "status": "completed",
                "prompt": "Hello again",
                "history": [
                    {"role": "assistant", "content": f"Message {index}: " + "content " * 70}
                    for index in range(12)
                ],
            }
        )

        async def create_job(_text: str) -> str:
            return job.id

        async def fetch_job(_job_id: str) -> None:
            return None

        async def wait_for_job(_job_id: str):
            return job

        monkeypatch.setattr(app, "_create_job", create_job)
        monkeypatch.setattr(app, "_fetch_and_store_job", fetch_job)
        monkeypatch.setattr(app, "_wait_for_terminal_job_state", wait_for_job)
        monkeypatch.setattr(app, "_start_progress_listener", lambda _job_id: None)

        async with app.run_test() as pilot:
            await app._submit_text("Hello again")
            await pilot.pause()
            log = app.query_one("#log-output", RichLog)
            assert log.max_scroll_y > 0
            assert log.scroll_y == log.max_scroll_y
            app.client = None

    asyncio.run(run_test())


def test_prompt_submitted_after_wait_routes_to_selected_running_job(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = app._to_job_state(
            {"id": "running-selected", "status": "running", "prompt": "First", "history": []}
        )
        app.active_job_id = job.id
        app.jobs[job.id] = job
        responded: list[tuple[str, str]] = []
        created: list[str] = []

        async def respond(job_id: str, text: str):
            responded.append((job_id, text))
            return app.jobs[job_id]

        async def create(text: str) -> str:
            created.append(text)
            return "unexpected"

        monkeypatch.setattr(app, "_respond_to_job", respond)
        monkeypatch.setattr(app, "_create_job", create)
        monkeypatch.setattr(app, "_start_progress_listener", lambda _job_id: None)

        async with app.run_test() as pilot:
            app._busy = False
            app.submit_prompt_text("Steer this session")
            await pilot.pause()
            assert responded == [(job.id, "Steer this session")]
            assert created == []
            app.client = None

    asyncio.run(run_test())


def test_prompt_submitted_to_queued_job_waits_then_steers_same_job(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = app._to_job_state(
            {"id": "queued-selected", "status": "queued", "prompt": "First", "history": []}
        )
        running = app._to_job_state(
            {"id": job.id, "status": "running", "prompt": "First", "history": []}
        )
        app.active_job_id = job.id
        app.jobs[job.id] = job
        statuses: list[str] = []
        responded: list[tuple[str, str]] = []
        created: list[str] = []

        async def get_job(job_id: str):
            statuses.append(job_id)
            return running

        async def respond(job_id: str, text: str):
            responded.append((job_id, text))
            return running

        async def create(text: str) -> str:
            created.append(text)
            return "unexpected"

        monkeypatch.setattr(app, "_get_job", get_job)
        monkeypatch.setattr(app, "_respond_to_job", respond)
        monkeypatch.setattr(app, "_create_job", create)
        monkeypatch.setattr(app, "_start_progress_listener", lambda _job_id: None)

        async with app.run_test() as pilot:
            app.submit_prompt_text("Steer queued session")
            await pilot.pause(0.3)
            assert statuses == [job.id]
            assert responded == [(job.id, "Steer queued session")]
            assert created == []
            app.client = None

    asyncio.run(run_test())


def test_transcript_displays_recorded_model_and_leaves_legacy_unlabeled(
    monkeypatch,
) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        app._selected_model_name = "current-model"
        job = app._to_job_state(
            {
                "id": "model-label-job",
                "status": "completed",
                "prompt": "Hello",
                "history": [
                    {"role": "assistant", "content": "Legacy reply"},
                    {
                        "role": "assistant",
                        "content": "Tagged reply",
                        "model": "claude-3",
                        "provider": "anthropic",
                    },
                ],
            }
        )
        app.active_job_id = job.id
        app.jobs[job.id] = job
        rendered: list[str] = []
        rendered_text: list[Text] = []

        def capture_message(_log, message, **_kwargs) -> None:
            rendered.append(message.plain if isinstance(message, Text) else str(message))
            if isinstance(message, Text):
                rendered_text.append(message)

        monkeypatch.setattr(app, "_write_log_message", capture_message)

        async with app.run_test() as pilot:
            app._render_job(job)
            await pilot.pause()

            assert "NEXUS\nLegacy reply" in rendered
            assert "NEXUS (current-model)" not in rendered
            assert "NEXUS (claude-3)\nTagged reply" in rendered
            tagged_message = next(
                message for message in rendered_text
                if message.plain.startswith("NEXUS (claude-3)")
            )
            header_spans = {
                span.start: str(span.style)
                for span in tagged_message.spans
                if span.end <= len("NEXUS (claude-3)")
            }
            assert header_spans[0] == f"{STATUS_COLOR} bold"
            assert header_spans[5] == TEXT_COLOR
            assert header_spans[7] == HIGHLIGHT
            assert header_spans[15] == TEXT_COLOR
            app.client = None

    asyncio.run(run_test())


def test_slash_command_action_returns_focus_to_prompt(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        async with app.run_test():
            await app._submit_text("/help")
            assert app.query_one("#command-input").has_focus
            app.client = None

    asyncio.run(run_test())


def test_enter_autocomplete_places_cursor_after_completed_command(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        async with app.run_test():
            prompt = app.query_one("#command-input", PromptTextArea)
            prompt.text = "/he"
            app._update_slash_overlay(prompt.text)
            app.submit_prompt_text(prompt.text)

            assert prompt.text == "/help"
            assert prompt.cursor_location == prompt.document.end
            app.client = None

    asyncio.run(run_test())


def test_confirmation_panel_uses_configured_message_and_actions(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        decisions: list[bool | None] = []

        async with app.run_test() as pilot:
            panel = app.query_one("#confirmation-panel", ConfirmationPanel)
            panel.show(
                "Run the selected action?",
                ok_label="Proceed",
                cancel_label="Keep session",
            )
            await pilot.pause()

            assert _label_text(panel.query_one("#confirmation-message")) == (
                "Run the selected action?"
            )
            assert _label_text(panel.query_one("#confirmation-ok")) == "Proceed"
            assert _label_text(panel.query_one("#confirmation-cancel")) == (
                "Keep session"
            )

            await pilot.click("#confirmation-cancel")
            await pilot.pause()
            assert not panel.display

            panel.show("Continue?")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert not panel.display
            app.client = None

    asyncio.run(run_test())


def test_delete_session_uses_reusable_confirmation_panel(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        deleted: list[dict] = []

        async def delete_conversations(result: dict) -> None:
            deleted.append(result)

        monkeypatch.setattr(app, "_delete_conversations", delete_conversations)
        job = app._to_job_state(
            {
                "id": "delete-job",
                "status": "completed",
                "prompt": "Hello",
                "history": [],
            }
        )
        app.active_job_id = job.id
        app.jobs[job.id] = job

        async with app.run_test(size=(160, 50)) as pilot:
            model_panel = app.query_one("#model-picker", SelectablePanel)
            model_panel.styles.display = "block"
            await pilot.pause()
            assert model_panel.region.width == 80
            model_panel.styles.display = "none"
            await pilot.pause()

            app.action_delete_selected_job()
            await pilot.pause()

            panel = app.query_one("#confirmation-panel", ConfirmationPanel)
            assert panel.display
            assert panel.size.height <= 6
            assert panel.region.width == 80
            assert app.query_one("#log-output").region.width > panel.region.width
            assert _label_text(panel.query_one("#confirmation-message")) == (
                "Delete the selected session?"
            )
            assert _label_text(panel.query_one("#confirmation-ok")) == (
                "Delete session"
            )

            assert panel.query_one("#confirmation-ok").has_focus
            await pilot.press("right")
            assert panel.query_one("#confirmation-cancel").has_focus
            await pilot.press("down")
            assert panel.query_one("#confirmation-ok").has_focus
            await pilot.press("left")
            assert panel.query_one("#confirmation-cancel").has_focus

            await pilot.click("#confirmation-cancel")
            await pilot.pause()
            assert not panel.display
            assert job.id in app.jobs
            assert app.query_one("#command-input").has_focus

            app.action_delete_selected_job()
            await pilot.pause()
            await pilot.click("#confirmation-ok")
            await pilot.pause()
            assert deleted == [{"job_ids": [job.id]}]
            assert not panel.display
            app.client = None

    asyncio.run(run_test())


def test_refresh_action_returns_focus_to_prompt(monkeypatch) -> None:
    async def run_test() -> None:
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        async def refresh_known_jobs() -> None:
            return None

        monkeypatch.setattr(app, "_refresh_known_jobs", refresh_known_jobs)
        async with app.run_test() as pilot:
            app.query_one("#job-list").focus()
            app.action_refresh()
            await pilot.pause()
            assert app.query_one("#command-input").has_focus
            app.client = None

    asyncio.run(run_test())
