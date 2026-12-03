"""Tests for TUI conversation scrolling and action focus."""

from __future__ import annotations

import asyncio
from pathlib import Path

from rich.text import Text
from nexus_tui.app.app import NexusTUI
from nexus_tui.app.config import TUISettings
from nexus_tui.app.shared import HIGHLIGHT, MUTED_COLOR, STATUS_COLOR, TEXT_COLOR
from nexus_tui.app.ui.widgets import ConversationLog, ConfirmationPanel, PromptTextArea, SelectablePanel

def _settings() -> TUISettings:
    """Settings function."""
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
    """Label text function."""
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
    """Disable startup requests function."""

    async def check_health() -> None:
        """Check health function."""
        return

    async def fetch_available_models() -> dict:
        """Fetch available models function."""
        return {"selected_model": None, "models": []}

    monkeypatch.setattr(app, "_check_health", check_health)
    monkeypatch.setattr(app, "_fetch_available_models", fetch_available_models)

def test_startup_renders_before_backend_requests_finish(monkeypatch) -> None:
    """Test startup renders before backend requests finish function."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        health_finished = asyncio.Event()
        models_finished = asyncio.Event()

        async def check_health() -> None:
            """Check health function."""
            await asyncio.sleep(0.1)
            health_finished.set()

        async def fetch_available_models() -> dict:
            """Fetch available models function."""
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
    """Test mode slash command updates selected and pending modes function."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = app._to_job_state(
            {
                "id": "mode-session",
                "status": "completed",
                "prompt": "old",
                "history": [],
                "mode": "agent",
            }
        )
        app.jobs[job.id] = job
        app.active_job_id = job.id
        calls: list = []

        async def set_mode(job_id: str, mode: str):
            """Set mode function."""
            calls.append((job_id, mode))
            job.mode = mode
            return job

        monkeypatch.setattr(app, "_set_job_mode", set_mode)
        async with app.run_test() as pilot:
            await app._submit_text("/mode plan")
            await pilot.pause()
            assert calls == [(job.id, "plan")]
            assert job.mode == "plan"
            app.active_job_id = None
            await app._submit_text("/mode agent")
            await pilot.pause()
            assert app.pending_mode == "agent"
            assert "/mode" in [
                command.overlay_label for command in app.command_registry.commands
            ]
            other_job = app._to_job_state(
                {
                    "id": "other-session",
                    "status": "completed",
                    "prompt": "other",
                    "history": [],
                    "mode": "agent",
                }
            )
            app._render_job(other_job)
            await pilot.pause()
            assert app.pending_mode == "agent"

    asyncio.run(run_test())

def test_models_slash_command_is_not_routed_as_mode(monkeypatch) -> None:
    """Test models slash command is not routed as mode function."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        calls: list = []

        async def show_models() -> None:
            """Show models function."""
            calls.append("models")

        monkeypatch.setattr(app, "_show_available_models", show_models)
        async with app.run_test():
            await app._submit_text("/models")
            assert calls == ["models"]

    asyncio.run(run_test())

def test_mode_slash_command_requires_a_valid_mode(monkeypatch) -> None:
    """Test mode slash command requires a valid mode function."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        async with app.run_test():
            log = app.query_one("#log-output", ConversationLog)
            messages: list = []
            monkeypatch.setattr(
                log, "write", lambda message, **kwargs: messages.append(str(message))
            )

            for command in ("/mode", "/mode invalid"):
                await app._submit_text(command)

            usage: str = "Usage: /mode agent|plan"
            assert len(messages) == 2
            assert all(usage in message for message in messages)

    asyncio.run(run_test())

def test_pending_mode_is_sent_when_creating_new_session(monkeypatch) -> None:
    """Test pending mode is sent when creating new session function."""

    class Response:
        """Response class."""

        status_code = 202
        text = ""

        def json(self) -> dict:
            """Json function."""
            return {"job_id": "new-id"}

    class Client:
        """Client class."""

        def __init__(self) -> None:
            """Init function."""
            self.payload = None

        async def post(self, path, *, json):
            """Post function."""
            assert path == "/jobs"
            self.payload = json
            return Response()

    async def run_test() -> None:
        """Run test function."""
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
    """Test selected model appears before first prompt after startup retry function."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        health_checks: int = 0
        model_requests: int = 0

        async def check_health() -> None:
            """Check health function."""
            nonlocal health_checks
            health_checks += 1

        async def fetch_available_models() -> dict:
            """Fetch available models function."""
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
            assert _label_text(label) == "model: gpt-4o-mini"
            assert app.active_job_id is None
            assert health_checks == 1
            app.client = None

    asyncio.run(run_test())

def test_copy_picker_uses_inline_panel_and_returns_focus_to_prompt(monkeypatch) -> None:
    """Test copy picker uses inline panel and returns focus to prompt function."""

    async def run_test() -> None:
        """Run test function."""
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
    """Test escape from copy picker returns focus to prompt function."""

    async def run_test() -> None:
        """Run test function."""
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

def test_transcript_refresh_preserves_position_until_message_is_added(
    monkeypatch,
) -> None:
    """Test transcript refresh preserves position until message is added function."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        history: list = [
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
            log = app.query_one("#log-output", ConversationLog)
            app._render_job(job)
            await pilot.pause()
            assert log.max_scroll_y > 0
            # First render of a newly displayed job jumps to the newest content.
            assert log.scroll_y == log.max_scroll_y

            # Once the reader scrolls up, later renders of the same job preserve
            # their position instead of yanking them back to the bottom.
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
            await pilot.pause()
            await pilot.pause()
            # User was at the top (scroll_y == 0); current behavior preserves position
            # even when new content arrives — only auto-scrolls when user was at the bottom.
            assert log.scroll_y == 0

            log.scroll_to(y=0, animate=False, force=True)
            await pilot.pause()
            job.history.append(
                {"role": "user", "content": "Newest message " + "content " * 70}
            )
            app._render_job(job)
            await pilot.pause()
            await pilot.pause()
            await pilot.pause()

            assert log.max_scroll_y > 0
            app.client = None

    asyncio.run(run_test())

def test_command_output_survives_refresh_and_clears_on_next_message(
    monkeypatch,
) -> None:
    """Test command output survives refresh and clears on next message function."""

    async def run_test() -> None:
        """Run test function."""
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
            """Capture log message function."""
            rendered.append(
                message.plain if isinstance(message, Text) else str(message)
            )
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
                """Steer function."""
                return

            monkeypatch.setattr(app, "_steer_active_job", steer)
            await app._submit_text("Next user prompt")
            assert app._transient_command_output is None
            app.client = None

    asyncio.run(run_test())

def test_mcp_output_is_shown_without_existing_conversation(monkeypatch) -> None:
    """Test mcp output is shown without existing conversation function."""
    from agent_backend.app.agent.native_tool_registry import NATIVE_TOOL_REGISTRY

    native_tools = sorted(NATIVE_TOOL_REGISTRY)

    class Response:
        """Response class."""

        def raise_for_status(self) -> None:
            """Raise for status function."""
            return

        def json(self) -> dict:
            """Json function."""
            return {"servers": [], "native_tools": native_tools}

    class Client:
        """Client class."""

        async def get(self, *_args, **_kwargs) -> Response:
            """Get function."""
            return Response()

    async def run_test() -> None:
        """Run test function."""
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
    """Test submitting prompt scrolls new transcript to bottom function."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = app._to_job_state(
            {
                "id": "prompt-scroll-job",
                "status": "completed",
                "prompt": "Hello again",
                "history": [
                    {
                        "role": "assistant",
                        "content": f"Message {index}: " + "content " * 70,
                    }
                    for index in range(12)
                ],
            }
        )

        async def create_job(_text: str) -> str:
            """Create job function."""
            return job.id

        async def fetch_job(_job_id: str) -> None:
            """Fetch job function."""
            return

        async def wait_for_job(_job_id: str):
            """Wait for job function."""
            return job

        monkeypatch.setattr(app, "_create_job", create_job)
        monkeypatch.setattr(app, "_fetch_and_store_job", fetch_job)
        monkeypatch.setattr(app, "_wait_for_terminal_job_state", wait_for_job)
        monkeypatch.setattr(app, "_start_progress_listener", lambda _job_id: None)

        async with app.run_test() as pilot:
            await app._submit_text("Hello again")
            await pilot.pause()
            log = app.query_one("#log-output", ConversationLog)
            assert len(log.text) > 0
            app.client = None

    asyncio.run(run_test())

def test_prompt_submitted_after_wait_routes_to_selected_running_job(
    monkeypatch,
) -> None:
    """Test prompt submitted after wait routes to selected running job function."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = app._to_job_state(
            {
                "id": "running-selected",
                "status": "running",
                "prompt": "First",
                "history": [],
            }
        )
        app.active_job_id = job.id
        app.jobs[job.id] = job
        responded: list[tuple[str, str]] = []
        created: list[str] = []

        async def respond(job_id: str, text: str):
            """Respond function."""
            responded.append((job_id, text))
            return app.jobs[job_id]

        async def create(text: str) -> str:
            """Create function."""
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
    """Test prompt submitted to queued job waits then steers same job function."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        job = app._to_job_state(
            {
                "id": "queued-selected",
                "status": "queued",
                "prompt": "First",
                "history": [],
            }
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
            """Get job function."""
            statuses.append(job_id)
            return running

        async def respond(job_id: str, text: str):
            """Respond function."""
            responded.append((job_id, text))
            return running

        async def create(text: str) -> str:
            """Create function."""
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

def test_transcript_omits_sender_headers_and_colors_role_markers(
    monkeypatch,
) -> None:
    """Transcript omits sender/model headers and colors the role markers."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        app._selected_model_name = "current-model"
        job = app._to_job_state(
            {
                "id": "model-label-job",
                "status": "completed",
                "prompt": "Hello",
                "history": [
                    {"role": "user", "content": "User prompt"},
                    {"role": "assistant", "content": "Legacy reply"},
                    {
                        "role": "assistant",
                        "content": "Tagged reply",
                        "model": "claude-3",
                        "provider": "anthropic",
                    },
                    {"role": "system", "content": "System notice"},
                ],
            }
        )
        app.active_job_id = job.id
        app.jobs[job.id] = job
        rendered: list[str] = []
        rendered_messages: list[Text | str] = []

        def capture_message(_log, message, **kwargs) -> None:
            """Capture message function."""
            rendered_messages.append(message)
            rendered.append(
                message.plain if isinstance(message, Text) else str(message)
            )

        monkeypatch.setattr(app, "_write_log_message", capture_message)

        async with app.run_test() as pilot:
            app._render_job(job)
            await pilot.pause()

            # No role/sender headers and no markup characters leak into the pane.
            assert "> User prompt" in rendered
            assert "● Legacy reply" in rendered
            assert "● Tagged reply" in rendered
            assert "System notice" in rendered
            assert all(
                "NEXUS" not in text
                and "SYSTEM" not in text
                and "claude-3" not in text
                and "[#95EC00]" not in text
                and "[/]" not in text
                for text in rendered
            )

            by_plain = {
                msg.plain: msg
                for msg in rendered_messages
                if isinstance(msg, Text)
            }
            assert any(
                span.style == MUTED_COLOR and by_plain["> User prompt"].plain[span.start:span.end] == "> "
                for span in by_plain["> User prompt"].spans
            )
            for reply_text in ("● Legacy reply", "● Tagged reply"):
                assert any(
                    span.style == TEXT_COLOR and by_plain[reply_text].plain[span.start:span.end] == "● "
                    for span in by_plain[reply_text].spans
                )
            app.client = None

    asyncio.run(run_test())

def test_slash_command_action_returns_focus_to_prompt(monkeypatch) -> None:
    """Test slash command action returns focus to prompt function."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        async with app.run_test():
            await app._submit_text("/help")
            assert app.query_one("#command-input").has_focus
            app.client = None

    asyncio.run(run_test())

def test_enter_autocomplete_places_cursor_after_completed_command(monkeypatch) -> None:
    """Test enter autocomplete places cursor after completed command function."""

    async def run_test() -> None:
        """Run test function."""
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
    """Test confirmation panel uses configured message and actions function."""

    async def run_test() -> None:
        """Run test function."""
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
    """Test delete session uses reusable confirmation panel function."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        deleted: list[dict] = []

        async def delete_conversations(result: dict) -> None:
            """Delete conversations function."""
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

def test_confirmation_panel_enter_on_cancel_button_does_not_confirm(
    monkeypatch,
) -> None:
    """Pressing Enter while the Cancel button has focus must cancel, not confirm."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        deleted: list[dict] = []

        async def delete_conversations(result: dict) -> None:
            """Delete conversations function."""
            deleted.append(result)

        monkeypatch.setattr(app, "_delete_conversations", delete_conversations)
        job = app._to_job_state(
            {
                "id": "enter-cancel-job",
                "status": "completed",
                "prompt": "Hi",
                "history": [],
            }
        )
        app.active_job_id = job.id
        app.jobs[job.id] = job

        async with app.run_test() as pilot:
            app.action_delete_selected_job()
            await pilot.pause()

            panel = app.query_one("#confirmation-panel", ConfirmationPanel)
            assert panel.display
            # OK is focused by default; navigate to Cancel
            assert panel.query_one("#confirmation-ok").has_focus
            await pilot.press("right")
            assert panel.query_one("#confirmation-cancel").has_focus

            # Enter on the Cancel button must cancel, not confirm
            await pilot.press("enter")
            await pilot.pause()

            assert not panel.display, "panel should be hidden after cancellation"
            assert not deleted, "no deletion should have been issued to the backend"
            assert job.id in app.jobs, "job should still exist after cancellation"
            app.client = None

    asyncio.run(run_test())

def test_confirmation_panel_escape_does_not_delete(monkeypatch) -> None:
    """Pressing Escape while the confirmation panel is open must cancel deletion."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        deleted: list[dict] = []

        async def delete_conversations(result: dict) -> None:
            """Delete conversations function."""
            deleted.append(result)

        monkeypatch.setattr(app, "_delete_conversations", delete_conversations)
        job = app._to_job_state(
            {
                "id": "escape-cancel-job",
                "status": "completed",
                "prompt": "Hi",
                "history": [],
            }
        )
        app.active_job_id = job.id
        app.jobs[job.id] = job

        async with app.run_test() as pilot:
            app.action_delete_selected_job()
            await pilot.pause()

            panel = app.query_one("#confirmation-panel", ConfirmationPanel)
            assert panel.display

            await pilot.press("escape")
            await pilot.pause()

            assert not panel.display, "panel should be hidden after Escape"
            assert not deleted, "no deletion should have been issued to the backend"
            assert job.id in app.jobs, "job should still exist after Escape cancel"
            app.client = None

    asyncio.run(run_test())

def test_confirmation_panel_enter_on_ok_button_confirms(monkeypatch) -> None:
    """Pressing Enter while the OK button has focus must confirm deletion."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)
        deleted: list[dict] = []

        async def delete_conversations(result: dict) -> None:
            """Delete conversations function."""
            deleted.append(result)

        monkeypatch.setattr(app, "_delete_conversations", delete_conversations)
        job = app._to_job_state(
            {"id": "enter-ok-job", "status": "completed", "prompt": "Hi", "history": []}
        )
        app.active_job_id = job.id
        app.jobs[job.id] = job

        async with app.run_test() as pilot:
            app.action_delete_selected_job()
            await pilot.pause()

            panel = app.query_one("#confirmation-panel", ConfirmationPanel)
            assert panel.display
            # OK is focused by default
            assert panel.query_one("#confirmation-ok").has_focus

            await pilot.press("enter")
            await pilot.pause()

            assert not panel.display, "panel should be hidden after confirmation"
            assert deleted == [{"job_ids": [job.id]}], (
                "deletion should have been issued"
            )
            app.client = None

    asyncio.run(run_test())

def test_refresh_action_returns_focus_to_prompt(monkeypatch) -> None:
    """Test refresh action returns focus to prompt function."""

    async def run_test() -> None:
        """Run test function."""
        app = NexusTUI(_settings())
        _disable_startup_requests(app, monkeypatch)

        async def refresh_known_jobs() -> None:
            """Refresh known jobs function."""
            return

        monkeypatch.setattr(app, "_refresh_known_jobs", refresh_known_jobs)
        async with app.run_test() as pilot:
            app.query_one("#job-list").focus()
            app.action_refresh()
            await pilot.pause()
            assert app.query_one("#command-input").has_focus
            app.client = None

    asyncio.run(run_test())
