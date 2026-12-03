"""Textual-based TUI client for the Nexus backend."""

from __future__ import annotations

import asyncio
import getpass
import json
import platform
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import httpx
from rich.text import Text
from textual import on
from textual.widgets import (
    Button,
    Label,
    ListView,
    TextArea,
)

from .commands import CommandRegistry, default_registry
from .config import TUISettings, load_tui_settings
from .http.client import NexusHttpMixin
from .shared import (
    ERROR_COLOR,
    HIGHLIGHT,
    MUTED_COLOR,
    STATUS_COLOR,
    TEXT_COLOR,
    ConversationEntry,
    JobState,
    # Backward-compat re-exports consumed by existing tests
    format_model_display_name,
    highlight,
    is_slash_command,
)
from .ui.handlers import NexusHandlersMixin
from .ui.presentation import NexusPresentation
from .ui.screens import (
    ConversationBrowserScreen,
)
from .ui.widgets import (
    ConfirmationPanel,
    ConversationLog,
    CopyMessageItem,
    InlineTextInputPanel,
    JobItem,
    ModelItem,
    PromptTextArea,
    QuestionItem,
    QuestionPanel,
    SelectablePanel,
    SlashCommandItem,
    styled,
)

MODEL_NOT_FOUND_ERROR_PREFIX = "llm_model_not_found:"

def _resolve_username() -> str:
    """Return the local user name (same result as `whoami`)."""
    try:
        return getpass.getuser()
    except Exception:  # pragma: no cover - environment fallback
        return "user"

class NexusTUI(NexusHandlersMixin, NexusHttpMixin, NexusPresentation):
    """Main Textual app for interacting with backend sessions."""

    TITLE = "Nexus Agent Control"
    SUB_TITLE = ""
    ENABLE_COMMAND_PALETTE = True
    CTRL_C_QUIT = False

    BINDINGS: ClassVar[list] = [
        ("ctrl+c", "quit", "Quit"),
        ("r", "refresh", "Refresh"),
        ("ctrl+delete", "delete_selected_job", "Delete session"),
        ("escape", "escape", "Back"),
    ]

    def __init__(self, settings: TUISettings) -> None:
        """Init function."""
        super().__init__()
        self.settings = settings
        self.startup_directory = str(Path.cwd())
        self.api_base_url = settings.api_base_url.rstrip("/")
        self.client: httpx.AsyncClient | None = None
        self.jobs: dict[str, JobState] = {}
        self.job_order: list[str] = []
        self.active_job_id: str | None = None
        self._busy = False
        self._doctor_prompt_pending = False
        self._doctor_mode = False
        self._deferred_steering: list[str] = []
        self._progress_tasks: dict[str, asyncio.Task[Any]] = {}
        self._is_connected: bool | None = None
        self._consecutive_request_failures = 0
        self._model_button_map: dict[str, str] = {}
        self._rendered_model_signature: tuple | None = None
        self._last_failed_prompt: str | None = None
        self._last_context_window_error_job_id: str | None = None
        self._pending_retry_prompt: str | None = None
        self._retrying_job_ids: set[str] = set()
        # Jobs the user stopped locally; stale "running" snapshots must not flip
        # the UI back before the backend reports a terminal state.
        self._locally_stopped: set[str] = set()
        self._jobs_loaded = False
        self._displayed_job_id: str | None = None
        self._rendered_scroll_messages: list[tuple[str, str]] = []
        self._rendered_visible_messages: list[tuple[str, str, str, str]] = []
        self._pending_prompt_scroll = False
        self._system_messages: dict[str, list[str]] = {}
        self._transient_command_output = None
        self._log_view_mode = "conversation"
        self._generating_frame = 0
        self._transient_scroll_pending = False
        self._rendered_transient_plain: str | None = None
        # Last rendered text per cached label, used to skip redundant refreshes
        # on poll ticks (each Label.update schedules its own layout pass).
        self._rendered_cli_header: str | None = None
        self._rendered_model_label: tuple | None = None
        self._rendered_generating: tuple[str, str] | None = None
        self._rendered_status_hints: str | None = None
        self._rendered_mode_label: str | None = None
        self._rendered_connection_status: tuple[str, str] | None = None
        self._rendered_context_text: str | None = None
        self._rendered_session_text: str | None = None
        self._rendered_session_display: str | None = None
        self._selected_model_name: str | None = None
        self._selected_model_context_window: int | None = None
        self._selected_model_loaded = False
        self._username = _resolve_username()
        self._pending_question_job_id: str | None = None
        self._custom_answer_job_id: str | None = None
        self._pending_confirmation_job_id: str | None = None
        self._rendered_question_signature: tuple[str, tuple[str, ...], Any] | None = (
            None
        )
        self._model_update_in_progress = False
        self.pending_mode = "agent"

        self.command_registry: CommandRegistry = default_registry()
        self._filtered_slash_commands: list[tuple[str, str]] = []
        self._slash_selected_index = 0
        self._suppress_slash_overlay_update = False
        self._prompt_history: list[str] = []
        self._prompt_history_index: int | None = None
        self._prompt_history_draft = ""
        self._history_navigation_update = False

    def _safe_query_one(self, selector: str, widget_type: type[Any] | None = None):
        """Return a queried widget when the UI has been mounted, else None."""
        if not getattr(self, "is_mounted", False):
            return None
        try:
            if widget_type is None:
                return self.query_one(selector)
            return self.query_one(selector, widget_type)
        except Exception:
            return None

    def _refresh_mode_label(self) -> None:
        """Refresh mode label function."""
        label = self._safe_query_one("#prompt-mode", Label)
        if label is None:
            return
        text = f"{self.pending_mode.upper()} MODE"
        if text == self._rendered_mode_label:
            return
        self._rendered_mode_label = text
        label.update(text)

    @staticmethod
    def _service_path() -> Path:
        """Service path function."""
        return Path(__file__).resolve().parents[2] / "service.py"

    @staticmethod
    def _systemd_unit_path() -> Path:
        """Systemd unit path function."""
        return Path.home() / ".config" / "systemd" / "user" / "nexus.service"

    @staticmethod
    def _service_python(service_path: Path) -> Path:
        """Use the workspace environment so the service has project dependencies."""
        workspace_python = service_path.parent / ".venv" / "bin" / "python"
        if workspace_python.is_file():
            # Keep the venv path itself; resolving its interpreter symlink makes
            # Python ignore the environment and load only system packages.
            return workspace_python.absolute()
        return Path(sys.executable).resolve()

    def _run_systemctl(self, *args: str) -> None:
        """Run systemctl function."""
        if platform.system() != "Linux":
            raise RuntimeError("Backend service commands require Linux with systemd.")
        systemctl = shutil.which("systemctl")
        if not systemctl:
            raise RuntimeError(
                "systemctl was not found; a systemd user manager is required."
            )
        try:
            result = subprocess.run(
                [systemctl, "--user", *args],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as exc:
            raise RuntimeError(f"Could not run systemctl: {exc}") from exc
        if result.returncode:
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(
                detail or f"systemctl exited with status {result.returncode}"
            )

    def _manage_service(self, action: str) -> str:
        """Perform a user-level systemd service operation."""
        # Validate the manager before any unit file or directory is changed.
        self._run_systemctl("show-environment")
        unit = self._systemd_unit_path()
        if action == "install":
            service_path = self._service_path().resolve()
            if not service_path.is_file():
                raise RuntimeError(
                    f"Could not find backend entry point: {service_path}"
                )
            python = self._service_python(service_path)
            quote = lambda value: (
                '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'
            )
            contents = (
                "[Unit]\nDescription=Nexus Agent Backend\nAfter=default.target\n\n"
                "[Service]\nType=simple\n"
                f"WorkingDirectory={service_path.parent}\n"
                f"ExecStart={quote(python)} {quote(service_path)}\n"
                "Restart=on-failure\n\n[Install]\nWantedBy=default.target\n"
            )
            unit.parent.mkdir(parents=True, exist_ok=True)
            unit.write_text(contents, encoding="utf-8")
            self._run_systemctl("daemon-reload")
            self._run_systemctl("enable", "--now", "nexus.service")
            # `enable --now` leaves an already-running unit on its old command.
            self._run_systemctl("restart", "nexus.service")
            return f"Installed and started {unit}."
        if action == "uninstall":
            self._run_systemctl("disable", "--now", "nexus.service")
            unit.unlink(missing_ok=True)
            self._run_systemctl("daemon-reload")
            return "Stopped, disabled, and removed the Nexus user service."
        if action == "start":
            self._run_systemctl("start", "nexus.service")
            return "Started the Nexus user service."
        if action == "restart":
            self._run_systemctl("restart", "nexus.service")
            return "Restarted the Nexus user service."
        raise RuntimeError(f"Unknown service action: {action}")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _load_prompt_history_from_file(self) -> None:
        """Populate _prompt_history from .nexus/prompt_history.json if it exists."""
        history_file = Path(self.startup_directory) / ".nexus" / "prompt_history.json"
        if not history_file.exists():
            return
        try:
            entries: list = json.loads(history_file.read_text(encoding="utf-8"))
            prompts: list = [
                e["prompt"] for e in entries if isinstance(e, dict) and "prompt" in e
            ]
            # Deduplicate while preserving first-seen order.
            seen: set[str] = set()
            unique_prompts: list[str] = []
            for p in prompts:
                if p not in seen:
                    seen.add(p)
                    unique_prompts.append(p)
            self._prompt_history = unique_prompts[-10:]
        except (json.JSONDecodeError, OSError, KeyError):
            pass

    async def on_mount(self) -> None:
        """Initialize HTTP client and periodic workers."""
        self._load_prompt_history_from_file()
        self._cleanup_old_paste_files()
        self.client = httpx.AsyncClient(base_url=self.api_base_url, timeout=10.0)
        self.set_interval(self.settings.poll_seconds, self._poll_active_job)
        self.set_interval(0.45, self._animate_generating)
        self.set_interval(self.settings.refresh_seconds, self._refresh_known_jobs)
        self.set_interval(self.settings.healthcheck_seconds, self._check_health)
        self.set_interval(1.0, self._refresh_model_availability)
        asyncio.create_task(self._initialize_backend_state())
        self._update_status_hints()
        self._refresh_mode_label()

        command_input = self._safe_query_one("#command-input", PromptTextArea)
        if command_input is not None:
            command_input.focus()

    async def _initialize_backend_state(self) -> None:
        """Load backend status and model metadata without blocking the initial render."""
        await asyncio.gather(self._check_health(), self._load_selected_model())

    async def _load_selected_model(self) -> None:
        """Load the selected model label after the initial UI render."""
        try:
            payload = await self._fetch_available_models()
            selected_id = payload.get("selected_model")
            models = payload.get("models", [])
            if not isinstance(models, list):
                raise TypeError("invalid /llm/models payload")
            self._selected_model_name = next(
                (
                    format_model_display_name(
                        str(model.get("model")),
                        provider=str(model.get("provider", "")),
                    )
                    for model in models
                    if isinstance(model, dict) and model.get("id") == selected_id
                ),
                None,
            )
            self._selected_model_context_window = next(
                (
                    model.get("context_window_tokens")
                    for model in models
                    if isinstance(model, dict) and model.get("id") == selected_id
                ),
                None,
            )
            self._selected_model_loaded = True
            label = self.query_one("#answer-model", Label)
            if self._selected_model_name:
                label.update(
                    Text.assemble(
                        ("model: ", MUTED_COLOR),
                        (format_model_display_name(self._selected_model_name), highlight),
                    )
                )
            else:
                label.update(Text("model: —", style=MUTED_COLOR))
        except Exception:
            pass

    async def on_unmount(self) -> None:
        """Close HTTP resources."""
        if self.client is not None:
            await self.client.aclose()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def action_refresh(self) -> None:
        """Manual refresh action."""
        asyncio.create_task(self._refresh_from_action())

    async def _refresh_from_action(self) -> None:
        """Refresh sessions and return focus to the prompt when no panel is active."""
        await self._refresh_known_jobs()
        self._focus_prompt_if_no_interactive_panel()

    def submit_prompt_text(self, value: str) -> None:
        """Submit text from the multiline prompt editor."""
        prompt = self.query_one("#command-input", PromptTextArea)
        if self._is_slash_overlay_visible() and self._filtered_slash_commands:
            command, _ = self._filtered_slash_commands[self._slash_selected_index]
            self._suppress_slash_overlay_update = True
            prompt.text = command
            prompt.move_cursor(prompt.document.end)
            self._hide_slash_overlay()
            prompt.focus()
            return

        text = value.strip()
        if text and not self._busy and not is_slash_command(text):
            if text not in self._prompt_history:
                self._prompt_history.append(text)
                del self._prompt_history[:-10]
        self._reset_prompt_history_navigation()
        prompt.clear()
        self._hide_slash_overlay()
        if (
            text
            and self._busy
            and not is_slash_command(text)
            and not self.active_job_id
        ):
            self._deferred_steering.append(text)
            return
        if text and not is_slash_command(text) and self.active_job_id:
            active_job = self.jobs.get(self.active_job_id)
            if active_job and active_job.status in {"queued", "running"}:
                asyncio.create_task(self._steer_active_job(self.active_job_id, text))
                return
        if text and not self._busy:
            asyncio.create_task(self._submit_text(text))

    def create_paste_file(self, text: str) -> str:
        """Write pasted text to a file under .nexus/pastes/ and return its path."""
        pastes_dir = Path(self.startup_directory) / ".nexus" / "pastes"
        pastes_dir.mkdir(parents=True, exist_ok=True)
        file_path = pastes_dir / f"paste_{uuid.uuid4().hex[:8]}.txt"
        file_path.write_text(text, encoding="utf-8")
        return str(file_path)

    def _cleanup_old_paste_files(self) -> None:
        """Delete paste files older than 24 hours from .nexus/pastes/."""
        pastes_dir = Path(self.startup_directory) / ".nexus" / "pastes"
        if not pastes_dir.exists():
            return
        cutoff = time.time() - 86400
        for f in pastes_dir.glob("paste_*.txt"):
            try:
                if f.stat().st_mtime < cutoff:
                    f.unlink(missing_ok=True)
            except OSError:
                pass

    async def _steer_active_job(self, job_id: str, text: str) -> None:
        """Send prompt text to the selected in-flight session."""
        try:
            job = self.jobs.get(job_id)
            if job and job.status == "queued":
                for _ in range(30):
                    await asyncio.sleep(0.2)
                    job = await self._get_job(job_id)
                    if job is None or job.status != "queued":
                        break
                if job is None:
                    return
                self._upsert_job(job)
            updated = await self._respond_to_job(job_id, text)
            self._upsert_job(updated)
            self._render_job(updated)
            self._start_progress_listener(job_id)
            self.query_one("#log-output", ConversationLog).write(
                Text("Steered the active session.", style=STATUS_COLOR),
                scroll_end=False,
            )
        except Exception as exc:
            self.query_one("#log-output", ConversationLog).write(
                styled("Could not steer active session: ", str(exc), ERROR_COLOR),
                scroll_end=False,
            )

    def action_delete_selected_job(self) -> None:
        """Ask for confirmation before deleting the selected session."""
        job_id = self.active_job_id
        if not job_id or job_id not in self.jobs:
            return
        self._pending_confirmation_job_id = job_id
        self.query_one("#confirmation-panel", ConfirmationPanel).show(
            "Delete the selected session?",
            ok_label="Delete session",
            ok_variant="error",
        )

    @on(ConfirmationPanel.Confirmed)
    def on_confirmation_panel_confirmed(
        self, _event: ConfirmationPanel.Confirmed
    ) -> None:
        """On confirmation panel confirmed function."""
        panel = self.query_one("#confirmation-panel", ConfirmationPanel)
        panel.hide()
        job_id = self._pending_confirmation_job_id
        self._pending_confirmation_job_id = None
        if job_id and job_id in self.jobs:
            asyncio.create_task(self._delete_conversations({"job_ids": [job_id]}))
        self._focus_prompt()

    @on(ConfirmationPanel.Cancelled)
    def on_confirmation_panel_cancelled(
        self, _event: ConfirmationPanel.Cancelled
    ) -> None:
        """On confirmation panel cancelled function."""
        self.query_one("#confirmation-panel", ConfirmationPanel).hide()
        self._pending_confirmation_job_id = None
        self._focus_prompt()

    def action_open_conversations(self) -> None:
        """Open local conversation browser modal."""
        entries = self._build_conversation_entries()
        self.push_screen(
            ConversationBrowserScreen(entries),
            callback=self._on_conversation_browser_result,
        )

    def action_escape(self) -> None:
        """Dismiss visible overlay surfaces."""
        confirmation = self._safe_query_one("#confirmation-panel", ConfirmationPanel)
        if confirmation is not None and confirmation.styles.display != "none":
            confirmation.hide()
            self._pending_confirmation_job_id = None
            self._focus_prompt()
            return
        if self._is_slash_overlay_visible():
            self._hide_slash_overlay()
            self._focus_prompt()
            return
        copy_panel = self._safe_query_one("#copy-message-panel", SelectablePanel)
        if copy_panel is not None and copy_panel.display:
            self._hide_copy_message_panel()
            return
        question_panel = self._safe_query_one("#question-panel", QuestionPanel)
        if question_panel is not None and question_panel.display:
            if self._pending_question_job_id:
                if not self._busy:
                    asyncio.create_task(
                        self._cancel_pending_question(self._pending_question_job_id)
                    )
            else:
                question_panel.display = False
                self._focus_prompt()
            return
        picker = self._safe_query_one("#model-picker", SelectablePanel)
        if picker is not None and picker.styles.display != "none":
            asyncio.create_task(self._hide_model_picker())

    # ------------------------------------------------------------------
    # Keyboard events
    # ------------------------------------------------------------------

    def on_key(self, event: Any) -> None:
        """Route arrows to slash suggestions or history at prompt boundaries."""
        if self._is_slash_overlay_visible():
            if event.key in ("up", "down"):
                event.prevent_default()
                event.stop()
                self._move_slash_selection(-1 if event.key == "up" else 1)
            return
        prompt = self.query_one("#command-input", PromptTextArea)
        if not prompt.has_focus or event.key not in ("up", "down"):
            return
        row, _ = prompt.cursor_location
        final_row = prompt.document.line_count - 1
        if row == (
            0 if event.key == "up" else final_row
        ) and self._navigate_prompt_history(-1 if event.key == "up" else 1):
            event.prevent_default()
            event.stop()

    def _navigate_prompt_history(self, offset: int) -> bool:
        """Navigate prompt history function."""
        if not self._prompt_history:
            return False
        if self._prompt_history_index is None:
            if offset > 0:
                return False
            prompt = self.query_one("#command-input", PromptTextArea)
            self._prompt_history_draft = prompt.text
            self._prompt_history_index = len(self._prompt_history)
        next_index = self._prompt_history_index + offset
        if next_index < 0 or next_index > len(self._prompt_history):
            return True
        self._prompt_history_index = next_index
        value = (
            self._prompt_history[next_index]
            if next_index < len(self._prompt_history)
            else self._prompt_history_draft
        )
        prompt = self.query_one("#command-input", PromptTextArea)
        self._history_navigation_update = True
        prompt.text = value
        prompt.move_cursor(prompt.document.end if value else (0, 0))
        return True

    def _reset_prompt_history_navigation(self) -> None:
        """Reset prompt history navigation function."""
        self._prompt_history_index = None
        self._prompt_history_draft = ""

    # ------------------------------------------------------------------
    # Widget event handlers
    # ------------------------------------------------------------------

    @on(ListView.Selected)
    def on_list_selected(self, event: ListView.Selected) -> None:
        """Handle session list selections."""
        if isinstance(event.item, CopyMessageItem):
            self._copy_selected_message(event.item.message_text)
            return
        if isinstance(event.item, JobItem):
            self.active_job_id = event.item.job_id
            job = self.jobs.get(self.active_job_id)
            if job:
                self.pending_mode = job.mode
                self._refresh_mode_label()
                self._log_view_mode = "conversation"
                self._render_job(job)
                asyncio.create_task(self._maybe_prompt_model_selection(job))
                self._update_status_hints()
                self._focus_prompt()
            return
        if isinstance(event.item, SlashCommandItem):
            command_input = self.query_one("#command-input", PromptTextArea)
            command_input.text = event.item.command
            command_input.move_cursor(command_input.document.end)
            self._hide_slash_overlay()
            command_input.focus()
            return
        if isinstance(event.item, ModelItem):
            if not self._busy:
                asyncio.create_task(self._set_model(event.item.model_id))
            return
        if isinstance(event.item, QuestionItem):
            asyncio.create_task(self._submit_question_choice(event.item))

    @on(InlineTextInputPanel.Submitted)
    def on_inline_text_input_submitted(
        self, event: InlineTextInputPanel.Submitted
    ) -> None:
        """On inline text input submitted function."""
        job_id = self._custom_answer_job_id
        answer = event.value.strip()
        if not job_id or not answer:
            if job_id:
                self._restore_custom_answer_question(job_id)
            else:
                self._hide_inline_text_input(restore_focus=True)
            return
        self._hide_inline_text_input(restore_focus=False)
        self._focus_prompt()
        asyncio.create_task(self._send_question_answer(job_id, answer))

    @on(InlineTextInputPanel.Cancelled)
    def on_inline_text_input_cancelled(
        self, _event: InlineTextInputPanel.Cancelled
    ) -> None:
        """On inline text input cancelled function."""
        job_id = self._custom_answer_job_id
        if job_id:
            self._restore_custom_answer_question(job_id)
        else:
            self._hide_inline_text_input(restore_focus=True)

    @on(TextArea.Changed)
    def on_prompt_changed(self, event: TextArea.Changed) -> None:
        """Show matching command suggestions while typing a slash command."""
        if event.text_area.id == "command-input":
            if self._history_navigation_update:
                self._history_navigation_update = False
                return
            self._reset_prompt_history_navigation()
            if self._suppress_slash_overlay_update:
                self._suppress_slash_overlay_update = False
                return
            self._update_slash_overlay(event.text_area.text)

    @on(Button.Pressed)
    def on_model_button_pressed(self, event: Button.Pressed) -> None:
        """Handle model selection button clicks from the picker."""
        model = self._model_button_map.get(event.button.id or "")
        if model and not self._busy:
            asyncio.create_task(self._set_model(model))

    # ------------------------------------------------------------------
    # Job lifecycle
    # ------------------------------------------------------------------

    async def _submit_text(self, text: str) -> None:
        """Create a new job, respond to awaiting-input, or run slash commands."""
        self._busy = True
        log = self.query_one("#log-output", ConversationLog)

        try:
            if self._doctor_prompt_pending and not is_slash_command(text):
                prompt = text.strip()
                if not prompt:
                    log.write(
                        Text(
                            "Enter a diagnostic prompt for Doctor.",
                            style=ERROR_COLOR,
                        ),
                        scroll_end=False,
                    )
                    return
                self._doctor_prompt_pending = False
                command_input = self._safe_query_one("#command-input", TextArea)
                if command_input is not None:
                    command_input.placeholder = "Type a prompt or /help..."
                await self._run_doctor(prompt, log)
                return
            if text == "/stop":
                await self._stop_active_job()
                return
            if text == "/mode" or text.startswith("/mode "):
                parts = text.split()
                valid_modes = self.command_registry.subcommand_names("mode")
                if len(parts) != 2 or parts[1] not in valid_modes:
                    log.write(
                        Text(
                            self.command_registry.usage("mode"),
                            style=ERROR_COLOR,
                        ),
                        scroll_end=False,
                    )
                    return
                mode = parts[1]
                selected = self.jobs.get(self.active_job_id or "")
                if selected:
                    updated = await self._set_job_mode(selected.id, mode)
                    self.jobs[selected.id] = updated
                    self._render_job(updated)
                else:
                    self.pending_mode = mode
                self._refresh_mode_label()
                log.write(
                    Text(f"Mode set to {mode}.", style=STATUS_COLOR),
                    scroll_end=False,
                )
                return
            if text == "/models":
                await self._show_available_models()
                return
            if text in {"/mcp", ":mcp"}:
                await self._show_mcp_info()
                return
            if text == "/doctor" or text.startswith("/doctor "):
                self._doctor_mode = True
                prompt = text[len("/doctor") :].strip()
                if not prompt:
                    self._doctor_prompt_pending = True
                    command_input = self._safe_query_one("#command-input", TextArea)
                    if command_input is not None:
                        command_input.placeholder = "Describe the issue for Doctor..."
                    log.write(
                        Text(
                            "Doctor ready. Enter your diagnostic prompt and press Enter.",
                            style=STATUS_COLOR,
                        ),
                        scroll_end=False,
                    )
                    return
                await self._run_doctor(prompt, log)
                return
            if text == "/copy":
                self._open_copy_message_panel()
                return
            if text.startswith("/service"):
                try:
                    parts = text.split()
                    if (
                        len(parts) != 2
                        or parts[1]
                        not in self.command_registry.subcommand_names("service")
                    ):
                        raise RuntimeError(
                            self.command_registry.usage("service")
                        )
                    message = await asyncio.to_thread(self._manage_service, parts[1])
                except (OSError, RuntimeError) as exc:
                    log.write(
                        styled("Service command failed: ", str(exc), ERROR_COLOR),
                        scroll_end=False,
                    )
                    return
                log.write(Text(str(message), style=STATUS_COLOR), scroll_end=False)
                return
            if text in {"/clear", "/new"}:
                self._doctor_mode = False
                self._doctor_prompt_pending = False
                self._log_view_mode = "conversation"
                self._clear_local_workspace_state()
                self._system_messages.pop("__new_conversation__", None)
                log.clear()
                log.write(
                    Text("New conversation started. TUI cleared.", style=STATUS_COLOR),
                    scroll_end=False,
                )
                return
            if text == "/help":
                self._render_help()
                return
            if is_slash_command(text):
                log.write(
                    styled(
                        "Unknown command: ",
                        f"{text} (try /help)",
                        STATUS_COLOR,
                        body_color=TEXT_COLOR,
                    ),
                    scroll_end=False,
                )
                return

            if self._doctor_mode:
                if text.strip():
                    await self._run_doctor(text.strip(), log)
                return

            if text.strip().lower() == "continue":
                selected_job = self.jobs.get(self.active_job_id or "")
                if selected_job and selected_job.status == "failed":
                    if self._last_context_window_error_job_id == selected_job.id:
                        self._last_context_window_error_job_id = None
                    await self._retry_failed_job(selected_job.id)
                    return

            self._log_view_mode = "conversation"
            if text.strip():
                self._transient_command_output = None
                self._pending_prompt_scroll = True
                log.call_after_refresh(self._scroll_log_to_bottom, log)
            selected_job = self.jobs.get(self.active_job_id or "")
            if selected_job and selected_job.status in {"queued", "running"}:
                await self._steer_active_job(selected_job.id, text)
                return
            reusable_active_job = self._get_reusable_active_job()
            if reusable_active_job is not None:
                updated = await self._respond_to_job(reusable_active_job.id, text)
                self._upsert_job(updated)
                self._start_progress_listener(reusable_active_job.id)
                self._render_job(updated)
                log.write(
                    Text(
                        "Sent message in active session; "
                        "queued for the next LLM request.",
                        style=STATUS_COLOR,
                    ),
                    scroll_end=False,
                )
                await self._maybe_prompt_model_selection(updated)
                return

            await self._hide_model_picker()
            job_id = await self._create_job(text)
            self.active_job_id = job_id
            self._start_progress_listener(job_id)
            deferred = self._deferred_steering
            self._deferred_steering = []
            for queued_text in deferred:
                asyncio.create_task(self._steer_active_job(job_id, queued_text))
            pending_system_messages = self._system_messages.pop(
                "__new_conversation__", []
            )
            if pending_system_messages:
                self._system_messages.setdefault(job_id, []).extend(
                    pending_system_messages
                )
            log.write(
                Text.assemble(
                    ("Started session", f"bold {HIGHLIGHT}"),
                    (f" {job_id}. You'll be redirected soon...", None),
                ),
                scroll_end=False,
            )
            await self._fetch_and_store_job(job_id)

            completed_job = await self._wait_for_terminal_job_state(job_id)
            if completed_job is not None:
                self._upsert_job(completed_job)
                self._render_job(completed_job)
                await self._maybe_prompt_model_selection(completed_job)
        except Exception as exc:  # pragma: no cover - UI fallback path
            log.write(
                styled("Submission failed: ", str(exc), ERROR_COLOR),
                scroll_end=False,
            )
        finally:
            self._pending_prompt_scroll = False
            self._busy = False
            self._update_status_hints()
            self._focus_prompt_if_no_interactive_panel()

    async def _run_doctor(self, prompt: str, log: ConversationLog) -> None:
        """Submit a diagnostic prompt and display the doctor result or API error."""
        try:
            payload = await self.doctor(prompt)
            log.write(
                Text.assemble(
                    ("Doctor: ", f"bold {STATUS_COLOR}"),
                    (str(payload["response"]), TEXT_COLOR),
                ),
                scroll_end=False,
            )
        except Exception as exc:
            log.write(
                styled("Doctor request failed: ", str(exc), ERROR_COLOR),
                scroll_end=False,
            )

    async def _fetch_and_store_job(self, job_id: str) -> None:
        """GET job status and render if active."""
        job = await self._get_job(job_id)
        if job is None:
            return
        if job_id in self._locally_stopped:
            if job.status in {"queued", "running"}:
                # Out-of-order snapshot from before the stop landed; keep the
                # local Stopped state until the backend agrees.
                return
            self._locally_stopped.discard(job_id)
        self._upsert_job(job)
        if job.status in {"queued", "running"}:
            self._start_progress_listener(job_id)
        if self.active_job_id == job_id:
            if job.status in {"queued", "running"}:
                try:
                    payload = await self._fetch_available_models()
                    selected_id = payload.get("selected_model")
                    self._selected_model_name = next(
                        (
                            format_model_display_name(
                                str(model.get("model")),
                                provider=str(model.get("provider", "")),
                            )
                            for model in payload.get("models", [])
                            if isinstance(model, dict)
                            and model.get("id") == selected_id
                        ),
                        None,
                    )
                    self._selected_model_context_window = next(
                        (
                            model.get("context_window_tokens")
                            for model in payload.get("models", [])
                            if isinstance(model, dict)
                            and model.get("id") == selected_id
                        ),
                        None,
                    )
                except Exception:
                    pass
            self._render_job(job)
            await self._maybe_prompt_model_selection(job)

    async def _poll_active_job(self) -> None:
        """Poll currently active job for updates."""
        if not self.active_job_id:
            return
        await self._fetch_and_store_job(self.active_job_id)

    async def _stop_active_job(self) -> None:
        """Stop the selected session, reflecting the stop before the request returns."""
        job_id = self.active_job_id
        if not job_id or not self.client:
            return
        previous = self.jobs.get(job_id)
        # Show the stop in the same frame the user typed it: the backend write
        # is synchronous, and the UI must not wait on the round trip to update.
        if previous is not None:
            stopped = replace(
                previous,
                status="cancelled",
                output="Stopped by user.",
                error=None,
                pending_question=None,
            )
            self._locally_stopped.add(job_id)
            self._upsert_job(stopped)
            self._render_job(stopped)
        task = self._progress_tasks.pop(job_id, None)
        if task is not None and not task.done():
            task.cancel()
        try:
            response = await self.client.post(f"/jobs/{job_id}/cancel")
            if response.status_code == 200:
                confirmed = self._to_job_state(response.json())
                if confirmed.status not in {"queued", "running"}:
                    self._locally_stopped.discard(job_id)
                self._upsert_job(confirmed)
            elif response.status_code == 404:
                self._locally_stopped.discard(job_id)
            else:
                # 409 (already not running) and other statuses: reconcile from
                # the authoritative snapshot.
                await self._fetch_and_store_job(job_id)
        except Exception as exc:
            self._locally_stopped.discard(job_id)
            if previous is not None:
                self._upsert_job(previous)
                self._render_job(previous)
            self.query_one("#log-output", ConversationLog).write(
                styled("Could not stop session: ", str(exc), ERROR_COLOR),
                scroll_end=False,
            )

    def action_stop_selected_job(self) -> None:
        """Request cancellation for the selected session."""
        asyncio.create_task(self._stop_active_job())

    def _animate_generating(self) -> None:
        """Refresh the in-progress answer indicator for the visible running job."""
        job = self.jobs.get(self.active_job_id or "")
        if job and job.status in {"queued", "running"}:
            self._generating_frame = (self._generating_frame + 1) % 4
            if self._displayed_job_id == job.id:
                self._render_job(job)

    async def _wait_for_terminal_job_state(self, job_id: str) -> JobState | None:
        """Wait briefly for a new job to leave queued/running states."""
        timeout_seconds: float = 8.0
        start = time.monotonic()

        while time.monotonic() - start < timeout_seconds:
            job = await self._get_job(job_id)
            if job is None:
                return None
            if job.status not in {"queued", "running"}:
                return job
            await asyncio.sleep(0.35)

        return None

    async def _refresh_known_jobs(self) -> None:
        """Refresh all known jobs in sidebar order."""
        if not self.job_order:
            return
        for job_id in list(self.job_order):
            known = self.jobs.get(job_id)
            if (
                known is not None
                and known.status in {"completed", "failed", "cancelled"}
                and job_id != self.active_job_id
            ):
                continue
            try:
                await self._fetch_and_store_job(job_id)
            except Exception as exc:  # pragma: no cover - UI fallback path
                self._report_connection_issue("Session refresh failed", exc)

    def _upsert_job(self, job: JobState) -> None:
        """Store/replace job and refresh sidebar."""
        if job.id not in self.jobs:
            self.job_order.insert(0, job.id)
        self.jobs[job.id] = job
        self._render_job_list()
        self._update_status_hints()

    # ------------------------------------------------------------------
    # Conversation management
    # ------------------------------------------------------------------

    def _get_reusable_active_job(self) -> JobState | None:
        """Return the active job when it can accept follow-up user input."""
        if not self.active_job_id:
            return None

        active_job = self.jobs.get(self.active_job_id)
        if active_job is None:
            return None
        if active_job.status in {"queued", "running"}:
            return None

        return active_job

    def _build_conversation_entries(self) -> list[ConversationEntry]:
        """Convert local jobs to conversation-browser entries."""
        entries: list[ConversationEntry] = []
        for job_id in self.job_order:
            job = self.jobs.get(job_id)
            if not job:
                continue
            tab = "Other" if job.prompt.strip().lower().startswith("other:") else "CLI"
            entries.append(
                ConversationEntry(
                    job_id=job.id,
                    status=job.status,
                    prompt=job.prompt,
                    updated_at=job.updated_at,
                    tab=tab,
                    total_tokens=job.total_tokens,
                    usage_estimated=job.usage_estimated,
                )
            )
        return entries

    def _on_conversation_browser_result(self, result: dict[str, Any] | None) -> None:
        """Handle conversation-browser selected action."""
        if not result:
            self._focus_prompt()
            return
        action = result.get("action")

        if action == "open":
            job_id = result.get("job_id")
            if not job_id:
                self._focus_prompt()
                return
            self.active_job_id = job_id
            job = self.jobs.get(job_id)
            if job:
                self.pending_mode = job.mode
                self._refresh_mode_label()
                self._log_view_mode = "conversation"
                self._render_job(job)
            self._update_status_hints()
            self._focus_prompt()
            return

        if action == "delete":
            self._focus_prompt()
            asyncio.create_task(self._delete_conversations(result))
            return
        self._focus_prompt()

    async def _delete_conversations(self, result: dict[str, Any]) -> None:
        """Delete selected conversations from backend and then local state."""
        assert self.client is not None
        job_ids = result.get("job_ids", [])
        if not isinstance(job_ids, list) or not job_ids:
            return
        log = self.query_one("#log-output", ConversationLog)
        deleted: list[str] = []
        for job_id in job_ids:
            try:
                response = await self.client.delete(f"/jobs/{job_id}")
                if response.status_code == 404:
                    deleted.append(job_id)
                else:
                    response.raise_for_status()
                    deleted.append(job_id)
            except Exception as exc:
                log.write(
                    styled(
                        f"Could not delete session {job_id[:8]}: ",
                        str(exc),
                        ERROR_COLOR,
                    ),
                    scroll_end=False,
                )

        for job_id in deleted:
            self.jobs.pop(job_id, None)
        self.job_order = [job_id for job_id in self.job_order if job_id not in deleted]
        if self.active_job_id in deleted:
            self.active_job_id = None
            log.clear()
            cli_header = self._safe_query_one("#cli-header", Label)
            if cli_header is not None:
                cli_header.update("")
                cli_header.styles.display = "none"
            self._update_context_indicator(None)
        self._render_job_list()
        self._update_status_hints()
        log.write(
            Text(
                f"Deleted {len(deleted)} session(s) from backend.",
                style=HIGHLIGHT,
            ),
            scroll_end=False,
        )
        self._focus_prompt()

    def _clear_local_workspace_state(self) -> None:
        """Start a fresh conversation while keeping known sessions visible."""
        self.active_job_id = None
        self._last_failed_prompt = None
        self._last_context_window_error_job_id = None
        self._pending_retry_prompt = None
        self._retrying_job_ids.clear()
        question_panel = self._safe_query_one("#question-panel", QuestionPanel)
        if question_panel is not None:
            question_panel.display = False
        choices = self._safe_query_one("#question-list", ListView)
        if choices is not None:
            choices.clear()
            choices.children._clear()
        self._pending_question_job_id = None
        self._rendered_question_signature = None
        try:
            self._render_job_list()
            self.query_one("#job-list", ListView).index = None
        except Exception:
            pass
        self._update_status_hints()
        self._update_context_indicator(None)
        cli_header = self._safe_query_one("#cli-header", Label)
        if cli_header is not None:
            cli_header.update("")
            cli_header.styles.display = "none"

def main() -> None:
    """Run the TUI app."""
    settings = load_tui_settings()
    NexusTUI(settings).run()
