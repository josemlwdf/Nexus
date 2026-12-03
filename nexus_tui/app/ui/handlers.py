"""UI event handlers and overlay/panel logic for NexusTUI.

Contains all interactive panel management methods extracted from app.py:
slash overlay, copy panel, model picker, question panel, focus helpers,
inline text input, and help/system-message rendering.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from rich.text import Text
from textual.widgets import Label, ListView

from ..shared import (
    ERROR_COLOR,
    STATUS_COLOR,
    JobState,
    format_model_display_name,
)
from .widgets import (
    ConversationLog,
    CopyMessageItem,
    ModelItem,
    ModelSectionHeader,
    PromptTextArea,
    QuestionItem,
    QuestionPanel,
    SelectablePanel,
    styled,
)

class NexusHandlersMixin:
    """UI event handlers and interactive-panel helpers.

    Designed to be mixed into NexusTUI via MRO. Assumes the following
    attributes exist on ``self`` (set in NexusTUI.__init__):

    - ``active_job_id``                : str | None
    - ``jobs``                         : dict[str, JobState]
    - ``_selected_model_name``         : str | None
    - ``_model_button_map``            : dict[str, str]
    - ``_rendered_model_signature``    : tuple | None
    - ``_model_update_in_progress``    : bool
    - ``_last_failed_prompt``          : str | None
    - ``_last_context_window_error_job_id`` : str | None
    - ``_pending_retry_prompt``        : str | None
    - ``_retrying_job_ids``            : set[str]
    - ``_system_messages``             : dict[str, list[str]]
    - ``command_registry``             : CommandRegistry
    - ``_filtered_slash_commands``     : list[tuple[str, str]]
    - ``_slash_selected_index``        : int
    - ``_pending_question_job_id``     : str | None
    - ``_custom_answer_job_id``        : str | None
    - ``_rendered_question_signature`` : tuple | None
    - ``_busy``                        : bool
    - ``_log_view_mode``               : str
    """

    # ------------------------------------------------------------------
    # Slash overlay
    # ------------------------------------------------------------------

    def _move_slash_selection(self, offset: int) -> None:
        """Move selection through matching commands, wrapping at each end."""
        if not self._is_slash_overlay_visible() or not self._filtered_slash_commands:
            return
        count = len(self._filtered_slash_commands)
        self._slash_selected_index = (self._slash_selected_index + offset) % count
        self._render_slash_overlay()
        list_view = self.query_one("#slash-command-list", ListView)
        list_view.index = self._slash_selected_index

    # ------------------------------------------------------------------
    # Copy message panel
    # ------------------------------------------------------------------

    def _open_copy_message_panel(self) -> None:
        """Show current-session messages in an inline selectable panel."""
        job = self.jobs.get(self.active_job_id) if self.active_job_id else None
        messages: list[tuple[str, str]] = []
        if job:
            tool_names: dict[str, str] = {}
            for item in job.history:
                if str(item.get("role")) == "assistant":
                    for call in item.get("tool_calls") or []:
                        if isinstance(call, dict) and call.get("id"):
                            tool_names[str(call["id"])] = str(
                                (call.get("function") or {}).get("name") or "tool"
                            )
            for item in job.history:
                if item.get("is_question_answer"):
                    continue
                raw_content = item.get("content")
                role = str(item.get("role", "unknown"))
                if role == "tool":
                    call_id = str(item.get("tool_call_id") or "")
                    failed: bool = False
                    try:
                        result = json.loads(str(raw_content or ""))
                        failed = isinstance(result, dict) and (
                            bool(result.get("error"))
                            or str(result.get("status", "")).lower()
                            in {"error", "failed"}
                        )
                    except Exception:
                        pass
                    status = "ERROR" if failed else "SUCCESS"
                    messages.append(
                        ("tool", f"{tool_names.get(call_id, 'result')} {status}")
                    )
                    continue
                if not raw_content and not (
                    role == "assistant" and item.get("reasoning_content")
                ):
                    continue
                text_content = str(raw_content)
                if role == "system":
                    try:
                        text_content = Text.from_markup(text_content).plain
                    except Exception:
                        pass
                reasoning = (
                    item.get("reasoning_content") if role == "assistant" else None
                )
                if not raw_content and isinstance(reasoning, str) and reasoning:
                    text_content = f"NEXUS\n\n{reasoning}" + (
                        f"\n\n{text_content}" if text_content else ""
                    )
                messages.append((role, text_content))
        list_view = self.query_one("#copy-message-list", ListView)
        list_view.clear()
        for index, (role, content) in enumerate(messages, 1):
            list_view.append(CopyMessageItem(role, content, index))
        self.query_one("#copy-message-panel", SelectablePanel).styles.display = "block"
        hints = self.query_one("#copy-message-hints", Label)
        hints.styles.display = "block"
        if messages:
            hints.update("↑/↓ Select · Enter Copy · Esc Back")
            list_view.index = 0
            list_view.focus()
        else:
            hints.update("There are no messages in the current session · Esc Back")
            self.query_one("#command-input", PromptTextArea).focus()

    def _hide_copy_message_panel(self) -> None:
        """Hide and clear the inline copy picker, then return to the prompt."""
        self.query_one("#copy-message-panel", SelectablePanel).styles.display = "none"
        self.query_one("#copy-message-list", ListView).clear()
        self.query_one("#copy-message-hints", Label).styles.display = "none"
        self._focus_prompt()

    def _copy_selected_message(self, content: str | None) -> None:
        """Copy a selected transcript message to the system clipboard."""
        self._hide_copy_message_panel()
        if content is None:
            return
        self.copy_to_clipboard(content)
        self.notify("Message copied to clipboard", title="Copy message")

    # ------------------------------------------------------------------
    # Model picker
    # ------------------------------------------------------------------

    async def _show_available_models(self) -> None:
        """Fetch and show selectable models, reporting endpoint failures in the log."""
        log = self.query_one("#log-output", ConversationLog)
        try:
            payload = await self._fetch_available_models()
            models = payload.get("models", [])
            if not isinstance(models, list):
                raise TypeError("invalid /llm/models payload")
            if not models:
                log.write(
                    Text(
                        "No models are currently available.",
                        style=STATUS_COLOR,
                    ),
                    scroll_end=False,
                )
                return
            selected_model = payload.get("selected_model")
            await self._show_model_picker(models=models, selected_model=selected_model)
        except Exception as exc:
            log.write(
                styled("Failed to load model choices: ", str(exc), ERROR_COLOR),
                scroll_end=False,
            )

    async def _refresh_model_availability(self) -> None:
        """Retry initial model loading and refresh picker status dots."""
        if not self._selected_model_loaded:
            await self._load_selected_model()
        picker = self.query_one("#model-picker", SelectablePanel)
        if picker.styles.display == "none":
            return
        try:
            payload = await self._fetch_available_models()
            models = payload.get("models", [])
            if not isinstance(models, list):
                return
            availability: dict = {
                model["id"]: model.get("available") is True
                for model in models
                if isinstance(model, dict) and isinstance(model.get("id"), str)
            }
            for item in self.query_one("#model-list", ListView).children:
                if isinstance(item, ModelItem) and item.model_id in availability:
                    item.set_available(availability[item.model_id])
                # ModelSectionHeader items are skipped (not selectable)
        except Exception:
            # Keep the last known statuses if a transient refresh fails.
            return

    async def _show_model_picker(
        self, *, models: list[dict[str, Any]], selected_model: str | None
    ) -> None:
        """Render clickable model options in a picker panel.

        The picker is rebuilt only when its contents changed. Polling re-prompts
        the picker on every tick while a failed job stays active, and a rebuild
        prunes rows asynchronously; rebuilding unchanged content would let a
        click land on an already-pruned row and crash the list view.
        """
        picker = self.query_one("#model-picker", SelectablePanel)
        header_text: str = "Select an available model"
        if isinstance(selected_model, str) and selected_model:
            header_text += f" (selected ID: {selected_model})"
        model_list = self.query_one("#model-list", ListView)
        # Availability dots are refreshed in place by
        # ``_refresh_model_availability``, so they are excluded from the
        # signature: a status flip must not churn the list rows.
        signature = (
            header_text,
            tuple(
                (
                    str(model.get("id")),
                    str(model.get("provider", "")),
                    str(model.get("model", "")),
                    str(model.get("label") or ""),
                    bool(model.get("autodiscovered")),
                )
                for model in models
                if isinstance(model, dict)
            ),
        )
        if picker.styles.display != "none" and self._rendered_model_signature == signature:
            return
        self._rendered_model_signature = signature
        self._model_button_map.clear()
        self.query_one("#model-picker-heading", Label).update(header_text)
        model_list.clear()
        rendered: int = 0

        configured = [m for m in models if isinstance(m, dict) and not m.get("autodiscovered")]
        autodiscovered = [m for m in models if isinstance(m, dict) and m.get("autodiscovered")]

        for model in configured:
            if not isinstance(model.get("id"), str):
                continue
            model_id = model["id"]
            provider = str(model.get("provider", ""))
            model_name = str(model.get("model", ""))
            raw_label = str(model.get("label") or f"{provider} / {model_name}")
            label = (
                format_model_display_name(model_name or raw_label, provider=provider)
                or model_id
            )
            model_list.append(
                ModelItem(
                    model_id,
                    label,
                    selected=model_id == selected_model,
                    available=model.get("available") is True,
                )
            )
            rendered += 1

        if autodiscovered:
            by_provider: dict[str, list] = {}
            for m in autodiscovered:
                by_provider.setdefault(str(m.get("provider", "")), []).append(m)
            for provider_name in sorted(by_provider.keys(), key=str.casefold):
                model_list.append(ModelSectionHeader(provider_name))
                for model in sorted(
                    by_provider[provider_name],
                    key=lambda m: str(m.get("model", "")).casefold(),
                ):
                    if not isinstance(model.get("id"), str):
                        continue
                    model_id = model["id"]
                    provider = str(model.get("provider", ""))
                    model_name = str(model.get("model", ""))
                    raw_label = str(model.get("label") or f"{provider} / {model_name}")
                    label = (
                        format_model_display_name(model_name or raw_label, provider=provider)
                        or model_id
                    )
                    model_list.append(
                        ModelItem(
                            model_id,
                            label,
                            selected=model_id == selected_model,
                            available=model.get("available") is True,
                        )
                    )
                    rendered += 1

        picker.styles.display = "block"
        if rendered:
            model_list.index = 0
            model_list.focus()

    async def _hide_model_picker(self) -> None:
        """Hide model picker panel and clear rendered options."""
        picker = self.query_one("#model-picker", SelectablePanel)
        self._model_button_map.clear()
        self._rendered_model_signature = None
        self.query_one("#model-list", ListView).clear()
        picker.styles.display = "none"
        self._focus_prompt()

    async def _maybe_prompt_model_selection(self, job: JobState) -> None:
        """Show a selectable model picker on model-not-found or context-window errors."""
        is_context_error = self._job_has_context_window_error(job)
        is_model_not_found = self._job_requires_model_selection(job)
        if not is_context_error and not is_model_not_found:
            return

        if is_context_error:
            self._last_context_window_error_job_id = job.id
            self._last_failed_prompt = None
        else:
            prompt = job.prompt.strip()
            self._last_failed_prompt = prompt if prompt else None
            self._last_context_window_error_job_id = None

        log = self.query_one("#log-output", ConversationLog)
        try:
            payload = await self._fetch_available_models()
            models = payload.get("models", [])
            selected_model = payload.get("selected_model")
            if not isinstance(models, list) or not models:
                reason = (
                    "Context window limit exceeded"
                    if is_context_error
                    else "Model not found"
                )
                log.write(
                    Text(
                        f"{reason}, but endpoint returned no models.",
                        style=STATUS_COLOR,
                    ),
                    scroll_end=False,
                )
                return
            await self._show_model_picker(models=models, selected_model=selected_model)
            if is_context_error:
                log.write(
                    Text(
                        "Context window limit exceeded. Click a model with a "
                        "larger context window below to switch and retry.",
                        style=STATUS_COLOR,
                    ),
                    scroll_end=False,
                )
            else:
                log.write(
                    Text(
                        "Configured model was not found. "
                        "Click a model below to switch.",
                        style=STATUS_COLOR,
                    ),
                    scroll_end=False,
                )
        except Exception as exc:  # pragma: no cover - UI fallback path
            log.write(
                styled("Failed to load model choices: ", str(exc), ERROR_COLOR),
                scroll_end=False,
            )

    def _job_has_context_window_error(self, job: JobState) -> bool:
        """True when the backend reports a context-window-limit-exceeded error."""
        return bool(job.error and "context_window_limit_exceeded" in job.error)

    def _job_requires_model_selection(self, job: JobState) -> bool:
        """True when the backend reports a model-not-found error."""
        from ..app import MODEL_NOT_FOUND_ERROR_PREFIX

        return bool(job.error and job.error.startswith(MODEL_NOT_FOUND_ERROR_PREFIX))

    async def _retry_failed_job(self, job_id: str) -> None:
        """Retry a failed job via POST /jobs/<job_id>/retry."""
        if job_id in self._retrying_job_ids:
            return
        self._retrying_job_ids.add(job_id)
        log = self.query_one("#log-output", ConversationLog)
        try:
            assert self.client is not None
            response = await self.client.post(f"/jobs/{job_id}/retry")
            if response.status_code == 404:
                log.write(
                    Text(
                        f"Cannot retry job {job_id}: job not found.",
                        style=ERROR_COLOR,
                    ),
                    scroll_end=False,
                )
                return
            if response.status_code == 409:
                log.write(
                    Text(
                        f"Job {job_id} is not in a failed state.",
                        style=STATUS_COLOR,
                    ),
                    scroll_end=False,
                )
                return
            response.raise_for_status()
            updated = self._to_job_state(response.json())
            self._upsert_job(updated)
            self.active_job_id = updated.id
            self._start_progress_listener(updated.id)
            self._render_job(updated)
            log.write(
                Text("Retrying failed job...", style=STATUS_COLOR),
                scroll_end=False,
            )
        except Exception as exc:
            log.write(
                styled("Failed to retry job: ", str(exc), ERROR_COLOR),
                scroll_end=False,
            )
        finally:
            self._retrying_job_ids.discard(job_id)

    def _on_retry_last_prompt_decision(self, should_retry: bool) -> None:
        """Handle retry decision from model-switch confirmation modal."""
        prompt = self._pending_retry_prompt
        self._pending_retry_prompt = None
        if not should_retry or not prompt:
            self._focus_prompt()
            return

        log = self.query_one("#log-output", ConversationLog)
        log.write(
            Text(
                "Retrying last failed prompt with updated model...",
                style=STATUS_COLOR,
            ),
            scroll_end=False,
        )
        asyncio.create_task(self._submit_text(prompt))

    # ------------------------------------------------------------------
    # Focus helpers
    # ------------------------------------------------------------------

    def _focus_prompt(self) -> None:
        """Return keyboard focus to the main prompt editor."""
        prompt = self._safe_query_one("#command-input", PromptTextArea)
        if prompt is not None:
            prompt.focus()

    def _focus_prompt_if_no_interactive_panel(self) -> None:
        """Focus the prompt unless an interactive inline panel is active."""
        panel_ids: tuple = (
            "#slash-overlay",
            "#model-picker",
            "#copy-message-panel",
            "#question-panel",
            "#inline-text-input",
        )
        if any(
            (panel := self._safe_query_one(panel_id)) is not None and panel.display
            for panel_id in panel_ids
        ):
            return
        self._focus_prompt()

    # ------------------------------------------------------------------
    # Question panel
    # ------------------------------------------------------------------

    def _render_question_panel(self, job: JobState) -> None:
        """Render question panel function."""
        panel = self.query_one("#question-panel", QuestionPanel)
        choices = self.query_one("#question-list", ListView)
        if self._custom_answer_job_id == job.id:
            return
        question = job.pending_question if job.status == "awaiting_input" else None
        if not isinstance(question, dict):
            choices.clear()
            panel.display = False
            self._pending_question_job_id = None
            self._rendered_question_signature = None
            return
        options = question.get("options")
        recommended = question.get("recommended")
        text = question.get("question")
        if not isinstance(options, list) or not isinstance(text, str):
            choices.clear()
            panel.display = False
            self._pending_question_job_id = None
            self._rendered_question_signature = None
            return
        option_values = tuple(option for option in options if isinstance(option, str))
        signature: tuple = (text, option_values, recommended)
        if (
            panel.display
            and self._pending_question_job_id == job.id
            and self._rendered_question_signature == signature
        ):
            return

        choices.clear()
        self.query_one("#question-heading", Label).update(Text(text))
        selected_index: int = 0
        option_index: int = 0
        for option in options:
            if not isinstance(option, str):
                continue
            if option == recommended:
                selected_index = option_index
            choices.append(QuestionItem(option, recommended=option == recommended))
            option_index += 1
        choices.append(QuestionItem("Other (write your own)", other=True))
        choices.index = selected_index
        was_visible = panel.display
        panel.display = True
        self._pending_question_job_id = job.id
        self._rendered_question_signature = signature
        if not was_visible:
            choices.focus()

    async def _submit_question_choice(self, item: QuestionItem) -> None:
        """Submit question choice function."""
        job_id = self._pending_question_job_id
        if not job_id or self._busy:
            return
        if item.other:
            self._custom_answer_job_id = job_id
            self._show_inline_text_input("Write your answer", "Your answer")
            self.query_one("#question-panel", QuestionPanel).display = False
            return
        if item.cancel:
            await self._cancel_pending_question(job_id)
            return
        await self._send_question_answer(job_id, item.value)

    async def _cancel_pending_question(self, job_id: str) -> None:
        """Cancel pending question function."""
        self._busy = True
        try:
            updated = await self._cancel_question(job_id)
            self._upsert_job(updated)
            self._render_job(updated)
        except Exception as exc:
            message = str(exc)
            if "(409)" in message:
                refreshed = await self._get_job(job_id)
                if refreshed is not None:
                    self._upsert_job(refreshed)
                    self._render_job(refreshed)
                    self._focus_question_choices()
                else:
                    self._pending_question_job_id = None
                    self.query_one("#question-panel", QuestionPanel).display = False
            else:
                self.query_one("#log-output", ConversationLog).write(
                    styled("Question cancellation failed: ", str(exc), ERROR_COLOR),
                    scroll_end=False,
                )
                self._focus_question_choices()
        finally:
            self._busy = False

    def _focus_question_choices(self) -> None:
        """Focus question choices function."""
        panel = self._safe_query_one("#question-panel", QuestionPanel)
        choices = self._safe_query_one("#question-list", ListView)
        if panel is not None and panel.display and choices is not None:
            choices.focus()

    async def _send_question_answer(self, job_id: str, answer: str) -> None:
        """Send question answer function."""
        self._busy = True
        self._pending_prompt_scroll = True
        log = self.query_one("#log-output", ConversationLog)
        log.call_after_refresh(self._scroll_log_to_bottom, log)
        try:
            updated = await self._respond_to_job(job_id, answer)
            self._custom_answer_job_id = None
            self._upsert_job(updated)
            self._render_job(updated)
        except Exception as exc:
            log = self.query_one("#log-output", ConversationLog)
            log.write(
                styled("Question response failed: ", str(exc), ERROR_COLOR),
                scroll_end=False,
            )
            if self._custom_answer_job_id == job_id:
                self._restore_custom_answer_question(job_id)
        finally:
            self._pending_prompt_scroll = False
            self._busy = False
            self._focus_prompt()

    def _restore_custom_answer_question(self, job_id: str) -> None:
        """Restore custom answer question function."""
        self._custom_answer_job_id = None
        job = self.jobs.get(job_id)
        if job is not None and job.status == "awaiting_input":
            self._render_question_panel(job)
        self._hide_inline_text_input(restore_focus=False)
        self._focus_question_choices()

    # ------------------------------------------------------------------
    # Help / system messages
    # ------------------------------------------------------------------

    def _render_help(self) -> None:
        """Render slash command help in the log pane."""
        message = Text("Slash commands\n\n")
        for label, description, is_subcommand in self.command_registry.help_entries():
            indent = "  " if is_subcommand else ""
            message.append(f"{indent}- {label} — {description}\n")
        message.append("\nSession commands\n\n")
        message.append(
            "- continue — Retry the active failed session with its preserved conversation history\n"
        )
        self._write_system_message(message)

    def _write_system_message(self, content: Text) -> None:
        """Show command output until the conversation receives another message.

        The transient is set *before* rendering so ``_render_job`` appends it in
        its single batched ``load_text`` call. Rendering first with the transient
        cleared and appending afterwards drew the whole transcript twice per
        command (once empty, once with the output), which flickered.
        """
        self._transient_command_output = content
        self._transient_scroll_pending = True
        job = self.jobs.get(self.active_job_id or "")
        log = self.query_one("#log-output", ConversationLog)
        if job is not None:
            # Rebuild from the transcript so repeated commands replace their
            # previous output without hiding older conversation messages.
            self._render_job(job)
            return
        # ``end_batch`` replaces the whole buffer, so no explicit clear is
        # needed; this keeps the command to a single non-empty load_text.
        log.begin_batch()
        self._render_system_message(content, scroll_to_bottom=False)
        log.end_batch()
        self._rendered_transient_plain = (
            content.plain if isinstance(content, Text) else str(content)
        )
        self._transient_scroll_pending = False
        log.call_after_refresh(self._scroll_log_to_bottom, log)

    def _render_system_message(
        self, content: Text, *, scroll_to_bottom: bool = False
    ) -> None:
        """Write one system-role message without changing stored conversation state."""
        log = self.query_one("#log-output", ConversationLog)
        self._write_log_message(log, content, scroll_end=scroll_to_bottom)
        if scroll_to_bottom:
            log.call_after_refresh(self._scroll_log_to_bottom, log)
