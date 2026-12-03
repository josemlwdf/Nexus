"""Layout and rendering base class for Nexus TUI."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from rich.markup import escape
from rich.text import Text
from textual.app import App, ComposeResult, SystemCommand
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Label, ListView

from agent_backend.app.agent.tool_messages import format_tool_usage_system_message

from ...goal_progress import goal_progress_lines
from ..shared import (
    ERROR_COLOR,
    GOLD_COLOR,
    MUTED_COLOR,
    STATUS_COLOR,
    TEXT_COLOR,
    JobState,
    format_model_display_name,
    highlight,
)
from .markdown import render_markdown_to_text
from .widgets import (
    ConfirmationPanel,
    ConversationLog,
    InlineTextInputPanel,
    JobItem,
    PromptTextArea,
    QuestionPanel,
    SafeListView,
    SelectablePanel,
    SlashCommandItem,
    WorkingDirHeaderItem,
)

class NexusPresentation(App):
    """Layout and rendering layer for Nexus TUI."""

    TITLE = "Nexus Agent Control"
    SUB_TITLE = ""
    ENABLE_COMMAND_PALETTE = True
    CSS_PATH = str(Path(__file__).parent / "nexus.tcss")

    def get_system_commands(self, screen: Screen) -> Iterable[SystemCommand]:
        """Return system commands excluding theme switching."""
        for command in super().get_system_commands(screen):
            if command.title.lower() != "theme":
                yield command

    def action_change_theme(self) -> None:
        """Disabled: only configured colors are used."""

    def _write_log_message(
        self,
        log: ConversationLog,
        message: Text | str,
        *,
        scroll_end: bool = False,
    ) -> None:
        """Write a styled message to the conversation log.

        Colors are carried by the Text spans; strings are written literally.
        """
        if isinstance(message, Text):
            log.write(message, scroll_end=scroll_end)
        else:
            log.write(Text(str(message)), scroll_end=scroll_end)

    def compose(self) -> ComposeResult:
        """Compose TUI layout."""
        with Horizontal(id="topbar"):
            yield Label("NEXUS", id="brand-name")
            yield Label("AGENT CONTROL", id="brand-subtitle")
            yield Label("Connecting", id="connection-status")
        with Horizontal(id="workspace"):
            with Vertical(id="sidebar"):
                yield Label("SESSIONS 00", id="jobs-heading")
                yield SafeListView(id="job-list")
            with Vertical(id="main-pane"):
                yield Label("", id="cli-header")
                yield Label("─" * 72, id="cli-divider")
                yield InlineTextInputPanel(id="inline-text-input")
                yield ConfirmationPanel(id="confirmation-panel")
                yield SelectablePanel(
                    "Slash commands",
                    id="slash-overlay",
                    heading_id="command-menu-heading",
                    list_id="slash-command-list",
                )
                yield SelectablePanel(
                    "Select an available model",
                    id="model-picker",
                    heading_id="model-picker-heading",
                    list_id="model-list",
                )
                yield SelectablePanel(
                    "Copy a message",
                    id="copy-message-panel",
                    heading_id="copy-message-heading",
                    list_id="copy-message-list",
                )
                yield Label(
                    "↑/↓ Select · Enter Copy · Esc Back",
                    id="copy-message-hints",
                )
                yield QuestionPanel(id="question-panel")
                yield ConversationLog(id="log-output")
                yield Label("", id="generating-status")
                with Vertical(id="prompt-box"):
                    with Horizontal(id="prompt-header"):
                        yield Label("PROMPT", id="prompt-heading")
                        yield Label("", id="answer-model")
                        yield Label("NORMAL MODE", id="prompt-mode")
                    with Horizontal(id="prompt-input-region"):
                        yield PromptTextArea("", id="command-input")
                    yield Label(
                        Text.assemble(
                            ("Enter", f"bold {highlight}"),
                            (" Submit · ↑/↓ Prompt history · ", None),
                            ("Ctrl+Del", f"bold {highlight}"),
                            (" Delete selected session", None),
                        ),
                        id="prompt-hints",
                    )
                    with Horizontal(id="prompt-footer"):
                        yield Label("Type / to browse commands", id="command-hints")
                        yield Label("", id="context-indicator")
                        yield Label("", id="session-token-indicator")
                yield Label("", id="status-hints")

    def _render_job_list(self) -> None:
        """Render sidebar list of known jobs, grouped by working directory."""
        list_view = self.query_one("#job-list", ListView)
        self.query_one("#jobs-heading", Label).update(
            f"SESSIONS {len(self.job_order):02d}"
        )

        # Group jobs by working directory, preserving job_order within each group.
        groups: dict[str, list[str]] = {}
        for job_id in self.job_order:
            job = self.jobs.get(job_id)
            if not job:
                continue
            key = job.working_directory or "(no project)"
            groups.setdefault(key, []).append(job_id)

        # Order groups: active-job group first, then by most-recent job position.
        active_key: str | None = None
        if self.active_job_id:
            active_job = self.jobs.get(self.active_job_id)
            if active_job:
                active_key = active_job.working_directory or "(no project)"

        def _group_sort_key(key: str) -> tuple[int, int]:
            if key == active_key:
                return (0, 0)
            first_id = groups[key][0] if groups[key] else ""
            pos = self.job_order.index(first_id) if first_id in self.job_order else 999
            return (1, pos)

        ordered_keys = sorted(groups.keys(), key=_group_sort_key)

        # Build the desired flat row sequence: group headers interleaved with
        # job items, each identified by a stable key so we can diff against the
        # existing DOM children instead of clear+rebuilding (which flickers).
        def _header_key(key: str) -> str:
            return f"dir:{key}"

        def _header_title(key: str) -> str:
            from pathlib import Path as _Path
            parts = _Path(key).parts
            if len(parts) >= 2:
                short = "/".join(parts[-2:])
            elif parts:
                short = parts[-1]
            else:
                short = key
            return short

        desired: list[tuple[str, str, str | None]] = []
        for key in ordered_keys:
            desired.append((_header_key(key), _header_title(key), None))
            for job_id in groups[key]:
                job = self.jobs.get(job_id)
                if not job:
                    continue
                marker, color, status = {
                    "queued": ("◌", STATUS_COLOR, "Queued"),
                    "running": ("●", STATUS_COLOR, "Running"),
                    "awaiting_input": ("!", STATUS_COLOR, "Waiting for input"),
                    "completed": ("✓", highlight, "Completed"),
                    "failed": ("×", ERROR_COLOR, "Failed"),
                    "cancelled": ("■", MUTED_COLOR, "Stopped"),
                }.get(job.status, ("·", MUTED_COLOR, job.status.title()))
                summary = (
                    "Active session"
                    if job.status in {"running", "awaiting_input"}
                    else ""
                )
                label = (
                    f"{marker}  {escape(job.id[:8])}\n"
                    f"[{color}]● {escape(status)}[/]\n"
                    f"[dim]{summary}[/dim]"
                )
                desired.append((f"job:{job_id}", label, job_id))

        # Diff against existing DOM children to avoid a full clear+rebuild
        # flicker. Remove stale rows, reuse/relabel rows whose key still
        # exists, and splice new rows in at widget-anchored positions.
        # Widget.remove() prunes asynchronously, so rows pending removal are
        # filtered via their _pruning flag rather than assumed absent.
        def _row_key(child: Widget) -> str | None:
            if isinstance(child, JobItem):
                return f"job:{child.job_id}"
            if isinstance(child, WorkingDirHeaderItem):
                return _header_key(getattr(child, "working_dir", None) or "")
            return None

        desired_keys = {row_key for row_key, *_ in desired}
        for child in list(list_view.children):
            key = _row_key(child)
            if key is None or key not in desired_keys:
                child.remove()

        existing_map: dict[str, Widget] = {
            key: child
            for child in list_view.children
            if not child._pruning and (key := _row_key(child)) in desired_keys
        }

        # For each position, the next already-present row at a later position;
        # used as the mount anchor for new rows with no in-place predecessor.
        anchor_after: list[Widget | None] = [None] * (len(desired) + 1)
        for position in range(len(desired) - 1, -1, -1):
            found = existing_map.get(desired[position][0])
            anchor_after[position] = (
                found if found is not None else anchor_after[position + 1]
            )

        previous: Widget | None = None
        resolved: dict[str, Widget] = {}
        for position, (row_key, label, job_id) in enumerate(desired):
            existing = existing_map.get(row_key)
            if existing is not None:
                if isinstance(existing, JobItem) and job_id is not None:
                    # Label.update schedules a layout pass; only rewrite when
                    # the rendered markup actually changed (this runs every tick).
                    if getattr(existing, "_label_markup", None) != label:
                        existing._label_markup = label
                        existing._label.update(label)
                    if job_id == self.active_job_id:
                        existing.add_class("job-active")
                    else:
                        existing.remove_class("job-active")
                resolved[row_key] = existing
                previous = existing
            else:
                if row_key.startswith("dir:"):
                    # Store the full working dir so row keys stay stable.
                    item: Widget = WorkingDirHeaderItem(row_key[4:])
                else:
                    item = JobItem(job_id or "", label)
                    item._label_markup = label
                    if job_id == self.active_job_id:
                        item.add_class("job-active")
                if previous is not None:
                    list_view.mount(item, after=previous)
                elif (anchor := anchor_after[position + 1]) is not None:
                    list_view.mount(item, before=anchor)
                else:
                    list_view.append(item)
                resolved[row_key] = item
                previous = item

        # Reorder rows whose group position changed (e.g. the active job's
        # directory moved to the top) without recreating them.
        current: list[Widget] = [
            child for child in list_view.children if not child._pruning
        ]
        for position, (row_key, *_rest) in enumerate(desired):
            row = resolved[row_key]
            if position >= len(current):
                break
            if current[position] is row:
                continue
            list_view.move_child(row, before=current[position])
            if row in current:
                current.remove(row)
            current.insert(position, row)

        # Ensure the active job row is selected without scrolling the pane.
        active_flat_index: int | None = None
        for index, child in enumerate(list_view.children):
            if isinstance(child, JobItem) and child.job_id == self.active_job_id:
                active_flat_index = index
                break
        if active_flat_index is not None and list_view.index != active_flat_index:
            list_view.index = active_flat_index

    def _display_role(self, role: str) -> str:
        """Map backend message roles to display names."""
        if role == "user":
            return "think"
        if role == "assistant":
            return "nexus"
        return role

    def _render_job(self, job: JobState) -> None:
        """Render selected job details in log panel."""
        self.pending_mode = job.mode
        self._refresh_mode_label()
        if getattr(self, "_log_view_mode", "conversation") != "conversation":
            return
        log = self.query_one("#log-output", ConversationLog)
        title = self.query_one("#cli-header", Label)
        goal = job.goal if isinstance(job.goal, dict) else {}
        progress_lines = goal_progress_lines(goal)
        header_text = "\n".join(escape(line) for line in progress_lines)
        if header_text != getattr(self, "_rendered_cli_header", None):
            self._rendered_cli_header = header_text
            title.update(header_text)
            title.styles.display = "block" if progress_lines else "none"
        # This label represents the configured model for the next prompt. It
        # must not be reset to the model recorded on an older assistant reply.
        model_name = format_model_display_name(self._selected_model_name)
        if model_name != getattr(self, "_rendered_model_label", None):
            self._rendered_model_label = model_name
            model_label = self.query_one("#answer-model", Label)
            if model_name:
                model_label.update(
                    Text.assemble(("model: ", MUTED_COLOR), (model_name, highlight))
                )
            else:
                model_label.update(Text("model: —", style=MUTED_COLOR))
        previous_scroll_y = log.scroll_y
        is_new_displayed_job = job.id != self._displayed_job_id
        scroll_messages: list = [
            (role, str(item.get("content") or ""))
            for item in job.history
            if (role := str(item.get("role", "unknown"))) in {"user", "assistant"}
            and item.get("content")
            and not item.get("is_question_answer")
        ]
        previous_scroll_messages = (
            getattr(self, "_rendered_scroll_messages", [])
            if not is_new_displayed_job
            else []
        )
        has_new_message = not is_new_displayed_job and any(
            index >= len(previous_scroll_messages)
            or previous_scroll_messages[index] != message
            for index, message in enumerate(scroll_messages)
        )

        visible_messages: list = [
            (
                role,
                str(item.get("content") or ""),
                str(item.get("reasoning_content") or "") if role == "assistant" else "",
                json.dumps(item.get("tool_calls") or [], sort_keys=True)
                if role == "assistant"
                else "",
            )
            for item in job.history
            if (role := str(item.get("role", "unknown"))) in {"user", "assistant"}
            and not item.get("is_question_answer")
            and (
                item.get("content")
                or (
                    role == "assistant"
                    and (item.get("reasoning_content") or item.get("tool_calls"))
                )
            )
        ]
        previous_visible_messages = (
            getattr(self, "_rendered_visible_messages", [])
            if not is_new_displayed_job
            else []
        )
        has_new_visible_message = not is_new_displayed_job and any(
            index >= len(previous_visible_messages)
            or previous_visible_messages[index] != message
            for index, message in enumerate(visible_messages)
        )
        if has_new_visible_message:
            self._transient_command_output = None
        transient_output = getattr(self, "_transient_command_output", None)
        transient_plain = (
            transient_output.plain if isinstance(transient_output, Text) else None
        )
        transient_changed = transient_plain != getattr(
            self, "_rendered_transient_plain", None
        )
        _log_max_scroll = max(0, log.virtual_size.height - log.size.height)
        _user_at_bottom = _log_max_scroll <= 2 or previous_scroll_y >= _log_max_scroll - 2
        should_scroll_to_bottom = (
            is_new_displayed_job
            or (has_new_message and _user_at_bottom)
            or self._pending_prompt_scroll
            or getattr(self, "_transient_scroll_pending", False)
        )
        self._pending_prompt_scroll = False
        self._transient_scroll_pending = False

        # Update the generating indicator (separate label; never requires a log rebuild).
        generating_label = self._safe_query_one("#generating-status", Label)
        if generating_label is not None:
            if job.status in {"queued", "running"}:
                dots = "." * (self._generating_frame + 1)
                generating_state = (f"Generating{dots}", "block")
            else:
                generating_state = ("", "none")
            if generating_state != getattr(self, "_rendered_generating", None):
                self._rendered_generating = generating_state
                generating_label.update(generating_state[0])
                generating_label.styles.display = generating_state[1]

        # Skip full log rebuild when nothing visible changed (e.g. during animation ticks
        # on a running job with no new content, or when viewing a completed session).
        previous_job_error = getattr(self, "_rendered_job_error", None)
        skip_rebuild = (
            not is_new_displayed_job
            and not has_new_visible_message
            and not transient_changed
            and not should_scroll_to_bottom
            and job.error == previous_job_error
        )
        if skip_rebuild:
            self._rendered_transient_plain = transient_plain
            self._render_question_panel(job)
            self._displayed_job_id = job.id
            self._rendered_scroll_messages = scroll_messages
            self._rendered_visible_messages = visible_messages
            self._rendered_job_error = job.error
            self._update_status_hints()
            self._update_context_indicator(job)
            return

        # No prior ``clear()``: it would ``load_text("")`` an empty frame before
        # the batch lands. ``end_batch`` replaces the whole buffer in one shot.
        log.begin_batch()
        history = job.history

        tool_calls: dict[str, dict[str, Any]] = {}
        tool_events: dict[str, dict[str, Any]] = {}
        for entry in history:
            if (
                entry.get("role") == "system"
                and entry.get("system_type") == "tool_usage"
            ):
                for event in entry.get("events") or []:
                    if isinstance(event, dict) and event.get("tool_call_id"):
                        tool_events[str(event["tool_call_id"])] = event
            if isinstance(entry, dict) and entry.get("role") == "assistant":
                for call in entry.get("tool_calls") or []:
                    if isinstance(call, dict) and call.get("id"):
                        tool_calls[str(call["id"])] = call

        tool_group: list[Text] = []

        def flush_tool_group() -> None:
            """Flush tool group function."""
            if not tool_group:
                return
            grouped = Text()
            for index, line in enumerate(tool_group):
                if index:
                    grouped.append("\n")
                grouped.append_text(line)
            self._write_log_message(log, grouped, scroll_end=False)
            tool_group.clear()

        for item in history:
            role = str(item.get("role", "unknown"))
            content = item.get("content") or ""

            if item.get("is_question_answer"):
                continue

            # A question request has no visible assistant text and its tool
            # response is intentionally hidden. Render the prompt itself so
            # the transcript still explains why it is waiting for the user.
            if role == "assistant" and not content:
                for call in item.get("tool_calls") or []:
                    function = call.get("function") or {}
                    if function.get("name") != "ask_question":
                        continue
                    raw_arguments = function.get("arguments") or {}
                    try:
                        question_args = (
                            json.loads(raw_arguments)
                            if isinstance(raw_arguments, str)
                            else raw_arguments
                        )
                    except (TypeError, ValueError):
                        question_args: dict = {}
                    question_text = (
                        question_args.get("question")
                        if isinstance(question_args, dict)
                        else None
                    )
                    if not isinstance(question_text, str) or not question_text:
                        continue
                    question_message = Text()
                    question_message.append("ask_question: ", style=f"{highlight} bold")
                    question_message.append(question_text, style=TEXT_COLOR)
                    self._write_log_message(log, question_message, scroll_end=False)
                continue

            if role == "tool":
                call_id = str(item.get("tool_call_id") or "")
                raw_result = str(content)
                failed: bool = False
                result_data: Any = {}
                try:
                    result_data = json.loads(raw_result)
                    failed = isinstance(result_data, dict) and (
                        result_data.get("isError") is True
                        or result_data.get("is_error") is True
                        or bool(result_data.get("error_code"))
                        or bool(result_data.get("error"))
                        or str(result_data.get("status", "")).lower()
                        in {"error", "failed", "timeout", "timed_out"}
                        or (
                            result_data.get("exit_code") is not None
                            and result_data.get("exit_code") != 0
                        )
                        or (
                            result_data.get("returncode") is not None
                            and result_data.get("returncode") != 0
                        )
                        or result_data.get("success") is False
                        or result_data.get("ok") is False
                    )
                except Exception:
                    failed = (
                        raw_result.strip()
                        .lower()
                        .startswith(
                            ("error:", "error ", "failed:", "exception:", "traceback")
                        )
                        or "timed out" in raw_result.lower()
                    )
                event = tool_events.get(call_id, {})
                if event.get("status") in {"ERROR", "SUCCESS"}:
                    failed = event["status"] == "ERROR"
                call = tool_calls.get(call_id, {})
                function = call.get("function") or {}
                function_name = str(event.get("name") or function.get("name") or "tool")
                raw_arguments = function.get("arguments") or {}
                try:
                    arguments = (
                        event.get("arguments")
                        if event
                        else (
                            json.loads(raw_arguments)
                            if isinstance(raw_arguments, str)
                            else raw_arguments
                        )
                    )
                except (TypeError, ValueError):
                    arguments: dict = {}
                message = Text()
                message.append("● ", style=ERROR_COLOR if failed else highlight)
                usage = format_tool_usage_system_message(
                    function_name,
                    arguments if isinstance(arguments, dict) else {},
                )
                if usage:
                    try:
                        message.append_text(Text.from_markup(usage))
                    except Exception:
                        message.append(usage, style=TEXT_COLOR)
                tool_group.append(message)
                continue

            # Tool events render with their matched result; legacy notices are ignored.
            if role == "system" and item.get("system_type") == "tool_usage":
                continue
            if role == "system" and str(content).startswith("Agent used "):
                continue

            if role in {"user", "assistant"} and (
                content or item.get("reasoning_content")
            ):
                flush_tool_group()

            reasoning = item.get("reasoning_content") if role == "assistant" else None
            if not content and not (isinstance(reasoning, str) and reasoning):
                continue
            message = Text()
            if role == "assistant":
                if content:
                    message.append("● ", style=TEXT_COLOR)
                    message.append_text(render_markdown_to_text(str(content)))
                elif isinstance(reasoning, str) and reasoning:
                    message.append_text(render_markdown_to_text(reasoning))
            elif role == "system":
                try:
                    message.append_text(Text.from_markup(str(content)))
                except Exception:
                    message.append(str(content), style=TEXT_COLOR)
            elif role == "user":
                message.append("> ", style=MUTED_COLOR)
                message.append(str(content), style=TEXT_COLOR)
            else:
                message.append(str(content), style=TEXT_COLOR)

            self._write_log_message(log, message, scroll_end=False)
        flush_tool_group()
        for system_message in getattr(self, "_system_messages", {}).get(job.id, []):
            try:
                self._render_system_message(
                    Text.from_markup(system_message), scroll_to_bottom=False
                )
            except Exception:
                self._render_system_message(
                    Text(system_message), scroll_to_bottom=False
                )
        transient_output = getattr(self, "_transient_command_output", None)
        if transient_output is not None:
            self._render_system_message(transient_output, scroll_to_bottom=False)
        if job.error:
            self._write_log_message(
                log,
                Text.assemble(
                    ("Error: ", f"bold {ERROR_COLOR}"),
                    (str(job.error), ERROR_COLOR),
                ),
                scroll_end=False,
            )
        log.end_batch()
        self._rendered_transient_plain = transient_plain
        self._render_question_panel(job)
        self._displayed_job_id = job.id
        self._rendered_scroll_messages = scroll_messages
        self._rendered_visible_messages = visible_messages
        self._rendered_job_error = job.error
        if should_scroll_to_bottom:
            log.call_after_refresh(self._scroll_log_to_bottom, log)
        else:
            log.call_after_refresh(self._restore_log_scroll, log, previous_scroll_y)
        self._update_status_hints()
        self._update_context_indicator(job)

    def _show_inline_text_input(
        self, title: str, placeholder: str, value: str = ""
    ) -> None:
        """Show the reusable inline input and focus its single-line editor."""
        panel = self.query_one("#inline-text-input", InlineTextInputPanel)
        panel.configure(title, placeholder, value)
        panel.styles.display = "block"
        panel.query_one("#inline-input").focus()

    def _hide_inline_text_input(self, *, restore_focus: bool) -> None:
        """Hide inline text entry and optionally return focus to the prompt."""
        self.query_one(
            "#inline-text-input", InlineTextInputPanel
        ).styles.display = "none"
        if restore_focus:
            self._focus_prompt()

    @staticmethod
    def _scroll_log_to_bottom(log: ConversationLog) -> None:
        """Scroll to the newest log content."""
        log.move_cursor_to_end()

    @staticmethod
    def _restore_log_scroll(log: ConversationLog, scroll_y: int) -> None:
        """Preserve the reader's position after rebuilding an unchanged transcript."""
        log.scroll_to(y=scroll_y, animate=False)

    @staticmethod
    def _job_status_color(status: str) -> str:
        """Map job state to its semantic accent color."""
        return {
            "queued": STATUS_COLOR,
            "running": STATUS_COLOR,
            "awaiting_input": STATUS_COLOR,
            "completed": highlight,
            "failed": ERROR_COLOR,
            "cancelled": MUTED_COLOR,
        }.get(status, MUTED_COLOR)

    @staticmethod
    def _estimate_request_tokens(
        history: list[dict],
        *,
        model: str | None = None,
    ) -> int:
        """Estimate how many tokens the current history occupies.

        Uses litellm.token_counter when available, otherwise falls back to
        a character-count heuristic (len(json) // 4).
        """
        if not history:
            return 0
        try:
            from litellm import token_counter as _tc

            if _tc is not None and model:
                return int(_tc(model=model, messages=history))
        except Exception:
            pass
        try:
            import json as _json

            return max(1, len(_json.dumps(history, ensure_ascii=False)) // 4)
        except Exception:
            return 0

    def _update_context_indicator(self, job: JobState | None = None) -> None:
        """Refresh the context-window usage label in the prompt box."""
        indicator = self._safe_query_one("#context-indicator")
        session_indicator = self._safe_query_one("#session-token-indicator")
        rendered_session_display = getattr(
            self, "_rendered_session_display", None
        )
        if session_indicator is not None:
            session_display = "none" if job is None else "block"
            if rendered_session_display != session_display:
                self._rendered_session_display = session_display
                session_indicator.styles.display = session_display
        if indicator is None:
            return
        if job is None:
            if getattr(self, "_rendered_context_text", None) != "":
                self._rendered_context_text = ""
                indicator.update("")
                indicator.styles.display = "none"
            return

        def _fmt_k(n: int) -> str:
            """Format a token count compactly: 1500 → '1.5k', 42000 → '42k'."""
            if n < 1000:
                return str(n)
            if n < 10_000:
                return f"{n / 1000:.1f}k"
            return f"{n // 1000}k"

        tokens = job.latest_request_tokens
        estimated_tokens = job.latest_request_estimated
        if tokens is None:
            if job.history:
                tokens = self._estimate_request_tokens(
                    job.history, model=getattr(self, "_selected_model_name", None)
                )
                estimated_tokens: bool = True
            else:
                tokens: int = 0
                estimated_tokens: bool = False
        limit: int | None = getattr(self, "_selected_model_context_window", None)

        if limit:
            pct = int(tokens / limit * 100)
            text = f"ctx {'~' if estimated_tokens else ''}{_fmt_k(tokens)}/{_fmt_k(limit)} {pct}%"
            if pct >= 95:
                color = ERROR_COLOR
            elif pct >= 80:
                color = GOLD_COLOR
            else:
                color = MUTED_COLOR
        else:
            text = f"ctx {'~' if estimated_tokens else ''}{_fmt_k(tokens)}"
            color = MUTED_COLOR

        markup = f"[{color}]{text}[/]"
        if markup != getattr(self, "_rendered_context_text", None):
            self._rendered_context_text = markup
            indicator.update(markup)
            indicator.styles.display = "block"
        self._update_session_token_label(session_indicator, job, color)

    def _update_session_token_label(
        self, indicator, job: JobState | None, color: str
    ) -> None:
        """Update session token label function."""
        if indicator is None or job is None:
            return

        def _fmt_total(n: int) -> str:
            """Fmt total function."""
            if n < 1000:
                return f"{n:,}"
            return f"{n / 1000:.1f}".rstrip("0").rstrip(".") + "k"

        display_tokens = job.input_tokens if job.input_tokens is not None else job.total_tokens
        if display_tokens is None:
            if job.history:
                total = self._estimate_request_tokens(
                    job.history, model=getattr(self, "_selected_model_name", None)
                )
                value = f"~{_fmt_total(total)}"
            else:
                value: str = "0"
        else:
            value = (
                f"{'~' if job.usage_estimated else ''}{_fmt_total(display_tokens)}"
            )
        markup = f"| [{color}]Total: {value} tokens[/]"
        if markup != getattr(self, "_rendered_session_text", None):
            self._rendered_session_text = markup
            indicator.update(markup)

    def _update_slash_overlay(self, input_text: str) -> None:
        """Filter and display command suggestions for slash-prefixed input."""
        self._filtered_slash_commands = self.command_registry.suggestions(input_text)
        if not self._filtered_slash_commands:
            self._hide_slash_overlay()
            return
        self._slash_selected_index = min(
            self._slash_selected_index, len(self._filtered_slash_commands) - 1
        )
        self._render_slash_overlay()
        self.query_one("#slash-overlay", SelectablePanel).styles.display = "block"

    def _hide_slash_overlay(self) -> None:
        """Hide and clear slash command suggestions."""
        try:
            self.query_one("#slash-overlay", SelectablePanel).styles.display = "none"
            self.query_one("#slash-command-list", ListView).clear()
        except Exception:
            return
        self._slash_selected_index = 0

    def _is_slash_overlay_visible(self) -> bool:
        """Return whether command suggestions are currently visible."""
        return (
            self.query_one("#slash-overlay", SelectablePanel).styles.display != "none"
        )

    def _render_slash_overlay(self) -> None:
        """Render the filtered slash command list."""
        list_view = self.query_one("#slash-command-list", ListView)
        list_view.clear()
        for index, (command, description) in enumerate(self._filtered_slash_commands):
            list_view.append(
                SlashCommandItem(
                    command,
                    description,
                    selected=index == self._slash_selected_index,
                )
            )
        list_view.index = self._slash_selected_index

    def _update_status_hints(self) -> None:
        """Refresh persistent action/status hints text."""
        connection = "connected" if self._is_connected is not False else "disconnected"
        active_status: str = "none"
        if self.active_job_id and (active := self.jobs.get(self.active_job_id)):
            active_status = f"{active.id[:8]}:{active.status}"
        hint = f"Esc back · {connection} · active {active_status}"
        if hint == getattr(self, "_rendered_status_hints", None):
            return
        try:
            self.query_one("#status-hints", Label).update(hint)
        except Exception:
            return
        self._rendered_status_hints = hint
