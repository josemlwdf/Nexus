"""Module documentation."""

from __future__ import annotations

from typing import Any, ClassVar

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, ListItem, ListView

from ..shared import (
    ConversationEntry,
    filter_conversation_entries,
    format_model_display_name,
)
from .widgets import SafeListView

class ConversationItem(ListItem):
    """List item for conversation-browser entries."""

    def __init__(self, entry: ConversationEntry, selected: bool = False) -> None:
        """Init function."""
        prompt = entry.prompt.strip() if entry.prompt else "(no prompt)"
        prompt_preview = prompt if len(prompt) <= 40 else f"{prompt[:37]}..."
        timestamp = entry.updated_at or "unknown time"
        _display_tokens = entry.input_tokens if entry.input_tokens is not None else entry.total_tokens
        usage = (
            "tokens unavailable"
            if _display_tokens is None
            else (
                f"tokens {'~' if entry.usage_estimated else ''}{_display_tokens:,}"
            )
        )
        marker = "[x]" if selected else "[ ]"
        label = (
            f"{marker} {entry.job_id[:8]} · {entry.status} · {timestamp} · {usage}\n"
            f"{prompt_preview}"
        )
        # Rich markup treats square brackets as tags, so render the selection
        # marker as plain text (otherwise [ ] / [x] may not appear literally).
        super().__init__(Label(label, markup=False))
        self.job_id = entry.job_id

class ModelSwitchRetryScreen(ModalScreen[bool]):
    """Confirmation modal asking whether to retry the last failed prompt."""

    BINDINGS: ClassVar[list] = [
        ("enter", "retry", "Retry"),
        ("escape", "cancel", "Cancel"),
    ]

    def __init__(self, model: str) -> None:
        """Initialize modal with the selected model name."""
        super().__init__()
        self.model = format_model_display_name(model) or model

    def compose(self) -> ComposeResult:
        """Render retry confirmation actions."""
        with Vertical(id="model-switch-confirmation"):
            yield Label(f"Model switched to {self.model}.")
            yield Label("Retry last failed prompt?")
            with Horizontal():
                yield Button("Retry now", id="retry-last-prompt", variant="primary")
                yield Button("Not now", id="skip-retry")

    @on(Button.Pressed)
    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Dismiss modal with retry decision."""
        if event.button.id == "retry-last-prompt":
            self.dismiss(True)
            return
        self.dismiss(False)

    def action_retry(self) -> None:
        """Dismiss modal and retry the last prompt."""
        self.dismiss(True)

    def action_cancel(self) -> None:
        """Dismiss modal without retrying."""
        self.dismiss(False)

class ConversationBrowserScreen(ModalScreen[dict[str, Any] | None]):
    """Conversation browser over locally known jobs."""

    BINDINGS: ClassVar[list] = [
        ("enter", "select", "Select"),
        ("tab", "switch_tab", "Switch tab"),
        ("space", "toggle_selected", "Mark"),
        ("f4", "toggle_selected", "Mark"),
        ("d", "delete", "Delete selected"),
        ("y", "confirm_delete", "Confirm delete"),
        ("n", "decline_delete", "Cancel delete"),
        ("escape", "cancel", "Back"),
    ]

    def __init__(self, entries: list[ConversationEntry]) -> None:
        """Init function."""
        super().__init__()
        self.entries = entries
        self.active_tab = "CLI"
        self.search_query = ""
        self.pending_delete_ids: list[str] | None = None
        self._selected_job_ids: set[str] = set()

    def compose(self) -> ComposeResult:
        """Render conversation browser widgets."""
        with Vertical(id="conversation-browser"):
            yield Label("Conversations", id="conversation-title")
            with Horizontal(id="conversation-tabs"):
                yield Button("CLI", id="tab-cli", classes="tab-button")
                yield Button("Other", id="tab-other", classes="tab-button")
            yield Input(
                placeholder="Type to search conversations...",
                id="conversation-search",
            )
            yield SafeListView(id="conversation-list")
            yield Label("", id="conversation-delete-hint")
            yield Label(
                "↑/↓ Navigate · Enter Open · Space Mark · d Delete marked · y/n Confirm · Esc Back",
                id="conversation-footer",
            )

    def on_mount(self) -> None:
        """Initialize tab state and list."""
        self._refresh_tabs()
        self._refresh_list()
        # The search input appears before the list in the widget tree and would
        # otherwise receive arrow/space keys intended for conversation rows.
        self.query_one("#conversation-list", ListView).focus()

    @on(Button.Pressed)
    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle tab button presses."""
        if event.button.id == "tab-cli":
            self.active_tab = "CLI"
        elif event.button.id == "tab-other":
            self.active_tab = "Other"
        else:
            return
        self.pending_delete_ids = None
        self._refresh_tabs()
        self._refresh_list()

    @on(Input.Changed)
    def on_search_changed(self, event: Input.Changed) -> None:
        """Update filter query and rerender list."""
        if event.input.id != "conversation-search":
            return
        self.search_query = event.value.strip()
        self.pending_delete_ids = None
        self._refresh_list()

    @on(ListView.Selected)
    def on_list_selected(self, event: ListView.Selected) -> None:
        """Select highlighted conversation."""
        if isinstance(event.item, ConversationItem):
            self.dismiss({"action": "open", "job_id": event.item.job_id})

    def action_select(self) -> None:
        """Select the currently highlighted conversation entry."""
        list_view = self.query_one("#conversation-list", ListView)
        if not list_view.children:
            return
        index = list_view.index or 0
        if index < 0 or index >= len(list_view.children):
            return
        item = list_view.children[index]
        if isinstance(item, ConversationItem):
            self.dismiss({"action": "open", "job_id": item.job_id})

    def action_switch_tab(self) -> None:
        """Toggle between CLI and Other tabs."""
        self.active_tab = "Other" if self.active_tab == "CLI" else "CLI"
        self.pending_delete_ids = None
        self._refresh_tabs()
        self._refresh_list()

    def action_delete(self) -> None:
        """Request confirmation before deleting marked conversations."""
        if not self.selected_job_ids:
            self._mark_current()
        if not self.selected_job_ids:
            return
        self.pending_delete_ids = sorted(self.selected_job_ids)
        self.query_one("#conversation-delete-hint", Label).update(
            f"Delete {len(self.pending_delete_ids)} selected session(s)? (y/n)"
        )

    @property
    def selected_job_ids(self) -> set[str]:
        """Selected job ids function."""
        return getattr(self, "_selected_job_ids", set())

    def action_toggle_selected(self) -> None:
        """Mark or unmark the highlighted conversation for deletion."""
        self._mark_current()

    def _mark_current(self) -> None:
        """Mark current function."""
        list_view = self.query_one("#conversation-list", ListView)
        if not list_view.children:
            return
        index = list_view.index or 0
        if index < 0 or index >= len(list_view.children):
            return
        item = list_view.children[index]
        if not isinstance(item, ConversationItem):
            return
        selected = set(self.selected_job_ids)
        if item.job_id in selected:
            selected.remove(item.job_id)
        else:
            selected.add(item.job_id)
        self._selected_job_ids = selected
        self._refresh_list()

    def action_confirm_delete(self) -> None:
        """Confirm local deletion after delete prompt."""
        if self.pending_delete_ids is None:
            return
        self.dismiss({"action": "delete", "job_ids": self.pending_delete_ids})

    def action_decline_delete(self) -> None:
        """Cancel a pending local delete confirmation."""
        if self.pending_delete_ids is None:
            return
        self.pending_delete_ids = None
        hint = self.query_one("#conversation-delete-hint", Label)
        hint.update("")

    def action_cancel(self) -> None:
        """Close browser or clear pending local delete confirmation."""
        if self.pending_delete_ids is not None:
            self.action_decline_delete()
            return
        self.dismiss(None)

    def _refresh_tabs(self) -> None:
        """Update visual state of tab buttons."""
        tab_cli = self.query_one("#tab-cli", Button)
        tab_other = self.query_one("#tab-other", Button)
        tab_cli.set_class(self.active_tab == "CLI", "tab-active")
        tab_other.set_class(self.active_tab == "Other", "tab-active")

    def _refresh_list(self) -> None:
        """Render filtered conversation list."""
        entries = filter_conversation_entries(
            self.entries,
            tab=self.active_tab,
            query=self.search_query,
        )
        list_view = self.query_one("#conversation-list", ListView)
        highlighted_job_id: None = None
        if list_view.index is not None and 0 <= list_view.index < len(
            list_view.children
        ):
            current = list_view.children[list_view.index]
            if isinstance(current, ConversationItem):
                highlighted_job_id = current.job_id
        with self.app.batch_update():
            list_view.clear()
            highlighted_index: int = 0
            for index, entry in enumerate(entries):
                if entry.job_id == highlighted_job_id:
                    highlighted_index = index
                list_view.append(
                    ConversationItem(entry, entry.job_id in self.selected_job_ids)
                )
            if entries:
                list_view.index = min(highlighted_index, len(entries) - 1)
            else:
                list_view.index = None
        hint = self.query_one("#conversation-delete-hint", Label)
        if self.pending_delete_ids is None:
            hint.update("")
