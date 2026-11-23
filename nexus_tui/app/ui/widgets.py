"""Module documentation."""

from __future__ import annotations

from typing import ClassVar

from rich.markup import escape
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.strip import Strip
from textual.widgets import Button, Input, Label, ListItem, ListView, TextArea

from ..shared import (
    ERROR_COLOR,
    HIGHLIGHT,
    INPUT_BACKGROUND_COLOR,
    TEXT_COLOR,
    format_model_display_name,
    highlight,
)

class JobItem(ListItem):
    """List view item that stores a job identifier."""

    def __init__(self, job_id: str, text: str) -> None:
        """Init function."""
        super().__init__(Label(text))
        self.job_id = job_id

class SlashCommandItem(ListItem):
    """List item for slash command overlay options."""

    def __init__(self, command: str, description: str, selected: bool = False) -> None:
        """Init function."""
        marker = "\u276f " if selected else "  "
        super().__init__(Label(f"{marker}[bold]{command}[/bold] \u2014 {description}"))
        self.command = command

class CopyMessageItem(ListItem):
    """Selectable message row that retains the full text for copying."""

    def __init__(self, role: str, content: str, index: int) -> None:
        """Init function."""
        preview = " ".join(content.split())
        if len(preview) > 72:
            preview = preview[:69] + "..."
        super().__init__(Label(f"{index}. {role.upper()}  {preview}", markup=False))
        self.message_text = content

class ModelItem(ListItem):
    """List item for selectable model options, styled like slash suggestions."""

    def __init__(
        self, model_id: str, label: str, selected: bool = False, available: bool = False
    ) -> None:
        """Init function."""
        marker = "\u276f " if selected else "  "
        suffix = " (selected)" if selected else ""
        clean_label = format_model_display_name(label) or label
        self.label_text = f"{marker}{clean_label}{suffix}"
        row = Text()
        row.append("\u25cf ", style=HIGHLIGHT if available else ERROR_COLOR)
        row.append(self.label_text)
        super().__init__(Label(row))
        self.model_id = model_id
        self.available = available

    def set_available(self, available: bool) -> None:
        """Update the availability dot without replacing the selectable row."""
        if self.available == available:
            return
        self.available = available
        row = Text()
        row.append("\u25cf ", style=HIGHLIGHT if available else ERROR_COLOR)
        row.append(self.label_text)
        self.query_one(Label).update(row)

class QuestionItem(ListItem):
    """Selectable answer option for a pending agent question."""

    def __init__(
        self,
        value: str,
        recommended: bool = False,
        other: bool = False,
        cancel: bool = False,
    ) -> None:
        """Init function."""
        label = escape(value)
        if recommended:
            label += f" [bold {highlight}](Recommended)[/]"
        super().__init__(Label(label))
        self.value = value
        self.other = other
        self.cancel = cancel

class SelectablePanel(Vertical):
    """Reusable compact panel with a heading and selectable list."""

    def __init__(
        self,
        title: str,
        *,
        id: str,
        heading_id: str,
        list_id: str,
    ) -> None:
        """Init function."""
        super().__init__(id=id)
        self.title = title
        self.heading_id = heading_id
        self.list_id = list_id

    def compose(self) -> ComposeResult:
        """Compose function."""
        yield Label(self.title, id=self.heading_id)
        yield ListView(id=self.list_id)

class QuestionPanel(Vertical):
    """Panel for a pending question and its keyboard hint."""

    def compose(self) -> ComposeResult:
        """Compose function."""
        yield Label("", id="question-heading")
        yield Label(
            f"[bold {highlight}]Esc[/] [{TEXT_COLOR}]Cancel[/]",
            id="question-cancel-hint",
        )
        yield ListView(id="question-list")

class ConfirmationPanel(Vertical):
    """Reusable inline panel for confirming or cancelling an action."""

    BINDINGS: ClassVar[list] = [
        Binding("enter", "confirm", "Confirm", priority=True),
        Binding("escape", "cancel", "Cancel", priority=True),
        Binding("left", "focus_previous_button", show=False, priority=True),
        Binding("up", "focus_previous_button", show=False, priority=True),
        Binding("right", "focus_next_button", show=False, priority=True),
        Binding("down", "focus_next_button", show=False, priority=True),
    ]

    class Confirmed(Message):
        """Confirmed class."""

    class Cancelled(Message):
        """Cancelled class."""

    def compose(self) -> ComposeResult:
        """Compose function."""
        yield Label("", id="confirmation-message", markup=False)
        with Horizontal(id="confirmation-actions"):
            yield Button("OK", id="confirmation-ok")
            yield Button("Cancel", id="confirmation-cancel")

    def configure(
        self,
        message: str,
        *,
        ok_label: str = "OK",
        cancel_label: str = "Cancel",
        ok_variant: str = "primary",
    ) -> None:
        """Configure function."""
        self.query_one("#confirmation-message", Label).update(message)
        ok_button = self.query_one("#confirmation-ok", Button)
        ok_button.label = ok_label
        ok_button.variant = ok_variant
        self.query_one("#confirmation-cancel", Button).label = cancel_label

    def show(
        self,
        message: str,
        *,
        ok_label: str = "OK",
        cancel_label: str = "Cancel",
        ok_variant: str = "primary",
    ) -> None:
        """Show function."""
        self.configure(
            message,
            ok_label=ok_label,
            cancel_label=cancel_label,
            ok_variant=ok_variant,
        )
        self.styles.display = "block"
        self.query_one("#confirmation-ok", Button).focus()

    def hide(self) -> None:
        """Hide function."""
        self.styles.display = "none"

    @on(Button.Pressed)
    def on_button_pressed(self, event: Button.Pressed) -> None:
        """On button pressed function."""
        event.stop()
        if event.button.id == "confirmation-ok":
            self.post_message(self.Confirmed())
        elif event.button.id == "confirmation-cancel":
            self.post_message(self.Cancelled())

    def action_confirm(self) -> None:
        """Activate the currently focused button rather than always confirming."""
        cancel_button = self.query_one("#confirmation-cancel", Button)
        if cancel_button.has_focus:
            self.post_message(self.Cancelled())
        else:
            self.post_message(self.Confirmed())

    def action_cancel(self) -> None:
        """Action cancel function."""
        self.post_message(self.Cancelled())

    def action_focus_previous_button(self) -> None:
        """Action focus previous button function."""
        self._focus_confirmation_button(-1)

    def action_focus_next_button(self) -> None:
        """Action focus next button function."""
        self._focus_confirmation_button(1)

    def _focus_confirmation_button(self, offset: int) -> None:
        """Focus confirmation button function."""
        buttons = list(self.query("#confirmation-actions Button"))
        if not buttons:
            return
        current_index = next(
            (index for index, button in enumerate(buttons) if button.has_focus),
            0,
        )
        buttons[(current_index + offset) % len(buttons)].focus()

class InlineTextInputPanel(Vertical):
    """Reusable inline single-line text entry panel."""

    BINDINGS: ClassVar[list] = [Binding("escape", "cancel", "Cancel", priority=True)]

    class Submitted(Message):
        """Submitted class."""

        def __init__(self, value: str) -> None:
            """Init function."""
            super().__init__()
            self.value = value

    class Cancelled(Message):
        """Cancelled class."""

    def compose(self) -> ComposeResult:
        """Compose function."""
        yield Label("", id="inline-input-heading")
        yield Input(id="inline-input")
        yield Label(
            f"[bold {highlight}]Enter[/] Submit · [bold {highlight}]Esc[/] Cancel",
            id="inline-input-hints",
        )

    def configure(self, title: str, placeholder: str, value: str = "") -> None:
        """Configure function."""
        self.query_one("#inline-input-heading", Label).update(title)
        input_widget = self.query_one("#inline-input", Input)
        input_widget.placeholder = placeholder
        input_widget.value = value

    @on(Input.Submitted)
    def on_input_submitted(self, event: Input.Submitted) -> None:
        """On input submitted function."""
        event.stop()
        self.post_message(self.Submitted(event.value))

    def action_cancel(self) -> None:
        """Action cancel function."""
        self.post_message(self.Cancelled())

class PromptTextArea(TextArea):
    """Multiline prompt editor with an explicit submit key."""

    BINDINGS: ClassVar[list] = [
        Binding("enter", "submit_prompt", "Submit", priority=True),
    ]

    def render_line(self, y: int) -> Strip:
        """Render the insertion cursor as a thin beam instead of a block."""
        strip = super().render_line(y)
        if not self.has_focus or not getattr(self, "_draw_cursor", True):
            return strip

        cursor = self.cursor_screen_offset
        content = self.content_region
        cursor_x = cursor.x - content.x
        cursor_y = cursor.y - content.y
        if cursor_y != y or not 0 <= cursor_x <= strip.cell_length:
            return strip

        beam = Strip(
            [Segment("\u258f", Style(color=highlight, bgcolor=INPUT_BACKGROUND_COLOR))],
            cell_length=1,
        )
        if cursor_x == strip.cell_length:
            return Strip.join((strip, beam))
        return Strip.join(
            (strip.crop(0, cursor_x), beam, strip.crop(cursor_x + 1, strip.cell_length))
        )

    def action_submit_prompt(self) -> None:
        """Submit the current prompt text."""
        app = self.app
        if hasattr(app, "submit_prompt_text"):
            app.submit_prompt_text(self.text)
