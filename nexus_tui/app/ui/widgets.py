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
from textual.events import Paste
from textual.message import Message
from textual.strip import Strip
from textual.widgets import Button, Input, Label, ListItem, ListView, TextArea

_LARGE_PASTE_THRESHOLD = 5

from ..shared import (
    ERROR_COLOR,
    HIGHLIGHT,
    INPUT_BACKGROUND_COLOR,
    MUTED_COLOR,
    TEXT_COLOR,
    format_model_display_name,
    highlight,
)

def styled(
    prefix: str | None,
    body: str,
    color: str,
    *,
    bold_prefix: bool = False,
    body_color: str | None = None,
) -> Text:
    """Build a colored Text for the conversation log (no Rich markup strings).

    ``color`` must be a palette hex string (see ``shared.py``). When ``prefix``
    is given it is rendered (bold when ``bold_prefix``) in ``color`` preceding
    ``body``; ``body`` uses ``body_color`` when provided, else ``color``.
    """
    body_style = body_color or color
    text = Text()
    if prefix:
        text.append(prefix, style=f"bold {color}" if bold_prefix else color)
    text.append(body, style=body_style)
    return text


def _split_rich_to_lines(text: Text) -> list[Text]:
    """Split a styled Rich Text into per-document-line Text objects preserving styling."""
    plain = text.plain
    line_strings = plain.split("\n")
    result: list[Text] = []
    char_offset = 0
    for line_str in line_strings:
        line_len = len(line_str)
        line_text = Text(line_str, no_wrap=True, end="")
        # Apply the Text's base style as an explicit span: Text.render() ignores
        # Text.style, so a base-styled line (Text("x", style=C)) would otherwise
        # render uncolored inside the TextArea.
        if text.style:
            line_text.stylize(text.style, 0, line_len)
        for span in text._spans:
            s = max(0, span.start - char_offset)
            span_end = span.end if span.end is not None else len(plain)
            e = min(line_len, span_end - char_offset)
            if s < e:
                line_text.stylize(span.style, s, e)
        result.append(line_text)
        char_offset += line_len + 1  # +1 for the \n separator
    return result


class ConversationLog(TextArea):
    """Read-only scrollable conversation display that supports text selection and copy."""

    BINDINGS: ClassVar[list] = [
        Binding("ctrl+c", "copy", show=False, priority=True),
    ]

    def __init__(self, **kwargs: object) -> None:
        """Init function."""
        kwargs["read_only"] = True
        kwargs.setdefault("show_line_numbers", False)
        kwargs.setdefault("soft_wrap", True)
        # The cursor line backgrounds over per-line colors, and the cursor block
        # masks the first character; neither belongs on a read-only transcript.
        kwargs.setdefault("highlight_cursor_line", False)
        super().__init__("", **kwargs)
        self._batch_lines: list[str] | None = None
        self._batch_styled: list[Text] | None = None
        self._styled_lines: list[Text] = []

    @property
    def _draw_cursor(self) -> bool:
        """Never draw an insertion cursor: this pane is a read-only transcript."""
        return False

    def get_line(self, line_index: int) -> Text:
        """Return the styled Rich Text for a document line."""
        if 0 <= line_index < len(self._styled_lines):
            result = self._styled_lines[line_index].copy()
            result.no_wrap = True
            return result
        return super().get_line(line_index)

    def clear(self) -> None:
        """Clear all content."""
        self._batch_lines = None
        self._batch_styled = None
        self._styled_lines = []
        self.load_text("")

    def begin_batch(self) -> None:
        """Start accumulating writes for a single efficient load_text() call."""
        self._batch_lines = []
        self._batch_styled = []

    def end_batch(self) -> None:
        """Flush accumulated writes into the TextArea with blank-line block separators."""
        if self._batch_lines is not None:
            parts: list[str] = []
            styled: list[Text] = []
            for i, (plain, rich) in enumerate(
                zip(self._batch_lines, self._batch_styled or [])
            ):
                if i > 0:
                    parts.append("")
                    styled.append(Text("", no_wrap=True, end=""))
                parts.append(plain)
                styled.extend(_split_rich_to_lines(rich))
            self._styled_lines = styled
            self.load_text("\n".join(parts))
            self._batch_lines = None
            self._batch_styled = None

    def move_cursor_to_end(self) -> None:
        """Move the cursor to the last character, causing TextArea to scroll to show it."""
        lines = self.document.lines
        if not lines:
            return
        last_row = len(lines) - 1
        last_col = len(lines[last_row])
        self.move_cursor((last_row, last_col), select=False)

    def write(
        self,
        content: object,
        *,
        scroll_end: bool = False,
    ) -> None:
        """Append content to the log. Accepts a styled Text or a plain string.

        Strings are rendered literally (no Rich markup parsing): all coloring is
        carried by the Text spans, which is the only styling the TextArea renders.
        """
        if isinstance(content, Text):
            rich_text = content
            plain = content.plain.rstrip()
        else:
            plain = ("" if content is None else str(content)).rstrip()
            rich_text = Text(plain)

        if not plain:
            return

        # Ensure rich_text's plain matches the stripped plain so line counts align.
        if rich_text.plain != plain:
            rich_text = rich_text[: len(plain)]

        if self._batch_lines is not None:
            self._batch_lines.append(plain)
            self._batch_styled.append(rich_text)  # type: ignore[union-attr]
        else:
            current = self.text
            if current:
                self._styled_lines.append(Text("", no_wrap=True, end=""))
            self._styled_lines.extend(_split_rich_to_lines(rich_text))
            sep = "\n" if current else ""
            self.load_text(current + sep + plain + "\n")
            if scroll_end:
                self.move_cursor_to_end()


class SafeListView(ListView):
    """ListView that ignores clicks on rows already pruned by an async rebuild.

    Textual prunes removed rows asynchronously, so a click message can arrive
    after its row was detached from the list. The stock handler then raises
    ``ValueError: <item> is not in list`` from ``self._nodes.index(...)``,
    which crashes the app. Rebuilding lists (model picker, slash overlay,
    question panel) makes this race reachable in normal use.
    """

    def _on_list_item__child_clicked(self, event: ListItem._ChildClicked) -> None:
        # Prevent the base ListView handler from also running.
        event.prevent_default()
        event.stop()
        if not self.is_attached:
            return
        self.focus()
        item = event.item
        if item._pruning or item not in self._nodes:
            return
        try:
            index = self._nodes.index(item)
        except ValueError:
            return
        self.index = index
        self.post_message(self.Selected(self, item, index))


class JobItem(ListItem):
    """List view item that stores a job identifier."""

    def __init__(self, job_id: str, text: str) -> None:
        """Init function."""
        self._label = Label(text)
        super().__init__(self._label)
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

class ModelSectionHeader(ListItem):
    """Non-selectable section divider between configured and autodiscovered models."""

    def __init__(self, title: str) -> None:
        """Init function."""
        row = Text(f"── {title} ──", style=MUTED_COLOR)
        super().__init__(Label(row), disabled=True)


class WorkingDirHeaderItem(ListItem):
    """Non-selectable sidebar header showing a working-directory project group."""

    def __init__(self, working_dir: str) -> None:
        """Init function."""
        self.working_dir = working_dir
        from pathlib import Path as _Path
        parts = _Path(working_dir).parts
        if len(parts) >= 2:
            short = "/".join(parts[-2:])
        elif parts:
            short = parts[-1]
        else:
            short = working_dir
        row = Text(short, style=MUTED_COLOR)
        super().__init__(Label(row), disabled=True)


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
        yield SafeListView(id=self.list_id)

class QuestionPanel(Vertical):
    """Panel for a pending question and its keyboard hint."""

    def compose(self) -> ComposeResult:
        """Compose function."""
        yield Label("", id="question-heading")
        yield Label(
            f"[bold {highlight}]Esc[/] [{TEXT_COLOR}]Cancel[/]",
            id="question-cancel-hint",
        )
        yield SafeListView(id="question-list")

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
        Binding("ctrl+c", "clear_prompt", show=False, priority=True),
    ]

    _paste_file: str | None = None
    _paste_placeholder: str = ""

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

    def on_paste(self, event: Paste) -> None:
        """Redirect large pastes to a temp file and show a compact placeholder."""
        pasted = event.text
        line_count = pasted.count("\n") + 1
        if line_count >= _LARGE_PASTE_THRESHOLD:
            app = self.app
            if hasattr(app, "create_paste_file"):
                file_path = app.create_paste_file(pasted)
                self._paste_file = file_path
                self._paste_placeholder = f"[Pasted text: +{line_count} lines]"
                self.insert(self._paste_placeholder)
                return
        self.insert(event.text)

    def action_submit_prompt(self) -> None:
        """Submit the current prompt text."""
        app = self.app
        if not hasattr(app, "submit_prompt_text"):
            return
        text = self.text
        if self._paste_file and self._paste_placeholder in text:
            text = text.replace(
                self._paste_placeholder,
                f"[Pasted text file: {self._paste_file}]",
            )
            self._paste_file = None
            self._paste_placeholder = ""
        app.submit_prompt_text(text)

    def action_clear_prompt(self) -> None:
        """Clear prompt text if non-empty with no selection, otherwise quit."""
        if self.text and not self.selected_text:
            self.clear()
            self.move_cursor((0, 0))
        else:
            self.app.action_quit()
