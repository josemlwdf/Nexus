"""Regression tests: colored Text written to ConversationLog renders its colors.

The conversation pane moved from RichLog to TextArea. Colors only survive there if
each stored line carries its styling as spans, because TextArea calls
``Text.render()`` (which ignores ``Text.style``). These tests pin that behavior and
guard against reintroducing Rich markup-string writes.
"""

from __future__ import annotations

import asyncio

from rich.color import Color
from rich.text import Text
from textual.app import App

from nexus_tui.app.shared import ERROR_COLOR, HIGHLIGHT, MUTED_COLOR
from nexus_tui.app.ui.widgets import ConversationLog


class _LogApp(App):
    def compose(self):
        yield ConversationLog(id="log")


def _foregrounds(strip) -> set[str]:
    """Collect non-empty foreground colors from a rendered Strip as hex strings."""
    colors: set[str] = set()
    for segment in strip:
        style = segment.style
        if style is not None and style.color is not None:
            colors.add(style.color.get_truecolor().hex.lower())
    return colors


def test_base_styled_text_renders_its_color() -> None:
    """Text(..., style=COLOR) must render colored, not fall back to the cursor line."""

    async def run_test() -> None:
        app = _LogApp()
        async with app.run_test(size=(60, 12)) as pilot:
            log = app.query_one("#log", ConversationLog)

            log.write(Text("first line", style=ERROR_COLOR))
            log.write(Text.assemble(("prefixed: ", f"bold {HIGHLIGHT}"), ("body", MUTED_COLOR)))
            log.write(Text("third line", style=HIGHLIGHT))
            await pilot.pause()

            # First line (the old cursor-line position) keeps its own color.
            assert Color.parse(ERROR_COLOR).get_truecolor().hex.lower() in _foregrounds(
                log.render_line(0)
            )

    asyncio.run(run_test())


def test_spans_render_on_non_cursor_line() -> None:
    """A span-colored prefix keeps its color on a line away from the cursor."""

    async def run_test() -> None:
        app = _LogApp()
        async with app.run_test(size=(60, 12)) as pilot:
            log = app.query_one("#log", ConversationLog)

            log.write(Text("plain line"))
            log.write(Text.assemble(("prefix: ", f"bold {HIGHLIGHT}"), ("body", None)))
            await pilot.pause()

            rendered = log.render_line(2)  # blank separator sits at y=1
            assert Color.parse(HIGHLIGHT).get_truecolor().hex.lower() in _foregrounds(
                rendered
            )

    asyncio.run(run_test())


def test_markup_strings_are_not_parsed() -> None:
    """A raw markup string is stored literally, so no stray tags reach the pane."""

    async def run_test() -> None:
        app = _LogApp()
        async with app.run_test() as pilot:
            log = app.query_one("#log", ConversationLog)
            log.write(f"[{ERROR_COLOR}]not a tag[/]")
            await pilot.pause()
            assert log.text.strip() == f"[{ERROR_COLOR}]not a tag[/]"

    asyncio.run(run_test())


def test_styled_helper_builds_colored_text() -> None:
    """The ``styled`` helper produces a Text with foreground spans, not markup."""
    from nexus_tui.app.ui.widgets import styled

    message = styled("Failed: ", "boom", ERROR_COLOR)
    assert message.plain == "Failed: boom"
    assert all(span.style for span in message.spans)
