"""Markdown rendering for Nexus TUI assistant messages."""

from __future__ import annotations

from typing import Any

from markdown_it import MarkdownIt
from pygments import lex
from pygments.lexers import TextLexer, get_lexer_by_name, guess_lexer
from pygments.styles import get_style_by_name
from rich.text import Text

from ..shared import (
    GOLD_COLOR,
    HIGHLIGHT,
    MUTED_COLOR,
    STATUS_COLOR,
    TEXT_COLOR,
)

def render_markdown_to_text(content: str) -> Text:
    """Render markdown content into a styled Rich Text object."""
    if not content:
        return Text()

    try:
        md = MarkdownIt("gfm-like")
        tokens = md.parse(content)
    except Exception:
        # Keep the conversation readable if markdown parsing encounters an
        # unexpected extension or malformed input.
        return Text(content, style=TEXT_COLOR)

    result = Text()
    style_stack: list[str] = [TEXT_COLOR]
    in_heading: bool = False
    heading_style: str = ""
    list_stack: list[dict[str, Any]] = []
    in_table: bool = False
    table_rows: list[list[str]] = []
    current_row: list[str] = []
    current_cell: list[str] = []
    in_blockquote: bool = False
    active_link_url: str = ""

    def current_style() -> str:
        """Current style function."""
        if in_heading:
            return heading_style
        return " ".join(style_stack)

    for t in tokens:
        # Table handling
        if t.type == "table_open":
            in_table: bool = True
            table_rows: list = []
            if result.plain and not result.plain.endswith("\n"):
                result.append("\n")
            continue
        elif t.type == "table_close":
            in_table: bool = False
            if table_rows:
                col_widths: list[int] = []
                for row in table_rows:
                    for c_idx, cell in enumerate(row):
                        if c_idx >= len(col_widths):
                            col_widths.append(len(cell))
                        else:
                            col_widths[c_idx] = max(col_widths[c_idx], len(cell))
                if table_rows:
                    hdr = table_rows[0]
                    hdr_str = " | ".join(
                        c.ljust(col_widths[ci]) for ci, c in enumerate(hdr)
                    )
                    result.append("  " + hdr_str + "\n", style=f"{STATUS_COLOR} bold")
                    sep_str = "-+-".join(
                        "-" * col_widths[ci] for ci in range(len(col_widths))
                    )
                    result.append("  " + sep_str + "\n", style=MUTED_COLOR)
                    for row in table_rows[1:]:
                        r_str = " | ".join(
                            c.ljust(col_widths[ci]) for ci, c in enumerate(row)
                        )
                        result.append("  " + r_str + "\n", style=TEXT_COLOR)
            continue
        elif in_table:
            if t.type == "tr_open":
                current_row: list = []
            elif t.type == "tr_close":
                table_rows.append(current_row)
            elif t.type in ("th_open", "td_open"):
                current_cell: list = []
            elif t.type in ("th_close", "td_close"):
                current_row.append("".join(current_cell).strip())
            elif t.type == "inline":
                current_cell.append(t.content)
            continue

        # Headings
        if t.type == "heading_open":
            level = int(t.tag[1:]) if len(t.tag) > 1 and t.tag[1:].isdigit() else 1
            if result.plain and not result.plain.endswith("\n"):
                result.append("\n")
            in_heading: bool = True
            if level == 1:
                heading_style = f"{GOLD_COLOR} bold"
            elif level == 2 or level == 3:
                heading_style = f"{STATUS_COLOR} bold"
            else:
                heading_style = f"{STATUS_COLOR} italic"
        elif t.type == "heading_close":
            in_heading: bool = False
            result.append("\n")

        # Paragraphs
        elif t.type == "paragraph_open":
            if (
                not list_stack
                and not in_blockquote
                and result.plain
                and not result.plain.endswith("\n\n")
            ):
                if not result.plain.endswith("\n"):
                    result.append("\n\n")
                else:
                    result.append("\n")
        elif t.type == "paragraph_close":
            if not list_stack:
                result.append("\n")

        # Lists
        elif t.type == "bullet_list_open":
            list_stack.append({"type": "bullet"})
            if result.plain and not result.plain.endswith("\n"):
                result.append("\n")
        elif t.type == "bullet_list_close":
            if list_stack:
                list_stack.pop()
            if result.plain and not result.plain.endswith("\n"):
                result.append("\n")
        elif t.type == "ordered_list_open":
            start: int = 1
            if t.attrs and "start" in t.attrs:
                try:
                    start = int(t.attrs["start"])
                except Exception:
                    start: int = 1
            list_stack.append({"type": "ordered", "count": start})
            if result.plain and not result.plain.endswith("\n"):
                result.append("\n")
        elif t.type == "ordered_list_close":
            if list_stack:
                list_stack.pop()
            if result.plain and not result.plain.endswith("\n"):
                result.append("\n")
        elif t.type == "list_item_open":
            indent = "  " * (len(list_stack) - 1)
            result.append(indent)
            if list_stack:
                current_list = list_stack[-1]
                if current_list["type"] == "bullet":
                    bullet = "• " if len(list_stack) == 1 else "⁃ "
                    result.append(bullet, style=f"{STATUS_COLOR} bold")
                else:
                    num = current_list["count"]
                    current_list["count"] += 1
                    result.append(f"{num}. ", style=f"{STATUS_COLOR} bold")
        elif t.type == "list_item_close":
            if not result.plain.endswith("\n"):
                result.append("\n")

        # Blockquote
        elif t.type == "blockquote_open":
            in_blockquote: bool = True
            style_stack.append(MUTED_COLOR)
            style_stack.append("italic")
            if result.plain and not result.plain.endswith("\n"):
                result.append("\n")
            result.append("▎ ", style=f"{STATUS_COLOR} bold")
        elif t.type == "blockquote_close":
            in_blockquote: bool = False
            if "italic" in style_stack:
                style_stack.remove("italic")
            if MUTED_COLOR in style_stack:
                style_stack.remove(MUTED_COLOR)
            if not result.plain.endswith("\n"):
                result.append("\n")

        # Horizontal rule
        elif t.type == "hr":
            if result.plain and not result.plain.endswith("\n"):
                result.append("\n")
            result.append("─" * 40, style=MUTED_COLOR)
            result.append("\n")

        # Code block
        elif t.type in ("fence", "code_block"):
            if result.plain and not result.plain.endswith("\n"):
                result.append("\n")
            lang = (t.info or "").strip().lower()
            code = t.content
            if lang:
                result.append(f"[{lang}]\n", style=MUTED_COLOR)
            try:
                lexer = get_lexer_by_name(lang) if lang else TextLexer()
            except Exception:
                try:
                    lexer = guess_lexer(code)
                except Exception:
                    lexer = TextLexer()
            style_cls = get_style_by_name("monokai")
            line_start: bool = True
            for token_type, value in lex(code, lexer):
                tok_style = style_cls.style_for_token(token_type)
                hex_c = tok_style.get("color")
                col = "#" + hex_c if hex_c else None
                parts: list = []
                if tok_style.get("bold"):
                    parts.append("bold")
                if tok_style.get("italic"):
                    parts.append("italic")
                if col:
                    parts.append(col)
                s_str = " ".join(parts) if parts else TEXT_COLOR

                lines = value.split("\n")
                for idx, l in enumerate(lines):
                    if idx > 0:
                        result.append("\n")
                        line_start: bool = True
                    if l:
                        if line_start:
                            result.append("  ")
                            line_start: bool = False
                        result.append(l, style=s_str)
            if not result.plain.endswith("\n"):
                result.append("\n")

        # Inlines
        elif t.type == "inline" and t.children:
            for child in t.children:
                if child.type == "text":
                    result.append(child.content, style=current_style())
                elif child.type == "code_inline":
                    result.append(child.content, style=f"{HIGHLIGHT} bold")
                elif child.type == "strong_open":
                    style_stack.append("bold")
                elif child.type == "strong_close":
                    if "bold" in style_stack:
                        style_stack.remove("bold")
                elif child.type == "em_open":
                    style_stack.append("italic")
                elif child.type == "em_close":
                    if "italic" in style_stack:
                        style_stack.remove("italic")
                elif child.type == "s_open":
                    style_stack.append("strike")
                elif child.type == "s_close":
                    if "strike" in style_stack:
                        style_stack.remove("strike")
                elif child.type == "link_open":
                    active_link_url = (
                        str(child.attrs.get("href", "")) if child.attrs else ""
                    )
                    style_stack.append("underline")
                    style_stack.append(HIGHLIGHT)
                elif child.type == "link_close":
                    if HIGHLIGHT in style_stack:
                        style_stack.remove(HIGHLIGHT)
                    if "underline" in style_stack:
                        style_stack.remove("underline")
                    if active_link_url:
                        url = active_link_url
                        active_link_url: str = ""
                        if not result.plain.endswith(url):
                            result.append(f" ({url})", style=MUTED_COLOR)
                elif child.type == "image":
                    alt = child.content or "image"
                    result.append(f"[{alt}]", style=f"{MUTED_COLOR} italic")
                elif child.type == "softbreak":
                    result.append("\n" if in_heading else " ", style=current_style())
                elif child.type == "hardbreak":
                    result.append("\n", style=current_style())

    result.rstrip()
    return result
