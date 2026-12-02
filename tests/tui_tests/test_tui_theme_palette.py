"""Tests for Nexus TUI theme disabling and stylesheet palette enforcement."""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import Mock
import pytest
from textual.app import App, SystemCommand
from textual.css.stylesheet import Stylesheet
from textual.screen import Screen

from nexus_tui.app.app import NexusTUI
from nexus_tui.app.ui.widgets import ConversationLog
from nexus_tui.app.config import TUISettings
from nexus_tui.app.shared import STATUS_COLOR
from nexus_tui.app.ui import NexusPresentation
from nexus_tui.palette import palette_color


TCSS_PATH = (
    Path("nexus_tui/app/ui/nexus.tcss")
    if Path("nexus_tui/app/ui/nexus.tcss").exists()
    else Path("nexus_tui/app/nexus.tcss")
)


def _test_settings(*, theme: str | None = None) -> TUISettings:
    return TUISettings(
        api_base_url="http://127.0.0.1:8000",
        poll_seconds=1.0,
        refresh_seconds=1.0,
        healthcheck_seconds=1.0,
        max_consecutive_failures_before_disconnect=3,
        theme=theme,
        config_file=Path("nexus_tui/tui.json"),
    )


def test_tcss_parses_without_errors() -> None:
    """nexus.tcss should parse cleanly with Textual Stylesheet."""
    app_module_path = Path(__import__(NexusTUI.__module__, fromlist=["__file__"]).__file__)
    loaded_tcss_path = app_module_path.parent / NexusTUI.CSS_PATH
    assert loaded_tcss_path.resolve() == TCSS_PATH.resolve()

    stylesheet = Stylesheet()
    stylesheet.read(str(loaded_tcss_path))
    stylesheet.parse()

    assert len(stylesheet._rules) > 0


def test_tcss_rules_use_variables_not_raw_hex() -> None:
    """All rules in nexus.tcss should use variables for colors rather than raw hex."""
    content = TCSS_PATH.read_text(encoding="utf-8")

    # Find the separator where rules begin (after palette and semantic variable declarations)
    rules_marker = "/* ==========================================================================\n   WIDGET & LAYOUT RULES"
    assert rules_marker in content, "Expected WIDGET & LAYOUT RULES section in nexus.tcss"

    rules_section = content.split(rules_marker, 1)[1]

    # Inside the rules section, check that no raw hex colors are used
    hex_pattern = re.compile(r"#[0-9a-fA-F]{3,8}\b")
    hex_matches = hex_pattern.findall(rules_section)

    assert not hex_matches, f"Found raw hex color literals in CSS rules: {hex_matches}"


def test_tcss_variables_gather_from_palette() -> None:
    """Semantic variables in nexus.tcss should reference $palette-* tokens."""
    content = TCSS_PATH.read_text(encoding="utf-8")

    palette_vars = set(re.findall(r"(\$palette-[a-zA-Z0-9-]+)\s*:", content))
    assert len(palette_vars) >= 15, "Expected comprehensive color palette declarations"

    # Verify that semantic color mappings point to $palette-* variables
    semantic_mappings = re.findall(r"(\$[a-zA-Z0-9-]+)\s*:\s*(\$palette-[a-zA-Z0-9-]+)\s*;", content)
    assert len(semantic_mappings) >= 10, "Expected semantic variables mapped to palette"

    for var_name, palette_target in semantic_mappings:
        assert palette_target in palette_vars, f"{var_name} points to undeclared palette var {palette_target}"


def test_core_colors_match_documented_palette() -> None:
    """Core palette colors should match the documented TUI theme."""
    content = TCSS_PATH.read_text(encoding="utf-8")
    palette = dict(
        re.findall(
            r"(\$palette-[a-zA-Z0-9-]+)\s*:\s*(#[0-9A-Fa-f]{6})\s*;",
            content,
        )
    )

    assert palette["$palette-bg-base"] == "#0F121C"
    assert palette["$palette-accent"] == "#95EC00"
    assert palette["$palette-gold"] == "#D4AF37"
    assert palette["$palette-warning"] == "#FF4F58"
    assert palette["$palette-error"] == "#FF4F58"
    assert palette["$palette-status"] == "#7F64AF"
    assert palette["$palette-text-muted"] == "#5A6772"
    assert palette["$palette-bg-message-user"] == "#292929"
    assert palette["$palette-bg-message-system"] == "#000000"
    assert palette["$palette-bg-card"] == "#000000"


def test_brand_colors_use_violet_and_white_palette_tokens() -> None:
    """The TUI brand name is violet and its subtitle is white."""
    for path in (TCSS_PATH, Path("nexus_tui/app/ui/nexus.tcss")):
        content = path.read_text(encoding="utf-8")

        assert "$color-brand-title:        $palette-status;" in content
        assert "$color-brand-subtitle:     $palette-text-bright;" in content


def test_python_rendering_resolves_colors_from_stylesheet() -> None:
    """Python rendering must resolve colors from TCSS instead of defining hex values."""
    assert palette_color("accent") == "#95EC00"
    assert palette_color("gold") == "#D4AF37"
    assert palette_color("status") == "#7F64AF"

    color_literal = re.compile(r"#[0-9a-fA-F]{3,8}\b")
    python_files = list(Path("nexus_tui").rglob("*.py"))
    python_files.append(Path("agent_backend/app/agent/tool_messages.py"))
    for path in python_files:
        assert not color_literal.search(path.read_text(encoding="utf-8")), (
            f"{path} defines a color outside the TUI stylesheet"
        )


def test_conversation_log_messages_write_rich_text() -> None:
    """Every message written to ConversationLog should be a rich Text object (no Padding wrapper)."""
    from rich.text import Text
    log = Mock(spec=ConversationLog)

    NexusPresentation()._write_log_message(log, "Test message")

    assert log.write.called
    written = log.write.call_args.args[0]
    assert isinstance(written, Text)
    assert "Test message" in str(written)


def test_textual_boost_does_not_override_prompt_with_default_blue() -> None:
    """The prompt cursor line and Textual boost surfaces should use palette colors."""
    content = TCSS_PATH.read_text(encoding="utf-8")

    assert "$primary:                  $palette-accent;" in content
    assert "$boost:                    $palette-bg-highlight;" in content
    assert (
        "#command-input .text-area--cursor-line {\n"
        "    background: $color-input-bg;\n"
        "}"
    ) in content


def test_command_palette_excludes_theme() -> None:
    """get_system_commands should filter out the 'Theme' command."""
    app = NexusPresentation()
    screen = Screen()

    system_commands = list(app.get_system_commands(screen))
    titles = [cmd.title for cmd in system_commands]

    assert "Theme" not in titles
    # Ensure remaining system commands like Quit are preserved
    assert any(cmd.title == "Quit" for cmd in system_commands)


def test_action_change_theme_is_noop() -> None:
    """action_change_theme should be a no-op and not raise or change theme."""
    app = NexusPresentation()
    initial_theme = app.theme
    app.action_change_theme()
    assert app.theme == initial_theme


def test_nexus_tui_does_not_override_theme_from_settings() -> None:
    """NexusTUI initialization should not set self.theme to settings.theme."""
    settings = _test_settings(theme="catppuccin-mocha")
    app = NexusTUI(settings)
    assert app.theme != "catppuccin-mocha"


def test_scrollbars_use_palette_accent() -> None:
    """All scrollbar states across the TUI should use the palette accent color."""
    content = TCSS_PATH.read_text(encoding="utf-8")

    assert "$scrollbar:                $palette-accent;" in content
    assert "$scrollbar-hover:          $palette-accent;" in content
    assert "$scrollbar-active:         $palette-accent;" in content

    accent_hex = palette_color("accent")
    app = NexusPresentation()

    async def _check() -> None:
        async with app.run_test() as pilot:
            job_list = app.query_one("#job-list")
            log_output = app.query_one("#log-output")
            for node in (app.screen, job_list, log_output):
                assert node.styles.scrollbar_color.hex.upper() == accent_hex.upper()
                assert node.styles.scrollbar_color_hover.hex.upper() == accent_hex.upper()
                assert node.styles.scrollbar_color_active.hex.upper() == accent_hex.upper()

    import asyncio
    asyncio.run(_check())
