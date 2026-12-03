"""Tests for the TUI slash-command registry and /service autocompletion."""

from __future__ import annotations

import asyncio
from pathlib import Path

from agent_backend.app.agent.modes import VALID_MODES
from nexus_tui.app.app import NexusTUI
from nexus_tui.app.commands import default_registry
from nexus_tui.app.config import TUISettings
from nexus_tui.app.ui.widgets import PromptTextArea

SERVICE_ACTIONS = {
    "/service install",
    "/service uninstall",
    "/service start",
    "/service restart",
}


def _settings() -> TUISettings:
    """Build default test settings for NexusTUI."""
    return TUISettings(
        api_base_url="http://127.0.0.1:8000",
        poll_seconds=3600,
        refresh_seconds=3600,
        healthcheck_seconds=3600,
        max_consecutive_failures_before_disconnect=3,
        theme=None,
        config_file=Path("nexus_tui/tui.json"),
    )


def _labels(registry) -> list[str]:
    return [label for label, _ in registry.suggestions("/")]


def test_registry_lists_top_level_without_refresh() -> None:
    """The default registry exposes commands but no /refresh."""
    labels = _labels(default_registry())

    assert "/service" in labels
    assert "/mode" in labels
    assert "/refresh" not in labels


def test_service_trailing_space_expands_subcommands() -> None:
    """A trailing space after /service must reveal its actions."""
    registry = default_registry()

    for text in ("/service", "/service ", "/service  "):
        labels = {label for label, _ in registry.suggestions(text)}
        assert labels == SERVICE_ACTIONS, text


def test_service_partial_argument_filters_subcommands() -> None:
    """Partial arguments filter the subcommand list."""
    registry = default_registry()

    assert [label for label, _ in registry.suggestions("/service in")] == [
        "/service install"
    ]
    assert [label for label, _ in registry.suggestions("/service r")] == [
        "/service restart"
    ]


def test_service_unknown_or_overlong_argument_has_no_suggestions() -> None:
    """Unknown or overlong arguments hide the overlay."""
    registry = default_registry()

    assert registry.suggestions("/service x") == []
    assert registry.suggestions("/service install extra") == []


def test_top_level_prefix_still_matches() -> None:
    """Typing part of the command name still suggests the command."""
    registry = default_registry()

    assert [label for label, _ in registry.suggestions("/serv")] == ["/service"]


def test_mode_subcommands_follow_backend_modes() -> None:
    """Mode completion is driven by the authoritative backend mode set."""
    registry = default_registry()

    names = registry.subcommand_names("mode")
    assert names == set(VALID_MODES)
    labels = {label for label, _ in registry.suggestions("/mode ")}
    assert labels == {f"/mode {mode}" for mode in VALID_MODES}


def test_usage_lines_are_registry_generated() -> None:
    """Usage text reflects the registered subcommands."""
    registry = default_registry()

    assert registry.usage("service") == "Usage: /service install|uninstall|start|restart"
    assert registry.usage("mode") == "Usage: /mode agent|plan"


def test_help_entries_include_indented_subcommands() -> None:
    """Help rows include subcommands flagged as indented."""
    entries = default_registry().help_entries()

    assert ("/service", "Manage the user service: install, uninstall, start, restart", False) in entries
    assert ("/service install", "Install, enable, and start the user service", True) in entries
    assert ("/mode agent", "Execute changes directly", True) in entries


def test_service_overlay_visible_after_trailing_space(monkeypatch) -> None:
    """The mounted overlay expands /service subcommands on a trailing space."""
    app = NexusTUI(_settings())

    async def noop(*args, **kwargs):
        return None

    async def empty_models() -> dict:
        return {"selected_model": None, "models": []}

    monkeypatch.setattr(app, "_check_health", noop)
    monkeypatch.setattr(app, "_fetch_available_models", empty_models)
    monkeypatch.setattr(app, "_refresh_known_jobs", noop)

    async def run_test() -> None:
        async with app.run_test():
            prompt = app.query_one("#command-input", PromptTextArea)
            prompt.text = "/service "
            app._update_slash_overlay(prompt.text)

            assert app.query_one("#slash-overlay").styles.display != "none"
            assert {
                label for label, _ in app._filtered_slash_commands
            } == SERVICE_ACTIONS
            app.client = None

    asyncio.run(run_test())
