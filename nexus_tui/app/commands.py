"""Slash-command metadata and suggestion engine for the Nexus TUI.

The registry is the single source of truth for slash-command names,
descriptions, aliases, and subcommands. The command overlay and the help
output both render from it, and dispatch validates subcommands against it,
so adding a command or subcommand is a one-line change here.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent_backend.app.agent.modes import VALID_MODES

from .shared import filter_slash_commands, is_slash_command

_MODE_DESCRIPTIONS: dict[str, str] = {
    "agent": "Execute changes directly",
    "plan": "Read-only planning; switch to agent after approval",
}


@dataclass(frozen=True, slots=True)
class Subcommand:
    """One action belonging to a parent slash command."""

    name: str
    description: str


@dataclass(frozen=True, slots=True)
class SlashCommand:
    """A registered top-level slash command."""

    name: str
    description: str
    subcommands: tuple[Subcommand, ...] = ()
    aliases: tuple[str, ...] = ()

    @property
    def overlay_label(self) -> str:
        """Return the label shown in the command overlay (e.g. ``/clear (new)``)."""
        alias_text = f" ({', '.join(self.aliases)})" if self.aliases else ""
        return f"/{self.name}{alias_text}"


class CommandRegistry:
    """Lookup, suggestion, and help helpers over a set of slash commands."""

    def __init__(self, commands: tuple[SlashCommand, ...]) -> None:
        """Store commands and build a casefolded name index."""
        self._commands = commands
        self._by_name = {command.name.casefold(): command for command in commands}

    @property
    def commands(self) -> tuple[SlashCommand, ...]:
        """Return the registered commands in display order."""
        return self._commands

    def get(self, name: str) -> SlashCommand | None:
        """Return the command registered under *name* (case-insensitive)."""
        return self._by_name.get(name.casefold())

    def subcommand_names(self, name: str) -> frozenset[str]:
        """Return the valid subcommand names for *name*."""
        command = self.get(name)
        if command is None:
            return frozenset()
        return frozenset(sub.name for sub in command.subcommands)

    def usage(self, name: str) -> str:
        """Return the usage line for *name* and its subcommands."""
        command = self.get(name)
        if command is None or not command.subcommands:
            return f"Usage: /{name}"
        options = "|".join(sub.name for sub in command.subcommands)
        return f"Usage: /{command.name} {options}"

    def _top_level_options(self) -> list[tuple[str, str]]:
        """Return ``(overlay_label, description)`` pairs for top-level commands."""
        return [
            (command.overlay_label, command.description) for command in self._commands
        ]

    def suggestions(self, text: str) -> list[tuple[str, str]]:
        """Return overlay ``(label, description)`` pairs matching *text*.

        Typing a parent command (with or without a trailing space) suggests its
        subcommands; typing part of a subcommand filters them. Otherwise the
        input is matched against top-level commands.
        """
        stripped = text.strip()
        if stripped == "/":
            return self._top_level_options()
        if not is_slash_command(stripped):
            return []

        body = stripped[1:]
        name = body.split(maxsplit=1)[0]
        command = self.get(name)
        if (
            command is not None
            and command.subcommands
            and (body == name or body.startswith(name + " "))
        ):
            options = [
                (f"/{command.name} {sub.name}", sub.description)
                for sub in command.subcommands
            ]
            return filter_slash_commands(options, text)
        return filter_slash_commands(self._top_level_options(), text)

    def help_entries(self) -> list[tuple[str, str, bool]]:
        """Return ``(label, description, is_subcommand)`` rows for help output."""
        entries: list[tuple[str, str, bool]] = []
        for command in self._commands:
            entries.append((command.overlay_label, command.description, False))
            for sub in command.subcommands:
                entries.append((f"/{command.name} {sub.name}", sub.description, True))
        return entries


def _mode_subcommands() -> tuple[Subcommand, ...]:
    """Build mode subcommands from the backend's authoritative mode set."""
    return tuple(
        Subcommand(mode, _MODE_DESCRIPTIONS.get(mode, mode.title()))
        for mode in sorted(VALID_MODES)
    )


def default_registry() -> CommandRegistry:
    """Return the registry of slash commands available in the TUI."""
    return CommandRegistry(
        (
            SlashCommand("models", "List and select an available LLM model"),
            SlashCommand(
                "mode",
                "Change the conversation mode: "
                + ", ".join(sorted(VALID_MODES)),
                subcommands=_mode_subcommands(),
            ),
            SlashCommand("mcp", "Show configured MCP servers and tools"),
            SlashCommand("doctor", "Diagnose or repair Nexus or Handy Coder"),
            SlashCommand(
                "clear",
                "Clear TUI and start a new conversation",
                aliases=("new",),
            ),
            SlashCommand("copy", "Choose a message from this session to copy"),
            SlashCommand("stop", "Cancel the selected active session"),
            SlashCommand(
                "service",
                "Manage the user service: install, uninstall, start, restart",
                subcommands=(
                    Subcommand("install", "Install, enable, and start the user service"),
                    Subcommand(
                        "uninstall", "Stop, disable, and remove the user service"
                    ),
                    Subcommand("start", "Start the user service"),
                    Subcommand("restart", "Restart the user service"),
                ),
            ),
            SlashCommand("help", "Show command help"),
        )
    )
