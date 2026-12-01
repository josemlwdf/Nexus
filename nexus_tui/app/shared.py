"""Module documentation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..palette import palette_color

HIGHLIGHT = palette_color("accent")
highlight = HIGHLIGHT
GOLD_COLOR = palette_color("gold")
STATUS_COLOR = palette_color("status")
ERROR_COLOR = palette_color("error")
MUTED_COLOR = palette_color("text-muted")
TEXT_COLOR = palette_color("text-bright")
BACKGROUND_COLOR = palette_color("bg-base")
CARD_BACKGROUND_COLOR = palette_color("bg-card")
USER_MESSAGE_BACKGROUND_COLOR = palette_color("bg-message-user")
SYSTEM_MESSAGE_BACKGROUND_COLOR = palette_color("bg-message-system")
BORDER_COLOR = palette_color("border-structural")
INPUT_BACKGROUND_COLOR = palette_color("bg-input")

@dataclass(slots=True)
class JobState:
    """Local view of a backend job."""

    id: str
    status: str
    prompt: str
    history: list[dict[str, Any]]
    output: str | None
    error: str | None
    created_at: str | None
    updated_at: str | None
    pending_question: dict[str, Any] | None = None
    latest_request_tokens: int | None = None
    latest_request_estimated: bool | None = None
    total_tokens: int | None = None
    input_tokens: int | None = None
    usage_estimated: bool | None = None
    parent_status: str = "active"
    outstanding_jobs: list[dict[str, Any]] = field(default_factory=list)
    mode: str = "agent"
    goal: dict[str, Any] = field(default_factory=dict)
    working_directory: str | None = None

@dataclass(slots=True)
class ConversationEntry:
    """Local conversation-browser entry backed by known jobs."""

    job_id: str
    status: str
    prompt: str
    updated_at: str | None
    tab: str
    total_tokens: int | None = None
    input_tokens: int | None = None
    usage_estimated: bool | None = None

def filter_slash_commands(
    commands: list[tuple[str, str]],
    text: str,
) -> list[tuple[str, str]]:
    """Return slash commands matching current command-input text."""
    stripped = text.strip()
    if text == "/":
        return commands
    if not is_slash_command(stripped):
        return []
    needle = stripped[1:].lower()
    if not needle:
        return commands

    command_matches: list = [
        (command, description)
        for command, description in commands
        if command[1:].lower().startswith(needle)
    ]
    if command_matches:
        return command_matches

    return [
        (command, description)
        for command, description in commands
        if needle in description.lower()
    ]

def is_slash_command(text: str) -> bool:
    """Return whether text starts with a slash command name."""
    stripped = text.lstrip()
    return len(stripped) > 1 and stripped[0] == "/" and stripped[1].isalpha()

def filter_conversation_entries(
    entries: list[ConversationEntry],
    *,
    tab: str,
    query: str,
) -> list[ConversationEntry]:
    """Filter local entries by tab and search query."""
    lowered = query.strip().lower()
    filtered: list = [entry for entry in entries if entry.tab == tab]
    if not lowered:
        return filtered
    return [
        entry
        for entry in filtered
        if lowered in entry.job_id.lower()
        or lowered in entry.status.lower()
        or lowered in entry.prompt.lower()
    ]

COMMON_PROVIDERS = (
    "openai",
    "anthropic",
    "google",
    "gemini",
    "groq",
    "ollama",
    "azure",
    "bedrock",
    "mistral",
    "deepseek",
    "together_ai",
    "openrouter",
    "cohere",
)

def format_model_display_name(name: str | None, provider: str | None = None) -> str:
    """Format a model name for display on the TUI without provider prefix."""
    if not name:
        return ""
    cleaned = str(name).strip()
    if not cleaned:
        return ""

    inferred_provider: None = None
    if " / " in cleaned:
        inferred_provider, cleaned = cleaned.split(" / ", 1)
        inferred_provider = inferred_provider.strip().lower()
        cleaned = cleaned.strip()

    prov = (provider or inferred_provider or "").strip().lower().rstrip("/")
    if prov:
        if cleaned.lower().startswith(f"{prov}/") or cleaned.lower().startswith(
            f"{prov}:"
        ):
            cleaned = cleaned[len(prov) + 1 :].strip()
    else:
        for common in COMMON_PROVIDERS:
            if cleaned.lower().startswith(f"{common}/"):
                cleaned = cleaned[len(common) + 1 :].strip()
                break

    return cleaned
