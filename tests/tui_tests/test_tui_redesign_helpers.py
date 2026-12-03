"""Helper-level tests for redesigned TUI slash and conversation filters."""

from __future__ import annotations

from pathlib import Path

from nexus_tui.app.app import (
    ConversationEntry,
    NexusTUI,
)
from nexus_tui.app.shared import (
    filter_conversation_entries,
    filter_slash_commands,
    is_slash_command,
)
from nexus_tui.app.config import TUISettings
from nexus_tui.app.ui.widgets import JobItem


def _settings() -> TUISettings:
    """Build default test settings for NexusTUI."""
    return TUISettings(
        api_base_url="http://127.0.0.1:8000",
        poll_seconds=1.0,
        refresh_seconds=1.0,
        healthcheck_seconds=1.0,
        max_consecutive_failures_before_disconnect=3,
        theme=None,
        config_file=Path("nexus_tui/tui.json"),
    )


def test_filter_slash_commands_returns_all_for_bare_slash() -> None:
    """It should return all options when only '/' is typed."""
    commands: list = [
        ("/mcp", "Show configured MCP servers and tools"),
        ("/conversations", "Open local conversation browser"),
        ("/clear", "Clear TUI and start a new conversation"),
    ]

    result = filter_slash_commands(commands, "/")

    assert result == commands


def test_slash_followed_by_space_or_symbol_is_prompt_text() -> None:
    """Slash input starts a command only when a command name follows it."""
    commands = [("/help", "Show command help")]

    for prompt in ("/ ", "/ hello", "/+hello", "//hello"):
        assert not is_slash_command(prompt)
        assert filter_slash_commands(commands, prompt) == []

    assert is_slash_command("/help")


def test_filter_slash_commands_matches_command_and_description() -> None:
    """It should match against command name and description text."""
    commands: list = [
        ("/mcp", "Show configured MCP servers and tools"),
        ("/conversations", "Open local conversation browser"),
        ("/help", "Show command help"),
        ("/clear", "Clear TUI and start a new conversation"),
    ]

    by_name = filter_slash_commands(commands, "/m")
    by_desc = filter_slash_commands(commands, "/browser")

    assert by_name == [("/mcp", "Show configured MCP servers and tools")]
    assert by_desc == [("/conversations", "Open local conversation browser")]


def test_filter_slash_commands_matches_clear_and_new_alias() -> None:
    """It should match /clear and /new command aliases by name and description."""
    commands: list = [
        ("/mcp", "Show configured MCP servers and tools"),
        ("/clear", "Clear TUI and start a new conversation"),
    ]

    clear_by_name = filter_slash_commands(commands, "/cl")
    clear_by_desc = filter_slash_commands(commands, "/new conversation")
    new_by_name = filter_slash_commands(commands, "/ne")

    assert clear_by_name == [("/clear", "Clear TUI and start a new conversation")]
    assert clear_by_desc == [("/clear", "Clear TUI and start a new conversation")]
    assert new_by_name == [("/clear", "Clear TUI and start a new conversation")]


def test_filter_conversation_entries_respects_tab_and_query() -> None:
    """It should filter entries by tab first, then query."""
    entries: list = [
        ConversationEntry("abc12345", "running", "summarize repo", None, "CLI"),
        ConversationEntry(
            "def67890", "completed", "other: inspect logs", None, "Other"
        ),
        ConversationEntry("xyz00000", "failed", "need help", None, "CLI"),
    ]

    cli_only = filter_conversation_entries(entries, tab="CLI", query="")
    cli_help = filter_conversation_entries(entries, tab="CLI", query="help")
    other_logs = filter_conversation_entries(entries, tab="Other", query="logs")

    assert [entry.job_id for entry in cli_only] == ["abc12345", "xyz00000"]
    assert [entry.job_id for entry in cli_help] == ["xyz00000"]
    assert [entry.job_id for entry in other_logs] == ["def67890"]


def test_build_conversation_entries_marks_other_prefix() -> None:
    """It should map prompts prefixed with 'other:' into the Other tab."""
    app = NexusTUI(_settings())
    app.job_order = ["1", "2"]
    app.jobs = {
        "1": app._to_job_state(
            {
                "id": "1",
                "status": "running",
                "prompt": "normal prompt",
                "history": [],
                "output": None,
                "error": None,
                "created_at": None,
                "updated_at": None,
            }
        ),
        "2": app._to_job_state(
            {
                "id": "2",
                "status": "completed",
                "prompt": "other: imported conversation",
                "history": [],
                "output": None,
                "error": None,
                "created_at": None,
                "updated_at": None,
            }
        ),
    }

    entries = app._build_conversation_entries()

    assert [entry.tab for entry in entries] == ["CLI", "Other"]


def test_get_reusable_active_job_skips_running_and_missing_jobs() -> None:
    """It should only return active jobs that can accept a follow-up user prompt."""
    app = NexusTUI(_settings())

    assert app._get_reusable_active_job() is None

    app.active_job_id = "missing"
    assert app._get_reusable_active_job() is None

    running_job = app._to_job_state(
        {
            "id": "1",
            "status": "running",
            "prompt": "hello",
            "history": [],
            "output": None,
            "error": None,
            "created_at": None,
            "updated_at": None,
        }
    )
    completed_job = app._to_job_state(
        {
            "id": "2",
            "status": "completed",
            "prompt": "hello",
            "history": [],
            "output": "done",
            "error": None,
            "created_at": None,
            "updated_at": None,
        }
    )
    app.jobs = {"1": running_job, "2": completed_job}

    app.active_job_id = "1"
    assert app._get_reusable_active_job() is None

    app.active_job_id = "2"
    assert app._get_reusable_active_job() == completed_job


def test_clear_local_workspace_state_keeps_known_sessions() -> None:
    """It should start a fresh conversation without hiding known sessions."""
    app = NexusTUI(_settings())
    app.active_job_id = "1"
    app._last_failed_prompt = "failed prompt"
    app._pending_retry_prompt = "retry me"
    app.job_order = ["1"]
    app.jobs = {
        "1": app._to_job_state(
            {
                "id": "1",
                "status": "failed",
                "prompt": "hello",
                "history": [],
                "output": None,
                "error": "err",
                "created_at": None,
                "updated_at": None,
            }
        )
    }

    app._clear_local_workspace_state()

    assert app.active_job_id is None
    assert app.job_order == ["1"]
    assert list(app.jobs) == ["1"]
    assert app._last_failed_prompt is None
    assert app._pending_retry_prompt is None


def test_render_question_panel_supports_arrow_navigation(monkeypatch) -> None:
    """It should keep selection in range and focus choices for keyboard navigation."""
    import asyncio

    app = NexusTUI(_settings())

    job = app._to_job_state(
        {
            "id": "question-job",
            "status": "awaiting_input",
            "prompt": "Choose",
            "history": [],
            "pending_question": {
                "question": "Choose [bold]literally[/bold]",
                "options": ["A", "B", "C", "D"],
                "recommended": "B",
            },
        }
    )

    async def run_test() -> None:
        async def check_health() -> None:
            return None

        async def fetch_available_models() -> dict:
            return {"selected_model": None, "models": []}

        monkeypatch.setattr(app, "_check_health", check_health)
        monkeypatch.setattr(app, "_fetch_available_models", fetch_available_models)
        app.settings.poll_seconds = 3600
        app.settings.refresh_seconds = 3600
        app.settings.healthcheck_seconds = 3600

        async with app.run_test() as pilot:
            app._render_question_panel(job)
            await pilot.pause()
            app._render_question_panel(job)
            await pilot.pause()

            choices = app.query_one("#question-list")
            assert len(choices.children) == 5
            assert choices.index == 1
            assert choices.has_focus
            heading = app.query_one("#question-heading")
            assert heading.render().plain == "Choose [bold]literally[/bold]"

            choices.index = 3
            app._render_question_panel(job)
            await pilot.pause()
            assert choices.index == 3

            await pilot.press("down")
            assert choices.index == 4
            await pilot.press("up")
            assert choices.index == 3
            # The UI-only test never sends a request through this client.
            app.client = None

    asyncio.run(run_test())


def test_format_model_display_name_removes_provider_prefix() -> None:
    """It should strip provider prefixes and delimiters from model display names."""
    from nexus_tui.app.shared import format_model_display_name

    assert format_model_display_name("openai / gpt-4o") == "gpt-4o"
    assert format_model_display_name("openai / gpt-5.3-codex-gmdt") == "gpt-5.3-codex-gmdt"
    assert format_model_display_name("anthropic / claude-3-5-sonnet") == "claude-3-5-sonnet"
    assert format_model_display_name("openai/gpt-4o", provider="openai") == "gpt-4o"
    assert format_model_display_name("openai/gpt-4o") == "gpt-4o"
    assert format_model_display_name("openai / nvidia/nemotron-3.5", provider="openai") == "nvidia/nemotron-3.5"
    assert format_model_display_name("nvidia/nemotron-3.5", provider="openai") == "nvidia/nemotron-3.5"
    assert format_model_display_name("openai / openai/gpt-oss-120b", provider="openai") == "gpt-oss-120b"
    assert format_model_display_name("ollama / gemma4:e2b") == "gemma4:e2b"
    assert format_model_display_name(None) == ""
    assert format_model_display_name("   ") == ""


def test_model_item_strips_provider_from_label() -> None:
    """ModelItem should display only the model name in its label."""
    from nexus_tui.app.ui.widgets import ModelItem

    item1 = ModelItem("test-1", "openai / gpt-4o-mini", selected=False)
    assert "openai" not in item1.label_text
    assert "gpt-4o-mini" in item1.label_text

    item2 = ModelItem("test-2", "anthropic / claude-3-5-sonnet", selected=True)
    assert "anthropic" not in item2.label_text
    assert "claude-3-5-sonnet" in item2.label_text
    assert "(selected)" in item2.label_text


def test_show_model_picker_populates_models_without_provider() -> None:
    """_show_model_picker should strip provider from displayed options."""
    import asyncio
    from textual.widgets import ListView

    app = NexusTUI(_settings())

    models_payload = [
        {
            "id": "m1",
            "provider": "openai",
            "model": "gpt-5.3-codex",
            "label": "openai / gpt-5.3-codex",
            "available": True,
        },
        {
            "id": "m2",
            "provider": "openai",
            "model": "nvidia/nemotron-120b",
            "label": "openai / nvidia/nemotron-120b",
            "available": False,
        },
        {
            "id": "m3",
            "provider": "anthropic",
            "model": "claude-sonnet",
            "label": "anthropic / claude-sonnet",
            "available": True,
        },
    ]

    async def run_test() -> None:
        async def check_health() -> None:
            return None

        async def fetch_available_models() -> dict:
            return {"selected_model": "m1", "models": models_payload}

        app._check_health = check_health  # type: ignore
        app._fetch_available_models = fetch_available_models  # type: ignore
        app.settings.poll_seconds = 3600
        app.settings.refresh_seconds = 3600
        app.settings.healthcheck_seconds = 3600

        async with app.run_test() as pilot:
            await app._show_model_picker(models=models_payload, selected_model="m1")
            await pilot.pause()

            model_list = app.query_one("#model-list", ListView)
            assert len(model_list.children) == 3

            plain_labels = [child.children[0].render().plain for child in model_list.children]
            assert all(label.startswith("\u25cf ") for label in plain_labels)
            assert "openai / " not in plain_labels[0]
            assert "gpt-5.3-codex" in plain_labels[0]
            assert "(selected)" in plain_labels[0]

            assert "openai / " not in plain_labels[1]
            assert "nvidia/nemotron-120b" in plain_labels[1]

            assert "anthropic / " not in plain_labels[2]
            assert "claude-sonnet" in plain_labels[2]
            from textual.color import Color

            from nexus_tui.app.shared import ERROR_COLOR, HIGHLIGHT

            first_row = model_list.children[0].children[0].render()
            second_row = model_list.children[1].children[0].render()
            assert first_row.spans[0].style.foreground == Color.parse(HIGHLIGHT)
            assert second_row.spans[0].style.foreground == Color.parse(ERROR_COLOR)
            app.client = None

    asyncio.run(run_test())


def test_question_item_recommended_highlight_color() -> None:
    """Recommended question option should include the tag styled in the highlight color."""
    from nexus_tui.app.shared import highlight
    from nexus_tui.app.ui.widgets import QuestionItem

    item_recommended = QuestionItem("Deploy now", recommended=True)
    label_widget = item_recommended._pending_children[0]
    rendered_text = label_widget.render()
    assert "(Recommended)" in rendered_text.plain
    styles = [str(span.style) for span in rendered_text.spans]
    assert any(highlight in s for s in styles)
    assert not any("#f0abfc" in s for s in styles)

    item_not_recommended = QuestionItem("Deploy later", recommended=False)
    not_rec_label = item_not_recommended._pending_children[0]
    assert "(Recommended)" not in not_rec_label.render().plain


def test_model_picker_is_not_rebuilt_when_content_is_unchanged() -> None:
    """Re-prompting with identical content must not churn (and prune) list rows.

    A context-window failure re-prompts the picker on every poll; rebuilding
    identical content let a click land on an already-pruned row and crashed
    the list view.
    """
    import asyncio

    from textual.widgets import ListView

    models_payload = [
        {"id": "m1", "provider": "openai", "model": "gpt-5.3-codex", "label": "", "available": True},
        {"id": "m2", "provider": "anthropic", "model": "claude-sonnet", "label": "", "available": True},
    ]

    async def run_test() -> None:
        app = NexusTUI(_settings())

        async def check_health() -> None:
            return None

        async def fetch_available_models() -> dict:
            return {"selected_model": "m1", "models": models_payload}

        app._check_health = check_health  # type: ignore
        app._fetch_available_models = fetch_available_models  # type: ignore
        app.settings.poll_seconds = 3600
        app.settings.refresh_seconds = 3600
        app.settings.healthcheck_seconds = 3600

        async with app.run_test() as pilot:
            await app._show_model_picker(models=models_payload, selected_model="m1")
            await pilot.pause()
            model_list = app.query_one("#model-list", ListView)
            first_rows = list(model_list.children)

            await app._show_model_picker(models=models_payload, selected_model="m1")
            await pilot.pause()
            assert list(model_list.children) == first_rows

            # Availability is refreshed in place, so a flip must not rebuild rows.
            flipped = [dict(model, available=False) for model in models_payload]
            await app._show_model_picker(models=flipped, selected_model="m1")
            await pilot.pause()
            assert list(model_list.children) == first_rows

            # Added models do change the content, so the picker must rebuild.
            grown = models_payload + [
                {"id": "m3", "provider": "ollama", "model": "qwen", "label": "", "available": True}
            ]
            await app._show_model_picker(models=grown, selected_model="m1")
            await pilot.pause()
            assert len(model_list.children) == 3
            app.client = None

    asyncio.run(run_test())


def test_list_view_ignores_click_on_pruned_row() -> None:
    """A click landing on a row removed by a rebuild must not crash the list."""
    import asyncio

    from textual.widgets import ListView
    from textual.widgets._list_item import ListItem

    async def run_test() -> None:
        app = NexusTUI(_settings())

        async def check_health() -> None:
            return None

        async def fetch_available_models() -> dict:
            return {"selected_model": None, "models": []}

        app._check_health = check_health  # type: ignore
        app._fetch_available_models = fetch_available_models  # type: ignore
        app.settings.poll_seconds = 3600
        app.settings.refresh_seconds = 3600
        app.settings.healthcheck_seconds = 3600

        async with app.run_test() as pilot:
            await pilot.pause()
            job_list = app.query_one("#job-list", ListView)
            job_list.append(JobItem("pruned-job", "old row"))
            await pilot.pause()
            stale = job_list.children[0]
            await stale.remove()
            await pilot.pause()

            # This used to raise ValueError: <item> is not in list.
            job_list._on_list_item__child_clicked(ListItem._ChildClicked(stale))
            await pilot.pause()
            assert app._exception is None
            app.client = None

    asyncio.run(run_test())
