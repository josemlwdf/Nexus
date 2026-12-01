"""Regression tests for the large-paste file redirect feature."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

import pytest

from nexus_tui.app.app import NexusTUI
from nexus_tui.app.config import TUISettings
from nexus_tui.app.ui.widgets import PromptTextArea, _LARGE_PASTE_THRESHOLD
from textual.events import Paste


def _settings() -> TUISettings:
    return TUISettings(
        api_base_url="http://127.0.0.1:8000",
        poll_seconds=3600,
        refresh_seconds=3600,
        healthcheck_seconds=3600,
        max_consecutive_failures_before_disconnect=3,
        theme=None,
        config_file=Path("nexus_tui/tui.json"),
    )


def _disable_startup_requests(app: NexusTUI, monkeypatch) -> None:
    async def check_health() -> None:
        return None

    async def fetch_available_models() -> dict:
        return {"selected_model": None, "models": []}

    monkeypatch.setattr(app, "_check_health", check_health)
    monkeypatch.setattr(app, "_fetch_available_models", fetch_available_models)


def _large_text(n: int = _LARGE_PASTE_THRESHOLD) -> str:
    return "\n".join(f"line {i}" for i in range(n))


# ---------------------------------------------------------------------------
# Unit tests for create_paste_file
# ---------------------------------------------------------------------------


def test_create_paste_file_writes_content(tmp_path: Path) -> None:
    app = NexusTUI(_settings())
    app.startup_directory = str(tmp_path)
    content = _large_text(10)

    path = app.create_paste_file(content)

    assert Path(path).read_text(encoding="utf-8") == content


def test_create_paste_file_creates_pastes_directory(tmp_path: Path) -> None:
    app = NexusTUI(_settings())
    app.startup_directory = str(tmp_path)
    pastes_dir = tmp_path / ".nexus" / "pastes"
    assert not pastes_dir.exists()

    app.create_paste_file("some text")

    assert pastes_dir.is_dir()


def test_create_paste_file_path_is_inside_nexus_pastes(tmp_path: Path) -> None:
    app = NexusTUI(_settings())
    app.startup_directory = str(tmp_path)
    expected_prefix = str(tmp_path / ".nexus" / "pastes" / "paste_")

    path = app.create_paste_file("x")

    assert path.startswith(expected_prefix)
    assert path.endswith(".txt")


def test_create_paste_file_each_call_produces_unique_path(tmp_path: Path) -> None:
    app = NexusTUI(_settings())
    app.startup_directory = str(tmp_path)

    path_a = app.create_paste_file("first")
    path_b = app.create_paste_file("second")

    assert path_a != path_b


# ---------------------------------------------------------------------------
# Unit tests for _cleanup_old_paste_files
# ---------------------------------------------------------------------------


def test_cleanup_removes_files_older_than_24h(tmp_path: Path) -> None:
    app = NexusTUI(_settings())
    app.startup_directory = str(tmp_path)
    old_file = app.create_paste_file("old content")
    # backdate mtime by 25 hours
    old_mtime = time.time() - (25 * 3600)
    os.utime(old_file, (old_mtime, old_mtime))

    app._cleanup_old_paste_files()

    assert not Path(old_file).exists()


def test_cleanup_keeps_recent_files(tmp_path: Path) -> None:
    app = NexusTUI(_settings())
    app.startup_directory = str(tmp_path)
    recent_file = app.create_paste_file("recent content")

    app._cleanup_old_paste_files()

    assert Path(recent_file).exists()


def test_cleanup_is_noop_when_directory_missing(tmp_path: Path) -> None:
    app = NexusTUI(_settings())
    app.startup_directory = str(tmp_path)
    # .nexus/pastes does not exist
    app._cleanup_old_paste_files()  # must not raise


def test_cleanup_only_removes_paste_txt_files(tmp_path: Path) -> None:
    """Files not matching paste_*.txt should be untouched."""
    app = NexusTUI(_settings())
    app.startup_directory = str(tmp_path)
    pastes_dir = tmp_path / ".nexus" / "pastes"
    pastes_dir.mkdir(parents=True)
    other = pastes_dir / "notes.txt"
    other.write_text("keep me")
    old_mtime = time.time() - (25 * 3600)
    os.utime(other, (old_mtime, old_mtime))

    app._cleanup_old_paste_files()

    assert other.exists()


# ---------------------------------------------------------------------------
# Integration tests with Textual harness
# ---------------------------------------------------------------------------


def test_large_paste_inserts_placeholder_in_widget(monkeypatch, tmp_path: Path) -> None:
    async def run() -> None:
        app = NexusTUI(_settings())
        app.startup_directory = str(tmp_path)
        _disable_startup_requests(app, monkeypatch)

        async with app.run_test() as pilot:
            prompt = app.query_one("#command-input", PromptTextArea)
            prompt.focus()
            await pilot.pause()

            large = _large_text(_LARGE_PASTE_THRESHOLD)
            prompt.on_paste(Paste(text=large))
            await pilot.pause()

            assert prompt.text == f"[Pasted text: +{_LARGE_PASTE_THRESHOLD} lines]"
            app.client = None

    asyncio.run(run())


def test_large_paste_sets_paste_file_attribute(monkeypatch, tmp_path: Path) -> None:
    async def run() -> None:
        app = NexusTUI(_settings())
        app.startup_directory = str(tmp_path)
        _disable_startup_requests(app, monkeypatch)

        async with app.run_test() as pilot:
            prompt = app.query_one("#command-input", PromptTextArea)
            prompt.focus()
            await pilot.pause()

            prompt.on_paste(Paste(text=_large_text(_LARGE_PASTE_THRESHOLD)))
            await pilot.pause()

            assert prompt._paste_file is not None
            assert Path(prompt._paste_file).exists()
            app.client = None

    asyncio.run(run())


def test_large_paste_file_contains_original_text(monkeypatch, tmp_path: Path) -> None:
    async def run() -> None:
        app = NexusTUI(_settings())
        app.startup_directory = str(tmp_path)
        _disable_startup_requests(app, monkeypatch)

        content = _large_text(8)
        async with app.run_test() as pilot:
            prompt = app.query_one("#command-input", PromptTextArea)
            prompt.focus()
            await pilot.pause()

            prompt.on_paste(Paste(text=content))
            await pilot.pause()

            assert Path(prompt._paste_file).read_text(encoding="utf-8") == content
            app.client = None

    asyncio.run(run())


def test_small_paste_inserts_text_normally(monkeypatch, tmp_path: Path) -> None:
    async def run() -> None:
        app = NexusTUI(_settings())
        app.startup_directory = str(tmp_path)
        _disable_startup_requests(app, monkeypatch)

        small = "\n".join(f"line {i}" for i in range(_LARGE_PASTE_THRESHOLD - 1))
        async with app.run_test() as pilot:
            prompt = app.query_one("#command-input", PromptTextArea)
            prompt.focus()
            await pilot.pause()

            prompt.on_paste(Paste(text=small))
            await pilot.pause()

            assert prompt.text == small
            assert prompt._paste_file is None
            app.client = None

    asyncio.run(run())


def test_submit_with_large_paste_sends_file_reference(monkeypatch, tmp_path: Path) -> None:
    async def run() -> None:
        app = NexusTUI(_settings())
        app.startup_directory = str(tmp_path)
        _disable_startup_requests(app, monkeypatch)

        submitted: list[str] = []
        original_submit = app.submit_prompt_text

        def capture_submit(text: str) -> None:
            submitted.append(text)

        monkeypatch.setattr(app, "submit_prompt_text", capture_submit)

        async with app.run_test() as pilot:
            prompt = app.query_one("#command-input", PromptTextArea)
            prompt.focus()
            await pilot.pause()

            prompt.on_paste(Paste(text=_large_text(_LARGE_PASTE_THRESHOLD)))
            await pilot.pause()

            paste_file = prompt._paste_file
            prompt.action_submit_prompt()
            await pilot.pause()

            assert len(submitted) == 1
            assert paste_file in submitted[0]
            assert "[Pasted text file:" in submitted[0]
            assert "[Pasted text: +" not in submitted[0]
            app.client = None

    asyncio.run(run())


def test_submit_clears_paste_state(monkeypatch, tmp_path: Path) -> None:
    async def run() -> None:
        app = NexusTUI(_settings())
        app.startup_directory = str(tmp_path)
        _disable_startup_requests(app, monkeypatch)
        monkeypatch.setattr(app, "submit_prompt_text", lambda text: None)

        async with app.run_test() as pilot:
            prompt = app.query_one("#command-input", PromptTextArea)
            prompt.focus()
            await pilot.pause()

            prompt.on_paste(Paste(text=_large_text(_LARGE_PASTE_THRESHOLD)))
            await pilot.pause()
            assert prompt._paste_file is not None

            prompt.action_submit_prompt()
            await pilot.pause()

            assert prompt._paste_file is None
            assert prompt._paste_placeholder == ""
            app.client = None

    asyncio.run(run())


def test_placeholder_replaced_when_mixed_with_user_text(monkeypatch, tmp_path: Path) -> None:
    """User types a prefix, pastes large text, types a suffix — only placeholder is swapped."""
    async def run() -> None:
        app = NexusTUI(_settings())
        app.startup_directory = str(tmp_path)
        _disable_startup_requests(app, monkeypatch)

        submitted: list[str] = []
        monkeypatch.setattr(app, "submit_prompt_text", lambda t: submitted.append(t))

        async with app.run_test() as pilot:
            prompt = app.query_one("#command-input", PromptTextArea)
            prompt.focus()
            await pilot.pause()

            await pilot.press(*list("prefix "))
            prompt.on_paste(Paste(text=_large_text(_LARGE_PASTE_THRESHOLD)))
            await pilot.pause()
            await pilot.press(*list(" suffix"))
            await pilot.pause()

            paste_file = prompt._paste_file
            prompt.action_submit_prompt()
            await pilot.pause()

            assert len(submitted) == 1
            result = submitted[0]
            assert "prefix" in result
            assert "suffix" in result
            assert paste_file in result
            assert "[Pasted text: +" not in result
            app.client = None

    asyncio.run(run())


def test_line_count_in_placeholder_matches_actual_lines(monkeypatch, tmp_path: Path) -> None:
    async def run() -> None:
        app = NexusTUI(_settings())
        app.startup_directory = str(tmp_path)
        _disable_startup_requests(app, monkeypatch)

        line_count = 12
        async with app.run_test() as pilot:
            prompt = app.query_one("#command-input", PromptTextArea)
            prompt.focus()
            await pilot.pause()

            prompt.on_paste(Paste(text=_large_text(line_count)))
            await pilot.pause()

            assert f"+{line_count} lines" in prompt.text
            app.client = None

    asyncio.run(run())
