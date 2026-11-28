"""Regression coverage for persisted tool outcome history rendering."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from rich.text import Text

from nexus_tui.app.app import NexusTUI
from nexus_tui.app.config import TUISettings
from nexus_tui.app.shared import ERROR_COLOR, highlight


def _app() -> NexusTUI:
    return NexusTUI(
        TUISettings(
            api_base_url="http://127.0.0.1:8000",
            poll_seconds=3600.0,
            refresh_seconds=3600.0,
            healthcheck_seconds=3600.0,
            max_consecutive_failures_before_disconnect=3,
            theme=None,
            config_file=Path("nexus_tui/tui.json"),
        )
    )


def _tool_call(call_id: str, command: str = "python --version") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "terminal_exec",
            "arguments": json.dumps({"command": command, "cwd": "/tmp/project"}),
        },
    }


def test_persisted_events_render_once_by_id_and_hide_raw_results(monkeypatch) -> None:
    """Same-looking calls stay separate, and error_code renders as ERROR."""
    app = _app()
    history = [
        {"role": "user", "content": "Check this project"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "capabilities",
                    "type": "function",
                    "function": {"name": "get_capabilities", "arguments": "{}"},
                },
                _tool_call("call-error"),
                _tool_call("call-ok"),
                {
                    "id": "scratchpad-call",
                    "type": "function",
                    "function": {
                        "name": "update_scratchpad",
                        "arguments": json.dumps({"content": "[stored in job scratchpad]"}),
                    },
                },
            ],
        },
        {"role": "tool", "tool_call_id": "capabilities", "content": json.dumps({"tools": ["terminal_exec"]})},
        {"role": "tool", "tool_call_id": "call-error", "content": json.dumps({"error_code": "cwd_missing", "stdout": "PRIVATE ERROR BODY"})},
        {
            "role": "system",
            "system_type": "tool_usage",
            "events": [
                {"tool_call_id": "capabilities", "name": "get_capabilities", "arguments": {}, "status": "SUCCESS"},
                {"tool_call_id": "call-error", "name": "terminal_exec", "arguments": {"command": "python --version", "cwd": "/tmp/project"}, "status": "ERROR"},
                {"tool_call_id": "call-ok", "name": "terminal_exec", "arguments": {"command": "python --version", "cwd": "/tmp/project"}, "status": "SUCCESS"},
            ],
        },
        {"role": "tool", "tool_call_id": "call-ok", "content": json.dumps({"exit_code": 0, "stdout": "PRIVATE SUCCESS BODY"})},
        {"role": "tool", "tool_call_id": "scratchpad-call", "content": json.dumps({"status": "updated", "characters": 15})},
        {
            "role": "system",
            "system_type": "tool_usage",
            "events": [
                {
                    "tool_call_id": "scratchpad-call",
                    "name": "update_scratchpad",
                    "arguments": {"content": "Decision: retain SQLite"},
                    "status": "SUCCESS",
                }
            ],
        },
        {"role": "assistant", "content": "Done"},
    ]
    job = app._to_job_state({"id": "persisted", "status": "completed", "prompt": "Check this project", "history": history})
    rendered: list[Text | str] = []
    original = app._write_log_message

    def capture(log, message, **kwargs):
        rendered.append(message)
        return original(log, message, **kwargs)

    monkeypatch.setattr(app, "_write_log_message", capture)

    async def render() -> None:
        async def no_health():
            return None

        async def no_models():
            return {"selected_model": None, "models": []}

        monkeypatch.setattr(app, "_check_health", no_health)
        monkeypatch.setattr(app, "_fetch_available_models", no_models)
        async with app.run_test() as pilot:
            app._render_job(job)
            await pilot.pause()
            app.client = None

    asyncio.run(render())

    tool_panels = [
        msg
        for msg in rendered
        if isinstance(msg, Text) and "● " in msg.plain and "get_capabilities" in msg.plain
    ]
    assert len(tool_panels) == 1
    panel = tool_panels[0]
    body = panel.plain
    assert "SYSTEM" not in body
    assert "SUCCESS" not in body
    assert "ERROR" not in body
    assert body.count("get_capabilities") == 1
    assert body.count("terminal_exec") == 2
    assert body.count("● ") == 4
    assert body.count("python --version") == 2
    assert "native-tool / update_scratchpad: Decision: retain SQLite" in body
    assert "PRIVATE ERROR BODY" not in body
    assert "PRIVATE SUCCESS BODY" not in body

    icon_styles = [
        span.style
        for span in panel.spans
        if panel.plain[span.start:span.end] == "● "
    ]
    assert icon_styles == [highlight, ERROR_COLOR, highlight, highlight]


def test_legacy_history_reconstructs_each_matched_outcome_once(monkeypatch) -> None:
    """Old notices are ignored; assistant calls and tool results match by ID."""
    app = _app()
    job = app._to_job_state(
        {
            "id": "legacy",
            "status": "completed",
            "prompt": "Inspect files",
            "history": [
                {"role": "user", "content": "Inspect files"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {
                        "id": "legacy-a",
                        "type": "function",
                        "function": {"name": "read_files", "arguments": json.dumps({"path": "README.md"})},
                    },
                    {
                        "id": "legacy-b",
                        "type": "function",
                        "function": {"name": "terminal_exec", "arguments": json.dumps({"command": "pytest"})},
                    },
                ]},
                {"role": "system", "system_type": "tool_usage", "content": "Agent used terminal_exec to run pytest"},
                {"role": "tool", "tool_call_id": "legacy-b", "content": json.dumps({"error_code": "pytest_failed", "stdout": "PRIVATE"})},
                {"role": "tool", "tool_call_id": "legacy-a", "content": json.dumps({"exit_code": 0, "stdout": "PRIVATE FILE"})},
                {"role": "assistant", "content": "Done"},
            ],
        }
    )
    rendered: list[Text | str] = []
    original = app._write_log_message

    def capture(log, message, **kwargs):
        rendered.append(message)
        return original(log, message, **kwargs)

    monkeypatch.setattr(app, "_write_log_message", capture)

    async def render() -> None:
        async def no_health():
            return None

        async def no_models():
            return {"selected_model": None, "models": []}

        monkeypatch.setattr(app, "_check_health", no_health)
        monkeypatch.setattr(app, "_fetch_available_models", no_models)
        async with app.run_test() as pilot:
            app._render_job(job)
            await pilot.pause()
            app.client = None

    asyncio.run(render())

    tool_panels = [
        msg
        for msg in rendered
        if isinstance(msg, Text) and "● " in msg.plain and "read_files" in msg.plain
    ]
    assert len(tool_panels) == 1
    panel = tool_panels[0]
    body = panel.plain
    assert "SUCCESS" not in body
    assert "ERROR" not in body
    assert body.count("read_files") == 1
    assert body.count("terminal_exec") == 1
    assert body.count("● ") == 2
    assert "PRIVATE" not in body
    all_plain = "\n".join(msg.plain if isinstance(msg, Text) else str(msg) for msg in rendered)
    assert "Agent used terminal_exec" not in all_plain

    icon_styles = [
        span.style
        for span in panel.spans
        if panel.plain[span.start:span.end] == "● "
    ]
    assert icon_styles == [ERROR_COLOR, highlight]
