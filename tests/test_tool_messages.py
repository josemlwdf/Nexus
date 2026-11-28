"""Tests for Handy Coder tool-usage system message formatting and loop integration."""

from __future__ import annotations

import asyncio
import json
from rich.text import Text

from agent_backend.app.agent.tool_messages import (
    MAX_PARAM_LENGTH,
    format_tool_usage_system_message,
)
import agent_backend.app.agent.loop as loop
from agent_backend.app.agent.loop import run_agent_loop


def test_root_tools_formatting() -> None:
    """It should format all 4 root Handy Coder tools."""
    # 1. discover_tools
    msg = format_tool_usage_system_message("discover_tools", {"query": "python tests"})
    assert "discover_tools" in msg
    assert "python tests" in msg
    assert "[bold #7F64AF]python tests[/]" in msg

    # 2. get_capabilities
    msg = format_tool_usage_system_message("get_capabilities", {})
    assert "get_capabilities" in msg
    assert "capabilities" in msg

    # 3. get_tool_details
    msg = format_tool_usage_system_message("get_tool_details", {"tool_name": "read_files"})
    assert "get_tool_details" in msg
    assert "read_files" in msg
    assert "[bold #7F64AF]read_files[/]" in msg

    # 4. invoke_tool directly with generic arguments
    msg = format_tool_usage_system_message("invoke_tool", {})
    assert "invoke_tool" in msg


def test_scratchpad_tool_notice_shows_bounded_update_snippet() -> None:
    message = format_tool_usage_system_message(
        "update_task_context", {"content": "private task notes"}
    )
    assert Text.from_markup(message).plain == (
        "NEXUS used native-tool / update_task_context: private task notes"
    )

    long_message = format_tool_usage_system_message(
        "update_task_context", {"content": "x" * 200}
    )
    plain = Text.from_markup(long_message).plain
    snippet = plain.rsplit(": ", 1)[1]
    assert len(snippet) == 100
    assert snippet.endswith("...")


def test_nested_invoke_tool_dispatch() -> None:
    """It should unwrap invoke_tool and format the nested tool with its main parameter."""
    msg = format_tool_usage_system_message(
        "invoke_tool",
        {
            "tool_name": "read_files",
            "arguments": {"paths": ["agent_backend/app/worker.py"]},
        },
    )
    assert "read_files" in msg
    nested_text = Text.from_markup(msg).plain
    assert nested_text.startswith("NEXUS used native-tool / read_files:")
    assert "agent_backend/app/worker.py" in nested_text


def test_nested_invoke_tool_native_tool_formatting() -> None:
    """It should unwrap invoke_tool for native tools and format as native-tool."""
    msg = format_tool_usage_system_message(
        "invoke_tool",
        {
            "tool_name": "update_task_context",
            "arguments": {"content": "saved notes"},
        },
    )
    assert "update_task_context" in msg
    nested_text = Text.from_markup(msg).plain
    assert nested_text.startswith("NEXUS used native-tool / update_task_context: saved notes")


def test_native_mcp_event_uses_native_tool_label() -> None:
    message = format_tool_usage_system_message(
        '["nexus-native", "git_manage"]', {"action": "status"}
    )
    assert Text.from_markup(message).plain == (
        "NEXUS used native-tool / git_manage: status"
    )


def test_legacy_json_array_tool_name_is_normalized() -> None:
    msg = format_tool_usage_system_message(
        '["discover_tools"]', {"query": "filesystem search"}
    )
    assert "discover_tools" in msg
    assert "filesystem search" in msg
    assert "all tools" not in msg


def test_core_file_tools_highlighting() -> None:
    """It should format read_files, apply_edits, and create_file with highlighted paths."""
    # read_files with list of paths
    msg_read = format_tool_usage_system_message("read_files", {"paths": ["a.py", "b.py"]})
    assert "read_files" in msg_read
    assert "[\"a.py\", \"b.py\"]" in msg_read

    # apply_edits
    msg_edit = format_tool_usage_system_message("apply_edits", {"path": "src/module.py"})
    assert "apply_edits" in msg_edit
    assert "src/module.py" in msg_edit

    # create_file
    msg_create = format_tool_usage_system_message("create_file", {"path": "docs/guide.md"})
    assert "create_file" in msg_create
    assert "docs/guide.md" in msg_create


def test_terminal_exec_truncation_to_150_chars() -> None:
    """It should highlight the command and truncate it to 150 chars when longer."""
    short_cmd = "pytest tests/test_tool_messages.py"
    msg_short = format_tool_usage_system_message("terminal_exec", {"command": short_cmd})
    assert "terminal_exec" in msg_short
    assert f"[bold #7F64AF]{short_cmd}[/]" in msg_short

    long_cmd = "echo " + ("x" * 200)
    msg_long = format_tool_usage_system_message("terminal_exec", {"command": long_cmd})
    expected_truncated = long_cmd[:MAX_PARAM_LENGTH] + "..."
    assert expected_truncated in msg_long
    assert "[bold #7F64AF]" in msg_long


def test_search_and_find_tools() -> None:
    """It should format search_text and find_files properly."""
    msg_search = format_tool_usage_system_message("search_text", {"pattern": "def test_", "path": "tests/"})
    assert "search_text" in msg_search
    assert "[bold #7F64AF]tests/[/]" in msg_search

    msg_find = format_tool_usage_system_message("find_files", {"pattern": "*.py"})
    assert "find_files" in msg_find
    assert "[bold #7F64AF]*.py[/]" in msg_find


def test_all_registered_handy_coder_nested_tools() -> None:
    """Verify formatting for all remaining nested tools from Handy Coder catalog."""
    # code_get_diagnostics
    msg = format_tool_usage_system_message("code_get_diagnostics", {"path": "main.py"})
    assert "code_get_diagnostics" in msg and "main.py" in msg

    # run_tests
    msg = format_tool_usage_system_message("run_tests", {"target": "unit"})
    assert "run_tests" in msg and "unit" in msg

    # build_project
    msg = format_tool_usage_system_message("build_project", {"project_path": "."})
    assert "build_project" in msg and "." in msg

    # git_manage
    msg = format_tool_usage_system_message("git_manage", {"action": "status"})
    assert "git_manage" in msg and "status" in msg

    # web_search
    msg = format_tool_usage_system_message("web_search", {"query": "python async"})
    assert "web_search" in msg and "python async" in msg

    # capture_url_screenshot
    msg = format_tool_usage_system_message("capture_url_screenshot", {"url": "https://example.com"})
    assert "capture_url_screenshot" in msg and "https://example.com" in msg

    # code_intel
    msg = format_tool_usage_system_message("code_intel", {"action": "navigate", "query": "MySymbol"})
    assert "code_intel" in msg and "MySymbol" in msg

    # skills_manage
    msg = format_tool_usage_system_message("skills_manage", {"action": "list"})
    assert "skills_manage" in msg and "list" in msg

    # orchestrator
    msg = format_tool_usage_system_message("orchestrator", {"action": "bootstrap"})
    assert "orchestrator" in msg and "bootstrap" in msg

    # web_fetch_docs
    msg = format_tool_usage_system_message("web_fetch_docs", {"url": "https://docs.python.org"})
    assert "web_fetch_docs" in msg and "https://docs.python.org" in msg

    # subagent_manage
    msg = format_tool_usage_system_message("subagent_manage", {"action": "run", "role": "planner"})
    assert "subagent_manage" in msg and "run" in msg
    assert "role=" not in msg


def test_special_characters_are_escaped_for_rich() -> None:
    """Special characters like [brackets] in paths or commands should not break Rich markup."""
    funky_path = "src/[module]/test[1].py"
    msg = format_tool_usage_system_message("read_files", {"path": funky_path})
    # Should parse into a Rich Text without raising MarkupError
    rich_text = Text.from_markup(msg)
    assert funky_path in rich_text.plain


def test_tool_notice_uses_provider_tool_and_value_without_parameter_name() -> None:
    msg = format_tool_usage_system_message(
        '["custom provider", "[literal_tool]"]', {"config_path": "lint.json"}
    )
    # The encoded identifier is a server/tool pair; markup metacharacters stay literal.
    rich_text = Text.from_markup(msg)
    assert rich_text.plain == "NEXUS used custom provider / [literal_tool]: lint.json"
    assert "config_path" not in rich_text.plain
    assert "[bold #7F64AF]NEXUS[/]" in msg
    assert "[bold #95EC00]custom provider[/]" in msg
    assert "[bold #95EC00]\\[literal_tool][/" in msg
    assert "[bold #7F64AF]lint.json[/]" in msg

    no_args = Text.from_markup(format_tool_usage_system_message("plain_tool", {}))
    assert no_args.plain == "NEXUS used nativetool / plain_tool: no parameters"


def test_agent_loop_registers_system_message_and_filters_for_litellm(monkeypatch) -> None:
    """It should register a system message in job history and keep LiteLLM request clean."""
    observed_requests: list[dict] = []

    step = 0

    def fake_completion(**kwargs):
        nonlocal step
        observed_requests.append(kwargs)
        step += 1
        if step == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps({
                                            "tool_name": "read_files",
                                            "arguments": {"paths": ["nexus.py"]},
                                        }),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "File nexus.py has been inspected.",
                    }
                }
            ]
        }

    monkeypatch.setattr(loop, "completion", fake_completion)

    def fake_executor(name, args):
        assert name == "invoke_tool"
        assert args["tool_name"] == "read_files"
        return {"content": "print('hello')"}

    result = run_agent_loop(
        prompt="Inspect nexus.py",
        history=[{"role": "user", "content": "Inspect nexus.py"}],
        mcp_tools=["get_capabilities", "get_tool_details", "invoke_tool"],
        tool_executor=fake_executor,
    )

    assert result["status"] == "completed"
    history = result["history"]

    # History should contain user, assistant (tool_calls), system (tool_usage), tool (result), assistant
    system_msgs = [m for m in history if m.get("role") == "system" and m.get("system_type") == "tool_usage"]
    assert len(system_msgs) == 1
    assert "read_files" in system_msgs[0]["content"]
    assert "nexus.py" in system_msgs[0]["content"]

    # The second LiteLLM completion request must NOT contain the tool_usage system message
    assert len(observed_requests) == 2
    second_request_messages = observed_requests[1]["messages"]
    assert not any(m.get("system_type") == "tool_usage" for m in second_request_messages)


def test_agent_loop_groups_consecutive_tool_calls_in_one_system_message(monkeypatch) -> None:
    observed_requests: list[dict] = []
    step = 0

    def fake_completion(**kwargs):
        nonlocal step
        observed_requests.append(kwargs)
        step += 1
        if step == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call-read",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps({
                                            "tool_name": "read_files",
                                            "arguments": {"path": "nexus.py"},
                                        }),
                                    },
                                },
                                {
                                    "id": "call-test",
                                    "type": "function",
                                    "function": {
                                        "name": "invoke_tool",
                                        "arguments": json.dumps({
                                            "tool_name": "terminal_exec",
                                            "arguments": {"command": "pytest"},
                                        }),
                                    },
                                },
                            ],
                        }
                    }
                ]
            }
        return {
            "choices": [
                {"message": {"role": "assistant", "content": "Done."}}
            ]
        }

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="Inspect and test",
        history=[{"role": "user", "content": "Inspect and test"}],
        mcp_tools=["get_capabilities", "get_tool_details", "invoke_tool"],
        tool_executor=lambda name, args: {"content": f"private result for {args['tool_name']}"},
    )

    assert result["status"] == "completed"
    history = result["history"]
    system_msgs = [
        item
        for item in history
        if item.get("role") == "system" and item.get("system_type") == "tool_usage"
    ]
    assert len(system_msgs) == 1
    assert "read_files" in system_msgs[0]["content"]
    assert "terminal_exec" in system_msgs[0]["content"]
    tool_results = [item for item in history if item.get("role") == "tool"    ]
    assert len(tool_results) == 2
    assert "private result for read_files" in tool_results[0]["content"]
    assert "private result for terminal_exec" in tool_results[1]["content"]
    second_request_messages = observed_requests[1]["messages"]
    assert not any(item.get("system_type") == "tool_usage" for item in second_request_messages)
    assert [item.get("role") for item in second_request_messages][-2:] == ["tool", "tool"]
    assert "private result for read_files" in second_request_messages[-2]["content"]
    assert "private result for terminal_exec" in second_request_messages[-1]["content"]


def test_agent_loop_groups_tool_notices_across_multiple_rounds(monkeypatch) -> None:
    step = 0

    def fake_completion(**kwargs):
        nonlocal step
        step += 1
        if step <= 2:
            nested_name = "read_files" if step == 1 else "terminal_exec"
            nested_arguments = (
                {"path": "nexus.py"}
                if nested_name == "read_files"
                else {"command": "pytest"}
            )
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": f"call-{step}",
                                    "type": "function",
                                    "function": {
                                    "name": "invoke_tool",
                                    "arguments": json.dumps({
                                        "tool_name": nested_name,
                                        "arguments": nested_arguments,
                                    }),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Done."}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="Inspect and test",
        history=[{"role": "user", "content": "Inspect and test"}],
        mcp_tools=["get_capabilities", "get_tool_details", "invoke_tool"],
        tool_executor=lambda name, args: {"content": f"private result for {args['tool_name']}"},
    )

    assert result["status"] == "completed"
    system_msgs = [
        item
        for item in result["history"]
        if item.get("role") == "system" and item.get("system_type") == "tool_usage"
    ]
    assert len(system_msgs) == 1
    assert "read_files" in system_msgs[0]["content"]
    assert "terminal_exec" in system_msgs[0]["content"]


def test_tool_usage_events_start_new_group_after_user_or_assistant_text() -> None:
    boundaries = (
        {"role": "user", "content": "Please also inspect the tests."},
        {"role": "assistant", "content": "The first task is complete."},
    )
    for boundary in boundaries:
        messages = [
            {"role": "user", "content": "Inspect the project."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call-1"}],
            },
            {
                "role": "system",
                "content": "first notice",
                "system_type": "tool_usage",
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "result"},
            boundary,
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call-2",
                    "function": {"name": "read_files", "arguments": '{"path":"README.md"}'},
                }],
            },
            {"role": "tool", "tool_call_id": "call-2", "content": "result"},
        ]

        loop._append_tool_usage_event(
            messages,
            messages[-2]["tool_calls"][0],
            {"content": "result"},
        )

        system_msgs = [
            item
            for item in messages
            if item.get("role") == "system" and item.get("system_type") == "tool_usage"
        ]
        assert len(system_msgs) == 2
        assert system_msgs[0]["content"] == "first notice"
        assert system_msgs[1]["events"] == [{
            "tool_call_id": "call-2",
            "name": "read_files",
            "arguments": {"path": "README.md"},
            "status": "SUCCESS",
        }]


def test_tui_renders_compact_tool_result_cards(monkeypatch) -> None:
    """Render NEXUS tool cards while keeping tool result content private."""
    import asyncio
    from pathlib import Path
    from nexus_tui.app.ui.widgets import ConversationLog
    from nexus_tui.app.app import NexusTUI
    from nexus_tui.app.config import TUISettings

    settings = TUISettings(
        api_base_url="http://127.0.0.1:8000",
        poll_seconds=3600.0,
        refresh_seconds=3600.0,
        healthcheck_seconds=3600.0,
        max_consecutive_failures_before_disconnect=3,
        theme=None,
        config_file=Path("nexus_tui/tui.json"),
    )
    app = NexusTUI(settings)

    job = app._to_job_state(
        {
            "id": "job-12345",
            "status": "completed",
            "prompt": "Read file",
            "history": [
                {"role": "user", "content": "Read file"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "read-call",
                            "type": "function",
                            "function": {
                                "name": "read_files",
                                "arguments": json.dumps({"path": "nexus.py"}),
                            },
                        }
                    ],
                },
                {
                    "role": "system",
                    "content": "Agent used [bold #95EC00]read_files[/] to read file [bold #7F64AF]nexus.py[/]",
                    "system_type": "tool_usage",
                },
                {"role": "tool", "tool_call_id": "read-call", "content": "private result"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "discover-call",
                            "type": "function",
                            "function": {
                                "name": "discover_tools",
                                "arguments": json.dumps({"query": "filesystem"}),
                            },
                        }
                    ],
                },
                {
                    "role": "system",
                    "content": "Agent used [bold #95EC00]discover_tools[/] to discover tools matching [bold #7F64AF]filesystem list directory root workspace[/]",
                    "system_type": "tool_usage",
                },
                {"role": "tool", "tool_call_id": "discover-call", "content": "private result"},
                {"role": "user", "content": "Also locate the matching files."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "find-call",
                            "type": "function",
                            "function": {
                                "name": "find_files",
                                "arguments": json.dumps({"pattern": "*.py"}),
                            },
                        }
                    ],
                },
                {
                    "role": "system",
                    "content": "Agent used [bold #95EC00]find_files[/] to find files matching [bold #7F64AF]all files[/]",
                    "system_type": "tool_usage",
                },
                {"role": "tool", "tool_call_id": "find-call", "content": "private result"},
                {"role": "assistant", "content": "Done reading"},
            ],
        }
    )

    async def run_test() -> None:
        async def fake_health() -> None:
            return None

        async def fake_models() -> dict:
            return {"selected_model": None, "models": []}

        monkeypatch.setattr(app, "_check_health", fake_health)
        monkeypatch.setattr(app, "_fetch_available_models", fake_models)

        async with app.run_test() as pilot:
            app._render_job(job)
            await pilot.pause()

            log = app.query_one("#log-output", ConversationLog)
            assert len(log.text) > 0
            rendered_lines_text = log.text
            assert "read_files" in rendered_lines_text
            assert "nexus.py" in rendered_lines_text
            assert "discover_tools" in rendered_lines_text
            assert "find_files" in rendered_lines_text
            # Legacy notice records are ignored; tool results render compact
            # entries without sender labels.
            assert rendered_lines_text.count("NEXUS") >= 3
            assert "SYSTEM" not in rendered_lines_text
            app.client = None

    asyncio.run(run_test())


def test_tui_synthesizes_tool_calls_when_missing_system_message(monkeypatch) -> None:
    """If an assistant message had tool_calls but no system message was logged, TUI synthesizes it."""
    import asyncio
    from pathlib import Path
    from nexus_tui.app.ui.widgets import ConversationLog
    from nexus_tui.app.app import NexusTUI
    from nexus_tui.app.config import TUISettings

    settings = TUISettings(
        api_base_url="http://127.0.0.1:8000",
        poll_seconds=3600.0,
        refresh_seconds=3600.0,
        healthcheck_seconds=3600.0,
        max_consecutive_failures_before_disconnect=3,
        theme=None,
        config_file=Path("nexus_tui/tui.json"),
    )
    app = NexusTUI(settings)

    job = app._to_job_state(
        {
            "id": "legacy-job",
            "status": "completed",
            "prompt": "Run tests",
            "history": [
                {"role": "user", "content": "Run tests"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c-1",
                            "type": "function",
                            "function": {
                                "name": "terminal_exec",
                                "arguments": json.dumps({"command": "pytest -v"}),
                            },
                        },
                        {
                            "id": "c-2",
                            "type": "function",
                            "function": {
                                "name": "read_files",
                                "arguments": json.dumps({"path": "README.md"}),
                            },
                        },
                        {
                            "id": "c-3",
                            "type": "function",
                            "function": {
                                "name": json.dumps(["custom provider", "[literal_tool]"]),
                                "arguments": json.dumps({"config_path": "lint.json"}),
                            },
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "c-1", "content": "PRIVATE TEST OUTPUT"},
                {"role": "tool", "tool_call_id": "c-2", "content": "PRIVATE FILE CONTENT"},
                {"role": "tool", "tool_call_id": "c-3", "content": "PRIVATE LINT OUTPUT"},
                {"role": "assistant", "content": "All tests passed"},
            ],
        }
    )

    async def run_test() -> None:
        async def fake_health() -> None:
            return None

        async def fake_models() -> dict:
            return {"selected_model": None, "models": []}

        monkeypatch.setattr(app, "_check_health", fake_health)
        monkeypatch.setattr(app, "_fetch_available_models", fake_models)

        async with app.run_test() as pilot:
            app._render_job(job)
            await pilot.pause()

            log = app.query_one("#log-output", ConversationLog)
            rendered_lines_text = log.text
            assert "terminal_exec" in rendered_lines_text
            assert "pytest -v" in rendered_lines_text
            assert "read_files" in rendered_lines_text
            assert "README.md" in rendered_lines_text
            assert "custom provider" in rendered_lines_text
            assert "lint.json" in rendered_lines_text
            assert rendered_lines_text.count("NEXUS") >= 3
            assert "SYSTEM" not in rendered_lines_text
            assert "PRIVATE TEST OUTPUT" not in rendered_lines_text
            assert "PRIVATE FILE CONTENT" not in rendered_lines_text
            assert "PRIVATE LINT OUTPUT" not in rendered_lines_text
            app.client = None

    asyncio.run(run_test())


def test_copy_message_panel_strips_markup_for_system_messages(monkeypatch) -> None:
    """When preparing messages for the inline picker, markup is stripped to plain text."""
    from pathlib import Path
    from nexus_tui.app.app import NexusTUI
    from nexus_tui.app.config import TUISettings

    app = NexusTUI(
        TUISettings(
            api_base_url="http://127.0.0.1:8000",
            poll_seconds=1.0,
            refresh_seconds=1.0,
            healthcheck_seconds=1.0,
            max_consecutive_failures_before_disconnect=3,
            theme=None,
            config_file=Path("nexus_tui/tui.json"),
        )
    )
    app.active_job_id = "test-job"
    app.jobs["test-job"] = app._to_job_state(
        {
            "id": "test-job",
            "status": "completed",
            "prompt": "Prompt",
            "history": [
                {"role": "user", "content": "Prompt"},
                {
                    "role": "system",
                    "content": "Agent used [bold #95EC00]read_files[/] to read file [bold #7F64AF]src/main.py[/]",
                    "system_type": "tool_usage",
                },
                {"role": "tool", "tool_call_id": "call-1", "content": "PRIVATE TOOL OUTPUT"},
            ],
        }
    )

    async def run_test() -> None:
        async def check_health() -> None:
            return None

        async def fetch_available_models() -> dict:
            return {"selected_model": None, "models": []}

        monkeypatch.setattr(app, "_check_health", check_health)
        monkeypatch.setattr(app, "_fetch_available_models", fetch_available_models)
        async with app.run_test():
            app._open_copy_message_panel()
            items = app.query_one("#copy-message-list").children
            assert len(items) == 3
            system_entry = items[1]
            assert system_entry.message_text == "Agent used read_files to read file src/main.py"
            assert "[" not in system_entry.message_text
            assert "PRIVATE TOOL OUTPUT" not in " ".join(item.message_text for item in items)
            app.client = None

    asyncio.run(run_test())


def test_system_messages_use_highlight_color_and_omit_parameter_names() -> None:
    """Tools in system messages must use highlight color (#95EC00) and omit parameter names."""
    # Tool tag highlight check
    msg = format_tool_usage_system_message("read_files", {"paths": ["main.py"]})
    assert "[bold #95EC00]read_files[/]" in msg

    # Generic tool fallback: should omit parameter name
    msg_generic = format_tool_usage_system_message("custom_lint_tool", {"config_path": "lint.json"})
    assert "[bold #95EC00]custom_lint_tool[/]" in msg_generic
    assert "[bold #7F64AF]lint.json[/]" in msg_generic
    assert "config_path=" not in msg_generic

    # ask_question: should use highlight color and omit question= parameter name
    msg_q = format_tool_usage_system_message(
        "ask_question",
        {"question": "Proceed with deployment?", "options": ["yes", "no"], "recommended": "yes"},
    )
    assert "[bold #95EC00]ask_question[/]" in msg_q
    assert "[bold #7F64AF]Proceed with deployment?[/]" in msg_q
    assert "question=" not in msg_q


def test_tui_suppresses_question_answers_from_user(monkeypatch) -> None:
    """TUI conversation should not display answers from the user to questions."""
    import asyncio
    from pathlib import Path
    from nexus_tui.app.ui.widgets import ConversationLog
    from nexus_tui.app.app import NexusTUI
    from nexus_tui.app.config import TUISettings

    settings = TUISettings(
        api_base_url="http://127.0.0.1:8000",
        poll_seconds=3600.0,
        refresh_seconds=3600.0,
        healthcheck_seconds=3600.0,
        max_consecutive_failures_before_disconnect=3,
        theme=None,
        config_file=Path("nexus_tui/tui.json"),
    )
    app = NexusTUI(settings)

    job = app._to_job_state(
        {
            "id": "q-job",
            "status": "completed",
            "prompt": "Setup project",
            "history": [
                {"role": "user", "content": "Setup project"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-q1",
                            "type": "function",
                            "function": {
                                "name": "ask_question",
                                "arguments": json.dumps({
                                    "question": "Which template to use?",
                                    "options": ["FastAPI", "Flask"],
                                    "recommended": "FastAPI",
                                }),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-q1",
                    "content": "FastAPI",
                    "is_question_answer": True,
                },
                {"role": "assistant", "content": "Setting up project with FastAPI..."},
            ],
        }
    )

    async def run_test() -> None:
        async def fake_health() -> None:
            return None

        async def fake_models() -> dict:
            return {"selected_model": None, "models": []}

        monkeypatch.setattr(app, "_check_health", fake_health)
        monkeypatch.setattr(app, "_fetch_available_models", fake_models)

        async with app.run_test() as pilot:
            app._render_job(job)
            await pilot.pause()

            log = app.query_one("#log-output", ConversationLog)
            rendered_lines_text = log.text

            # The question is shown, while its answer remains hidden.
            assert "ask_question" in rendered_lines_text
            assert "Which template to use?" in rendered_lines_text

            # But the user's answer ('FastAPI' as a tool response bubble) should NOT be displayed
            # Note: 'Setting up project with FastAPI...' is in the assistant message, but there shouldn't be a TOOL panel with 'FastAPI'
            assert "TOOL" not in rendered_lines_text

            # The subsequent assistant content must still be rendered
            assert "Setting up project with FastAPI..." in rendered_lines_text
            app.client = None

    asyncio.run(run_test())


def test_copy_message_panel_suppresses_question_answers_from_user(monkeypatch) -> None:
    """The inline copy picker should exclude question answers from the user."""
    from pathlib import Path
    from nexus_tui.app.app import NexusTUI
    from nexus_tui.app.config import TUISettings

    app = NexusTUI(
        TUISettings(
            api_base_url="http://127.0.0.1:8000",
            poll_seconds=1.0,
            refresh_seconds=1.0,
            healthcheck_seconds=1.0,
            max_consecutive_failures_before_disconnect=3,
            theme=None,
            config_file=Path("nexus_tui/tui.json"),
        )
    )
    app.active_job_id = "job-with-question"
    app.jobs["job-with-question"] = app._to_job_state(
        {
            "id": "job-with-question",
            "status": "completed",
            "prompt": "Pick DB",
            "history": [
                {"role": "user", "content": "Pick DB"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "q-db",
                            "type": "function",
                            "function": {
                                "name": "ask_question",
                                "arguments": json.dumps({
                                    "question": "Which DB?",
                                    "options": ["PostgreSQL", "SQLite"],
                                    "recommended": "SQLite",
                                }),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "q-db",
                    "content": "PostgreSQL",
                    "is_question_answer": True,
                },
                {"role": "assistant", "content": "Configuring PostgreSQL database."},
            ],
        }
    )

    async def run_test() -> None:
        async def check_health() -> None:
            return None

        async def fetch_available_models() -> dict:
            return {"selected_model": None, "models": []}

        monkeypatch.setattr(app, "_check_health", check_health)
        monkeypatch.setattr(app, "_fetch_available_models", fetch_available_models)
        async with app.run_test():
            app._open_copy_message_panel()
            contents = [
                item.message_text
                for item in app.query_one("#copy-message-list").children
            ]
            # Keep the prompt and assistant response, but omit the question-answer tool result.
            assert "Pick DB" in contents
            assert "Configuring PostgreSQL database." in contents
            assert "PostgreSQL" not in contents
            app.client = None

    asyncio.run(run_test())
