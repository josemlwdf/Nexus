"""Focused tests for the independent Nexus doctor entry points."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import httpx

from doctor.doctor import prune_messages, run_doctor
from doctor.tools.py_compile_check import py_compile_check
from doctor.tools.terminal_exec import terminal_exec
from doctor.tools.scratchpad import scratchpad
from nexus_tui.app.app import NexusTUI
from nexus_tui.app.config import TUISettings
from nexus_tui.app.http.client import NexusHttpMixin
from nexus_tui.app.ui.widgets import ConversationLog


def test_doctor_uses_selected_credentials_handy_path_and_only_shell_tool(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "llm": [
                    {"id": "first", "provider": "openai", "model": "other"},
                    {
                        "id": "chosen",
                        "provider": "anthropic",
                        "model": "chosen-model",
                        "api_key_env": "DOCTOR_TEST_KEY",
                    },
                ],
                "selected_model": "chosen",
                "mcp": [
                    {
                        "name": "handy-coder",
                        "command": "/opt/handy-coder/.venv/bin/python",
                        "args": ["/opt/handy-coder/server.py", "--stdio"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DOCTOR_TEST_KEY", "configured-test-key")
    received = {}

    def fake_completion(**kwargs):
        received.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="diagnosis complete", tool_calls=None)
                )
            ]
        )

    result = run_doctor("diagnose", str(config_path), completion_fn=fake_completion)
    assert result == "diagnosis complete"
    assert received["model"] == "anthropic/chosen-model"
    assert received["api_key"] == "configured-test-key"
    assert [tool["function"]["name"] for tool in received["tools"]] == ["terminal_exec", "scratchpad", "py_compile_check"]
    assert [m["role"] for m in received["messages"]] == ["system", "system", "user"]
    system_prompt = received["messages"][0]["content"]
    assert "/opt/handy-coder/server.py" in system_prompt
    assert "--stdio" in system_prompt


def test_doctor_does_not_duplicate_provider_prefix(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({
            "llm": [{"id": "nvidia", "provider": "nvidia", "model": "nvidia/nemotron-test"}],
            "selected_model": "nvidia",
        }),
        encoding="utf-8",
    )
    received = {}

    def fake_completion(**kwargs):
        received.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None))])

    assert run_doctor("diagnose", str(config_path), completion_fn=fake_completion) == "ok"
    assert received["model"] == "nvidia/nemotron-test"


def test_standalone_cli_runs_outside_checkout_without_nexus_or_handy(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "llm": [
                    {
                        "id": "standalone",
                        "provider": "openai",
                        "model": "test-model",
                        "api_key": "configured-credential",
                    }
                ],
                "selected_model": "standalone",
                "mcp": [
                    {
                        "name": "handy-coder",
                        "command": "/missing/handy/python",
                        "args": ["/missing/handy/server.py"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    (stub_dir / "litellm.py").write_text(
        """from types import SimpleNamespace
def completion(**kwargs):
    assert kwargs['model'] == 'openai/test-model'
    assert kwargs['api_key'] == 'configured-credential'
    assert [tool['function']['name'] for tool in kwargs['tools']] == ['terminal_exec', 'scratchpad', 'py_compile_check']
    assert '/missing/handy/server.py' in kwargs['messages'][0]['content']
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='standalone ready', tool_calls=None))])
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["NEXUS_CONFIG_PATH"] = str(config_path)
    env["PYTHONPATH"] = str(stub_dir)
    process = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "doctor" / "doctor.py"), "diagnose"],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == "standalone ready"


def test_terminal_exec_supports_external_cwd_failures_invalid_cwd_and_timeout(tmp_path):
    external_directory = tmp_path / "outside-nexus"
    external_directory.mkdir()
    result = terminal_exec("pwd", cwd=str(external_directory))
    assert Path(result["stdout"].strip()).resolve() == external_directory.resolve()

    failed = terminal_exec("exit 17", cwd=str(external_directory))
    assert failed["exit_code"] == 17

    with pytest.raises(ValueError, match="working directory does not exist"):
        terminal_exec("pwd", cwd=str(external_directory / "missing"))

    timed_out = terminal_exec("sleep 1", cwd=str(external_directory), timeout_ms=20)
    assert timed_out["exit_code"] == 124
    assert "timed out" in timed_out["error"]


def test_scratchpad_read_replace_append_and_clean():
    original = scratchpad("read")["content"]
    try:
        exact_content = "literal $content\r\nsecond line\\n"
        assert scratchpad("replace", exact_content)['content'] == exact_content
        assert scratchpad("read")['content'] == exact_content
        assert scratchpad("append", "tail\r\n")['content'] == exact_content + "tail\r\n"
        assert scratchpad("clean")['content'] == ""
    finally:
        scratchpad("replace", original)


def test_each_doctor_request_starts_with_prompt_scratchpad_and_only_current_user(tmp_path, monkeypatch):
    import doctor.doctor as doctor_module

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"llm": [{"id": "m", "provider": "openai", "model": "m"}], "selected_model": "m"}), encoding="utf-8")
    scratch_contents = iter(["finding one", "finding two"])
    monkeypatch.setattr(doctor_module, "scratchpad", lambda action: {"content": next(scratch_contents)})
    requests = []

    def fake_completion(**kwargs):
        requests.append(kwargs["messages"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None))])

    assert run_doctor("first request", str(config_path), completion_fn=fake_completion) == "done"
    assert run_doctor("second request", str(config_path), completion_fn=fake_completion) == "done"
    assert len(requests) == 2
    assert [message["role"] for message in requests[0]] == ["system", "system", "user"]
    assert requests[0][1]["content"] == "Doctor scratchpad:\nfinding one"
    assert requests[0][2]["content"] == "first request"
    assert [message["role"] for message in requests[1]] == ["system", "system", "user"]
    assert requests[1][1]["content"] == "Doctor scratchpad:\nfinding two"
    assert requests[1][2]["content"] == "second request"


def test_doctor_pruning_keeps_request_anchors_and_complete_tool_groups(monkeypatch):
    import doctor.doctor as doctor_module

    monkeypatch.setattr(doctor_module, "_estimate_doctor_tokens", lambda items, model, tools: len(items))
    anchors = [
        {"role": "system", "content": "main"},
        {"role": "system", "content": "scratch"},
        {"role": "user", "content": "latest"},
    ]
    old = [{"role": "assistant", "content": "old"}]
    first_group = [
        {"role": "assistant", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "tool_call_id": "1", "content": "one"},
    ]
    second_group = [
        {"role": "assistant", "tool_calls": [{"id": "2"}]},
        {"role": "tool", "tool_call_id": "2", "content": "two"},
    ]
    result = prune_messages(anchors + old + first_group + second_group, 7, "model", [])
    assert result[:3] == anchors
    assert result[3:] == first_group + second_group
    with pytest.raises(RuntimeError, match="exceeds the 2-token context limit"):
        prune_messages(anchors, 2, "model", [])


def test_doctor_api_validates_prompt_and_returns_response(app_client, monkeypatch):
    app, client = app_client
    del app
    calls = []

    def fake_doctor(prompt, config_path):
        calls.append((prompt, config_path))
        return "API doctor response"

    monkeypatch.setattr("doctor.doctor.run_doctor", fake_doctor)
    assert client.post("/doctor", json=[]).status_code == 400
    assert client.post("/doctor", json={}).status_code == 400
    assert client.post("/doctor", json={"prompt": "  "}).status_code == 400
    response = client.post("/doctor", json={"prompt": " Diagnose "})
    assert response.status_code == 200
    assert response.get_json() == {"response": "API doctor response"}
    assert calls and calls[0][0] == "Diagnose"


def test_doctor_api_logs_traceback_and_returns_type_for_empty_error(app_client, monkeypatch):
    app, client = app_client

    def fail_doctor(_prompt, _config_path):
        raise RuntimeError()

    monkeypatch.setattr("doctor.doctor.run_doctor", fail_doctor)
    response = client.post("/doctor", json={"prompt": "private diagnostic prompt"})

    assert response.status_code == 502
    assert response.get_json() == {"error": "RuntimeError"}
    log_path = Path(app.extensions["agent_backend"]["config_path"]).parent / "logs" / "doctor.log"
    contents = log_path.read_text(encoding="utf-8")
    assert "Doctor failed (RuntimeError: RuntimeError)" in contents
    assert "Traceback (most recent call last)" in contents
    assert "private diagnostic prompt" not in contents


def test_standalone_doctor_logs_failure_beside_active_config(tmp_path, monkeypatch, capsys):
    import doctor.doctor as doctor_module

    config_path = tmp_path / "custom-config.json"
    monkeypatch.setenv("NEXUS_CONFIG_PATH", str(config_path))

    def fail_doctor(_prompt):
        raise ValueError("model unavailable")

    monkeypatch.setattr(doctor_module, "run_doctor", fail_doctor)
    assert doctor_module.main(["diagnose"]) == 1
    assert "Doctor failed: ValueError: model unavailable" in capsys.readouterr().err
    log_path = tmp_path / "logs" / "doctor.log"
    assert "ValueError: model unavailable" in log_path.read_text(encoding="utf-8")


def test_tui_doctor_http_helper_posts_and_reports_api_error():
    class ClientOwner(NexusHttpMixin):
        pass

    async def run_test():
        requests = []

        def respond(request):
            requests.append(request)
            if request.url.path == "/doctor":
                return httpx.Response(200, json={"response": "diagnosis"})
            return httpx.Response(502, json={"error": "model unavailable"})

        owner = ClientOwner()
        owner.client = httpx.AsyncClient(
            base_url="http://nexus.test",
            transport=httpx.MockTransport(respond),
        )
        try:
            assert await owner.doctor("inspect") == {"response": "diagnosis"}
            assert requests[0].method == "POST"
            assert json.loads(requests[0].content) == {"prompt": "inspect"}
            async def failing_respond(request):
                return httpx.Response(502, json={"error": "model unavailable"})

            await owner.client.aclose()
            owner.client = httpx.AsyncClient(
                base_url="http://nexus.test",
                transport=httpx.MockTransport(failing_respond),
            )
            with pytest.raises(RuntimeError, match="model unavailable"):
                await owner.doctor("inspect")
        finally:
            await owner.client.aclose()

    asyncio.run(run_test())


def _tui_settings() -> TUISettings:
    return TUISettings(
        api_base_url="http://127.0.0.1:8000",
        poll_seconds=3600,
        refresh_seconds=3600,
        healthcheck_seconds=3600,
        max_consecutive_failures_before_disconnect=3,
        theme=None,
        config_file=Path("nexus_tui/tui.json"),
    )


@pytest.mark.parametrize(
    ("doctor_result", "expected"),
    [({"response": "doctor found the issue"}, "doctor found the issue"),
     (RuntimeError("doctor failed (502): model unavailable"), "model unavailable")],
)
def test_tui_doctor_displays_success_and_api_error(monkeypatch, doctor_result, expected):
    logged = []
    original_write = ConversationLog.write

    def record_write(widget, content, *args, **kwargs):
        logged.append(str(content))
        return original_write(widget, content, *args, **kwargs)

    monkeypatch.setattr(ConversationLog, "write", record_write)

    async def run_test():
        app = NexusTUI(_tui_settings())

        async def check_health():
            return

        async def fetch_models():
            return {"selected_model": None, "models": []}

        monkeypatch.setattr(app, "_check_health", check_health)
        monkeypatch.setattr(app, "_fetch_available_models", fetch_models)
        async with app.run_test() as pilot:
            async def fake_doctor(prompt):
                assert prompt == "inspect service"
                if isinstance(doctor_result, Exception):
                    raise doctor_result
                return doctor_result

            monkeypatch.setattr(app, "doctor", fake_doctor)
            await app._submit_text("/doctor inspect service")
            await pilot.pause()
            assert any(expected in entry for entry in logged)

    asyncio.run(run_test())


def test_bare_doctor_command_requests_prompt_in_existing_input(monkeypatch):
    async def run_test():
        app = NexusTUI(_tui_settings())

        async def check_health():
            return

        async def fetch_models():
            return {"selected_model": None, "models": []}

        monkeypatch.setattr(app, "_check_health", check_health)
        monkeypatch.setattr(app, "_fetch_available_models", fetch_models)
        prompts = []
        help_commands = []
        async with app.run_test() as pilot:
            async def fake_doctor(prompt):
                prompts.append(prompt)
                return {"response": "issue diagnosed"}

            monkeypatch.setattr(app, "doctor", fake_doctor)
            monkeypatch.setattr(app, "_render_help", lambda: help_commands.append(True))
            await app._submit_text("/doctor")
            assert app._doctor_prompt_pending
            assert app.query_one("#command-input").placeholder == (
                "Describe the issue for Doctor..."
            )
            await app._submit_text("The Nexus service will not start")
            await pilot.pause()
            assert not app._doctor_prompt_pending
            assert prompts == ["The Nexus service will not start"]
            assert app._doctor_mode
            await app._submit_text("Check the service logs too")
            await app._submit_text("/help")
            assert prompts == ["The Nexus service will not start", "Check the service logs too"]
            assert help_commands == [True]
            await app._submit_text("/new")
            assert not app._doctor_mode

    asyncio.run(run_test())


def test_py_compile_check_no_errors(tmp_path):
    nexus_dir = tmp_path / "nexus"
    handy_dir = tmp_path / "handy"
    (nexus_dir / "app").mkdir(parents=True)
    (nexus_dir / ".venv" / "lib").mkdir(parents=True)
    (handy_dir / "lib").mkdir(parents=True)

    valid_nexus = nexus_dir / "app" / "main.py"
    valid_nexus.write_text("x = 1 + 2\n", encoding="utf-8")
    (nexus_dir / ".venv" / "lib" / "ignored.py").write_text("def broken(:\n", encoding="utf-8")
    (nexus_dir / "app" / "test_ignored.py").write_text("def broken(:\n", encoding="utf-8")
    (nexus_dir / "app" / "conftest.py").write_text("def broken(:\n", encoding="utf-8")

    valid_handy = handy_dir / "lib" / "helper.py"
    valid_handy.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    handy_entry = handy_dir / "handy_coder_mcp.py"
    handy_entry.write_text("import sys\n", encoding="utf-8")

    result = py_compile_check(
        nexus_root=str(nexus_dir),
        handy_config={"command": "/usr/bin/python3", "args": [str(handy_entry), "--root", str(nexus_dir)]},
    )

    assert result["total_errors"] == 0
    assert result["total_files"] == 3
    assert result["projects"]["nexus"]["unreachable"] is False
    assert result["projects"]["nexus"]["files"] == [str(valid_nexus.resolve())]
    assert result["projects"]["handy_coder"]["unreachable"] is False
    assert result["projects"]["handy_coder"]["root"] == str(handy_dir.resolve())
    assert set(result["projects"]["handy_coder"]["files"]) == {
        str(handy_entry.resolve()),
        str(valid_handy.resolve()),
    }


def test_py_compile_check_detects_error(tmp_path):
    nexus_dir = tmp_path / "nexus"
    nexus_dir.mkdir()
    bad_file = nexus_dir / "broken.py"
    bad_file.write_text("def broken(:\n    pass\n", encoding="utf-8")

    result = py_compile_check(nexus_root=str(nexus_dir), handy_config={})

    assert result["total_files"] == 1
    assert result["total_errors"] == 1
    assert str(bad_file.resolve()) in result["projects"]["nexus"]["errors"]


def test_py_compile_check_handy_unreachable(tmp_path):
    nexus_dir = tmp_path / "nexus"
    nexus_dir.mkdir()

    missing_result = py_compile_check(
        nexus_root=str(nexus_dir),
        handy_config={"args": [str(tmp_path / "does_not_exist" / "handy_coder_mcp.py")]},
    )
    handy_info = missing_result["projects"]["handy_coder"]
    assert handy_info["unreachable"] is True
    assert handy_info["root"] is None
    assert "does not exist" in handy_info["unreachable_reason"]

    empty_result = py_compile_check(nexus_root=str(nexus_dir), handy_config={})
    assert empty_result["projects"]["handy_coder"]["unreachable"] is True
    assert "No args configured" in empty_result["projects"]["handy_coder"]["unreachable_reason"]


def test_py_compile_check_registered_in_doctor(tmp_path, monkeypatch):
    handy_dir = tmp_path / "handy"
    handy_dir.mkdir()
    handy_entry = handy_dir / "handy_coder_mcp.py"
    handy_entry.write_text("x = 1\n", encoding="utf-8")

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "llm": [{"id": "m", "provider": "openai", "model": "m"}],
                "selected_model": "m",
                "mcp": [{"name": "handy-coder", "command": "python", "args": [str(handy_entry)]}],
            }
        ),
        encoding="utf-8",
    )

    calls = iter([
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                id="call-1",
                                function=SimpleNamespace(name="py_compile_check", arguments="{}"),
                            )
                        ],
                    )
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="syntax check complete", tool_calls=None)
                )
            ]
        ),
    ])
    recorded_messages = []

    def fake_completion(**kwargs):
        recorded_messages.append(kwargs["messages"])
        return next(calls)

    result = run_doctor("run pycompile check", str(config_path), completion_fn=fake_completion)
    assert result == "syntax check complete"
    tool_msg = next(m for m in recorded_messages[-1] if m.get("role") == "tool")
    payload = json.loads(tool_msg["content"])
    assert payload["projects"]["handy_coder"]["unreachable"] is False
    assert payload["projects"]["handy_coder"]["root"] == str(handy_dir.resolve())


def test_doctor_cli_check_syntax(tmp_path):
    handy_dir = tmp_path / "handy"
    handy_dir.mkdir()
    handy_entry = handy_dir / "handy_coder_mcp.py"
    handy_entry.write_text("ok = True\n", encoding="utf-8")

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "llm": [{"id": "m", "provider": "openai", "model": "m"}],
                "selected_model": "m",
                "mcp": [{"name": "handy-coder", "command": "python", "args": [str(handy_entry)]}],
            }
        ),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["NEXUS_CONFIG_PATH"] = str(config_path)
    process = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "doctor" / "doctor.py"), "--check-syntax"],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    payload = json.loads(process.stdout)
    assert payload["projects"]["handy_coder"]["unreachable"] is False
    assert payload["projects"]["handy_coder"]["root"] == str(handy_dir.resolve())
    assert payload["total_errors"] == 0
