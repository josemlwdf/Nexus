"""Connection and tool-calling tests for the Mistral entry in ``config.json``.

Unit tests (mocked ``completion``) always run and verify that Nexus routes the
configured Mistral provider and executes a simple tool call through
``run_agent_loop``.

Opt-in live tests validate the configured Mistral credentials, model
connectivity, and a live tool call without running in the default CI suite::

    NEXUS_RUN_MISTRAL_INTEGRATION=1 .venv/bin/pytest -v tests/test_mistral_model_integration.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
import pytest

from agent_backend.app.agent import loop
from agent_backend.app.agent.mcp_client import MCPClientManager
from agent_backend.app.llm import list_available_models, normalize_litellm_api_base


_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = Path(os.getenv("NEXUS_CONFIG_PATH", str(_ROOT / "config.json")))


def _load_mistral_entry() -> dict:
    if not _CONFIG_PATH.exists():
        pytest.skip(f"config file not present: {_CONFIG_PATH}")
    config = json.loads(_CONFIG_PATH.read_text(encoding="utf-8-sig"))
    for entry in config.get("llm", []):
        if entry.get("provider", "").casefold() == "mistral":
            return entry
    pytest.skip("No Mistral provider entry found in config.json llm list")


def _resolve_key(entry: dict) -> str:
    key = entry.get("api_key") or os.getenv(entry.get("api_key_env", "")) or ""
    if not key:
        pytest.skip(
            "No API key available for configured Mistral provider "
            f"(api_key_env={entry.get('api_key_env')!r})"
        )
    return key


def test_configured_mistral_routes_through_agent_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The configured Mistral entry must route to ``mistral/<model>``."""
    entry = _load_mistral_entry()
    observed: dict = {}

    def fake_completion(**kwargs):
        observed.update(kwargs)
        return {"choices": [{"message": {"content": "MISTRAL_ROUTE_OK"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = loop.run_agent_loop(
        prompt="Reply with MISTRAL_ROUTE_OK",
        history=[],
        model=entry["model"],
        provider=entry["provider"],
        llm_providers=[entry],
        mcp_tools=[],
        mcp_tool_schemas=[],
        tool_executor=None,
    )

    assert result["status"] == "completed", result
    assert observed["model"] == f"mistral/{entry['model']}"
    assert observed["api_base"] == normalize_litellm_api_base(
        provider="mistral", base_url=entry.get("base_url")
    )


def test_configured_mistral_executes_simple_tool_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The configured Mistral entry must complete a simple tool call loop."""
    entry = _load_mistral_entry()
    calls: list[tuple[str, dict]] = []
    turn = {"count": 0}

    def fake_completion(**kwargs):
        turn["count"] += 1
        if turn["count"] == 1:
            tool_id = json.dumps(["smoke", "ping"], separators=(",", ":"))
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_mistral_ping_1",
                                    "type": "function",
                                    "function": {
                                        "name": tool_id,
                                        "arguments": json.dumps({"value": "hello"}),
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
                        "content": "TOOL_PING_OK: pong:hello",
                    }
                }
            ]
        }

    def execute_tool(name: str, arguments: dict) -> str:
        calls.append((name, arguments))
        return f"pong:{arguments.get('value', '')}"

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = loop.run_agent_loop(
        prompt="Call ping with value 'hello' and return its result.",
        history=[],
        model=entry["model"],
        provider=entry["provider"],
        llm_providers=[entry],
        mcp_tools=["ping"],
        mcp_tool_schemas=[
            {
                "server": "smoke",
                "name": "ping",
                "tool_id": json.dumps(["smoke", "ping"], separators=(",", ":")),
                "description": "Echo back a pong response for the given value.",
                "input_schema": {
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "required": ["value"],
                },
            }
        ],
        tool_executor=execute_tool,
    )

    assert result["status"] == "completed", result
    assert calls == [(json.dumps(["smoke", "ping"], separators=(",", ":")), {"value": "hello"})]
    assert "TOOL_PING_OK" in str(result.get("output", ""))


@pytest.mark.skipif(
    os.getenv("NEXUS_RUN_MISTRAL_INTEGRATION") != "1",
    reason="set NEXUS_RUN_MISTRAL_INTEGRATION=1 to run live Mistral requests",
)
def test_mistral_provider_connection() -> None:
    """Verify live Mistral API authentication, model listing, and chat completion."""
    entry = _load_mistral_entry()
    api_key = _resolve_key(entry)
    base_url = entry.get("base_url") or "https://api.mistral.ai/v1"

    models = list_available_models(
        base_url=base_url,
        api_key_env=entry.get("api_key_env", "MISTRAL_API_KEY"),
        api_key=api_key,
    )
    assert models, "Mistral /models returned an empty model list"

    resp = httpx.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": entry["model"],
            "messages": [{"role": "user", "content": "Respond with exactly PONG."}],
        },
        timeout=30.0,
    )
    assert resp.status_code == 200, (
        f"Mistral chat completion failed for model={entry['model']!r}: "
        f"{resp.status_code} {resp.text[:500]}"
    )
    content = resp.json()["choices"][0]["message"]["content"]
    assert "PONG" in content.upper(), f"Unexpected reply: {content!r}"


@pytest.mark.skipif(
    os.getenv("NEXUS_RUN_MISTRAL_INTEGRATION") != "1",
    reason="set NEXUS_RUN_MISTRAL_INTEGRATION=1 to run live Mistral requests",
)
def test_mistral_configured_model_simple_tool_call(tmp_path: Path) -> None:
    """The configured Mistral model must execute a simple MCP tool call live."""
    entry = _load_mistral_entry()
    api_key = _resolve_key(entry)

    server_script = tmp_path / "echo_server.py"
    server_script.write_text(
        "from mcp.server.mcpserver import MCPServer\n"
        "mcp = MCPServer(name='mistral-smoke')\n"
        "@mcp.tool()\n"
        "def echo_tag(tag: str) -> str:\n"
        "    return f'ECHO:{tag}'\n"
        "mcp.run(transport='stdio')\n",
        encoding="utf-8",
    )

    manager = MCPClientManager(discovery_timeout_seconds=15)
    manager.load({"smoke": {"command": sys.executable, "args": [str(server_script)]}})
    schemas = manager.tool_schemas()
    assert manager.list_tools() == ["echo_tag"]

    calls: list[tuple[str, object]] = []

    def execute_tool(name: str, arguments: dict[str, object]) -> object:
        result = manager.call_tool(name, arguments)
        calls.append((name, result))
        return result

    result = loop.run_agent_loop(
        prompt=(
            "Call the echo_tag tool with tag='MISTRAL_TOOL_OK' and return the exact "
            "tool output."
        ),
        history=[],
        model=entry["model"],
        provider=entry["provider"],
        llm_providers=[{**entry, "api_key": api_key}],
        mcp_tools=manager.list_tools(),
        mcp_tool_schemas=schemas,
        tool_executor=execute_tool,
    )

    assert result.get("status") == "completed", result
    assert calls, "Mistral model did not invoke echo_tag"
    assert "ECHO:MISTRAL_TOOL_OK" in str(result.get("output", ""))
