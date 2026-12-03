"""Live smoke test for tool calling with the configured OpenRouter model.

Run with ``NEXUS_RUN_OPENROUTER_TOOL_INTEGRATION=1 pytest -q
tests/test_openrouter_tool_integration.py``. This makes a real provider request.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from agent_backend.app.agent.loop import run_agent_loop
from agent_backend.app.agent.mcp_client import MCPClientManager


pytestmark = pytest.mark.skipif(
    os.getenv("NEXUS_RUN_OPENROUTER_TOOL_INTEGRATION") != "1",
    reason="set NEXUS_RUN_OPENROUTER_TOOL_INTEGRATION=1 for a live OpenRouter request",
)


def test_configured_openrouter_model_calls_list_dir(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    config_path = Path(os.getenv("NEXUS_CONFIG_PATH", root / "config.json"))
    if not config_path.exists():
        pytest.skip(f"config file not present: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    matches = [
        item
        for item in config.get("llm", [])
        if "openrouter.ai" in str(item.get("base_url", "")).lower()
        or "openrouter" in str(item.get("api_key_env", "")).lower()
    ]
    assert len(matches) == 1, "expected one OpenRouter entry in config.json"
    provider = matches[0]

    server_script = tmp_path / "list_dir_server.py"
    server_script.write_text(
        "from pathlib import Path\n"
        "from mcp.server.mcpserver import MCPServer\n"
        "mcp = MCPServer(name='openrouter-list-dir-smoke')\n"
        "@mcp.tool()\n"
        "def list_dir(path: str) -> list[str]:\n"
        "    return sorted(item.name for item in Path(path).iterdir())\n"
        "mcp.run(transport='stdio')\n",
        encoding="utf-8",
    )

    manager = MCPClientManager(discovery_timeout_seconds=15)
    manager.load(
        {"smoke-filesystem": {"command": sys.executable, "args": [str(server_script)]}}
    )
    schemas = manager.tool_schemas()
    assert manager.list_tools() == ["list_dir"]

    current_dir = Path.cwd().resolve()
    expected_names = sorted(item.name for item in current_dir.iterdir())
    calls: list[tuple[str, object]] = []

    def execute_tool(name: str, arguments: dict[str, object]) -> object:
        result = manager.call_tool(name, arguments)
        calls.append((name, result))
        return result

    result = run_agent_loop(
        prompt=(
            f"Call list_dir with path {str(current_dir)!r}. Return every name from its "
            "result exactly, one per line. Do not guess or omit entries."
        ),
        history=[],
        model=provider["model"],
        provider=provider["provider"],
        llm_providers=[provider],
        mcp_tools=manager.list_tools(),
        mcp_tool_schemas=schemas,
        tool_executor=execute_tool,
    )

    assert result.get("status") == "completed", result
    assert calls and calls[0][0] == json.dumps(
        ["smoke-filesystem", "list_dir"], separators=(",", ":")
    ), "model did not call list_dir"
    tool_text = str(calls[0][1])
    assert all(name in tool_text for name in expected_names), "tool result missed directory entries"
    output = str(result.get("output", ""))
    missing = [name for name in expected_names if name not in output]
    assert not missing, f"model output omitted directory entries: {missing!r}; output={output!r}"
