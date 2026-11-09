"""Dedicated tests for checking configured MCP tool availability."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from agent_backend.app.agent.mcp_client import MCPClientManager
from agent_backend.app.config import load_runtime_config


def test_configured_mcp_exposes_at_least_one_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Configured MCP should expose at least one discovered tool."""

    def _fake_discover(
        self, *, command, args, timeout_seconds
    ) -> tuple:  # noqa: ANN001
        """Fake discover function."""
        del self, command, args, timeout_seconds
        return ["alpha_tool", "beta_tool"], "live"

    monkeypatch.setattr(MCPClientManager, "_discover_tools_for_server", _fake_discover)

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "app": {"db_path": str(tmp_path / "test.db"), "worker_threads": 1},
                "llm": [{"provider": "openai", "model": "gpt-4o-mini"}],
                "mcp": [{
                    "name": "fake",
                    "command": sys.executable,
                    "args": ["-m", "fake_mcp_server"],
                }],
                "extras": {},
            }
        ),
        encoding="utf-8",
    )

    runtime_config = load_runtime_config(str(config_path))

    manager = MCPClientManager(discovery_timeout_seconds=3.0)
    manager.load(runtime_config.mcp_servers)

    tools = manager.list_tools()
    assert len(tools) > 0
    assert tools == ["alpha_tool", "beta_tool"]
