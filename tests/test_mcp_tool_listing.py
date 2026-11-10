from __future__ import annotations

import asyncio

from nexus_tui.app.http.client import NexusHttpMixin


def test_mcp_info_lists_native_then_each_server_alphabetically() -> None:
    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "servers": [
                    {"name": "handy-coder", "tools": ["invoke_tool", "get_tool_details"]},
                    {"name": "mcp-y", "tools": ["zeta", "alpha"]},
                    {"name": "mcp-x", "tools": ["second", "first"]},
                ],
                "native_tools": ["send_message", "ask_question", "spawn_subagent"],
            }

    class FakeClient:
        async def get(self, _path: str, **_kwargs) -> FakeResponse:
            return FakeResponse()

    class FakeUI:
        client = FakeClient()

        def _write_system_message(self, message) -> None:  # noqa: ANN001
            self.message = message

    async def run_test() -> None:
        ui = FakeUI()
        await NexusHttpMixin._show_mcp_info(ui)
        available_tools = ui.message.plain.split("Available Tools\n", 1)[1]
        assert available_tools.splitlines() == [
            "- ask_question (Nexus)",
            "- send_message (Nexus)",
            "- spawn_subagent (Nexus)",
            "- get_tool_details (subagent-only)",
            "- invoke_tool (subagent-only)",
            "- first (MCP mcp-x)",
            "- second (MCP mcp-x)",
            "- alpha (MCP mcp-y)",
            "- zeta (MCP mcp-y)",
        ]

    asyncio.run(run_test())
