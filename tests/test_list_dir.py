"""Tests for the list_dir native tool — live integration check with configured providers.

Run explicitly with ``$env:NEXUS_RUN_LLM_TOOL_INTEGRATION='1'; pytest -q
tests/test_list_dir.py``. This makes real requests to the providers in the active Nexus config.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from agent_backend.app.agent.loop import run_agent_loop
from agent_backend.app.agent.mcp_client import MCPClientManager
from agent_backend.app import create_app


pytestmark = pytest.mark.skipif(
    os.getenv("NEXUS_RUN_LLM_TOOL_INTEGRATION") != "1",
    reason="set NEXUS_RUN_LLM_TOOL_INTEGRATION=1 to make live provider requests",
)


def test_a_configured_provider_uses_list_dir_directly_and_through_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A configured LLM must use discovered list_dir directly and in a backend job."""
    root = Path(__file__).resolve().parents[1]
    config_path = Path(os.getenv("NEXUS_CONFIG_PATH", root / "config.json"))
    if not config_path.exists():
        pytest.skip(f"config file not present: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    providers = config.get("llm")
    assert isinstance(providers, list) and providers, (
        "expected at least one configured LLM provider"
    )

    marker = "nexus-list-dir-integration-marker.txt"
    target_dir = tmp_path / "listing-target"
    target_dir.mkdir()
    (target_dir / marker).write_text("tool result marker", encoding="utf-8")

    server_script = tmp_path / "list_dir_server.py"
    server_script.write_text(
        "from pathlib import Path\n"
        "from mcp.server.mcpserver import MCPServer\n"
        "mcp = MCPServer(name='nexus-list-dir-integration')\n"
        "@mcp.tool()\n"
        "def list_dir(path: str) -> list[str]:\n"
        "    return sorted(item.name for item in Path(path).iterdir())\n"
        "mcp.run(transport='stdio')\n",
        encoding="utf-8",
    )

    mcp = MCPClientManager(discovery_timeout_seconds=15)
    mcp.load(
        {
            "integration-filesystem": {
                "command": sys.executable,
                "args": [str(server_script)],
            }
        }
    )
    assert mcp.list_tools() == ["list_dir"]
    schemas = mcp.tool_schemas()
    assert schemas and schemas[0]["name"] == "list_dir"
    assert mcp.list_server_configs()[0]["discovery"] == "live"

    failures: list[str] = []
    direct_succeeded = False
    working_provider: dict[str, object] | None = None
    for provider in providers:
        calls: list[tuple[str, dict[str, object], object]] = []

        def record_tool(name: str, arguments: dict[str, object]) -> object:
            result = mcp.call_tool(name, arguments)
            calls.append((name, arguments, result))
            return result

        result = run_agent_loop(
            prompt=(
                f"Call list_dir on the directory {target_dir}. Then return the tool's "
                f"result verbatim, including {marker}. Do not answer without calling it."
            ),
            history=[],
            model=provider["model"],
            provider=provider["provider"],
            llm_providers=[provider],
            mcp_tools=mcp.list_tools(),
            mcp_tool_schemas=schemas,
            tool_executor=record_tool,
        )
        if (
            result.get("status") == "completed"
            and any(name == "list_dir" and marker in str(tool_result) for name, _, tool_result in calls)
            and marker in str(result.get("output", ""))
        ):
            direct_succeeded = True
            working_provider = provider
            break
        failures.append(
            f"{provider.get('id', provider.get('model'))}: status={result.get('status')}, "
            f"tool_calls={[name for name, _, _ in calls]}, output={result.get('output')!r}, "
            f"error={result.get('error')!r}"
        )

    assert direct_succeeded, "No configured provider completed the direct tool call:\n" + "\n".join(failures)
    assert working_provider is not None

    backend_failures: list[str] = []
    for provider in [working_provider]:
        backend_config = {
            "app": {"db_path": str(tmp_path / f"backend-{provider['id']}.db"), "worker_threads": 1},
            "llm": providers,
            "selected_model": provider["id"],
            "mcp": [
                {
                    "name": "integration-filesystem",
                    "command": sys.executable,
                    "args": [str(server_script)],
                }
            ],
            "extras": {},
        }
        backend_config_path = tmp_path / f"backend-{provider['id']}.json"
        backend_config_path.write_text(json.dumps(backend_config), encoding="utf-8")
        prompt_dir = tmp_path / "prompts"
        prompt_dir.mkdir(exist_ok=True)
        prompt_dir.joinpath("prompts.md").write_text(
            (Path(__file__).resolve().parents[1] / "prompts" / "prompts.md").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        monkeypatch.setenv("NEXUS_CONFIG_PATH", str(backend_config_path))
        monkeypatch.setenv("AGENT_DB_PATH", str(tmp_path / f"backend-{provider['id']}.db"))
        monkeypatch.setenv("NEXUS_MCP_DISCOVERY_TIMEOUT_SECONDS", "15")
        app = create_app()
        worker_manager = app.extensions["agent_backend"]["worker_manager"]
        try:
            mcp_client = app.extensions["agent_backend"]["mcp_client"]
            discovery_deadline = time.monotonic() + 20
            while time.monotonic() < discovery_deadline:
                if mcp_client.list_tools() == ["list_dir"]:
                    break
                time.sleep(0.1)
            assert mcp_client.list_tools() == ["list_dir"], (
                "backend did not discover list_dir; "
                f"runtime config={app.extensions['agent_backend']['runtime_config'].mcp_servers!r}; "
                f"server status={mcp_client.list_server_configs()!r}"
            )

            with app.test_client() as client:
                response = client.post(
                    "/jobs",
                    json={
                        "prompt": (
                            f"Call list_dir on the directory {target_dir}. Then return the tool's "
                            f"result verbatim, including {marker}. Do not answer without calling it."
                        )
                    },
                )
                assert response.status_code == 202
                job_id = response.get_json()["job_id"]
                job_deadline = time.monotonic() + 180
                while time.monotonic() < job_deadline:
                    job = client.get(f"/jobs/{job_id}").get_json()
                    if job["status"] in {"completed", "failed", "awaiting_input"}:
                        break
                    time.sleep(0.2)
                if (
                    job.get("status") == "completed"
                    and marker in str(job.get("output", ""))
                    and any(
                        message.get("role") == "tool" and marker in str(message.get("content", ""))
                        for message in job.get("history", [])
                    )
                ):
                    return
                backend_failures.append(
                    f"{provider['id']}: status={job.get('status')}, "
                    f"output={job.get('output')!r}, error={job.get('error')!r}"
                )
        finally:
            worker_manager.stop()

    pytest.fail(
        "No configured provider completed the list_dir task through the backend:\n"
        + "\n".join(backend_failures)
    )
