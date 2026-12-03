"""Regression coverage for the Cohere entry configured in ``config.json``.

The unit test verifies Nexus translates Cohere's v2 API root to the full path
LiteLLM requires.  The opt-in live test can be used to validate the configured
credentials and model without running the complete suite:

``NEXUS_RUN_COHERE_INTEGRATION=1 .venv/bin/pytest -v tests/test_cohere_model_integration.py``
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agent_backend.app.agent import loop
from agent_backend.app.llm import normalize_litellm_api_base


_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = Path(os.getenv("NEXUS_CONFIG_PATH", str(_ROOT / "config.json")))


def _load_cohere_entry() -> dict:
    if not _CONFIG_PATH.exists():
        pytest.skip(f"config file not present: {_CONFIG_PATH}")
    config = json.loads(_CONFIG_PATH.read_text(encoding="utf-8-sig"))
    for entry in config.get("llm", []):
        if entry.get("provider", "").casefold() == "cohere":
            return entry
    pytest.skip("No Cohere provider entry found in config.json llm list")


def test_configured_cohere_v2_root_is_sent_to_litellm_as_chat_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured Cohere v2 root must not be posted to directly (404)."""
    entry = _load_cohere_entry()
    observed: dict = {}

    def fake_completion(**kwargs):
        observed.update(kwargs)
        return {"choices": [{"message": {"content": "COHERE_ROUTE_OK"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = loop.run_agent_loop(
        prompt="Reply with COHERE_ROUTE_OK",
        history=[],
        model=entry["model"],
        provider=entry["provider"],
        llm_providers=[entry],
        mcp_tools=[],
        mcp_tool_schemas=[],
        tool_executor=None,
    )

    assert result["status"] == "completed"
    assert observed["model"] == f"cohere/{entry['model']}"
    assert observed["api_base"] == normalize_litellm_api_base(
        provider="cohere", base_url=entry["base_url"]
    )
    assert observed["api_base"].endswith("/v2/chat")


@pytest.mark.skipif(
    os.getenv("NEXUS_RUN_COHERE_INTEGRATION") != "1",
    reason="set NEXUS_RUN_COHERE_INTEGRATION=1 to run a live Cohere request",
)
def test_configured_cohere_model_returns_a_response() -> None:
    """The configured Cohere model should complete a minimal Nexus request."""
    entry = _load_cohere_entry()
    api_key = entry.get("api_key") or os.getenv(entry.get("api_key_env", ""))
    if not api_key:
        pytest.skip("No API key available for configured Cohere provider")

    result = loop.run_agent_loop(
        prompt="Respond with exactly COHERE_NEXUS_OK.",
        history=[],
        model=entry["model"],
        provider=entry["provider"],
        llm_providers=[{**entry, "api_key": api_key}],
        mcp_tools=[],
        mcp_tool_schemas=[],
        tool_executor=None,
    )

    assert result.get("status") == "completed", result.get("error")
    assert "COHERE_NEXUS_OK" in str(result.get("output", "")).upper()
