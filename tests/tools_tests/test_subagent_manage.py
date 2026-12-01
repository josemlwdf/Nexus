"""Integration test for the subagent_manage tool.

subagent_manage is a Continue-only tool (not registered in NativeToolClient)
that manages delegated subagent tasks. This test exercises the tool's Python
function directly since full backend routing requires a Continue MCP session.

The dry_run=True flag validates inputs without spawning a real task.
"""

from __future__ import annotations

import pytest

import agent_backend.app.tools.lib.utils.support as support
from agent_backend.app.tools.lib.utils.subagents.runtime import subagent_run


def test_subagent_manage_dry_run_returns_response_dict(tmp_path, monkeypatch):
    """subagent_run with dry_run=True must return a valid response dict."""
    monkeypatch.setattr(support, "ROOT", tmp_path)

    result = subagent_run(
        role="generalist",
        task="Echo the word hello.",
        dry_run=True,
    )

    assert isinstance(result, dict), f"Expected dict, got {result!r}"
    # dry_run returns status or error_code
    has_status = "status" in result
    has_error = "error_code" in result
    assert has_status or has_error, (
        f"Response missing 'status' or 'error_code': {result!r}"
    )


def test_subagent_manage_unknown_role_raises(tmp_path, monkeypatch):
    """subagent_run with an unknown role must raise ValueError."""
    monkeypatch.setattr(support, "ROOT", tmp_path)
    import pytest
    with pytest.raises(ValueError, match="Unknown role"):
        subagent_run(
            role="nonexistent_role_xyz",
            task="Do something.",
            dry_run=True,
        )
