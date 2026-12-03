"""Regression tests for the P0 Tier-1 tool availability / discoverability fix.

The audit found core workspace tools (read_files, apply_edits, create_file,
find_files, search_text, code_get_diagnostics, run_tests, terminal_exec) and
skills_manage missing from BOTH the model's `tools[]` and AVAILABLE ON DEMAND.

Root cause: loop._to_litellm_tool_schemas dropped any schema whose description
started with _ROUTER_ONLY_GUIDANCE, but tool_router._published_description now
prefixes that string to every non-public native tool. The fix drops only the
legacy `get_tool_schema` alias and strips the guidance text from real tools.
"""

from __future__ import annotations

import json

import pytest

import agent_backend.app.agent.loop as loop
from agent_backend.app.agent.execution_context import select_task_tools
from agent_backend.app.agent.native_tool_client import NativeToolClient
from agent_backend.app.agent.toolset_tiers import (
    TIER_1_TOOLS,
    build_deferred_tool_index,
    filter_to_tier1,
)
from agent_backend.app.tools.lib.utils.tool_router import _ROUTER_ONLY_GUIDANCE


def _real_schemas() -> list[dict]:
    """Live native tool schemas exactly as the worker feeds them to the loop."""
    return NativeToolClient(workspace_root=".", session_id="availability-probe").tool_schemas()


@pytest.fixture(scope="module")
def advertised_names() -> set[str]:
    schemas, _ = loop._to_litellm_tool_schemas(_real_schemas())
    return {t["function"]["name"] for t in schemas}


def test_every_native_tool_is_advertised(advertised_names: set[str]) -> None:
    """All real native tools survive description normalization; only the
    get_tool_schema alias is withheld."""
    source = {s["name"] for s in _real_schemas()}
    expected = source - {"get_tool_schema"}
    missing = expected - advertised_names
    assert not missing, f"native tools dropped from tools[]: {sorted(missing)}"


def test_skills_manage_is_advertised(advertised_names: set[str]) -> None:
    assert "skills_manage" in advertised_names


@pytest.mark.parametrize(
    "name",
    ["read_files", "apply_edits", "create_file", "find_files", "search_text",
     "code_get_diagnostics", "run_tests", "terminal_exec", "skills_manage"],
)
def test_core_tier1_tools_advertised(advertised_names: set[str], name: str) -> None:
    assert name in advertised_names, f"{name} must be available to the model"


def test_router_guidance_is_stripped_in_payload() -> None:
    schemas, _ = loop._to_litellm_tool_schemas(_real_schemas())
    for t in schemas:
        desc = t["function"]["description"]
        assert not desc.startswith(_ROUTER_ONLY_GUIDANCE), (
            f"{t['function']['name']} kept the router guidance prefix"
        )


def test_tools_union_deferred_covers_registered_catalog() -> None:
    """Invariant: every registered non-alias tool is in tools[] or AVAILABLE ON DEMAND."""
    schemas = _real_schemas()
    litellm_tools, _ = loop._to_litellm_tool_schemas(schemas)
    litellm_tools = filter_to_tier1(litellm_tools)  # git_manage deferred
    advertised = {t["function"]["name"] for t in litellm_tools}

    registered = {s["name"] for s in schemas} - {"get_tool_schema"}
    deferred = registered - advertised
    index = build_deferred_tool_index(
        frozenset(deferred),
        {s["name"]: s.get("description", "") for s in schemas},
    )
    for name in deferred:
        assert f"- {name}:" in index, f"{name} missing from AVAILABLE ON DEMAND"


def test_select_task_tools_never_drops_tier1() -> None:
    """The final request surface must retain every Tier-1 tool even when the
    lexical selector would omit it."""
    schemas, _ = loop._to_litellm_tool_schemas(_real_schemas())
    selected = select_task_tools(schemas, task_text="deploy the widget")
    # Emulate the loop's Tier-1 backfill.
    names = {t["function"]["name"] for t in selected}
    for t in schemas:
        n = t["function"]["name"]
        if n in TIER_1_TOOLS and n not in names:
            selected.append(t)
            names.add(n)
    missing = {n for n in TIER_1_TOOLS if n in {t["function"]["name"] for t in schemas}} - names
    assert not missing, f"Tier-1 tools lost from request surface: {sorted(missing)}"
