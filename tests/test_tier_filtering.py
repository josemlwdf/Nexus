"""Regression tests for the Tier-1/Tier-2 tool and skill filtering system."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from agent_backend.app.agent import loop
from agent_backend.app.agent.loop import run_agent_loop
from agent_backend.app.agent.skill_tiers import (
    SKILL_TIER_1_INLINE,
    SKILL_TIER_2A,
    SKILL_TIER_3_HIDDEN,
    build_skills_index,
    detect_active_stacks,
)
from agent_backend.app.agent.toolset_tiers import (
    TIER_1_TOOLS,
    TIER_2_ONE_LINERS,
    TIER_2_TOOLS,
    _DEFERRED_HEADER,
    build_deferred_tool_index,
    filter_to_tier1,
)


# ---------------------------------------------------------------------------
# toolset_tiers — static invariants
# ---------------------------------------------------------------------------


def test_tier1_and_tier2_are_disjoint() -> None:
    assert TIER_1_TOOLS.isdisjoint(TIER_2_TOOLS), (
        f"Overlap between tiers: {TIER_1_TOOLS & TIER_2_TOOLS}"
    )


def test_tier2_one_liners_covers_all_tier2_tools() -> None:
    missing = TIER_2_TOOLS - set(TIER_2_ONE_LINERS)
    assert not missing, f"TIER_2_ONE_LINERS missing entries for: {missing}"


def test_deferred_header_uses_tool_name_param() -> None:
    assert '"tool_name"' in _DEFERRED_HEADER, (
        "_DEFERRED_HEADER must use tool_name (not name) — the actual get_tool_details param"
    )


# ---------------------------------------------------------------------------
# filter_to_tier1
# ---------------------------------------------------------------------------


def _make_schema(name: str) -> dict:
    return {"type": "function", "function": {"name": name, "description": f"desc {name}"}}


def test_filter_to_tier1_removes_tier2_tools() -> None:
    schemas = [_make_schema("read_files"), _make_schema("git_manage"), _make_schema("web_search")]
    result = filter_to_tier1(schemas)
    names = {s["function"]["name"] for s in result}
    assert "read_files" in names
    assert "git_manage" not in names
    assert "web_search" not in names


def test_filter_to_tier1_passes_unknown_tools() -> None:
    schemas = [_make_schema("some_mcp_proxy_tool"), _make_schema("git_manage")]
    result = filter_to_tier1(schemas)
    names = {s["function"]["name"] for s in result}
    assert "some_mcp_proxy_tool" in names
    assert "git_manage" not in names


def test_filter_to_tier1_exception_promotes_git_manage() -> None:
    schemas = [_make_schema("read_files"), _make_schema("git_manage")]
    result = filter_to_tier1(schemas, exceptions=frozenset({"git_manage"}))
    names = {s["function"]["name"] for s in result}
    assert "git_manage" in names
    assert "read_files" in names


# ---------------------------------------------------------------------------
# build_deferred_tool_index
# ---------------------------------------------------------------------------


def test_build_deferred_tool_index_empty_set_returns_empty_string() -> None:
    assert build_deferred_tool_index(frozenset()) == ""


def test_build_deferred_tool_index_contains_all_tool_names_and_descriptions() -> None:
    result = build_deferred_tool_index()
    for name, desc in TIER_2_ONE_LINERS.items():
        assert name in result, f"Missing tool name '{name}' in deferred index"
        assert desc in result, f"Missing description for '{name}' in deferred index"


def test_build_deferred_tool_index_subset() -> None:
    result = build_deferred_tool_index(frozenset({"git_manage", "web_search"}))
    assert "git_manage" in result
    assert "web_search" in result
    assert "code_intel" not in result


# ---------------------------------------------------------------------------
# skill_tiers — static invariants
# ---------------------------------------------------------------------------


def test_skill_tiers_are_disjoint() -> None:
    tier2a_names = frozenset(SKILL_TIER_2A)
    assert SKILL_TIER_1_INLINE.isdisjoint(tier2a_names), (
        f"Tier-1 and Tier-2A overlap: {SKILL_TIER_1_INLINE & tier2a_names}"
    )
    assert SKILL_TIER_1_INLINE.isdisjoint(SKILL_TIER_3_HIDDEN), (
        f"Tier-1 and Tier-3 overlap: {SKILL_TIER_1_INLINE & SKILL_TIER_3_HIDDEN}"
    )
    assert tier2a_names.isdisjoint(SKILL_TIER_3_HIDDEN), (
        f"Tier-2A and Tier-3 overlap: {tier2a_names & SKILL_TIER_3_HIDDEN}"
    )


def test_tier3_contains_hidden_skills() -> None:
    for skill in ("grill-me", "handoff", "skill-authoring-optimizer"):
        assert skill in SKILL_TIER_3_HIDDEN, f"'{skill}' must be in SKILL_TIER_3_HIDDEN"


def test_tier1_inline_contains_caveman_and_implement() -> None:
    assert "caveman" in SKILL_TIER_1_INLINE
    assert "implement" in SKILL_TIER_1_INLINE


# ---------------------------------------------------------------------------
# build_skills_index
# ---------------------------------------------------------------------------


def test_build_skills_index_no_path_includes_tier2a() -> None:
    result = build_skills_index(repo_path=None)
    assert result, "skills index should be non-empty when Tier-2A skills exist"
    for name in SKILL_TIER_2A:
        assert name in result, f"Tier-2A skill '{name}' missing from index"


def test_build_skills_index_excludes_tier3_skills() -> None:
    result = build_skills_index(repo_path=None)
    for skill in SKILL_TIER_3_HIDDEN:
        assert skill not in result, f"Tier-3 skill '{skill}' must NOT appear in skills index"


def test_build_skills_index_excludes_tier1_skills() -> None:
    result = build_skills_index(repo_path=None)
    for skill in SKILL_TIER_1_INLINE:
        assert skill not in result, f"Tier-1 inline skill '{skill}' must NOT appear in skills index"


def test_build_skills_index_dotnet_repo(tmp_path: Path) -> None:
    (tmp_path / "App.csproj").write_text("<Project/>")
    result = build_skills_index(repo_path=str(tmp_path))
    assert "dotnet-tests" in result
    assert "dotnet-webapi" in result
    assert "analyzing-dotnet-performance" in result


def test_build_skills_index_python_repo(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[tool.poetry]")
    result = build_skills_index(repo_path=str(tmp_path))
    assert "python-fact-grounded-coding" in result


def test_build_skills_index_non_stack_repo_excludes_stack_skills(tmp_path: Path) -> None:
    result = build_skills_index(repo_path=str(tmp_path))
    assert "dotnet-tests" not in result
    assert "python-fact-grounded-coding" not in result


# ---------------------------------------------------------------------------
# detect_active_stacks
# ---------------------------------------------------------------------------


def test_detect_active_stacks_none_path_returns_empty() -> None:
    assert detect_active_stacks(None) == frozenset()


def test_detect_active_stacks_nonexistent_path_returns_empty() -> None:
    assert detect_active_stacks("/nonexistent/path/xyz123") == frozenset()


def test_detect_active_stacks_dotnet_csproj(tmp_path: Path) -> None:
    (tmp_path / "App.csproj").write_text("<Project/>")
    assert "dotnet" in detect_active_stacks(str(tmp_path))


def test_detect_active_stacks_dotnet_sln(tmp_path: Path) -> None:
    sub = tmp_path / "src"
    sub.mkdir()
    (sub / "Solution.sln").write_text("")
    assert "dotnet" in detect_active_stacks(str(tmp_path))


def test_detect_active_stacks_python_pyproject(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("")
    assert "python" in detect_active_stacks(str(tmp_path))


def test_detect_active_stacks_python_top_level_py(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("")
    assert "python" in detect_active_stacks(str(tmp_path))


def test_detect_active_stacks_incidental_nested_py_not_detected(tmp_path: Path) -> None:
    sub = tmp_path / "vendor" / "scripts"
    sub.mkdir(parents=True)
    (sub / "helper.py").write_text("")
    stacks = detect_active_stacks(str(tmp_path))
    assert "python" not in stacks


# ---------------------------------------------------------------------------
# Integration: tier filtering in run_agent_loop
# ---------------------------------------------------------------------------


def _tier_schema(name: str) -> dict:
    """Minimal tool schema as returned by mcp_tool_schemas_provider."""
    return {
        "server": "nexus-native",
        "name": name,
        "tool_id": name,
        "description": f"{name} tool",
        "inputSchema": {"type": "object", "properties": {}},
    }


def test_loop_excludes_tier2_tools_from_completion(monkeypatch) -> None:
    """Tier-2 tool schemas must NOT appear in any completion call's tool list."""
    all_tool_names: set[str] = set()

    def _fake_completion(*, model=None, messages, tools=None, **kwargs) -> dict:
        for t in tools or []:
            if isinstance(t, dict) and isinstance(t.get("function"), dict):
                all_tool_names.add(t["function"].get("name", ""))
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    schemas = [
        _tier_schema("read_files"),
        _tier_schema("git_manage"),
        _tier_schema("web_search"),
        _tier_schema("apply_edits"),
    ]

    run_agent_loop(
        prompt="implement the feature described in the task",
        history=[{"role": "user", "content": "implement the feature described in the task"}],
        mcp_tool_schemas=schemas,
        mode="agent",
    )

    assert all_tool_names, "completion was never called"
    assert "git_manage" not in all_tool_names, "Tier-2 tool git_manage must be deferred"
    assert "web_search" not in all_tool_names, "Tier-2 tool web_search must be deferred"


def test_loop_injects_available_on_demand_block(monkeypatch) -> None:
    """System prompt must contain AVAILABLE ON DEMAND when Tier-2 tools are deferred."""
    captured_prompts: list[str] = []

    def _fake_completion(*, model=None, messages, tools=None, **kwargs) -> dict:
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "system":
                captured_prompts.append(msg.get("content", ""))
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    schemas = [_tier_schema("read_files"), _tier_schema("git_manage")]

    run_agent_loop(
        prompt="read the main file",
        history=[{"role": "user", "content": "read the main file"}],
        mcp_tool_schemas=schemas,
        mode="agent",
    )

    combined = "\n".join(captured_prompts)
    assert "AVAILABLE ON DEMAND" in combined, "System prompt must contain AVAILABLE ON DEMAND block"
    assert "git_manage" in combined, "git_manage must appear in the deferred tool index"


def test_loop_promotes_git_manage_on_git_intent(monkeypatch) -> None:
    """git_manage must be in Tier-1 when the prompt contains git keywords."""
    captured: list[list] = []

    def _fake_completion(*, model=None, messages, tools=None, **kwargs) -> dict:
        captured.append(tools or [])
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    schemas = [_tier_schema("read_files"), _tier_schema("git_manage")]

    run_agent_loop(
        prompt="git commit all changes",
        history=[{"role": "user", "content": "git commit all changes"}],
        mcp_tool_schemas=schemas,
        mode="agent",
    )

    assert captured, "completion was never called"
    tool_names = {t["function"]["name"] for t in captured[0]}
    assert "git_manage" in tool_names, (
        "git_manage must be promoted to Tier-1 when prompt has git intent"
    )


# ---------------------------------------------------------------------------
# Integration: catalog-based deferred discovery + promotion (F3)
# ---------------------------------------------------------------------------


def test_deferred_index_lists_catalog_tools_absent_from_payload(monkeypatch) -> None:
    """Available-on-demand must be built from the full registered catalog, so a
    registered tool absent from the payload (skills_manage) remains discoverable
    even though it was never a Tier-2 removal from the filtered schemas."""
    captured_prompts: list[str] = []

    def _fake_completion(*, model=None, messages, tools=None, **kwargs) -> dict:
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "system":
                captured_prompts.append(str(msg.get("content", "")))
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", _fake_completion)

    # skills_manage is registered on the MCP bridge but NOT present in the
    # payload schemas passed here — exactly the audit's missing-discoverability case.
    schemas = [_tier_schema("read_files"), _tier_schema("git_manage")]

    run_agent_loop(
        prompt="implement the feature described in the task",
        history=[{"role": "user", "content": "implement the feature described in the task"}],
        mcp_tool_schemas=schemas,
        mode="agent",
    )

    combined = "\n".join(captured_prompts)
    assert "AVAILABLE ON DEMAND" in combined
    # skills_manage comes from NATIVE_TOOL_REGISTRY / runtime catalog.
    if "skills_manage" in loop.NATIVE_TOOL_REGISTRY:
        assert "skills_manage" in combined, (
            "skills_manage must appear in the available-on-demand index"
        )


def test_promote_deferred_schema_builds_registered_tool() -> None:
    """The promotion helper turns a registered deferred tool into a full litellm
    schema, skipping tools already advertised and unknown tools."""
    schema = loop._promote_deferred_schema("search_repository", [])
    assert schema is not None
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "search_repository"
    assert "query" in schema["function"]["parameters"].get("properties", {})

    # Already-advertised → no duplicate promotion.
    existing = [{"type": "function", "function": {"name": "search_repository"}}]
    assert loop._promote_deferred_schema("search_repository", existing) is None
    # Unknown tool → cannot promote.
    assert loop._promote_deferred_schema("not_a_registered_tool", []) is None
