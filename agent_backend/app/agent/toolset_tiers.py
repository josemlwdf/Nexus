"""Tool tier definitions for token-budget optimization."""

from __future__ import annotations

# Tier 1: always present in LLM tools[] with full schemas.
# These cover ~90% of coding tasks from Turn 1 without discovery.
TIER_1_TOOLS: frozenset[str] = frozenset(
    {
        "get_tool_details",
        "read_files",
        "apply_edits",
        "create_file",
        "find_files",
        "search_text",
        "code_get_diagnostics",
        "run_tests",
        "terminal_exec",
        "skills_manage",
    }
)

# Tier 2: deferred — only a compact 1-line index is injected into the system
# prompt; full schema is returned on demand by get_tool_details.
TIER_2_TOOLS: frozenset[str] = frozenset(
    {
        "git_manage",
        "code_intel",
        "build_project",
        "code_polish",
        "list_dir",
        "web_search",
        "web_fetch_docs",
        "capture_url_screenshot",
        "inspect_image",
    }
)

TIER_2_ONE_LINERS: dict[str, str] = {
    "build_project": "full project compilation",
    "capture_url_screenshot": "screenshot URLs via gowitness",
    "code_intel": "symbol definitions, references, call hierarchy",
    "code_polish": "format and lint-fix files",
    "git_manage": "branch, stage, commit, push, pull, merge, rebase, stash, blame, log",
    "inspect_image": "inspect workspace image via multimodal backend",
    "list_dir": "single-folder listing (prefer find_files)",
    "web_fetch_docs": "fetch public HTTP(S) text",
    "web_search": "public web search",
}

_DEFERRED_HEADER = 'Need a tool below? Call get_tool_details({"tool_name": "<tool>"}) first:\n'


def build_deferred_tool_index(available: frozenset[str] | None = None) -> str:
    """Return the compact 1-line deferred-tool index for injection into system prompts."""
    tools = available if available is not None else TIER_2_TOOLS
    lines = [
        f"- {name}: {TIER_2_ONE_LINERS[name]}"
        for name in sorted(tools)
        if name in TIER_2_ONE_LINERS
    ]
    return (_DEFERRED_HEADER + "\n".join(lines)) if lines else ""


def filter_to_tier1(
    schemas: list[dict],
    exceptions: frozenset[str] | None = None,
) -> list[dict]:
    """Remove Tier-2 tool schemas from the LLM payload.

    Tier-1 and unregistered (e.g. MCP proxy) tools pass through unchanged.
    Tier-2 tools are removed unless their name appears in *exceptions*, which
    allows callers to promote specific Tier-2 tools (e.g. git_manage when the
    user request has clear git intent) without permanently moving them to Tier 1.
    """
    _exc = exceptions or frozenset()
    return [
        s
        for s in schemas
        if isinstance(s, dict)
        and isinstance(s.get("function"), dict)
        and (
            s["function"].get("name") not in TIER_2_TOOLS
            or s["function"].get("name") in _exc
        )
    ]
