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
        "subagent_manage",
        # Discovery surface: capability summaries are discoverable on demand,
        # not worth a permanent Tier-1 slot (get_tool_details stays Tier-1 so
        # deferred tools remain reachable).
        "get_capabilities",
        # Auto-capture records file writes, commits and basic evidence; the
        # explicit patch tool is only for non-derivable facts.
        "update_task_context",
    }
)

TIER_2_ONE_LINERS: dict[str, str] = {
    "build_project": "full project compilation",
    "capture_url_screenshot": "screenshot URLs via gowitness",
    "code_intel": "symbol definitions, references, call hierarchy",
    "code_polish": "format and lint-fix files",
    "git_manage": "branch, stage, commit, push, pull, merge, rebase, stash, blame, log",
    "inspect_image": "inspect workspace image via multimodal backend",
    "subagent_manage": "delegate a bounded task to an isolated subagent; status/result/send_message/cancel",
    "list_dir": "single-folder listing (prefer find_files)",
    "web_fetch_docs": "fetch public HTTP(S) text",
    "web_search": "public web search",
    "get_capabilities": "list available tools, skills, and environment features",
    "update_task_context": "record decisions, blockers, criteria not captured automatically",
}

_DEFERRED_HEADER = 'Need a tool below? Call get_tool_details({"tool_name": "<tool>"}) first:\n'


def build_deferred_tool_index(
    available: frozenset[str] | None = None,
    fallback_descriptions: dict[str, str] | None = None,
) -> str:
    """Return the compact 1-line deferred-tool index for injection into system prompts.

    Every deferred tool is listed. Tier-2 tools use their curated one-liner;
    any other deferred tool (e.g. a Tier-1 tool dropped from the payload for a
    turn) uses a short description fallback so it never disappears from BOTH
    ``tools`` and ``AVAILABLE ON DEMAND`` — the P0 discoverability invariant.
    """
    tools = available if available is not None else TIER_2_TOOLS
    fallback = fallback_descriptions or {}
    lines = []
    for name in sorted(tools):
        summary = TIER_2_ONE_LINERS.get(name)
        if summary is None:
            desc = (fallback.get(name) or "").strip().splitlines()
            summary = desc[0][:120] if desc else "additional capability"
        lines.append(f"- {name}: {summary}")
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


# ---------------------------------------------------------------------------
# git_manage action-scoped promotion
# ---------------------------------------------------------------------------
# git_manage is one multiplexed tool. Ordinary git requests (inspect, stage,
# commit, history) only need the core actions; the network/history-rewriting
# actions are exposed when the request asks for them. Promotion is sticky and
# monotonic (core -> advanced, never back) so the request prefix stays stable.

GIT_TOOL_NAME = "git_manage"
GIT_ADVANCED_MARKER = "git_manage:advanced"

GIT_CORE_ACTIONS: tuple[str, ...] = ("status", "diff", "add", "unstage", "commit", "log")
GIT_ADVANCED_ACTIONS: tuple[str, ...] = (
    "push", "pull", "merge", "rebase", "checkout", "branch", "stash", "blame", "init",
)

# Keywords that call for the advanced action set (core intent is broader and
# lives with the loop's git-intent detection).
GIT_ADVANCED_INTENT_KEYWORDS: frozenset[str] = frozenset(
    {
        "push", "pull", "merge", "rebase", "checkout", "branch", "branches",
        "stash", "blame", "init", "cherry", "upstream", "remote", "fetch", "tag",
    }
)

# Parameters only meaningful for advanced actions; dropped from the core schema.
_GIT_ADVANCED_ONLY_PARAMS: frozenset[str] = frozenset(
    {
        "remote", "ref", "refs", "branch", "set_upstream", "force_with_lease",
        "tags", "dry_run", "stash_operation", "stash_message", "blame_path",
    }
)


def has_advanced_git_intent(tokens: set[str] | frozenset[str]) -> bool:
    """True when normalized request tokens call for push/pull/branch/etc."""
    return bool(set(tokens) & GIT_ADVANCED_INTENT_KEYWORDS)


def _scope_git_description(description: str) -> str:
    """Keep only core-action lines of the action mapping (and core action names).

    The description is the argument contract the model reads, so it must match
    the scoped ``action`` enum: no advanced/init lines or names the schema
    cannot accept.
    """
    import re

    advanced = "|".join(re.escape(a) for a in GIT_ADVANCED_ACTIONS)
    kept = [
        line
        for line in description.split("\n")
        if not re.match(rf"^\s+(?:{advanced})\s+—", line)
    ]
    scoped = "\n".join(kept)
    scoped = re.sub(
        r"(Run a validated workspace Git action: )[^.]*\.",
        r"\1" + ", ".join(GIT_CORE_ACTIONS) + ".",
        scoped,
        count=1,
    )
    # A mapping line can be followed by prose on the same line (the last mapped
    # action, blame); drop that action's inline entry if it survived.
    scoped = re.sub(rf"\n\s+(?:{advanced})\s+—[^\n]*", "", scoped)
    return scoped


def scope_git_schema(schemas: list[dict], advanced: bool) -> list[dict]:
    """Return ``schemas`` with git_manage restricted to the core action set.

    With ``advanced=True`` the schemas pass through untouched. The input is
    never mutated (the live FastMCP schema is shared).
    """
    if advanced:
        return schemas
    from copy import deepcopy

    scoped: list[dict] = []
    for schema in schemas:
        function = schema.get("function") if isinstance(schema, dict) else None
        if not isinstance(function, dict) or function.get("name") != GIT_TOOL_NAME:
            scoped.append(schema)
            continue
        schema = deepcopy(schema)
        description = schema["function"].get("description")
        if isinstance(description, str):
            schema["function"]["description"] = _scope_git_description(description)
        params = schema["function"].get("parameters")
        props = params.get("properties") if isinstance(params, dict) else None
        if isinstance(props, dict):
            action = props.get("action")
            if isinstance(action, dict) and "enum" in action:
                action["enum"] = [a for a in action["enum"] if a in GIT_CORE_ACTIONS]
            for name in _GIT_ADVANCED_ONLY_PARAMS:
                props.pop(name, None)
            required = params.get("required")
            if isinstance(required, list):
                params["required"] = [r for r in required if r in props]
        scoped.append(schema)
    return scoped
