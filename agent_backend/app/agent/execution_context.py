"""Task-scoped selection of optional instructions and provider tool schemas."""

from __future__ import annotations

import re
from typing import Any

_CORE_INSTRUCTION_SECTIONS = {
    "ROLE",
    "TASK",
    "CORE RULES",
    "GOAL RULES",
    "COMMUNICATION RULES",
    "CORE LOOP",
}
_OPTIONAL_INSTRUCTION_SECTIONS = {
    "TASK CONTEXT MANAGEMENT",
    "SUBAGENT RULES",
    "ASYNC EXECUTION",
}
_CORE_TOOLS = {
    "ask_question",
    "update_task_context",
    "get_capabilities",
    "get_tool_details",
    "change_mode",
    "manage_execution_registry",
    "mcp_nexus_native_get_capabilities",
    "mcp_nexus_native_get_tool_details",
    "read_files",
    "create_file",
    "apply_edits",
    "find_files",
    "search_text",
    "code_get_diagnostics",
    "run_tests",
    "terminal_exec",
    "skills_manage",
    "mcp_nexus_native_read_files",
    "mcp_nexus_native_create_file",
    "mcp_nexus_native_apply_edits",
    "mcp_nexus_native_find_files",
    "mcp_nexus_native_search_text",
    "mcp_nexus_native_terminal_exec",
    "mcp_nexus_native_skills_manage",
}
_STOP_WORDS = {
    "about",
    "after",
    "again",
    "also",
    "and",
    "any",
    "are",
    "because",
    "been",
    "before",
    "being",
    "between",
    "could",
    "does",
    "from",
    "have",
    "into",
    "make",
    "more",
    "need",
    "only",
    "please",
    "same",
    "should",
    "some",
    "that",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "through",
    "using",
    "what",
    "when",
    "where",
    "which",
    "with",
    "would",
    "your",
    "task",
    "work",
    "goal",
}

def _tokens(value: str) -> set[str]:
    """Tokens function."""
    return {
        token
        for token in re.findall(r"[a-z0-9]+", value.casefold())
        if len(token) > 2 and token not in _STOP_WORDS
    }

def select_instruction_modules(
    prompt: str,
    *,
    task_text: str,
    mode: str,
    task_context: dict[str, Any] | None = None,
    has_spawned_subagents: bool = False,
    has_git_manage: bool = False,
) -> str:
    """Keep the core contract and add optional instruction sections as needed."""
    lines = prompt.splitlines()
    sections: list[tuple[str | None, list[str]]] = []
    current_name: str | None = None
    current_lines: list[str] = []
    heading_re = re.compile(r"^[A-Z][A-Z0-9 /-]{2,}$")
    for line in lines:
        stripped = line.strip()
        if heading_re.fullmatch(stripped):
            sections.append((current_name, current_lines))
            current_name, current_lines = stripped, [line]
        else:
            current_lines.append(line)
    sections.append((current_name, current_lines))
    if not any(name is not None for name, _ in sections):
        return prompt

    context = task_context or {}
    tokens = _tokens(task_text)
    context_needed = (
        bool(
            any(
                context.get(key)
                for key in (
                    "acceptance_criteria",
                    "constraints",
                    "decisions",
                    "completed_work",
                    "verification",
                    "pending_work",
                    "blockers",
                    "subagents",
                )
            )
        )
        or len(tokens) >= 8
        or any(
            word in task_text.casefold()
            for word in (
                "implement",
                "multiple",
                "verify",
                "test",
                "refactor",
                "build",
                "create",
            )
        )
    )
    has_subagents = bool(has_spawned_subagents or context.get("subagents"))
    delegation_needed = mode == "multiagent" or has_subagents
    selected: list = []
    for name, content in sections:
        keep = name is None or name in _CORE_INSTRUCTION_SECTIONS
        if name == "TASK CONTEXT MANAGEMENT":
            keep = context_needed or has_git_manage
        elif name in {"SUBAGENT RULES", "ASYNC EXECUTION"}:
            keep = delegation_needed
        elif name in _OPTIONAL_INSTRUCTION_SECTIONS:
            keep: bool = False
        else:
            # Keep custom prompt sections by default; only the known optional
            # modules are omitted, so local safeguards remain intact.
            keep: bool = True
        if keep:
            selected.extend(content)
    return "\n".join(selected).strip()

def select_task_tools(
    tools: list[dict[str, Any]], *, task_text: str
) -> list[dict[str, Any]]:
    """Select tools relevant to the current work while retaining discovery."""
    task_tokens = _tokens(task_text)
    if not task_tokens:
        # No actionable tokens (e.g. greeting "hi") → return only core tools so
        # the tool list stays stable across all requests in the session rather
        # than advertising every registered tool on the first turn.
        core = [
            item for item in tools
            if isinstance(item, dict)
            and str((item.get("function") or {}).get("name") or "") in _CORE_TOOLS
        ]
        return core if core else tools
    selected: list[dict[str, Any]] = []
    for item in tools:
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict):
            selected.append(item)
            continue
        name = str(function.get("name") or "")
        if name in _CORE_TOOLS:
            selected.append(item)
            continue
        searchable = name + " " + str(function.get("description") or "")
        overlap = task_tokens & _tokens(searchable)
        if overlap:
            selected.append(item)
    # A task with no lexical match should retain its tools so the agent can
    # discover capability names instead of receiving an unusable empty surface.
    return selected if selected else tools
