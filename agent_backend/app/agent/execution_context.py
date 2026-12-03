"""Task-scoped selection of optional instructions and provider tool schemas."""

from __future__ import annotations

import re
from typing import Any

from .task_intake import is_simple_task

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
    "SESSION WORKSPACE",
}

# Tools whose instruction module is delivered as a separate system message once
# the tool is discovered or promoted. Fixed order keeps the request bytes
# deterministic across turns.
TOOL_INSTRUCTION_MODULE_ORDER: tuple[str, ...] = ("git_manage", "subagent_manage")
_CORE_TOOLS = {
    "ask_question",
    "update_task_context",
    "get_tool_details",
    "mcp_nexus_native_get_tool_details",
    "read_files",
    "create_file",
    "apply_edits",
    "find_files",
    "list_dir",
    "git_manage",
    "terminal_exec",
    "mcp_nexus_native_read_files",
    "mcp_nexus_native_create_file",
    "mcp_nexus_native_apply_edits",
    "mcp_nexus_native_find_files",
    "mcp_nexus_native_list_dir",
    "mcp_nexus_native_git_manage",
    "mcp_nexus_native_terminal_exec",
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

def task_tokens(value: str) -> set[str]:
    """Content tokens used for lexical task/tool relevance scoring."""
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
    tokens = task_tokens(task_text)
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
    selected: list = []
    for name, content in sections:
        keep = name is None or name in _CORE_INSTRUCTION_SECTIONS
        if name == "TASK CONTEXT MANAGEMENT":
            keep = context_needed
        elif name == "SESSION WORKSPACE":
            # Scratch-space rules only matter for multi-step work; a single-step
            # request (e.g. "commit all") never writes session artifacts.
            keep = not is_simple_task(task_text)
        elif name in _OPTIONAL_INSTRUCTION_SECTIONS:
            keep: bool = False
        else:
            # Keep custom prompt sections by default; only the known optional
            # modules are omitted, so local safeguards remain intact.
            keep: bool = True
        if keep:
            selected.extend(content)
    return "\n".join(selected).strip()

def select_tool_instruction_modules(
    promoted: frozenset[str] | set[str],
    registered: frozenset[str] | set[str],
    modules: dict[str, str],
) -> list[str]:
    """Return the on-demand instruction module texts for this request.

    A module is delivered only once its tool has been discovered or promoted in
    the session (``promoted``) and is actually registered in this runtime
    (``registered``). The order is fixed so the request bytes stay stable.
    """
    return [
        modules[tool]
        for tool in TOOL_INSTRUCTION_MODULE_ORDER
        if tool in promoted and tool in registered and modules.get(tool)
    ]


def select_task_tools(
    tools: list[dict[str, Any]], *, task_text: str
) -> list[dict[str, Any]]:
    """Select tools relevant to the current work while retaining discovery."""
    task_token_set = task_tokens(task_text)
    if not task_token_set:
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
        overlap = task_token_set & task_tokens(searchable)
        if overlap:
            selected.append(item)
    # A task with no lexical match should retain its tools so the agent can
    # discover capability names instead of receiving an unusable empty surface.
    return selected if selected else tools
