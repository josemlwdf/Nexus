"""Canonical catalog of native tools registered by the agent loop."""

from __future__ import annotations

from typing import Any

from .tools.question import QUESTION_TOOL_NAME, QUESTION_TOOL_SCHEMA
from .tools.task_context import (
    TASK_CONTEXT_TOOL_DESCRIPTION,
    TASK_CONTEXT_TOOL_NAME,
    TASK_CONTEXT_TOOL_SCHEMA,
)

GENERATE_PLAN_TOOL_NAME = "generate_plan"
SEARCH_REPOSITORY_TOOL_NAME = "search_repository"
GIT_MANAGE_TOOL_NAME = "git_manage"
SUBAGENT_MANAGE_TOOL_NAME = "subagent_manage"

SUBAGENT_ACTIONS = (
    "run",
    "status",
    "result",
    "send_message",
    "cancel",
)

SUBAGENT_MANAGE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(SUBAGENT_ACTIONS)},
        "role": {
            "type": "string",
            "description": "Subagent role for action=run (e.g. generalist, explorer, reviewer, planner, coder).",
        },
        "task": {"type": "string", "description": "Task for action=run."},
        "context": {"type": "string", "description": "Optional context for action=run."},
        "deliverable": {
            "type": "string",
            "description": "Optional deliverable format for action=run.",
        },
        "wait": {
            "type": "boolean",
            "default": False,
            "description": "action=run: wait briefly for completion instead of returning immediately.",
        },
        "verify_workspace_claims": {"type": "boolean", "default": False},
        "verification_policy": {
            "type": "string",
            "enum": ["report", "strict"],
            "default": "report",
        },
        "strict_verification": {"type": "boolean", "default": False},
        "dry_run": {"type": "boolean", "default": False},
        "task_id": {"type": "string", "description": "Target task id for status/result/send_message/cancel."},
        "message": {"type": "string", "description": "Message for action=send_message."},
        "offset": {
            "type": "integer",
            "minimum": 0,
            "description": "Character offset for paging action=result.",
        },
        "reason": {"type": "string", "description": "Optional cancellation reason."},
        "confirm": {
            "type": "boolean",
            "default": False,
            "description": "Must be true for action=cancel.",
        },
    },
    "required": ["action"],
    "additionalProperties": False,
}


# Presence in this map means the native operation is registered. Exposure may
# still depend on the active mode/context; /mcp intentionally reports all keys.
NATIVE_TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    QUESTION_TOOL_NAME: {
        "description": "Ask user. Wait for answer.",
        "schema": QUESTION_TOOL_SCHEMA,
        "registration": "builtin",
    },
    TASK_CONTEXT_TOOL_NAME: {
        "description": TASK_CONTEXT_TOOL_DESCRIPTION,
        "schema": TASK_CONTEXT_TOOL_SCHEMA,
        "registration": "builtin",
    },
    GENERATE_PLAN_TOOL_NAME: {
        "description": "Write or replace plan.md in the conversation working directory.",
        "schema": {
            "type": "object",
            "properties": {"plan": {"type": "string"}},
            "required": ["plan"],
            "additionalProperties": False,
        },
        "registration": "plan",
    },
    SEARCH_REPOSITORY_TOOL_NAME: {
        "description": "Search readable source and documentation files under the conversation working directory. This tool is read-only.",
        "schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "path": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
        "registration": "plan",
    },
    GIT_MANAGE_TOOL_NAME: {
        "description": (
            "Run git operations: status, diff (staged/unstaged/both), log, add, commit (with stage_all), "
            "push, pull, merge, rebase, checkout, branch, stash, blame, init. "
            "Before committing: run diff(mode='both', include_status=True). Small changes return full diffs; "
            "large changes return a complete digest (review_mode='digest_complete') covering every file plus a "
            "risk audit. Inspect only risky_files with diff_paths; continue an oversized file with diff_cursor. "
            "Only pass diff_reviewed=True once review_complete is true and no risky files remain."
        ),
        # Schema is the live FastMCP tool schema (see native_tool_client and the
        # loop's nexus-native registration), never a hand-written copy: a second
        # static schema drifted (missing diff_cursor) and shadowed the real one.
        "schema": None,
        "registration": "native",
    },
    SUBAGENT_MANAGE_TOOL_NAME: {
        "description": (
            "Delegate a bounded task to an isolated in-process subagent, or manage one already running. "
            "Actions: run (role, task; optional context, deliverable, wait, verification flags), "
            "status (task_id), result (task_id, optional offset for paging), "
            "send_message (task_id, message to a queued/running subagent), cancel (task_id, confirm)."
        ),
        "schema": SUBAGENT_MANAGE_TOOL_SCHEMA,
        "registration": "deferred",
    },
}
