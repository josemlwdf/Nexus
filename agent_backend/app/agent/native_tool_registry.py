"""Canonical catalog of native tools registered by the agent loop."""

from __future__ import annotations

from typing import Any

from .tools.question import QUESTION_TOOL_NAME, QUESTION_TOOL_SCHEMA
from .tools.task_context import (
    TASK_CONTEXT_TOOL_DESCRIPTION,
    TASK_CONTEXT_TOOL_NAME,
    TASK_CONTEXT_TOOL_SCHEMA,
)

SPAWN_SUBAGENT_TOOL_NAME = "spawn_subagent"
THINKING_LEVEL_TOOL_NAME = "set_thinking_level"
EXECUTION_REGISTRY_TOOL_NAME = "manage_execution_registry"
CHANGE_MODE_TOOL_NAME = "change_mode"
GENERATE_PLAN_TOOL_NAME = "generate_plan"
SEARCH_REPOSITORY_TOOL_NAME = "search_repository"
SEND_MESSAGE_TOOL_NAME = "send_message"
GIT_MANAGE_TOOL_NAME = "git_manage"

GIT_MANAGE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": [
                "status", "diff", "log", "add", "unstage", "commit",
                "push", "pull", "merge", "rebase", "checkout", "branch",
                "stash", "blame", "init",
            ],
            "description": (
                "Git operation. add: all, add_paths. unstage: add_paths. commit: message, stage_all, diff_reviewed. "
                "diff: mode, diff_paths, diff_stat, name_only, include_status, diff_reviewed. "
                "checkout: ref. branch: branch. push: remote, ref, set_upstream, force_with_lease, tags, dry_run. "
                "pull: remote, branch. merge/rebase: refs. stash: stash_operation, stash_message. "
                "log: count, oneline, decorate, all_refs, path_regex, max_candidates, per_file_diffs. "
                "blame: blame_path. status/init: no extra fields."
            ),
        },
        "repo_path": {
            "type": "string",
            "description": "Repository root path; optional when only one repo exists.",
        },
        "mode": {
            "type": "string",
            "enum": ["unstaged", "staged", "both"],
            "description": "Diff mode for action=diff (default: unstaged).",
        },
        "diff_paths": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Files to limit diff to (action=diff only).",
        },
        "diff_stat": {"type": "boolean", "description": "Show diff statistics (action=diff only)."},
        "name_only": {"type": "boolean", "description": "Show only changed filenames (action=diff only)."},
        "include_status": {
            "type": "boolean",
            "description": "Also run git status and return structured status alongside the diff (action=diff only).",
        },
        "add_paths": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Paths to stage (action=add). Omit to stage all.",
        },
        "all": {
            "type": "boolean",
            "description": "Stage all changes (action=add). Cannot combine with add_paths.",
        },
        "message": {
            "type": "string",
            "description": "Commit message (action=commit). Do not include the word 'commit'; use an imperative verb phrase.",
        },
        "ref": {
            "type": "string",
            "description": "Branch/tag/commit for action=checkout, or refspec for action=push.",
        },
        "remote": {"type": "string", "description": "Remote name (action=push or pull)."},
        "branch": {
            "type": "string",
            "description": "Remote branch (action=pull) or new branch name (action=branch). Omit with branch action to list branches.",
        },
        "set_upstream": {"type": "boolean", "description": "Set upstream when pushing (action=push)."},
        "force_with_lease": {"type": "boolean", "description": "Use force-with-lease when pushing (action=push)."},
        "tags": {"type": "boolean", "description": "Push tags (action=push)."},
        "dry_run": {"type": "boolean", "description": "Preview push without changing remote (action=push)."},
        "count": {"type": "integer", "description": "Max commits returned (action=log)."},
        "oneline": {"type": "boolean", "description": "Compact one-line output (action=log)."},
        "decorate": {"type": "boolean", "description": "Show ref decorations (action=log)."},
        "all_refs": {"type": "boolean", "description": "Include all refs (action=log)."},
        "path_regex": {"type": "string", "description": "Filter commits by file path regex (action=log)."},
        "max_candidates": {"type": "integer", "description": "Max candidate commits when path_regex is used (action=log)."},
        "per_file_diffs": {"type": "integer", "description": "Per-file diffs for path_regex log (action=log)."},
        "stash_operation": {
            "type": "string",
            "enum": ["list", "push", "pop", "apply", "drop"],
            "description": "Stash sub-operation (action=stash).",
        },
        "stash_message": {
            "type": "string",
            "description": "Optional stash message for stash push (action=stash).",
        },
        "refs": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Refs required by action=merge or action=rebase.",
        },
        "blame_path": {"type": "string", "description": "File to annotate (action=blame)."},
        "preview_only": {
            "type": "boolean",
            "description": "Classify files without staging (action=add).",
        },
        "risk_policy": {
            "type": "string",
            "enum": ["balanced", "strict"],
            "description": "Risk policy for staging validation (action=add or commit).",
        },
        "exclude_paths": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Glob patterns to exclude from staging (action=add).",
        },
        "allow_risky": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Risk categories to allow during staging (action=add). Values: large-binary, unknown.",
        },
        "diff_reviewed": {
            "type": "boolean",
            "description": "Caller has reviewed the diff; bypasses the CRLF staging gate for action=add or action=commit with stage_all=true.",
        },
        "stage_all": {
            "type": "boolean",
            "description": "Stage all eligible changes before committing (action=commit). Requires message.",
        },
    },
    "required": ["action"],
    "additionalProperties": False,
}

THINKING_LEVEL_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "level": {
            "type": "string",
            "enum": ["none", "low", "medium", "high"],
        }
    },
    "required": ["level"],
    "additionalProperties": False,
}
EXECUTION_REGISTRY_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["list", "get", "create", "update"]},
        "id": {
            "type": "integer",
            "default": None,
            "description": "Optional short task number. Usually omit it when there is only one matching task.",
        },
        "task": {
            "type": "string",
            "default": None,
            "description": "Exact task objective used to select a task for get or update when its number is unnecessary.",
        },
        "objective": {"type": "string", "default": None},
        "resource_ids": {"type": "array", "items": {"type": "string"}, "default": None},
        "status": {
            "type": "string",
            "default": None,
            "enum": [
                "pending",
                "running",
                "verifying",
                "completed",
                "partially_completed",
                "blocked",
                "failed",
                "cancelled",
            ],
        },
        "dependencies": {
            "type": "array",
            "items": {"type": "string"},
            "default": None,
            "description": "Task numbers or exact task objectives.",
        },
        "verification": {
            "type": "object",
            "default": None,
            "description": "Optional verification checks keyed by check name. Each check must contain passed (boolean) and evidence (string).",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "passed": {"type": "boolean"},
                    "evidence": {"type": "string"},
                },
                "required": ["passed", "evidence"],
                "additionalProperties": False,
            },
        },
        "result": {"type": "string", "default": None},
        "error": {"type": "string", "default": None},
    },
    "required": ["action"],
    "additionalProperties": False,
}
SPAWN_SUBAGENT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "goal": {
            "type": "string",
            "minLength": 1,
            "description": "The child agent's concrete task.",
        },
        "categories": {
            "type": "array",
            "items": {"type": "string"},
            "uniqueItems": True,
            "description": "Capability categories relevant to the task. The child can call the tools discovered for its task directly.",
        },
        "working_path": {
            "type": "string",
            "minLength": 1,
            "description": "Absolute working directory for the child.",
        },
        "thinking_level": {"type": "string", "enum": ["none", "low", "medium", "high"]},
        "wait_for_result": {
            "type": "boolean",
            "default": True,
            "description": "Pause the parent loop until this child reports. Defaults to true.",
        },
        "defer_user_messages": {
            "type": "boolean",
            "default": False,
            "description": "Keep working while withholding assistant replies until this child reports.",
        },
    },
    "required": ["goal", "categories", "working_path", "thinking_level"],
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
    THINKING_LEVEL_TOOL_NAME: {
        "description": "Set reasoning effort for subsequent main-agent model requests. Defaults to medium.",
        "schema": THINKING_LEVEL_TOOL_SCHEMA,
        "registration": "thinking",
    },
    SPAWN_SUBAGENT_TOOL_NAME: {
        "description": "Delegate a bounded task to a subagent.",
        "schema": SPAWN_SUBAGENT_TOOL_SCHEMA,
        "registration": "subagent",
    },
    EXECUTION_REGISTRY_TOOL_NAME: {
        "description": "Manage tasks. Omit the task number when your current task is clear. For get or update, you may select by exact task objective; if selection is ambiguous, use one candidate's short integer ID. Verification is an object keyed by check name, with each value containing passed (boolean) and evidence (string). Registry errors mean the update was not applied; inspect the returned error details before retrying. Conversation and child IDs are managed automatically.",
        "schema": EXECUTION_REGISTRY_TOOL_SCHEMA,
        "registration": "coordinator",
    },
    CHANGE_MODE_TOOL_NAME: {
        "description": "Switch this conversation to agent or multiagent. In Plan mode, call only after the user explicitly approves implementation.",
        "schema": {
            "type": "object",
            "properties": {"mode": {"type": "string", "enum": ["agent", "multiagent"]}},
            "required": ["mode"],
            "additionalProperties": False,
        },
        "registration": "plan",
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
    SEND_MESSAGE_TOOL_NAME: {
        "description": "Send a message to another agent.",
        "schema": {
            "type": "object",
            "properties": {"target": {"type": "string"}, "message": {"type": "string"}},
            "required": ["target", "message"],
            "additionalProperties": False,
        },
        "registration": "internal",
    },
    GIT_MANAGE_TOOL_NAME: {
        "description": (
            "Run git operations: status, diff (staged/unstaged/both), log, add, commit (with stage_all option), "
            "push, pull, merge, rebase, checkout, branch, stash, blame, init. "
            "Always review the diff before committing: diff(mode='staged') then commit(message=..., diff_reviewed=True)."
        ),
        "schema": GIT_MANAGE_TOOL_SCHEMA,
        "registration": "builtin",
    },
}
