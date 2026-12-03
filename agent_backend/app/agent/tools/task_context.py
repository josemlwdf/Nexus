"""Schema and validation for the per-job active-memory tool."""

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

TASK_CONTEXT_TOOL_NAME = "update_task_context"
TASK_CONTEXT_TOOL_DESCRIPTION = (
    "Patch canonical task context once execution has begun. null clears a field; lists replace it. "
    "verification must cite real tool results. git_state is application-managed and not patchable. "
    "See TASK CONTEXT MANAGEMENT in the system prompt."
)
MAX_CONTEXT_PATCH_CHARS = 12_000

# ---------------------------------------------------------------------------
# Ephemeral Git status fact detection
# ---------------------------------------------------------------------------

# Patterns that identify ephemeral Git status claims inside project_facts.
# These are volatile state facts that belong in git_state, not durable knowledge.
_GIT_EPHEMERAL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bahead\b.*?\b\d+\b", re.IGNORECASE),
    re.compile(r"\bbehind\b.*?\b\d+\b", re.IGNORECASE),
    re.compile(r"\b\d+\b.*?\bahead\b", re.IGNORECASE),
    re.compile(r"\b\d+\b.*?\bbehind\b", re.IGNORECASE),
    re.compile(r"working.{0,5}tree.{0,5}clean", re.IGNORECASE),
    re.compile(r"nothing.{0,5}to.{0,5}commit", re.IGNORECASE),
    re.compile(r"working.{0,5}directory.{0,5}clean", re.IGNORECASE),
    re.compile(r"clean.{0,5}working.{0,5}tree", re.IGNORECASE),
    re.compile(r"unstaged.{0,10}changes?", re.IGNORECASE),
    re.compile(r"untracked.{0,5}files?", re.IGNORECASE),
    re.compile(r"\bmodified.{0,5}files?", re.IGNORECASE),
    re.compile(r"staged.{0,10}changes?", re.IGNORECASE),
    re.compile(r"\bgit\s+status\b", re.IGNORECASE),
]

def _is_ephemeral_git_fact(fact: str) -> bool:
    """Return True if a project_facts entry is an ephemeral Git status claim."""
    return any(pat.search(fact) for pat in _GIT_EPHEMERAL_PATTERNS)

def _strip_ephemeral_git_facts(facts: list[str]) -> list[str]:
    """Filter out ephemeral Git status entries from project_facts."""
    return [f for f in facts if not _is_ephemeral_git_fact(f)]

# ---------------------------------------------------------------------------
# Git mutating actions (refresh git_state when structured state is returned)
# ---------------------------------------------------------------------------

#: git_manage action values that mutate the working tree / history.
#: Mutations may change Git state, so require a returned structured snapshot or
#: retain the previous one with its stale marker set.
GIT_MUTATING_ACTIONS: frozenset[str] = frozenset({
    "commit",
    "create_commit",
    "push",
    "pull",
    "merge",
    "rebase",
    "stage",
    "add",
    "reset",
    "revert",
    "checkout",
    "switch",
    "branch",
    "stash",
    "cherry_pick",
    "cherry-pick",
    "amend",
})

# ---------------------------------------------------------------------------
# Git state snapshot validation
# ---------------------------------------------------------------------------

GIT_STATE_REQUIRED_FIELDS = frozenset({
    "branch", "head", "ahead", "behind", "working_tree_clean",
    "modified_files", "last_verified_at",
})

def validate_git_state(value: Any) -> dict[str, Any] | None:
    """Return an unchanged valid structured Git snapshot, or None."""
    if not isinstance(value, dict) or not GIT_STATE_REQUIRED_FIELDS.issubset(value):
        return None
    if value["branch"] is not None and not isinstance(value["branch"], str):
        return None
    if value["head"] is not None and not isinstance(value["head"], str):
        return None
    for key in ("ahead", "behind"):
        number = value[key]
        if number is not None and (type(number) is not int or number < 0):
            return None
    if type(value["working_tree_clean"]) is not bool:
        return None
    files = value["modified_files"]
    if not isinstance(files, list) or any(not isinstance(path, str) for path in files):
        return None
    if not isinstance(value["last_verified_at"], str):
        return None
    for key in ("modified_count", "deleted_count"):
        # Present only when the inline path list was omitted for size.
        if key in value and (type(value[key]) is not int or value[key] < 0):
            return None
    if value["working_tree_clean"] and (files or value.get("modified_count")):
        return None
    if "stale" in value and type(value["stale"]) is not bool:
        return None
    return dict(value)

def stale_git_state(value: Any) -> dict[str, Any] | None:
    """Preserve an existing snapshot while marking it stale."""
    if not isinstance(value, dict):
        return None
    stale = dict(value)
    stale["stale"] = True
    return stale

# ---------------------------------------------------------------------------
# Pydantic model for structured content patches
# ---------------------------------------------------------------------------

class TaskContextContent(BaseModel):
    """Content fields for task context patch."""

    model_config = ConfigDict(extra="allow")

    goal: str | None = Field(
        default=None, description="Current primary objective or user goal"
    )
    expected_outcome: str | None = Field(
        default=None, description="Description of the expected end result"
    )
    context: list[str] | str | None = Field(
        default=None, description="Relevant background extracted from the request"
    )
    unresolved_questions: list[str] | str | None = Field(
        default=None,
        description="Only genuinely missing information; remove entries once answered",
    )
    plan: list[str] | str | None = Field(
        default=None, description="Planned steps or approach to achieve the goal"
    )
    acceptance_criteria: list[str] | str | None = Field(
        default=None, description="Specific conditions required for completion"
    )
    constraints: list[str] | str | None = Field(
        default=None, description="Technical, operational, or design boundaries"
    )
    decisions: list[str] | str | None = Field(
        default=None, description="Key architectural or implementation decisions"
    )
    project_facts: list[str] | str | None = Field(
        default=None,
        description=(
            "Durable facts learned about the project/codebase. "
            "Do NOT include ephemeral Git status (ahead/behind, clean/dirty, modified files) — "
            "those belong in git_state."
        ),
    )
    files_changed: list[str] | str | None = Field(
        default=None, description="Paths of files created, modified, or removed"
    )
    interfaces: list[str] | str | None = Field(
        default=None,
        description="API endpoints, CLI commands, or contracts added or changed",
    )
    completed_work: list[str] | str | None = Field(
        default=None, description="Verified steps and milestones completed"
    )
    verification: list[str] | str | None = Field(
        default=None,
        description="Test results, checks performed, and verification evidence",
    )
    pending_work: list[str] | str | None = Field(
        default=None, description="Remaining tasks or next steps"
    )
    blockers: list[str] | str | None = Field(
        default=None, description="Current blockers, issues, or blockers resolved"
    )
    subagents: list[str] | str | None = Field(
        default=None,
        description="Subagent references, assignments, and summary results",
    )
    kwargs: Any = Field(
        default=None,
        description="Arbitrary additional context, unstructured notes, or fallback payload",
    )

    @field_validator("goal", "expected_outcome", mode="before")
    @classmethod
    def _coerce_str_fields(cls, v: Any) -> Any:
        """Coerce str fields function."""
        if v is None:
            return None
        if not isinstance(v, str):
            if isinstance(v, (dict, list)):
                return json.dumps(v, ensure_ascii=False)
            return str(v)
        return v

    @field_validator(
        "context",
        "unresolved_questions",
        "plan",
        "acceptance_criteria",
        "constraints",
        "decisions",
        "project_facts",
        "files_changed",
        "interfaces",
        "completed_work",
        "verification",
        "pending_work",
        "blockers",
        "subagents",
        mode="before",
    )
    @classmethod
    def _coerce_list_fields(cls, v: Any) -> Any:
        """Coerce list fields function."""
        if v is None:
            return None
        if isinstance(v, (list, set, tuple)):
            return [
                str(x)
                if not isinstance(x, (dict, list))
                else json.dumps(x, ensure_ascii=False)
                for x in v
            ]
        if isinstance(v, dict):
            return [f"{k}: {val}" for k, val in v.items()]
        if isinstance(v, (int, float, bool)):
            return str(v)
        if isinstance(v, str):
            return v
        return str(v)

# ---------------------------------------------------------------------------
# JSON schema for the tool
# ---------------------------------------------------------------------------

TASK_CONTEXT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "content": {
            "type": "object",
            "description": (
                "Partial field patch for task context containing standard fields or arbitrary custom keys. "
                "git_state is application-managed and cannot be patched here."
            ),
            "additionalProperties": True,
            "properties": {
                "goal": {
                    "type": "string",
                    "default": None,
                    "description": "Current primary objective",
                },
                "expected_outcome": {
                    "type": "string",
                    "default": None,
                    "description": "Expected end result",
                },
                "context": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Relevant background for the task",
                },
                "unresolved_questions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Genuinely missing information; drop once answered",
                },
                "plan": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Planned steps",
                },
                "acceptance_criteria": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Conditions required for completion",
                },
                "constraints": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Boundaries",
                },
                "decisions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Key implementation decisions",
                },
                "project_facts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Durable codebase facts; no ephemeral Git state",
                },
                "files_changed": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Files created, modified, or removed",
                },
                "interfaces": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "APIs, CLI commands, or contracts changed",
                },
                "completed_work": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Verified completed steps",
                },
                "verification": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Verification evidence (must cite real tool results)",
                },
                "pending_work": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Remaining tasks",
                },
                "blockers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Current blockers",
                },
                "subagents": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Subagent assignments and results",
                },
                "kwargs": {
                    "default": None,
                    "description": "Arbitrary extra context",
                },
            },
        }
    },
    "required": ["content"],
    "additionalProperties": False,
}

# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------

def validate_task_context_arguments(arguments: Any) -> dict[str, Any]:
    """Validate a partial structured context patch while preserving flat arguments."""
    if arguments is None:
        return {"content": {}}

    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
            if isinstance(parsed, dict):
                arguments = parsed
            else:
                return {"content": {"kwargs": parsed}}
        except (TypeError, ValueError):
            return {"content": {"kwargs": arguments}}

    if not isinstance(arguments, dict):
        return {"content": {"kwargs": arguments}}

    if "content" in arguments:
        content = arguments["content"]
        if isinstance(content, str) or not isinstance(
            content, (dict, TaskContextContent)
        ):
            raise ValueError("content must be a JSON object")

        if isinstance(content, dict):
            sibling_keys: dict = {k: v for k, v in arguments.items() if k != "content"}
            if sibling_keys:
                content: dict = {**sibling_keys, **content}
    else:
        content = arguments

    try:
        if isinstance(content, TaskContextContent):
            model = content
        else:
            # This field is used only in redacted model history. Treat it as
            # metadata so replaying a summary cannot patch canonical context.
            if isinstance(content, dict):
                content: dict = {
                    key: value
                    for key, value in content.items()
                    if key not in {"updated_fields", "git_state"}
                }
            model = TaskContextContent.model_validate(content)
        return {"content": model.model_dump(exclude_unset=True)}
    except Exception:
        if isinstance(content, dict):
            content = {key: value for key, value in content.items() if key != "git_state"}
        return {"content": {"kwargs": content}}

# ---------------------------------------------------------------------------
# Patch application
# ---------------------------------------------------------------------------

SPECIFICATION_OWNED_FIELDS = frozenset(
    {"goal", "expected_outcome", "acceptance_criteria", "constraints"}
)

# Compiler-seeded fields the execution agent may update as it learns more.
_AGENT_LIST_EXTRAS = frozenset({"context", "unresolved_questions"})


def apply_task_context_patch(
    context: dict[str, Any],
    patch: dict[str, Any],
    *,
    application_managed: bool = False,
    specification_owned: bool = False,
) -> dict[str, Any]:
    """Apply a validated field patch while preserving unrelated context fields.

    ``git_state`` is application-managed and is preserved regardless of any
    model-authored patch value.
    All standard list fields (project_facts, etc.) continue to use replace
    semantics for the whole list (the caller builds the full desired list).

    ``goal``, ``acceptance_criteria`` and ``constraints`` are compiler-owned in
    the execution agent (pass ``specification_owned=True``): execution can
    never silently rewrite the specification it was given.  The evaluator and
    the compiler persist those fields through their own paths.
    """
    from ..context import FIELDS, normalize_context

    updated = normalize_context(context)
    for key, value in patch.items():
        if key == "workspace":
            continue
        if specification_owned and key in SPECIFICATION_OWNED_FIELDS:
            continue
        if key == "git_state":
            if application_managed and isinstance(value, dict):
                updated[key] = value
            continue
        elif key in _AGENT_LIST_EXTRAS or key == "expected_outcome":
            if value is None or value == [] or value == "":
                updated.pop(key, None)
            elif key == "expected_outcome":
                updated[key] = value if isinstance(value, str) else str(value)
            else:
                updated[key] = (
                    [str(item) for item in value]
                    if isinstance(value, list)
                    else [str(value)]
                )
        elif value is None:
            if key == "goal":
                updated[key] = ""
            elif key in FIELDS:
                updated[key] = []
            else:
                updated.pop(key, None)
        elif key == "goal":
            updated[key] = value if isinstance(value, str) else str(value)
        elif key in FIELDS:
            if isinstance(value, list):
                updated[key] = [str(item) for item in value]
            else:
                updated[key] = [str(value)]
        elif key == "kwargs":
            if isinstance(updated.get("kwargs"), dict) and isinstance(value, dict):
                updated["kwargs"] = {**updated["kwargs"], **value}
            else:
                updated["kwargs"] = value
        else:
            updated[key] = value
    return updated
