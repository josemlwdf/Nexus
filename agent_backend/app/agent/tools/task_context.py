"""Schema and validation for the per-job active-memory tool."""

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

TASK_CONTEXT_TOOL_NAME = "update_task_context"
TASK_CONTEXT_TOOL_DESCRIPTION = (
    "Patch canonical task context at meaningful milestones. "
    "Automatic facts are conservative; explicit update_task_context calls are required for decisions, plans, acceptance criteria, and nuanced verification. "
    "Raw tool output belongs in audit history, not structured context. Standard fields: goal (str), plan (list or str), "
    "acceptance_criteria, constraints, decisions, project_facts, files_changed, interfaces, completed_work, verification, "
    "pending_work, blockers, subagents (each list or str), kwargs (arbitrary context or fallback notes). "
    "git_state is a mutable point-in-time snapshot automatically updated from git_manage status results — "
    "do NOT write ephemeral Git status facts (ahead/behind counts, clean/dirty state, modified files) into project_facts. "
    "project_facts is for durable knowledge about the codebase; git_state holds working-tree state and is replaced on each status call. "
    "Arbitrary custom keys and flexible JSON objects are also supported. "
    "Verification entries must be supported by successful tool results in conversation history; unsupported entries are omitted with an explanation. "
    "Set a field to null to clear it; lists replace that field. Do not copy raw tool output or repeat the transcript."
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
# Git mutating actions (invalidate git_state snapshot)
# ---------------------------------------------------------------------------

#: git_manage action values that mutate the working tree / history.
#: A successful call to any of these should clear (invalidate) git_state
#: so the agent re-fetches status before reasoning about tree state again.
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
# Git state snapshot builder
# ---------------------------------------------------------------------------

def parse_git_state_from_status(
    result: dict[str, Any],
    raw_text: str | None = None,
) -> dict[str, Any]:
    """Build a git_state snapshot from a successful git_manage status result.

    Accepts either a parsed JSON dict (preferred) or falls back to scanning
    *raw_text* for common textual patterns when the dict lacks keys.

    Working tree clean detection follows this priority:
    1. Explicit flags (clean, is_clean, dirty) override all field inspection
    2. If no explicit flag, inspect change-indicating fields:
       - modified, modified_files, changes
       - deleted, deleted_files
       - untracked, untracked_files
       - staged, unstaged
    3. Derivation rules:
       - ANY non-empty field → working_tree_clean = False
       - ALL present fields explicitly empty lists → working_tree_clean = True
       - No change fields present → working_tree_clean = None (unknown)

    Modified files aggregation:
    - Collects files from ALL change-indicating fields
    - Maintains order: modified first, then deleted, untracked, staged, unstaged
    - Deduplicates: each file appears only once

    Returns a dict with keys:
        branch, head, ahead, behind, working_tree_clean, modified_files,
        last_verified_at.
    """
    import datetime

    snapshot: dict[str, Any] = {
        "branch": None,
        "head": None,
        "ahead": None,
        "behind": None,
        "working_tree_clean": None,
        "modified_files": [],
        "last_verified_at": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }

    if isinstance(result, dict):
        # Branch
        snapshot["branch"] = (
            result.get("branch")
            or result.get("current_branch")
            or result.get("branch_name")
        )
        # HEAD commit hash
        snapshot["head"] = (
            result.get("head")
            or result.get("commit")
            or result.get("current_commit")
            or result.get("sha")
            or result.get("hash")
        )
        # Ahead / behind tracking counts
        if "ahead" in result:
            try:
                snapshot["ahead"] = int(result["ahead"])
            except (TypeError, ValueError):
                pass
        if "behind" in result:
            try:
                snapshot["behind"] = int(result["behind"])
            except (TypeError, ValueError):
                pass
        # Working tree clean flag
        # Priority 1: Explicit clean/dirty flags override all field inspection
        if "clean" in result:
            snapshot["working_tree_clean"] = bool(result["clean"])
        elif "is_clean" in result:
            snapshot["working_tree_clean"] = bool(result["is_clean"])
        elif "dirty" in result:
            snapshot["working_tree_clean"] = not bool(result["dirty"])
        else:
            # Priority 2: Inspect all change-indicating fields
            # Field list: modified, modified_files, changes, deleted, deleted_files,
            # untracked, untracked_files, staged, unstaged
            change_field_names = (
                "modified", "modified_files", "changes",
                "deleted", "deleted_files",
                "untracked", "untracked_files",
                "staged", "unstaged",
            )
            # Collect fields that are present and their values
            has_any_field = False
            has_non_empty_field = False
            all_present_are_empty = True
            
            for field_name in change_field_names:
                if field_name in result:
                    has_any_field = True
                    val = result[field_name]
                    if isinstance(val, list):
                        if len(val) > 0:
                            has_non_empty_field = True
                            all_present_are_empty = False
                    elif val:  # Non-list, non-empty value
                        has_non_empty_field = True
                        all_present_are_empty = False
            
            # Derive working_tree_clean based on aggregated inspection:
            # - If ANY field has changes → dirty (False)
            # - If ALL present fields are explicitly empty lists → clean (True)
            # - If no change fields present → unknown (None)
            if has_non_empty_field:
                snapshot["working_tree_clean"] = False
            elif has_any_field and all_present_are_empty:
                snapshot["working_tree_clean"] = True
            # else: working_tree_clean remains None (no change fields found)
        
        # Modified file list - aggregate ALL change-indicating fields
        # Order: modified, deleted, untracked, staged, unstaged
        # Ensure each file appears only once (deduplicate)
        all_changed_files: list[str] = []
        seen_files: set[str] = set()
        
        # Priority order for aggregation
        aggregation_fields = [
            ("modified", "modified_files", "changes"),
            ("deleted", "deleted_files"),
            ("untracked", "untracked_files"),
            ("staged",),
            ("unstaged",),
        ]
        
        for field_group in aggregation_fields:
            for key in field_group:
                val = result.get(key)
                if isinstance(val, list) and val:
                    for f in val:
                        file_str = str(f)
                        if file_str not in seen_files:
                            all_changed_files.append(file_str)
                            seen_files.add(file_str)
                    break  # Only use first matching field in each group
        
        snapshot["modified_files"] = all_changed_files

    # Text-pattern fallback using raw_text or serialized result
    text = raw_text or (
        json.dumps(result, ensure_ascii=False) if isinstance(result, dict) else ""
    )
    text_lower = text.lower()

    if snapshot["working_tree_clean"] is None:
        if any(m in text_lower for m in ("working tree clean", "nothing to commit", "no changes")):
            snapshot["working_tree_clean"] = True
        elif any(m in text_lower for m in ("modified:", "untracked files:", "changes not staged")):
            snapshot["working_tree_clean"] = False

    if snapshot["branch"] is None:
        m = re.search(r"(?:on branch|branch[:\s]+)\s*([\w./_-]+)", text_lower)
        if m:
            snapshot["branch"] = m.group(1).strip()

    if snapshot["ahead"] is None:
        m = re.search(
            r"ahead.*?by\s+(\d+)|ahead\s+(\d+)|(\d+)\s+commit.*?ahead",
            text_lower,
        )
        if m:
            val = next(g for g in m.groups() if g is not None)
            try:
                snapshot["ahead"] = int(val)
            except ValueError:
                pass

    if snapshot["behind"] is None:
        m = re.search(
            r"behind.*?by\s+(\d+)|behind\s+(\d+)|(\d+)\s+commit.*?behind",
            text_lower,
        )
        if m:
            val = next(g for g in m.groups() if g is not None)
            try:
                snapshot["behind"] = int(val)
            except ValueError:
                pass

    return snapshot

# ---------------------------------------------------------------------------
# Pydantic model for structured content patches
# ---------------------------------------------------------------------------

class TaskContextContent(BaseModel):
    """Content fields for task context patch."""

    model_config = ConfigDict(extra="allow")

    goal: str | None = Field(
        default=None, description="Current primary objective or user goal"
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
    git_state: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Mutable point-in-time Git working-tree snapshot. "
            "Automatically replaced on each successful git_manage status call. "
            "Fields: branch, head, ahead, behind, working_tree_clean, modified_files, last_verified_at. "
            "Set to null to invalidate/clear the snapshot."
        ),
    )
    kwargs: Any = Field(
        default=None,
        description="Arbitrary additional context, unstructured notes, or fallback payload",
    )

    @field_validator("goal", mode="before")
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
            "description": "Partial field patch for task context containing standard fields or arbitrary custom keys",
            "additionalProperties": True,
            "properties": {
                "goal": {
                    "type": "string",
                    "default": None,
                    "description": "Current primary objective or user goal",
                },
                "plan": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Planned steps or approach to achieve the goal",
                },
                "acceptance_criteria": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Specific conditions required for completion",
                },
                "constraints": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Technical, operational, or design boundaries",
                },
                "decisions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Key architectural or implementation decisions",
                },
                "project_facts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": (
                        "Durable facts about the project/codebase. "
                        "Do NOT include ephemeral Git status here."
                    ),
                },
                "files_changed": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Paths of files created, modified, or removed",
                },
                "interfaces": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "API endpoints, CLI commands, or contracts added or changed",
                },
                "completed_work": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Verified steps and milestones completed",
                },
                "verification": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Test results, checks performed, and verification evidence",
                },
                "pending_work": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Remaining tasks or next steps",
                },
                "blockers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Current blockers, issues, or blockers resolved",
                },
                "subagents": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": None,
                    "description": "Subagent references, assignments, and summary results",
                },
                "git_state": {
                    "type": ["object", "null"],
                    "default": None,
                    "description": (
                        "Mutable point-in-time Git snapshot. "
                        "Automatically maintained — set to null to invalidate. "
                        "Fields: branch, head, ahead, behind, working_tree_clean, "
                        "modified_files, last_verified_at."
                    ),
                    "properties": {
                        "branch": {"type": ["string", "null"]},
                        "head": {"type": ["string", "null"]},
                        "ahead": {"type": ["integer", "null"]},
                        "behind": {"type": ["integer", "null"]},
                        "working_tree_clean": {"type": ["boolean", "null"]},
                        "modified_files": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "last_verified_at": {"type": ["string", "null"]},
                    },
                    "additionalProperties": True,
                },
                "kwargs": {
                    "default": None,
                    "description": "Arbitrary additional context, unstructured notes, or fallback payload",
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
                    if key != "updated_fields"
                }
            model = TaskContextContent.model_validate(content)
        return {"content": model.model_dump(exclude_unset=True)}
    except Exception:
        return {"content": {"kwargs": content}}

# ---------------------------------------------------------------------------
# Patch application
# ---------------------------------------------------------------------------

def apply_task_context_patch(
    context: dict[str, Any], patch: dict[str, Any]
) -> dict[str, Any]:
    """Apply a validated field patch while preserving unrelated context fields.

    ``git_state`` uses **replace** semantics: a non-None dict value completely
    replaces the previous snapshot; ``None`` removes/invalidates it.
    All standard list fields (project_facts, etc.) continue to use replace
    semantics for the whole list (the caller builds the full desired list).
    """
    from ..context import FIELDS, normalize_context

    updated = normalize_context(context)
    for key, value in patch.items():
        if key == "workspace":
            continue
        if key == "git_state":
            # Replace semantics: None removes, dict replaces entirely.
            if value is None:
                updated.pop("git_state", None)
            elif isinstance(value, dict):
                updated["git_state"] = value
            # Non-dict non-None git_state values are silently ignored.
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
