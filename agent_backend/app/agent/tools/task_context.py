"""Schema and validation for the per-job active-memory tool."""

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

TASK_CONTEXT_TOOL_NAME = "update_task_context"
TASK_CONTEXT_TOOL_DESCRIPTION = (
    "Patch canonical task context at meaningful milestones. "
    "Automatic facts are conservative; explicit update_task_context calls are required for decisions, plans, acceptance criteria, and nuanced verification. "
    "Raw tool output belongs in audit history, not structured context. Standard fields: goal (str), plan (list or str), "
    "acceptance_criteria, constraints, decisions, project_facts, files_changed, interfaces, completed_work, verification, "
    "pending_work, blockers, subagents (each list or str), kwargs (arbitrary context or fallback notes). "
    "Arbitrary custom keys and flexible JSON objects are also supported. "
    "Verification entries must be supported by successful tool results in conversation history; unsupported entries are omitted with an explanation. "
    "Set a field to null to clear it; lists replace that field. Do not copy raw tool output or repeat the transcript."
)
MAX_CONTEXT_PATCH_CHARS = 12_000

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
        default=None, description="Important facts learned about the project/codebase"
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
                    "description": "Important facts learned about the project/codebase",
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

def apply_task_context_patch(
    context: dict[str, Any], patch: dict[str, Any]
) -> dict[str, Any]:
    """Apply a validated field patch while preserving unrelated context fields."""
    from ..context import FIELDS, normalize_context

    updated = normalize_context(context)
    for key, value in patch.items():
        if key == "workspace":
            continue
        if value is None:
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
