"""Schema and validation for the per-job active-memory tool."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


TASK_CONTEXT_TOOL_NAME = "update_task_context"
TASK_CONTEXT_TOOL_DESCRIPTION = (
    "Patch canonical task context at meaningful milestones. Standard fields: goal (str), plan (list or str), workspace (str), "
    "acceptance_criteria, constraints, decisions, project_facts, files_changed, interfaces, completed_work, verification, "
    "pending_work, blockers, subagents (each list or str). Arbitrary custom keys and flexible JSON objects are also supported. "
    "Set a field to null to clear it; lists replace that field. Do not copy raw tool output or repeat the transcript."
)
MAX_CONTEXT_PATCH_CHARS = 12_000


class TaskContextContent(BaseModel):
    """Content fields for task context patch."""

    model_config = ConfigDict(extra="allow")

    goal: str | None = Field(default=None, description="Current primary objective or user goal")
    plan: list[str] | str | None = Field(default=None, description="Planned steps or approach to achieve the goal")
    workspace: str | None = Field(default=None, description="Workspace path or active working directory")
    acceptance_criteria: list[str] | str | None = Field(default=None, description="Specific conditions required for completion")
    constraints: list[str] | str | None = Field(default=None, description="Technical, operational, or design boundaries")
    decisions: list[str] | str | None = Field(default=None, description="Key architectural or implementation decisions")
    project_facts: list[str] | str | None = Field(default=None, description="Important facts learned about the project/codebase")
    files_changed: list[str] | str | None = Field(default=None, description="Paths of files created, modified, or removed")
    interfaces: list[str] | str | None = Field(default=None, description="API endpoints, CLI commands, or contracts added or changed")
    completed_work: list[str] | str | None = Field(default=None, description="Verified steps and milestones completed")
    verification: list[str] | str | None = Field(default=None, description="Test results, checks performed, and verification evidence")
    pending_work: list[str] | str | None = Field(default=None, description="Remaining tasks or next steps")
    blockers: list[str] | str | None = Field(default=None, description="Current blockers, issues, or blockers resolved")
    subagents: list[str] | str | None = Field(default=None, description="Subagent references, assignments, and summary results")

    @field_validator("goal", "workspace", mode="before")
    @classmethod
    def _coerce_str_fields(cls, v: Any) -> Any:
        if v is not None and not isinstance(v, str):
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
        if isinstance(v, list):
            return [str(x) for x in v]
        if isinstance(v, (int, float, bool)):
            return str(v)
        return v


class TaskContextArguments(BaseModel):
    """Patch canonical structured task context."""

    model_config = ConfigDict(extra="allow")

    content: TaskContextContent = Field(
        ...,
        description="Partial field patch for task context containing standard fields or arbitrary custom keys",
    )


def _resolve_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline all $ref entries from $defs so providers receive a flat schema."""
    import copy

    resolved = copy.deepcopy(schema)
    defs = resolved.pop("$defs", {})

    def _inline(node: Any) -> Any:
        if isinstance(node, list):
            return [_inline(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref_key = node["$ref"].split("/")[-1]
            inlined = copy.deepcopy(defs.get(ref_key, {}))
            # Merge sibling keys from the $ref node (e.g. description override)
            for k, v in node.items():
                if k != "$ref":
                    inlined[k] = v
            return _inline(inlined)
        return {k: _inline(v) for k, v in node.items()}

    return _inline(resolved)


TASK_CONTEXT_TOOL_SCHEMA: dict[str, Any] = _resolve_refs(TaskContextArguments.model_json_schema())


def validate_task_context_arguments(arguments: Any) -> dict[str, Any]:
    """Validate a partial structured context patch."""
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be an object")
    if "content" not in arguments:
        arguments = {"content": arguments}
    elif not isinstance(arguments.get("content"), (dict, TaskContextContent)):
        raise ValueError("content must be an object")
    try:
        model = TaskContextArguments.model_validate(arguments)
    except ValidationError as exc:
        raise ValueError(str(exc.errors()[0].get("msg", exc))) from exc
    content = model.content
    if isinstance(content, TaskContextContent):
        return {"content": content.model_dump(exclude_unset=True)}
    return {"content": content}


def apply_task_context_patch(context: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Apply a validated field patch while preserving unrelated context fields."""
    from ..context import FIELDS, normalize_context

    updated = normalize_context(context)
    for key, value in patch.items():
        if value is None:
            if key in {"goal", "workspace"}:
                updated[key] = ""
            elif key in FIELDS:
                updated[key] = []
            else:
                updated.pop(key, None)
        elif key in {"goal", "workspace"}:
            updated[key] = value if isinstance(value, str) else str(value)
        elif key in FIELDS:
            if isinstance(value, list):
                updated[key] = [str(item) for item in value]
            else:
                updated[key] = [str(value)]
        else:
            updated[key] = value
    return updated
