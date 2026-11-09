"""Schema and validation for the per-job active-memory tool."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

SCRATCHPAD_TOOL_NAME = "update_scratchpad"
SCRATCHPAD_TOOL_DESCRIPTION = (
    "Keep concise task notes. Update after key decisions or before pauses; "
    "replace the whole scratchpad and remove stale details."
)
MAX_SCRATCHPAD_CHARS = 12_000


class ScratchpadArguments(BaseModel):
    """Replace the current job's concise task notes."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(
        ...,
        max_length=MAX_SCRATCHPAD_CHARS,
        description=(
            "Full replacement: goal, constraints, verified facts, decisions, open "
            "questions, blockers, and next steps. Omit stale or redundant details, "
            "private reasoning, secrets, credentials, and raw tool output. Aim for "
            "under 1,500 characters (max 12,000); empty clears it."
        ),
    )

    @field_validator("content")
    @classmethod
    def _normalize_content(cls, value: str) -> str:
        return value.strip()


SCRATCHPAD_TOOL_SCHEMA: dict[str, Any] = ScratchpadArguments.model_json_schema()


def validate_scratchpad_arguments(arguments: Any) -> dict[str, Any]:
    """Validate a full scratchpad replacement."""
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be an object")
    try:
        model = ScratchpadArguments.model_validate(arguments)
    except ValidationError as exc:
        raise ValueError(str(exc.errors()[0].get("msg", exc))) from exc
    return model.model_dump()
