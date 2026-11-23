"""Schema and validation for the built-in human question tool."""

from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

QUESTION_TOOL_NAME = "ask_question"

class AskQuestionArguments(BaseModel):
    """Ask user a question and wait for answer."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., description="The question to ask user.")
    options: list[str] = Field(
        default_factory=list,
        description="Choices user can pick. Use an empty list for an open-ended question.",
    )
    recommended: str = Field(
        default="",
        description="Best pick. Must match one option; leave empty when there are no options.",
    )

    @field_validator("question")
    @classmethod
    def _strip_and_validate_text(cls, value: str) -> str:
        """Strip and validate text function."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be a non-empty string")
        return cleaned

    @field_validator("recommended")
    @classmethod
    def _strip_recommended(cls, value: str) -> str:
        """Strip recommended function."""
        return value.strip()

    @field_validator("options")
    @classmethod
    def _normalize_options(cls, value: list[str]) -> list[str]:
        """Normalize options function."""
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise TypeError("each option must be a string")
            item = item.strip()
            if not item:
                raise ValueError("options cannot be empty")
            cleaned.append(item)
        return cleaned

    @model_validator(mode="after")
    def _validate_recommended_option(self) -> "AskQuestionArguments":
        """Validate recommended option function."""
        if not self.options and not self.recommended:
            return self
        if self.recommended not in self.options:
            raise ValueError("recommended must match one of the options")
        return self

QUESTION_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "question": {
            "type": "string",
            "description": "The question to ask user.",
        },
        "options": {
            "type": "array",
            "items": {"type": "string"},
            "default": [],
            "description": "Choices user can pick. Use an empty list for an open-ended question.",
        },
        "recommended": {
            "type": "string",
            "default": "",
            "description": "Best pick. Must match one option; leave empty when there are no options.",
        },
    },
    "required": ["question"],
    "additionalProperties": False,
}

def validate_question_arguments(arguments: Any) -> dict[str, Any]:
    """Validate ask_question arguments and return normalized data."""
    if not isinstance(arguments, dict):
        raise TypeError("tool arguments must be an object")
    try:
        model = AskQuestionArguments.model_validate(arguments)
    except ValidationError as exc:
        raise ValueError(str(exc.errors()[0].get("msg", exc))) from exc
    return model.model_dump()
