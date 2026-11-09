"""Schema and validation for the built-in human question tool."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

QUESTION_TOOL_NAME = "ask_question"


class AskQuestionArguments(BaseModel):
    """Ask user a question and wait for answer."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., description="The question to ask user.")
    options: list[str] = Field(..., description="Choices user can pick.")
    recommended: str = Field(..., description="Best pick. Must match one option.")

    @field_validator("question", "recommended")
    @classmethod
    def _strip_and_validate_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must be a non-empty string")
        return cleaned

    @field_validator("options")
    @classmethod
    def _normalize_options(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("must include at least one option")
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("each option must be a string")
            item = item.strip()
            if not item:
                raise ValueError("options cannot be empty")
            cleaned.append(item)
        return cleaned

    @model_validator(mode="after")
    def _validate_recommended_option(self) -> "AskQuestionArguments":
        if self.recommended not in self.options:
            raise ValueError("recommended must match one of the options")
        return self


QUESTION_TOOL_SCHEMA: dict[str, Any] = AskQuestionArguments.model_json_schema()


def validate_question_arguments(arguments: Any) -> dict[str, Any]:
    """Validate ask_question arguments and return normalized data."""
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be an object")
    try:
        model = AskQuestionArguments.model_validate(arguments)
    except ValidationError as exc:
        raise ValueError(str(exc.errors()[0].get("msg", exc))) from exc
    return model.model_dump()
