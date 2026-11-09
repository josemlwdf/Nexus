"""Schema and validation for the built-in user message tool."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

SEND_MESSAGE_TOOL_NAME = "send_message"


class SendMessageArguments(BaseModel):
    """Send a brief note to the user without stopping the working loop."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., description="Text to send user. Short and clear.")

    @field_validator("message")
    @classmethod
    def _normalize_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("message must be a non-empty string")
        return cleaned


SEND_MESSAGE_TOOL_SCHEMA: dict[str, Any] = SendMessageArguments.model_json_schema()


def validate_send_message_arguments(arguments: Any) -> dict[str, Any]:
    """Validate send_message arguments and return normalized data."""
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be an object")
    try:
        model = SendMessageArguments.model_validate(arguments)
    except ValidationError as exc:
        raise ValueError(str(exc.errors()[0].get("msg", exc))) from exc
    return model.model_dump()
