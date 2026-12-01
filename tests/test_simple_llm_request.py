"""Regression tests for goals.simple_llm_request."""

from __future__ import annotations

import types
from unittest.mock import MagicMock, patch

import pytest

from agent_backend.app.agent.goals import simple_llm_request


def _make_response(content: str):
    """Return an object-attribute-style response like a real litellm response."""
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    # Ensure it doesn't pass isinstance(response, dict)
    resp.__class__ = MagicMock  # not dict
    return resp


def _make_dict_response(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


def _make_bad_request_error(message: str):
    """Create an exception whose type.__name__ == 'BadRequestError'."""
    BadRequestError = type("BadRequestError", (Exception,), {})
    return BadRequestError(message)


def _resolve_passthrough(*, model, provider):
    return f"{provider}/{model}"


@patch("agent_backend.app.agent.loop._resolve_litellm_model", side_effect=_resolve_passthrough)
@patch("litellm.completion")
def test_reasoning_effort_low_in_initial_call(mock_completion, mock_resolve):
    mock_completion.return_value = _make_response("ok")
    simple_llm_request(model="gpt-4o", provider="openai", system_prompt="sys", context="ctx")
    call_kwargs = mock_completion.call_args[1]
    assert call_kwargs.get("reasoning_effort") == "low"


@patch("agent_backend.app.agent.loop._resolve_litellm_model", side_effect=_resolve_passthrough)
@patch("litellm.completion")
def test_fallback_retry_on_reasoning_effort_rejection(mock_completion, mock_resolve):
    err = _make_bad_request_error("reasoning_effort is not supported")
    mock_completion.side_effect = [err, _make_response("fallback ok")]
    result = simple_llm_request(model="m", provider="p", system_prompt="s", context="c")
    assert result == "fallback ok"
    assert mock_completion.call_count == 2
    # Retry must not include reasoning_effort
    retry_kwargs = mock_completion.call_args_list[1][1]
    assert "reasoning_effort" not in retry_kwargs


@pytest.mark.parametrize("phrase", [
    "reasoning_effort",
    "unsupported",
    "unknown parameter",
    "unknown field",
    "unrecognized",
    "invalid parameter",
])
@patch("agent_backend.app.agent.loop._resolve_litellm_model", side_effect=_resolve_passthrough)
@patch("litellm.completion")
def test_fallback_triggers_on_all_rejection_phrases(mock_completion, mock_resolve, phrase):
    err = _make_bad_request_error(f"The parameter {phrase} is bad")
    mock_completion.side_effect = [err, _make_response("ok")]
    result = simple_llm_request(model="m", provider="p", system_prompt="s", context="c")
    assert result == "ok"
    assert mock_completion.call_count == 2


@patch("agent_backend.app.agent.loop._resolve_litellm_model", side_effect=_resolve_passthrough)
@patch("litellm.completion")
def test_non_matching_bad_request_error_reraises(mock_completion, mock_resolve):
    err = _make_bad_request_error("content policy violation")
    mock_completion.side_effect = err
    with pytest.raises(type(err)):
        simple_llm_request(model="m", provider="p", system_prompt="s", context="c")
    assert mock_completion.call_count == 1


@patch("agent_backend.app.agent.loop._resolve_litellm_model", side_effect=_resolve_passthrough)
@patch("litellm.completion")
def test_other_exception_type_reraises_without_retry(mock_completion, mock_resolve):
    mock_completion.side_effect = ValueError("network error")
    with pytest.raises(ValueError):
        simple_llm_request(model="m", provider="p", system_prompt="s", context="c")
    assert mock_completion.call_count == 1


@patch("agent_backend.app.agent.loop._resolve_litellm_model", side_effect=_resolve_passthrough)
@patch("litellm.completion")
def test_api_key_included_when_truthy(mock_completion, mock_resolve):
    mock_completion.return_value = _make_response("ok")
    simple_llm_request(model="m", provider="p", system_prompt="s", context="c", api_key="secret")
    assert mock_completion.call_args[1].get("api_key") == "secret"


@patch("agent_backend.app.agent.loop._resolve_litellm_model", side_effect=_resolve_passthrough)
@patch("litellm.completion")
def test_api_key_absent_when_falsy(mock_completion, mock_resolve):
    mock_completion.return_value = _make_response("ok")
    simple_llm_request(model="m", provider="p", system_prompt="s", context="c", api_key=None)
    assert "api_key" not in mock_completion.call_args[1]
    simple_llm_request(model="m", provider="p", system_prompt="s", context="c", api_key="")
    assert "api_key" not in mock_completion.call_args[1]


@patch("agent_backend.app.agent.goals.normalize_litellm_api_base", return_value="https://normalized/")
@patch("agent_backend.app.agent.loop._resolve_litellm_model", side_effect=_resolve_passthrough)
@patch("litellm.completion")
def test_api_base_normalized_and_included(mock_completion, mock_resolve, mock_normalize):
    mock_completion.return_value = _make_response("ok")
    simple_llm_request(model="m", provider="p", system_prompt="s", context="c", api_base="http://raw/")
    mock_normalize.assert_called_once_with(provider="p", base_url="http://raw/")
    assert mock_completion.call_args[1].get("api_base") == "https://normalized/"


@patch("agent_backend.app.agent.loop._resolve_litellm_model", side_effect=_resolve_passthrough)
@patch("litellm.completion")
def test_api_base_absent_when_falsy(mock_completion, mock_resolve):
    mock_completion.return_value = _make_response("ok")
    simple_llm_request(model="m", provider="p", system_prompt="s", context="c", api_base=None)
    assert "api_base" not in mock_completion.call_args[1]


@patch("agent_backend.app.agent.loop._resolve_litellm_model", side_effect=_resolve_passthrough)
@patch("litellm.completion")
def test_raises_type_error_on_none_content(mock_completion, mock_resolve):
    mock_completion.return_value = _make_dict_response.__func__ if False else {"choices": [{"message": {"content": None}}]}
    with pytest.raises(TypeError, match="simple_llm_request_missing_response"):
        simple_llm_request(model="m", provider="p", system_prompt="s", context="c")


@patch("agent_backend.app.agent.loop._resolve_litellm_model", side_effect=_resolve_passthrough)
@patch("litellm.completion")
def test_dict_shaped_response_handled(mock_completion, mock_resolve):
    mock_completion.return_value = _make_dict_response("dict result")
    result = simple_llm_request(model="m", provider="p", system_prompt="s", context="c")
    assert result == "dict result"


@patch("agent_backend.app.agent.loop._resolve_litellm_model", side_effect=_resolve_passthrough)
@patch("litellm.completion")
def test_object_shaped_response_handled(mock_completion, mock_resolve):
    mock_completion.return_value = _make_response("object result")
    result = simple_llm_request(model="m", provider="p", system_prompt="s", context="c")
    assert result == "object result"
