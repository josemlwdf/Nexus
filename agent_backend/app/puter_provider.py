"""LiteLLM CustomLLM provider for Puter /drivers/call (free-tier compatible).

Registering this module makes litellm.completion() calls with model strings
prefixed with "puter/" post to https://api.puter.com/drivers/call instead of
the blocked /puterai/openai/v1/chat/completions gateway.

Usage:
    import agent_backend.app.puter_provider  # side-effect: registers handler

    litellm.completion(
        model="puter/deepseek/deepseek-v4-pro",
        messages=[{"role": "user", "content": "Hello"}],
        api_key="<PUTER_AUTH_TOKEN>",
    )
"""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx
import litellm
from litellm import CustomLLM, ModelResponse
from litellm.types.utils import Choices, Message

logger = logging.getLogger(__name__)

_DRIVERS_URL = "https://api.puter.com/drivers/call"

# The api.puter.com base URL that the config may contain — we intercept it.
PUTER_BLOCKED_BASE = "api.puter.com/puterai/openai"


def is_puter_blocked_base_url(url: str | None) -> bool:
    """Return True when *url* points at the subscription-required gateway."""
    if not url:
        return False
    return PUTER_BLOCKED_BASE in url.casefold()


class PuterDriverLLM(CustomLLM):
    """Routes litellm.completion() calls to Puter's /drivers/call endpoint."""

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_payload(
        self, model: str, messages: list[dict], optional_params: dict
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"messages": messages, "model": model}
        for key in ("tools", "tool_choice", "temperature", "max_tokens"):
            val = optional_params.get(key)
            if val is not None:
                args[key] = val
        return {
            "interface": "puter-chat-completion",
            "driver": "ai-chat",
            "test_mode": False,
            "method": "complete",
            "args": args,
        }

    def _to_model_response(self, body: dict, model: str) -> ModelResponse:
        result = body.get("result", body)
        msg = result.get("message", {})
        content = msg.get("content") or ""
        tool_calls_raw = msg.get("tool_calls") or []

        message = Message(role="assistant", content=content)

        # Map Puter tool_calls to LiteLLM ChatCompletionMessageToolCall objects
        if tool_calls_raw:
            try:
                from litellm.types.utils import ChatCompletionMessageToolCall, Function

                mapped: list[ChatCompletionMessageToolCall] = []
                for tc in tool_calls_raw:
                    fn = tc.get("function", {})
                    args_val = fn.get("arguments", "{}")
                    if not isinstance(args_val, str):
                        import json as _json

                        args_val = _json.dumps(args_val)
                    mapped.append(
                        ChatCompletionMessageToolCall(
                            id=tc.get("id", "call_0"),
                            type="function",
                            function=Function(
                                name=fn.get("name", ""),
                                arguments=args_val,
                            ),
                        )
                    )
                message.tool_calls = mapped  # type: ignore[attr-defined]
            except Exception as exc:
                logger.warning("puter_provider: could not map tool_calls: %s", exc)
                # Fall back to attaching raw list so agent loop sees it
                message.tool_calls = tool_calls_raw  # type: ignore[attr-defined]

        finish_reason = "tool_calls" if tool_calls_raw else "stop"
        choice = Choices(finish_reason=finish_reason, index=0, message=message)
        resp = ModelResponse(model=model, choices=[choice])
        return resp

    # ------------------------------------------------------------------
    # CustomLLM synchronous interface
    # ------------------------------------------------------------------

    def completion(  # type: ignore[override]
        self,
        model: str,
        messages: list[dict],
        api_base: str | None = None,
        custom_prompt_dict: dict | None = None,
        model_response: ModelResponse | None = None,
        print_verbose: Any = None,
        encoding: Any = None,
        api_key: str | None = None,
        logging_obj: Any = None,
        optional_params: dict | None = None,
        acompletion: Any = None,
        litellm_params: dict | None = None,
        logger_fn: Any = None,
        headers: dict | None = None,
        timeout: float | None = None,
        client: Any = None,
        **kwargs: Any,
    ) -> ModelResponse:
        token = api_key or os.environ.get("PUTER_AUTH_TOKEN", "")
        if not token:
            raise ValueError(
                "Puter auth token not found. "
                "Set PUTER_AUTH_TOKEN env var or provide api_key in config.json."
            )

        # Strip the "puter/" provider prefix LiteLLM prepends to the model name
        bare_model = model.removeprefix("puter/")

        payload = self._build_payload(bare_model, messages, optional_params or {})

        logger.debug(
            "puter_provider: POST %s model=%s tools=%s",
            _DRIVERS_URL,
            bare_model,
            bool((optional_params or {}).get("tools")),
        )

        response = httpx.post(
            _DRIVERS_URL,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout or 120.0,
        )
        response.raise_for_status()
        body = response.json()

        if not body.get("success", True):
            raise RuntimeError(f"Puter /drivers/call error: {body}")

        return self._to_model_response(body, bare_model)


# ---------------------------------------------------------------------------
# Registration — executed once at import time
# ---------------------------------------------------------------------------
_puter_llm = PuterDriverLLM()

# Prepend so our handler wins over any existing "puter" entry
existing = [
    entry
    for entry in (getattr(litellm, "custom_provider_map", None) or [])
    if entry.get("provider") != "puter"
]
litellm.custom_provider_map = [
    {"provider": "puter", "custom_handler": _puter_llm},
    *existing,
]

logger.debug("puter_provider: registered PuterDriverLLM for provider='puter'")
