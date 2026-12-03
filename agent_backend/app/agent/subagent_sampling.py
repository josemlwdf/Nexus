"""Build the per-job sampling callback used by in-process subagents.

Each job runs subagents on its own configured model/provider. The callback is
captured per job (not stored in a process-global) so concurrent jobs cannot
leak one another's model or credentials into a subagent.
"""

from __future__ import annotations

import os
from typing import Any, Callable

SamplingCallback = Callable[[str, list[dict[str, str]], int], str]


def build_sampling_callback(
    entry: dict[str, Any], cancel_event: Any = None
) -> SamplingCallback:
    """Return a ``(system_prompt, history, max_tokens) -> str`` completion fn.

    When ``cancel_event`` is provided the provider call is abortable: a parent
    job stop tears the call down instead of letting it run to completion.
    """
    from ..llm import normalize_litellm_api_base
    from ..provider_logging import suppress_provider_output
    from .loop import Cancelled, _resolve_litellm_model, call_with_cancellation

    model = _resolve_litellm_model(
        model=entry.get("model", ""),
        provider=entry.get("provider", "openai"),
        base_url=entry.get("base_url"),
    )
    kwargs: dict[str, Any] = {"model": model}
    api_key = entry.get("api_key") or os.environ.get(
        entry.get("api_key_env") or "", ""
    )
    if api_key:
        kwargs["api_key"] = api_key
    base_url = entry.get("base_url")
    if base_url:
        kwargs["api_base"] = normalize_litellm_api_base(
            provider=entry.get("provider", "openai"), base_url=base_url
        )

    def _sampling(
        system_prompt: str, history: list[dict[str, str]], max_tokens: int
    ) -> str:
        from litellm import completion

        try:
            with suppress_provider_output():
                response = call_with_cancellation(
                    lambda: completion(
                        messages=[{"role": "system", "content": system_prompt}, *history],
                        max_tokens=max_tokens,
                        **kwargs,
                    ),
                    (lambda: cancel_event.is_set()) if cancel_event is not None else None,
                )
        except Cancelled as exc:
            raise RuntimeError("subagent_cancelled") from exc
        choices = getattr(response, "choices", None)
        if not choices:
            return ""
        message = getattr(choices[0], "message", None)
        return getattr(message, "content", None) or ""

    return _sampling
