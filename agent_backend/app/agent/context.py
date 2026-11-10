"""Rolling structured task context, separate from the immutable job transcript."""
from __future__ import annotations

import json
from typing import Any

from .loop import _resolve_litellm_model, token_counter

FIELDS = ("goal", "facts", "decisions", "files_inspected", "files_modified",
          "completed_actions", "errors_and_blockers", "pending_actions", "important_tool_results")


def empty_context() -> dict[str, Any]:
    return {key: ("" if key == "goal" else []) for key in FIELDS}


def _valid_context(value: Any) -> bool:
    return isinstance(value, dict) and set(value) in (set(FIELDS), set(FIELDS) | {"summaries"}) and isinstance(value["goal"], str) and all(
        isinstance(value[key], list) and all(isinstance(item, str) for item in value[key]) for key in FIELDS if key != "goal"
    ) and ("summaries" not in value or isinstance(value["summaries"], list))


def _count_transcript(model: str, messages: list[dict[str, Any]]) -> int:
    """Count only messages beyond the summary checkpoint."""
    try:
        if token_counter:
            return int(token_counter(model=model, messages=messages))
    except Exception:
        pass
    return max(1, len(json.dumps(messages, ensure_ascii=False)) // 4)


def _safe_cut(messages: list[dict[str, Any]], checkpoint: int, retain: int = 6) -> int:
    cut = max(checkpoint, len(messages) - retain)
    # Commit at assistant turn ends, or between consecutive user messages when
    # the provider transcript contains queued prompts without assistant replies.
    # Never split an assistant tool call from its matching tool result.
    while cut > checkpoint:
        calls = set()
        results = set()
        for message in messages[checkpoint:cut]:
            if message.get("role") == "assistant":
                calls.update(call.get("id") for call in message.get("tool_calls", []) if call.get("id"))
            elif message.get("role") == "tool" and message.get("tool_call_id"):
                results.add(message["tool_call_id"])
        last = messages[cut - 1] if cut else {}
        complete_turn = (
            (last.get("role") == "assistant" and not last.get("tool_calls"))
            or (
                last.get("role") == "user"
                and cut < len(messages)
                and messages[cut].get("role") == "user"
            )
        )
        if calls <= results and complete_turn:
            return cut
        cut -= 1
    return checkpoint


def compact_if_needed(*, model_entry: dict[str, Any], providers: list[dict[str, Any]], context: dict[str, Any], checkpoint: int,
                      history: list[dict[str, Any]], scratchpad: str, budget: int, recorder=None,
                      thinking_level: str | None = None, agent_prompt: str = "") -> tuple[dict[str, Any], int]:
    """Summarize the oldest complete prefix using the configured provider sequence."""
    model = _resolve_litellm_model(model=model_entry["model"], provider=model_entry["provider"])
    # The threshold is based only on the transcript not yet summarized. A
    # selected model's configured context limit takes precedence; older jobs
    # and providers without one retain the 20k-token fallback.
    trigger = int(model_entry.get("context_window_tokens") * 0.6) if model_entry.get("context_window_tokens") else 20000
    if _count_transcript(model, history[checkpoint:]) <= trigger:
        return context, checkpoint
    cut = _safe_cut(history, checkpoint)
    if cut <= checkpoint:
        return context, checkpoint
    transcript = history[checkpoint:cut]
    summaries = context.get("summaries", [])
    consolidate = len(summaries) >= 3
    base = {key: context[key] for key in FIELDS} if consolidate else empty_context()
    prompt = "Update this structured task context from the older transcript" + (" and all retained summaries plus current context" if consolidate else " only; do not use prior summaries") + ". Preserve useful facts and decisions; list files, completed/pending actions, blockers and important tool results. Return only valid JSON with exactly these keys: " + ", ".join(FIELDS) + ". Each key except goal is an array of concise strings; goal is a string.\nEXISTING CONTEXT:\n" + json.dumps(base, ensure_ascii=False) + ("\nRETAINED SUMMARIES:\n" + json.dumps(summaries, ensure_ascii=False) if consolidate else "") + "\nSCRATCHPAD:\n" + (scratchpad if consolidate else "") + "\nOLDER TRANSCRIPT:\n" + json.dumps(transcript, ensure_ascii=False)
    for entry in providers:
        try:
            from litellm import completion
            request_messages = ([{"role": "system", "content": agent_prompt}] if agent_prompt else [])
            request_messages.append({"role": "user", "content": prompt})
            kwargs: dict[str, Any] = {"model": _resolve_litellm_model(model=entry["model"], provider=entry["provider"]),
                                      "messages": request_messages, "response_format": {"type": "json_object"}}
            if thinking_level == "none":
                kwargs["think"] = False
            elif thinking_level in {"low", "medium", "high"}:
                kwargs["reasoning_effort"] = thinking_level
            if entry.get("api_key") or entry.get("api_key_env"):
                import os
                kwargs["api_key"] = entry.get("api_key") or os.getenv(entry["api_key_env"])
            if entry.get("base_url"):
                kwargs["api_base"] = entry["base_url"]
            if recorder:
                recorder({**{key: value for key, value in kwargs.items() if key != "api_key"},
                          "thinking_level": thinking_level or "default"})
            response = completion(**kwargs)
            raw = response["choices"][0]["message"].get("content", "")
            updated = json.loads(raw)
            if not _valid_context(updated):
                raise ValueError("invalid_structured_context")
            if consolidate:
                updated["summaries"] = [updated.copy()]
                return updated, cut
            retained = list(summaries)
            retained.append({key: updated[key] for key in FIELDS})
            context = dict(context)
            context["summaries"] = retained
            return context, cut
        except Exception:
            continue
    return context, checkpoint
