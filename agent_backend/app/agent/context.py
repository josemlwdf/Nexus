"""Rolling structured task context, separate from the immutable job transcript."""
from __future__ import annotations

import json
from typing import Any

from .loop import _resolve_litellm_model, token_counter

FIELDS = ("goal", "plan", "acceptance_criteria", "constraints", "decisions", "workspace",
          "project_facts", "files_changed", "interfaces", "completed_work",
          "verification", "pending_work", "blockers", "subagents")


def empty_context() -> dict[str, Any]:
    return {key: ("" if key in {"goal", "workspace"} else []) for key in FIELDS}


def _valid_context(value: Any) -> bool:
    return (isinstance(value, dict) and set(FIELDS).issubset(set(value))
            and isinstance(value.get("goal"), str) and isinstance(value.get("workspace"), str)
            and all(isinstance(value[key], list) for key in FIELDS if key not in {"goal", "workspace"}))


def normalize_context(value: Any) -> dict[str, Any]:
    """Normalize legacy context into the canonical shape, dropping summary stacks."""
    result = empty_context()
    if not isinstance(value, dict):
        return result
    mapping = {
        "facts": "project_facts",
        "files_modified": "files_changed", "completed_actions": "completed_work",
        "errors_and_blockers": "blockers", "pending_actions": "pending_work",
        "important_tool_results": "verification",
    }
    for key, item in value.items():
        target = mapping.get(key, key)
        if key == "summaries":
            continue
        if target in {"goal", "workspace"}:
            if isinstance(item, str):
                result[target] = item
            elif item is not None:
                result[target] = str(item)
        elif target in FIELDS:
            if isinstance(item, list):
                result[target].extend(str(x) for x in item if str(x) not in result[target])
            elif isinstance(item, str):
                if item and item not in result[target]:
                    result[target].append(item)
            elif isinstance(item, (int, float, bool)):
                s = str(item)
                if s not in result[target]:
                    result[target].append(s)
        else:
            if item is not None:
                result[target] = item
    return result


def is_goal_likely_stale(context: dict[str, Any] | Any, history_length: int, checkpoint: int) -> bool:
    """Heuristic: goal is likely stale when many turns have passed since the checkpoint
    without a goal update, and the goal text matches the original prompt verbatim."""
    if not isinstance(context, dict):
        return False
    turns_since_checkpoint = max(0, history_length - checkpoint)
    return (
        turns_since_checkpoint >= 6
        and bool(context.get("goal"))
        and not any(context.get(f) for f in ("completed_work", "pending_work", "blockers"))
    )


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
        if calls == results and complete_turn:
            return cut
        cut -= 1
    return checkpoint


def compact_if_needed(*, model_entry: dict[str, Any], providers: list[dict[str, Any]], context: dict[str, Any], checkpoint: int,
                      history: list[dict[str, Any]], budget: int, recorder=None,
                      thinking_level: str | None = None, agent_prompt: str = "") -> tuple[dict[str, Any], int]:
    """Summarize the oldest complete prefix using the configured provider sequence."""
    context = normalize_context(context)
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
    # Older versions stored a stack of segment summaries. Keep them available
    # during migration, but write a single rolling context from now on.
    base = {key: context.get(key, empty_context()[key]) for key in FIELDS}
    legacy_summaries = context.get("summaries", [])
    prompt = (
        "Update this existing structured task context using only new evidence since its checkpoint. "
        "Preserve useful prior facts and decisions; incorporate new user requests, decisions, verified tool results, "
        "constraints and blockers. Do not reconstruct state from an older transcript. Return only valid JSON with exactly "
        "these keys: " + ", ".join(FIELDS) + ". Each key except goal and workspace is an array of concise strings; goal and workspace are strings.\n"
        "EXISTING CONTEXT:\n" + json.dumps(base, ensure_ascii=False)
        + ("\nLEGACY SUMMARIES:\n" + json.dumps(legacy_summaries, ensure_ascii=False) if legacy_summaries else "")
        + "\nNEW EVIDENCE SINCE CHECKPOINT:\n" + json.dumps(transcript, ensure_ascii=False)
    )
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
            preserved = {k: v for k, v in context.items() if k not in FIELDS and k != "summaries"}
            return {**preserved, **updated}, cut
        except Exception:
            continue
    return context, checkpoint
