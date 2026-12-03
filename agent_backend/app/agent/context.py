"""Rolling structured task context, separate from the immutable job transcript."""

from __future__ import annotations

import json
from typing import Any

from ..llm import normalize_litellm_api_base
from .loop import _resolve_litellm_model
from .usage import extract_usage

try:
    from litellm import completion, token_counter
except Exception:  # pragma: no cover
    completion = None
    token_counter = None

FIELDS = (
    "goal",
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
)

def empty_context() -> dict[str, Any]:
    """Empty context function."""
    return {key: ("" if key == "goal" else []) for key in FIELDS}

def _valid_context(value: Any) -> bool:
    """Valid context function."""
    return (
        isinstance(value, dict)
        and set(FIELDS).issubset(set(value))
        and isinstance(value.get("goal"), str)
        and all(isinstance(value[key], list) for key in FIELDS if key != "goal")
    )

def normalize_context(value: Any) -> dict[str, Any]:
    """Normalize legacy context into the canonical shape, dropping summary stacks."""
    result = empty_context()
    if not isinstance(value, dict):
        return result
    mapping: dict = {
        "facts": "project_facts",
        "files_modified": "files_changed",
        "completed_actions": "completed_work",
        "errors_and_blockers": "blockers",
        "pending_actions": "pending_work",
        "important_tool_results": "verification",
    }
    for key, item in value.items():
        target = mapping.get(key, key)
        if key in {"summaries", "workspace"}:
            continue
        if target == "goal":
            if isinstance(item, str):
                result[target] = item
            elif item is not None:
                result[target] = str(item)
        elif target in FIELDS:
            if isinstance(item, list):
                result[target].extend(
                    str(x) for x in item if str(x) not in result[target]
                )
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

def is_goal_likely_stale(
    context: dict[str, Any] | Any, history_length: int, checkpoint: int
) -> bool:
    """Heuristic: goal is likely stale when many turns have passed since the checkpoint
    without a goal update, and the goal text matches the original prompt verbatim."""
    if not isinstance(context, dict):
        return False
    turns_since_checkpoint = max(0, history_length - checkpoint)
    return (
        turns_since_checkpoint >= 6
        and bool(context.get("goal"))
        and not any(
            context.get(f) for f in ("completed_work", "pending_work", "blockers")
        )
    )

def _count_transcript(model: str, messages: list[dict[str, Any]]) -> int:
    """Count only messages beyond the summary checkpoint."""
    return estimate_tokens(messages, model=model)

def estimate_tokens(
    messages: list[dict[str, Any]],
    *,
    model: str = "gpt-4o-mini",
    tools: list[dict[str, Any]] | None = None,
) -> int:
    """One shared token-estimation helper using LiteLLM counter with serialized fallback."""
    try:
        from . import loop

        tc = globals().get("token_counter") or getattr(loop, "token_counter", None)
        if tc is not None:
            kwargs: dict[str, Any] = {"model": model, "messages": messages}
            if tools:
                kwargs["tools"] = tools
            return int(tc(**kwargs))
    except Exception:
        pass
    payload = json.dumps(messages, ensure_ascii=False)
    if tools:
        payload += json.dumps(tools, ensure_ascii=False)
    return max(1, len(payload) // 4)

def bounded_tool_result_preview(
    result: Any,
    max_chars: int = 8000,
    *,
    event_id: Any = None,
) -> Any:
    """Bounded tool-result preview retaining head and tail while preserving failure fields."""
    if result is None:
        return result
    if isinstance(result, str):
        if len(result) <= max_chars:
            return result
        half = max(50, (max_chars - 120) // 2)
        omitted = len(result) - (2 * half)
        marker = f"\n... [truncated {omitted} characters; original size: {len(result)}; event_id: {event_id or 'none'}] ...\n"
        return result[:half] + marker + result[-half:]

    if isinstance(result, dict):
        serialized = json.dumps(result, ensure_ascii=False)
        if len(serialized) <= max_chars:
            return result
        diagnostic_keys: set = {
            "error",
            "error_code",
            "isError",
            "is_error",
            "status",
            "failure_stage",
            "retryable",
            "error_count",
        }
        diagnostics: dict = {k: v for k, v in result.items() if k in diagnostic_keys}
        content = result.get("content")
        if isinstance(content, str):
            bounded_c = bounded_tool_result_preview(
                content, max(100, max_chars - 200), event_id=event_id
            )
            return {
                **diagnostics,
                "content": bounded_c,
                "truncated": True,
                "original_size": len(serialized),
                "event_id": event_id,
            }
        elif isinstance(content, list):
            bounded_items: list = []
            for item in content:
                if (
                    isinstance(item, dict)
                    and item.get("type") == "text"
                    and isinstance(item.get("text"), str)
                ):
                    bounded_items.append(
                        {
                            **item,
                            "text": bounded_tool_result_preview(
                                item["text"],
                                max(100, max_chars // max(1, len(content))),
                                event_id=event_id,
                            ),
                        }
                    )
                else:
                    bounded_items.append(item)
            return {
                **diagnostics,
                "content": bounded_items,
                "truncated": True,
                "original_size": len(serialized),
                "event_id": event_id,
            }
        else:
            half = max(50, (max_chars - 160) // 2)
            omitted = len(serialized) - (2 * half)
            head = serialized[:half]
            tail = serialized[-half:]
            return {
                **diagnostics,
                "truncated": True,
                "original_size": len(serialized),
                "event_id": event_id,
                "preview": f"{head}\n... [truncated {omitted} characters; original size: {len(serialized)}; event_id: {event_id or 'none'}] ...\n{tail}",
            }

    serialized = str(result)
    if len(serialized) <= max_chars:
        return result
    half = max(50, (max_chars - 120) // 2)
    omitted = len(serialized) - (2 * half)
    marker = f"\n... [truncated {omitted} characters; original size: {len(serialized)}; event_id: {event_id or 'none'}] ...\n"
    return serialized[:half] + marker + serialized[-half:]

def bound_structured_context(
    context: dict[str, Any],
    budget_tokens: int = 4000,
    model: str = "gpt-4o-mini",
) -> dict[str, Any]:
    """Deterministically normalize and bound structured context before persistence and provider injection."""
    if not isinstance(context, dict):
        return {}
    ctx = dict(context)
    if "workspace" in ctx and "goal" in ctx:
        ctx.pop("workspace", None)

    max_str_len: int = 500
    cleaned: dict[str, Any] = {}
    for k, v in ctx.items():
        if isinstance(v, str):
            cleaned[k] = v[:max_str_len] if len(v) > max_str_len else v
        elif isinstance(v, list):
            cleaned[k] = [
                (str(x)[:max_str_len] if len(str(x)) > max_str_len else x) for x in v
            ]
        elif isinstance(v, dict):
            cleaned[k] = v
        else:
            cleaned[k] = v

    ctx = cleaned

    def current_tokens() -> int:
        """Current tokens function."""
        return estimate_tokens(
            [{"role": "system", "content": json.dumps(ctx, ensure_ascii=False)}],
            model=model,
        )

    if current_tokens() <= budget_tokens:
        return ctx

    ctx["context_truncated"] = True

    # 1. Custom / arbitrary keys and kwargs first; Git state is application-owned.
    custom_keys: list = [
        k
        for k in list(ctx)
        if k not in FIELDS and k not in {"context_truncated", "git_state", "kwargs"}
    ]
    for k in custom_keys:
        ctx.pop(k, None)
        if current_tokens() <= budget_tokens:
            return ctx

    if "kwargs" in ctx:
        ctx.pop("kwargs", None)
        if current_tokens() <= budget_tokens:
            return ctx

    # 2. Non-active standard fields: subagents, completed_work, interfaces, files_changed, project_facts, decisions
    secondary_fields: list = [
        "subagents",
        "completed_work",
        "interfaces",
        "files_changed",
        "project_facts",
        "decisions",
    ]
    for k in secondary_fields:
        if k in ctx:
            if isinstance(ctx[k], list) and len(ctx[k]) > 2:
                ctx[k] = ctx[k][-2:]
                if current_tokens() <= budget_tokens:
                    return ctx
            ctx.pop(k, None)
            if current_tokens() <= budget_tokens:
                return ctx

    # 3. Active fields: plan, verification, blockers, pending_work, constraints, acceptance_criteria
    active_fields_to_trim: list = [
        "plan",
        "verification",
        "blockers",
        "pending_work",
        "constraints",
        "acceptance_criteria",
    ]
    for k in active_fields_to_trim:
        if k in ctx and isinstance(ctx[k], list) and len(ctx[k]) > 1:
            while len(ctx[k]) > 1:
                ctx[k] = ctx[k][1:]  # drop oldest
                if current_tokens() <= budget_tokens:
                    return ctx
            ctx.pop(k, None)
            if current_tokens() <= budget_tokens:
                return ctx

    return ctx

def _safe_cut(messages: list[dict[str, Any]], checkpoint: int, retain: int = 6) -> int:
    """Safe cut function."""
    cut = max(checkpoint, len(messages) - retain)
    # Commit at assistant turn ends, or between consecutive user messages when
    # the provider transcript contains queued prompts without assistant replies.
    # Never split an assistant tool call from its matching tool result.
    while cut > checkpoint:
        calls = set()
        results = set()
        for message in messages[checkpoint:cut]:
            if message.get("role") == "assistant":
                calls.update(
                    call.get("id")
                    for call in message.get("tool_calls", [])
                    if call.get("id")
                )
            elif message.get("role") == "tool" and message.get("tool_call_id"):
                results.add(message["tool_call_id"])
        last = messages[cut - 1] if cut else {}
        complete_turn = (
            last.get("role") == "assistant" and not last.get("tool_calls")
        ) or (
            last.get("role") == "user"
            and cut < len(messages)
            and messages[cut].get("role") == "user"
        )
        if calls == results and complete_turn:
            return cut
        cut -= 1
    return checkpoint

_COMPACT_LOG = __import__("logging").getLogger("nexus.backend")

def compact_if_needed(
    *,
    model_entry: dict[str, Any],
    providers: list[dict[str, Any]],
    context: dict[str, Any],
    checkpoint: int,
    history: list[dict[str, Any]],
    budget: int = 8000,
    recorder=None,
    usage_recorder=None,
    thinking_level: str | None = None,
    agent_prompt: str = "",
    tool_result_preview_chars: int = 8000,
    effective_request_limit: int | None = None,
    compaction_trigger_ratio: float = 0.8,
) -> tuple[dict[str, Any], int]:
    """Summarize the transcript in bounded chunks using the configured provider sequence."""
    current_context = normalize_context(context)
    model = _resolve_litellm_model(
        model=model_entry["model"], provider=model_entry["provider"]
    )
    base_limit = (
        effective_request_limit or model_entry.get("context_window_tokens") or 20000
    )
    trigger = int(base_limit * compaction_trigger_ratio)
    _COMPACT_LOG.debug(
        "compact_if_needed: model=%s base_limit=%d trigger=%d ratio=%.2f",
        model_entry.get("model", "unknown"),
        base_limit,
        trigger,
        compaction_trigger_ratio,
    )

    def get_valid_cuts(start_cp: int) -> list[int]:
        """Get valid cuts function."""
        max_cut = _safe_cut(history, start_cp)
        if max_cut <= start_cp:
            return []
        has_assistant = any(
            m.get("role") == "assistant" for m in history[start_cp:max_cut]
        )
        valid_cuts: list = []
        for cut in range(start_cp + 1, max_cut + 1):
            calls = set()
            results = set()
            for message in history[start_cp:cut]:
                if message.get("role") == "assistant":
                    calls.update(
                        call.get("id")
                        for call in message.get("tool_calls", [])
                        if call.get("id")
                    )
                elif message.get("role") == "tool" and message.get("tool_call_id"):
                    results.add(message["tool_call_id"])
            if calls != results:
                continue
            last = history[cut - 1]
            if has_assistant:
                if last.get("role") == "assistant" and not last.get("tool_calls"):
                    valid_cuts.append(cut)
            else:
                if (
                    last.get("role") == "user"
                    and cut < len(history)
                    and history[cut].get("role") == "user"
                ):
                    valid_cuts.append(cut)
        if not valid_cuts and max_cut > start_cp:
            valid_cuts.append(max_cut)
        return valid_cuts

    current_checkpoint = checkpoint

    def _bounded_for_count(msgs: list[dict]) -> list[dict]:
        result = []
        for m in msgs:
            if m.get("role") == "tool":
                bounded = bounded_tool_result_preview(m.get("content"), tool_result_preview_chars)
                result.append({**m, "content": bounded})
            else:
                result.append(m)
        return result

    _MIN_COMPACTION_TOKENS = 8_000
    if _count_transcript(model, _bounded_for_count(history[current_checkpoint:])) < _MIN_COMPACTION_TOKENS:
        return current_context, current_checkpoint

    _original_goal = current_context.get("goal", "")

    while _count_transcript(model, _bounded_for_count(history[current_checkpoint:])) > trigger:
        valid_cuts = get_valid_cuts(current_checkpoint)
        if not valid_cuts:
            break

        base: dict = {
            key: current_context.get(key, empty_context()[key]) for key in FIELDS
        }
        legacy_summaries = current_context.get("summaries", [])
        base_prompt_text = (
            "Update this existing structured task context using only new evidence since its checkpoint. "
            "Preserve useful prior facts and decisions; incorporate new user requests, decisions, verified tool results, "
            "constraints and blockers. Do not reconstruct state from an older transcript. Return only valid JSON with exactly "
            "these keys: "
            + ", ".join(FIELDS)
            + ". The goal is a string; all other standard fields are arrays of concise strings.\n"
            "EXISTING CONTEXT:\n"
            + json.dumps(base, ensure_ascii=False)
            + (
                "\nLEGACY SUMMARIES:\n"
                + json.dumps(legacy_summaries, ensure_ascii=False)
                if legacy_summaries
                else ""
            )
            + "\nNEW EVIDENCE SINCE CHECKPOINT:\n"
        )

        chosen_cut: None = None
        for cut in valid_cuts:
            chunk: list = []
            for msg in history[current_checkpoint:cut]:
                if msg.get("role") == "assistant" and "reasoning_content" in msg:
                    msg = {k: v for k, v in msg.items() if k != "reasoning_content"}
                if msg.get("role") == "tool":
                    bounded_content = bounded_tool_result_preview(
                        msg.get("content"),
                        tool_result_preview_chars,
                        event_id=msg.get("tool_call_id"),
                    )
                    chunk.append({**msg, "content": bounded_content})
                else:
                    chunk.append(msg)
            full_prompt = base_prompt_text + json.dumps(chunk, ensure_ascii=False)
            prompt_tokens = estimate_tokens(
                [{"role": "user", "content": full_prompt}], model=model
            )
            if prompt_tokens <= budget:
                chosen_cut = cut
            elif chosen_cut is None:
                chosen_cut = cut
                break
            else:
                break

        if chosen_cut is None:
            chosen_cut = valid_cuts[0]

        chunk: list = []
        for msg in history[current_checkpoint:chosen_cut]:
            if msg.get("role") == "assistant" and "reasoning_content" in msg:
                msg = {k: v for k, v in msg.items() if k != "reasoning_content"}
            if msg.get("role") == "tool":
                bounded_content = bounded_tool_result_preview(
                    msg.get("content"),
                    tool_result_preview_chars,
                    event_id=msg.get("tool_call_id"),
                )
                chunk.append({**msg, "content": bounded_content})
            else:
                chunk.append(msg)

        full_prompt = base_prompt_text + json.dumps(chunk, ensure_ascii=False)

        chunk_success: bool = False
        for entry in providers:
            try:
                request_messages = (
                    [{"role": "system", "content": agent_prompt}]
                    if agent_prompt
                    else []
                )
                request_messages.append({"role": "user", "content": full_prompt})
                kwargs: dict[str, Any] = {
                    "model": _resolve_litellm_model(
                        model=entry["model"], provider=entry["provider"]
                    ),
                    "messages": request_messages,
                    "response_format": {"type": "json_object"},
                }
                if thinking_level == "none":
                    kwargs["think"] = False
                elif thinking_level in {"low", "medium", "high"}:
                    kwargs["reasoning_effort"] = thinking_level
                if entry.get("api_key") or entry.get("api_key_env"):
                    import os

                    kwargs["api_key"] = entry.get("api_key") or os.getenv(
                        entry["api_key_env"]
                    )
                if entry.get("base_url"):
                    kwargs["api_base"] = normalize_litellm_api_base(
                        provider=entry["provider"], base_url=entry["base_url"]
                    )
                request_id = None
                if recorder:
                    request_id = recorder(
                        {
                            **{
                                key: value
                                for key, value in kwargs.items()
                                if key != "api_key"
                            },
                            "thinking_level": thinking_level or "default",
                            "request_type": "context_compaction",
                        }
                    )
                response = completion(**kwargs)
                if usage_recorder is not None and request_id is not None:
                    measured = extract_usage(response)
                    try:
                        usage_recorder(
                            request_id,
                            measured["prompt_tokens"],
                            measured["completion_tokens"],
                            measured,
                        )
                    except Exception:
                        _COMPACT_LOG.exception("failed to record compaction usage")
                raw = response["choices"][0]["message"].get("content", "")
                updated = json.loads(raw)
                if not _valid_context(updated):
                    raise ValueError("invalid_structured_context")
                preserved: dict = {
                    k: v
                    for k, v in current_context.items()
                    if k not in FIELDS and k != "summaries"
                }
                current_context: dict = {**preserved, **updated}
                # Preserve non-empty prior goal if LLM returned empty
                if not current_context.get("goal") and _original_goal:
                    current_context["goal"] = _original_goal
                current_checkpoint = chosen_cut
                chunk_success: bool = True
                break
            except Exception as _chunk_exc:
                _COMPACT_LOG.warning(
                    "compact_if_needed: provider=%s model=%s chunk summarization failed: %s: %s",
                    entry.get("provider", "unknown"),
                    entry.get("model", "unknown"),
                    type(_chunk_exc).__name__,
                    _chunk_exc,
                )
                continue

        if not chunk_success:
            _COMPACT_LOG.warning(
                "compact_if_needed: all providers failed to summarize chunk "
                "(checkpoint=%d, chosen_cut=%d); stopping compaction.",
                current_checkpoint,
                chosen_cut,
            )
            break

    return current_context, current_checkpoint
