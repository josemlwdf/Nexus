"""Context recovery strategies: summarization and middle-out stripping."""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def summarize_interaction_groups(groups: list[list[dict[str, Any]]]) -> str:
    """Condense interaction groups into a compact summary string.

    For each group:
    - User prompts/questions
    - Assistant key decisions/responses
    - Tool calls made and their outcomes
    - Errors encountered
    Target max ~200 tokens per group summary.
    """
    if not groups:
        return ""

    group_summaries: list[str] = []
    for idx, group in enumerate(groups, 1):
        if not group:
            continue
        user_parts: list[str] = []
        assistant_parts: list[str] = []
        tool_parts: list[str] = []
        error_parts: list[str] = []

        for msg in group:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            content = msg.get("content")
            if isinstance(content, list):
                text_blocks = [
                    b.get("text", "")
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                content = " ".join(text_blocks)
            elif not isinstance(content, str):
                content = str(content or "")

            content = content.strip()

            if role == "user":
                if content:
                    user_parts.append(content[:150])
            elif role == "assistant":
                tool_calls = msg.get("tool_calls") or []
                if tool_calls:
                    for tc in tool_calls:
                        if isinstance(tc, dict):
                            fn = tc.get("function", {})
                            fn_name = fn.get("name", "unknown")
                            tool_parts.append(f"called {fn_name}")
                if content:
                    assistant_parts.append(content[:150])
            elif role == "tool":
                preview = content[:100] if content else "completed"
                lower_preview = preview.lower()
                if "error" in lower_preview or "exception" in lower_preview or "failed" in lower_preview:
                    error_parts.append(f"tool error: {preview[:80]}")
                else:
                    tool_parts.append(f"result: {preview[:80]}")
            elif role == "system":
                if content:
                    user_parts.append(f"system info: {content[:100]}")

        lines: list[str] = [f"--- Interaction Summary (Turn {idx}) ---"]
        if user_parts:
            lines.append("User: " + " | ".join(user_parts))
        if assistant_parts:
            lines.append("Assistant: " + " | ".join(assistant_parts))
        if tool_parts:
            lines.append("Tools: " + "; ".join(tool_parts[:5]))
        if error_parts:
            lines.append("Errors: " + "; ".join(error_parts[:3]))

        group_summary = "\n".join(lines)
        if len(group_summary) > 800:
            group_summary = group_summary[:790] + "..."
        group_summaries.append(group_summary)

    return "\n\n".join(group_summaries)


def select_middle_groups_for_removal(
    groups: list[Any],
    tokens_to_remove: int,
    group_tokens: list[int] | None = None,
    preserve_start: int = 2,
    preserve_end: int = 3,
) -> list[int]:
    """Select middle interaction groups for removal from oldest to newest.

    Preserves first `preserve_start` groups (context establishment) and
    last `preserve_end` groups (recent activity + live request).
    Returns indices of groups to remove.
    """
    total_groups = len(groups)
    if total_groups <= preserve_start + preserve_end or tokens_to_remove <= 0:
        return []

    start_idx = preserve_start
    end_idx = total_groups - preserve_end

    removed_indices: list[int] = []
    accumulated_tokens = 0

    for idx in range(start_idx, end_idx):
        removed_indices.append(idx)
        if group_tokens and idx < len(group_tokens):
            accumulated_tokens += group_tokens[idx]
        else:
            accumulated_tokens += 1
        if accumulated_tokens >= tokens_to_remove:
            break

    return removed_indices


def inject_summary_message(
    messages: list[dict[str, Any]],
    summary: str,
    insertion_index: int,
) -> list[dict[str, Any]]:
    """Insert a synthetic system message containing summary at the specified index."""
    if not summary:
        return list(messages)
    result = list(messages)
    idx = max(0, min(insertion_index, len(result)))
    summary_msg = {
        "role": "system",
        "content": f"[Context Recovery Summary of Previous Turns]\n{summary}",
    }
    result.insert(idx, summary_msg)
    return result


def _condense_text_middle(text: str, target_chars: int) -> str:
    """Condense long text from the middle, retaining head and tail."""
    if len(text) <= target_chars:
        return text
    marker = "\n[... content truncated for context limit ...]\n"
    if target_chars <= len(marker):
        return text[:target_chars]
    available = target_chars - len(marker)
    head_len = available // 2
    tail_len = available - head_len
    return text[:head_len] + marker + text[-tail_len:]


def apply_middle_out_stripping(
    messages: list[dict[str, Any]],
    target_tokens: int,
    groups: list[Any] | None = None,
    model: str = "gpt-4o",
    tools: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Apply middle-out context stripping with summarization to fit within target_tokens.

    Preserves system messages, the first 2 interaction groups, and the last 3
    interaction groups. Removed middle groups are condensed via
    `summarize_interaction_groups` and injected as a synthetic system message
    after leading system messages. If the result still exceeds `target_tokens`,
    progressively condenses the middle of the largest non-system text messages.
    """
    from .context import estimate_tokens

    current_tokens = estimate_tokens(messages, model=model, tools=tools)
    if current_tokens <= target_tokens:
        return list(messages)

    tokens_to_remove = int(current_tokens - (target_tokens * 0.9))
    if tokens_to_remove <= 0:
        tokens_to_remove = current_tokens - target_tokens

    # Build interaction groups if not provided or if provided as indices
    group_msgs: list[list[dict[str, Any]]] = []
    if groups and isinstance(groups[0], list):
        if groups[0] and isinstance(groups[0][0], int):
            # List of index lists
            group_msgs = [[messages[i] for i in g if i < len(messages)] for g in groups]
        else:
            # List of message lists
            group_msgs = groups  # type: ignore[assignment]
    else:
        # Partition messages into groups
        current_grp: list[dict[str, Any]] = []
        is_completed = False
        for msg in messages:
            if msg.get("role") == "system":
                continue
            if msg.get("role") == "user" and current_grp and is_completed:
                group_msgs.append(current_grp)
                current_grp = []
                is_completed = False
            current_grp.append(msg)
            if (
                msg.get("role") == "assistant"
                and not msg.get("tool_calls")
                and not msg.get("function_call")
            ):
                is_completed = True
        if current_grp:
            group_msgs.append(current_grp)

    # Compute group token estimates
    group_tokens = [
        estimate_tokens(g, model=model, tools=tools) for g in group_msgs
    ]

    removed_indices = select_middle_groups_for_removal(
        group_msgs,
        tokens_to_remove=tokens_to_remove,
        group_tokens=group_tokens,
    )

    result_messages = list(messages)

    if removed_indices:
        removed_groups = [group_msgs[i] for i in removed_indices]
        original_removed_tokens = sum(
            group_tokens[i] for i in removed_indices if i < len(group_tokens)
        )
        logger.info(
            "Middle-out stripping removing %d group(s) at indices %s (estimated %d tokens saved).",
            len(removed_indices),
            removed_indices,
            original_removed_tokens,
        )
        try:
            summary = summarize_interaction_groups(removed_groups)
        except Exception as sum_err:
            logger.warning(
                "Summary generation failed (%s); falling back to simple group count message.",
                sum_err,
            )
            summary = ""

        if not summary or not summary.strip():
            logger.warning(
                "Summary generation produced empty output for %d removed group(s); falling back to simple group count message.",
                len(removed_groups),
            )
            summary = (
                f"[{len(removed_groups)} earlier interaction group(s) removed "
                "to fit context window limit.]"
            )

        summary_tokens = estimate_tokens(
            [{"role": "system", "content": summary}], model=model, tools=None
        )
        logger.info(
            "Generated context summary for %d removed group(s): original=%d tokens, summary=%d tokens.",
            len(removed_groups),
            original_removed_tokens,
            summary_tokens,
        )

        removed_ids = {id(msg) for g in removed_groups for msg in g}
        result_messages = [m for m in result_messages if id(m) not in removed_ids]

        # Find insertion index after initial preserved groups / system messages
        insert_idx = 0
        for i, m in enumerate(result_messages):
            if m.get("role") == "system":
                insert_idx = i + 1
            else:
                break
        result_messages = inject_summary_message(result_messages, summary, insert_idx)
    else:
        logger.info(
            "No removable middle groups found (total_groups=%d, target_tokens=%d).",
            len(group_msgs),
            target_tokens,
        )

    # If still over budget after group removal (or if no middle groups existed),
    # condense the middle of the largest non-system messages
    current_tokens = estimate_tokens(result_messages, model=model, tools=tools)
    if current_tokens > target_tokens:
        logger.info(
            "Middle group removal insufficient (%d > %d tokens). Condensing large messages.",
            current_tokens,
            target_tokens,
        )
        # Progressively condense messages with largest string content
        for _ in range(5):
            candidates = [
                (idx, m)
                for idx, m in enumerate(result_messages)
                if isinstance(m.get("content"), str) and len(m.get("content")) > 500
            ]
            if not candidates:
                break
            # Pick message with largest content length
            candidates.sort(key=lambda item: len(item[1]["content"]), reverse=True)
            target_idx, target_msg = candidates[0]
            current_content = target_msg["content"]
            # Halve the content
            new_target_chars = max(300, len(current_content) // 2)
            condensed_content = _condense_text_middle(current_content, new_target_chars)
            new_msg = dict(target_msg)
            new_msg["content"] = condensed_content
            result_messages[target_idx] = new_msg

            current_tokens = estimate_tokens(result_messages, model=model, tools=tools)
            if current_tokens <= target_tokens:
                break

    final_tokens = estimate_tokens(result_messages, model=model, tools=tools)
    logger.info(
        "Middle-out stripping finished: final_messages=%d, final_tokens=%d (target=%d).",
        len(result_messages),
        final_tokens,
        target_tokens,
    )
    return result_messages
