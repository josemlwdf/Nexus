"""Task-scoped selection of conversation history for each LLM request.

Persistence is comprehensive; the request context is selective.  Durable
history (`jobs.history`, `execution_events`) and stored request traces keep
everything.  This module only decides which *completed* prior turns are worth
replaying to the model for the active task.

Only whole user-anchored turn groups are removed, so assistant tool calls and
their results always travel together and the provider transcript stays valid.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .execution_context import task_tokens

_GREETING_TOKENS = frozenset({
    "hi", "hello", "hey", "howdy", "yo", "sup", "hiya",
    "thanks", "thank", "ok", "okay", "cool", "great", "good",
    "there", "morning", "afternoon", "evening", "again",
})
_SMALL_TALK_LIMIT_CHARS = 200
_COMPILED_RELEVANCE_KEYS = (
    "goal",
    "criteria",
    "decisions",
    "pending_work",
    "blockers",
)
_FOLLOW_UP_TOKENS = frozenset({
    "again", "also", "continue", "do", "it", "more", "next", "proceed",
    "retry", "same", "that", "this", "those", "try", "yes",
})
# Function words that appear in almost any turn and must not create a false
# relevance match between unrelated tasks.
_COMMON_WORDS = frozenset({
    "the", "all", "and", "for", "you", "your", "can", "not", "but", "was",
    "has", "had", "will", "one", "two", "get", "set", "use", "new", "old",
    "any", "are", "how", "now", "our", "out", "see", "its", "who", "why",
})


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    try:
        return json.dumps(content, ensure_ascii=False)
    except TypeError:
        return str(content)


def _normalized_tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", str(text).casefold()) if token}


def is_greeting_or_small_talk(text: str) -> bool:
    """True for pure greeting/acknowledgement turns ("hi", "thanks, ok")."""
    tokens = _normalized_tokens(text)
    return bool(tokens) and tokens.issubset(_GREETING_TOKENS)


def split_turn_groups(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split history into groups starting at each user message.

    A group carries one user objective plus every assistant/tool message that
    answers it, so removal never separates a tool call from its result.
    Leading non-user messages (system/steering residue) form their own group.
    """
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "user" and current:
            groups.append(current)
            current = []
        current.append(message)
    if current:
        groups.append(current)
    return groups


def _group_user_text(group: list[dict[str, Any]]) -> str:
    return " ".join(
        _message_text(message.get("content"))
        for message in group
        if message.get("role") == "user"
    ).strip()


def _group_has_tool_activity(group: list[dict[str, Any]]) -> bool:
    return any(
        (
            message.get("role") == "assistant"
            and (message.get("tool_calls") or message.get("function_call"))
        )
        or message.get("role") == "tool"
        for message in group
    )


def _group_is_complete(group: list[dict[str, Any]]) -> bool:
    """A group is complete when no tool call is left unanswered."""
    pending = {
        str(call.get("id"))
        for message in group
        if message.get("role") == "assistant"
        for call in (message.get("tool_calls") or [])
        if isinstance(call, dict) and call.get("id")
    }
    answered = {
        str(message.get("tool_call_id"))
        for message in group
        if message.get("role") == "tool" and message.get("tool_call_id")
    }
    return pending.issubset(answered)


def _group_final_reply(group: list[dict[str, Any]]) -> dict[str, Any] | None:
    for message in reversed(group):
        if message.get("role") == "assistant":
            return message
    return None


def _is_trivial_exchange(group: list[dict[str, Any]]) -> bool:
    """A completed greeting/chit-chat pair that carries no task information."""
    if _group_has_tool_activity(group):
        return False
    reply = _group_final_reply(group)
    if reply is None or reply.get("tool_calls") or reply.get("reasoning_content"):
        return False
    if len(_message_text(reply.get("content"))) >= _SMALL_TALK_LIMIT_CHARS:
        return False
    return is_greeting_or_small_talk(_group_user_text(group))


def _is_follow_up(group: list[dict[str, Any]]) -> bool:
    """A short pronoun/continuation turn ("do it", "proceed") that depends on the previous one."""
    tokens = _normalized_tokens(_group_user_text(group))
    return bool(tokens) and len(tokens) <= 3 and tokens.issubset(_FOLLOW_UP_TOKENS)


def _relevance_tokens(
    group: list[dict[str, Any]],
    active_tokens: set[str],
) -> bool:
    if not active_tokens:
        return False
    group_tokens = task_tokens(
        " ".join(
            _message_text(message.get("content"))
            for message in group
            if message.get("role") in ("user", "assistant")
        )
    )
    return bool((group_tokens - _COMMON_WORDS) & active_tokens)


def _compiled_state_text(compiled_state: dict[str, Any] | None) -> str:
    if not isinstance(compiled_state, dict) or not compiled_state:
        return ""
    parts: list[str] = []
    for key in _COMPILED_RELEVANCE_KEYS:
        value = compiled_state.get(key)
        if value in (None, "", []):
            continue
        parts.append(_message_text(value))
    return " ".join(parts)


def select_history_for_request(
    messages: list[dict[str, Any]],
    *,
    active_text: str,
    compiled_state: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return the subset of completed history turns relevant to the active task.

    Rules, applied to whole turn groups (the active/last group is always kept):
    * Trivial greeting/chit-chat exchanges are dropped wherever they appear.
    * A follow-up turn ("do it", "proceed") keeps the turn it refers to.
    * Other completed turns are kept only when their content overlaps the active
      task tokens, or when they are the most recent completed turn that used
      tools (so an immediate "fix that" still sees the work it means).
    The caller's durable history is never modified.
    """
    groups = split_turn_groups(messages)
    if len(groups) <= 1:
        return [message for group in groups for message in group]

    active_tokens = (
        task_tokens(active_text) | task_tokens(_compiled_state_text(compiled_state))
    ) - _COMMON_WORDS

    last_index = len(groups) - 1
    keep: list[bool] = [True] * len(groups)
    latest_tool_group: int | None = None
    seen_tool_group = False
    for index in range(last_index, -1, -1):
        if _group_has_tool_activity(groups[index]):
            if index == last_index and not seen_tool_group:
                # The active group itself is in progress; fall through so the
                # most recent *completed* tool turn still counts.
                seen_tool_group = True
                continue
            latest_tool_group = index
            break

    # Without usable task tokens there is no defensible relevance signal, so
    # only clearly trivial exchanges are dropped and the rest is kept.
    relevance_available = bool(active_tokens)

    for index in range(last_index):
        group = groups[index]
        if not any(message.get("role") == "user" for message in group):
            # Leading system/steering residue is protocol furniture, not a
            # completed conversation turn; never filter it.
            continue
        if _is_trivial_exchange(group):
            keep[index] = False
            continue
        if (
            index == last_index - 1
            and _is_follow_up(groups[last_index])
        ):
            continue
        if index == latest_tool_group:
            continue
        if _relevance_tokens(group, active_tokens):
            continue
        if not relevance_available or not _group_is_complete(group):
            continue
        keep[index] = False

    return [
        message
        for index, group in enumerate(groups)
        if keep[index]
        for message in group
    ]
