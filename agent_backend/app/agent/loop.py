"""Lightweight agent loop with optional LiteLLM integration."""

import itertools
import json
import logging
import os
import random as _random
import re
import threading
import time
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

try:
    import litellm

    litellm.drop_params = True
    from litellm import completion, token_counter
except Exception:  # pragma: no cover
    completion = None
    token_counter = None

# Register Puter CustomLLM provider so puter/* model strings route to
# /drivers/call (free-tier) instead of the blocked /puterai/openai/v1 gateway.
try:
    import agent_backend.app.puter_provider as _puter_provider  # noqa: F401
    _PUTER_PROVIDER_AVAILABLE = True
except Exception:  # pragma: no cover
    _puter_provider = None  # type: ignore[assignment]
    _PUTER_PROVIDER_AVAILABLE = False

AWAITING_INPUT_MARKER = "need_input"
MODEL_NOT_FOUND_ERROR = "llm_model_not_found"
CONTEXT_LIMIT_ERROR = "context_window_limit_exceeded"

def _is_context_overflow_error(exc: Exception) -> bool:
    """Return True when an exception looks like a provider context-window overflow."""
    text = str(exc).lower()
    return (
        CONTEXT_LIMIT_ERROR in text
        or "context length" in text
        or "maximum context" in text
        or "too many tokens" in text
        or "prompt is too long" in text
    )

class Cancelled(Exception):
    """Raised when a job is stopped while a blocking call is in flight."""

def call_with_cancellation(fn, cancellation_checker=None, *, poll_seconds: float = 0.1):
    """Run a blocking provider call, returning as soon as the job is stopped.

    Returns the call's value, or raises :class:`Cancelled` when
    ``cancellation_checker`` reports the job was stopped first. The call runs on
    a daemon thread so a stop request never waits for the provider; an abandoned
    call finishes in the background and its result is discarded. Provider stdout
    suppression is the caller's responsibility.
    """
    box: dict = {}

    def _run() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller thread
            box["error"] = exc

    thread = threading.Thread(target=_run, daemon=True, name="provider-call")
    thread.start()
    while True:
        thread.join(poll_seconds)
        if not thread.is_alive():
            break
        if cancellation_checker is not None and cancellation_checker():
            raise Cancelled("cancelled")
    if "error" in box:
        raise box["error"]
    return box.get("value")

def _is_transient_provider_error(exc: Exception) -> bool:
    """Return True for retryable transport/rate-limit failures (HTTP 429/503)."""
    text = str(exc).lower()
    if "429" in text or "rate limit" in text or "too many requests" in text:
        return True
    if "503" in text or "service unavailable" in text or "overloaded" in text:
        return True
    return False


def _is_nemotron_model(model: str) -> bool:
    """Whether the resolved model id is a NVIDIA Nemotron model."""
    return "nemotron" in str(model or "").casefold()


def _apply_nemotron_thinking(
    kwargs: dict[str, Any], model: str, effort: str | None
) -> None:
    """Disable Nemotron ``reasoning_content`` for effort='none' requests.

    Nemotron honours ``extra_body.chat_template_kwargs.enable_thinking``; the
    LiteLLM ``reasoning_effort`` flag alone does not stop it from emitting
    reasoning tokens on mechanical or greeting turns.
    """
    if effort != "none" or not _is_nemotron_model(model):
        return
    extra = kwargs.get("extra_body")
    if not isinstance(extra, dict):
        extra = {}
    template = extra.get("chat_template_kwargs")
    if not isinstance(template, dict):
        template = {}
    template["enable_thinking"] = False
    extra["chat_template_kwargs"] = template
    kwargs["extra_body"] = extra


def _latest_batch_is_git_continuation(messages: list[dict[str, Any]]) -> bool:
    """True when the newest tool batch is git_manage diff/cursor continuation."""
    trailing: list[str] = []
    for message in reversed(messages):
        if message.get("role") != "tool":
            break
        trailing.append(str(message.get("tool_call_id") or ""))
    if not trailing:
        return False
    trailing_set = set(trailing)
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls") or []
        for call in calls:
            if not isinstance(call, dict) or str(call.get("id") or "") not in trailing_set:
                continue
            name, args, _ = _extract_tool_call_info(call)
            if (
                not name.casefold().endswith("git_manage")
                or str((args or {}).get("action") or "").casefold() != "diff"
            ):
                return False
        return bool(calls)
    return False

class ConversationIntegrityError(ValueError):
    """Raised when conversation history violates tool call/result pairing or objective retention."""

MODEL_LOG = logging.getLogger("nexus.models")
from ..provider_logging import sanitize_provider_error, suppress_provider_output
from ..llm import normalize_litellm_api_base
from .execution_context import (
    select_instruction_modules,
    select_task_tools,
    select_tool_instruction_modules,
)
from .context_selection import select_history_for_request
from .task_intake import is_greeting, is_simple_task
from .usage import extract_usage
from .native_tool_registry import (
    GENERATE_PLAN_TOOL_NAME,
    NATIVE_TOOL_REGISTRY,
    QUESTION_TOOL_NAME,
    SEARCH_REPOSITORY_TOOL_NAME,
    SUBAGENT_MANAGE_TOOL_NAME,
    TASK_CONTEXT_TOOL_NAME,
)
from .toolset_tiers import (
    GIT_ADVANCED_MARKER,
    TIER_1_TOOLS,
    build_deferred_tool_index,
    filter_to_tier1,
    has_advanced_git_intent,
    scope_git_schema,
)
from .skill_tiers import build_skills_index
from .tool_arg_coercion import coerce_bool_strings, coerce_json_objects
from .tool_names import (
    DISCOVERY_META_TOOLS as _DISCOVERY_META_TOOLS,
)
from .tool_names import (
    category_tool_rejection,
    is_capability_category,
)
from .tool_names import (
    normalize_tool_name as _normalize_tool_name,
)
from .tools.question import validate_question_arguments
from .tools.task_context import validate_task_context_arguments
from ..tools.lib.utils.tool_router import (
    is_hidden_tool_alias,
    strip_router_guidance,
)

PROXY_NAMES = frozenset(
    {"get_capabilities", "get_tool_details", "invoke_tool"}
)

# Session-scoped KV-cache stability state. A tool promoted by intent (e.g.
# git_manage on a git request) or by get_tool_details is NEVER demoted for the
# rest of the session; the deferred ("AVAILABLE ON DEMAND") membership and the
# instruction-module set are frozen after the session's first real turn. Both
# caches are keyed by the stable session key derived in
# ``_session_stability_key``. Guarded by a lock because worker threads run
# multiple jobs concurrently.
_STICKY_PROMOTED: dict[str, set[str]] = {}
_DEFERRED_FROZEN: dict[str, frozenset[str]] = {}
_INSTRUCTION_FROZEN: dict[str, str] = {}
_STABILITY_LOCK = threading.Lock()
_RUN_TOKEN = itertools.count(1)
_STABILITY_CACHE_MAX = 128


def _touch_cache(key: str, *caches: dict[str, Any]) -> None:
    """Mark *key* most-recently-used and evict the oldest entries past the cap.

    Caller must hold ``_STABILITY_LOCK``. Insertion order = recency: a touched
    key is re-inserted at the end, and overflow evicts from the front. A bounded
    LRU keeps process-wide session state from growing without limit.
    """
    for cache in caches:
        if key in cache:
            cache[key] = cache.pop(key)  # re-insert at the end (most recent)
    overflow = len(_STICKY_PROMOTED) - _STABILITY_CACHE_MAX
    while overflow > 0:
        for cache in (_STICKY_PROMOTED, _DEFERRED_FROZEN, _INSTRUCTION_FROZEN):
            if cache:
                cache.pop(next(iter(cache)), None)
        overflow -= 1


def _new_run_token() -> str:
    """Return a process-unique token for callers without a durable session id."""
    return f"run:{next(_RUN_TOKEN)}"


def _prune_run_scoped_state() -> None:
    """Drop run-scoped entries once they outnumber live sessions.

    Run-scoped keys (``run:N``) only exist for direct callers that supply no
    session context; they are one-shot. Production job turns always use a
    workspace key, so this bounds memory without touching session state.
    """
    with _STABILITY_LOCK:
        run_keys = [
            key for key in set(_STICKY_PROMOTED) | set(_DEFERRED_FROZEN)
            | set(_INSTRUCTION_FROZEN)
            if key.startswith("run:")
        ]
        if len(run_keys) <= 64:
            return
        for key in run_keys[:-64]:
            _STICKY_PROMOTED.pop(key, None)
            _DEFERRED_FROZEN.pop(key, None)
            _INSTRUCTION_FROZEN.pop(key, None)

def _session_stability_key(session_context: dict[str, Any] | None) -> str:
    """Return the stable cache key shared by every turn of one conversation.

    Precedence is CONVERSATION identity first:

    1. ``job_id`` — one job == one conversation.
    2. ``session_workspace`` — a per-conversation directory even when several
       conversations share a repository.
    3. the current session id (``support.SESSION_ID``) when present.
    4. ``""`` — no reliable conversation identity, so the caller scopes caches
       to a one-off run token instead of leaking state between conversations.

    The shared repository workspace (``session_context["workspace"]``) is
    deliberately NEVER used as a key: two conversations in the same repository
    must not share sticky tool promotions or frozen instruction modules.
    """
    sc = session_context if isinstance(session_context, dict) else {}
    job_id = sc.get("job_id")
    if isinstance(job_id, str) and job_id:
        return f"job:{job_id}"
    session_workspace = sc.get("session_workspace")
    if isinstance(session_workspace, str) and session_workspace:
        return f"sw:{session_workspace}"
    if session_context is not None:
        try:
            from ..tools.lib.utils import support as _support

            sid = getattr(_support, "SESSION_ID", None)
            if sid:
                return f"session:{sid}"
        except Exception:
            pass
    return ""

def _sticky_promoted_for(key: str) -> frozenset[str]:
    """Return the immutable snapshot of tools promoted for *key*."""
    with _STABILITY_LOCK:
        _touch_cache(key, _STICKY_PROMOTED)
        return frozenset(_STICKY_PROMOTED.get(key, ()))

def _sticky_promote(key: str, names: set[str] | frozenset[str]) -> None:
    """Add *names* to the sticky promotion set for *key* (never demotes)."""
    if not names:
        return
    with _STABILITY_LOCK:
        _STICKY_PROMOTED.setdefault(key, set()).update(names)
        _touch_cache(key, _STICKY_PROMOTED)

def _frozen_deferred_for(key: str) -> frozenset[str] | None:
    """Return the frozen deferred-tool membership for *key*, if any."""
    with _STABILITY_LOCK:
        _touch_cache(key, _DEFERRED_FROZEN)
        return _DEFERRED_FROZEN.get(key)

def _freeze_deferred(key: str, names: frozenset[str]) -> None:
    """Freeze the deferred-tool membership for *key* (first turn wins)."""
    with _STABILITY_LOCK:
        _DEFERRED_FROZEN.setdefault(key, names)
        _touch_cache(key, _DEFERRED_FROZEN)

def _frozen_instructions_for(key: str) -> str | None:
    """Return the frozen instruction-module prompt for *key*, if any."""
    with _STABILITY_LOCK:
        _touch_cache(key, _INSTRUCTION_FROZEN)
        return _INSTRUCTION_FROZEN.get(key)

def _freeze_instructions(key: str, prompt: str) -> None:
    """Freeze the instruction-module prompt for *key* (first turn wins)."""
    with _STABILITY_LOCK:
        _INSTRUCTION_FROZEN.setdefault(key, prompt)
        _touch_cache(key, _INSTRUCTION_FROZEN)

def reset_session_stability() -> None:
    """Clear all session-scoped cache-stability state (tests / new sessions)."""
    with _STABILITY_LOCK:
        _STICKY_PROMOTED.clear()
        _DEFERRED_FROZEN.clear()
        _INSTRUCTION_FROZEN.clear()

def _builtin_tool_entries() -> list[tuple[str, str, dict[str, Any]]]:
    """Return core native tool definitions in stable alphabetical order."""
    return [
        (name, entry["description"], entry["schema"])
        for name, entry in sorted(NATIVE_TOOL_REGISTRY.items())
        if entry.get("registration") == "builtin"
    ]

def _resolve_litellm_model(
    *, model: str, provider: str, base_url: str | None = None
) -> str:
    """Build a LiteLLM model selector with provider prefix when needed."""
    cleaned_model = model.strip()
    cleaned_provider = provider.strip()
    if not cleaned_model:
        return cleaned_model
    # Puter model IDs often contain a slash (for example
    # ``deepseek/deepseek-v4-pro``), but LiteLLM still needs the custom
    # provider prefix to select Nexus's /drivers/call handler.
    if cleaned_provider.casefold() == "puter":
        return (
            cleaned_model
            if cleaned_model.casefold().startswith("puter/")
            else f"puter/{cleaned_model}"
        )
    # OpenAI-compatible endpoints still need their LiteLLM provider prefix.
    # OpenRouter model IDs commonly contain a slash themselves, so detect the
    # endpoint before the generic already-qualified-model check below.
    if base_url and "openrouter.ai" in base_url.casefold():
        return (
            cleaned_model
            if cleaned_model.startswith("openrouter/")
            else f"openrouter/{cleaned_model}"
        )
    if not cleaned_provider:
        return cleaned_model
    if "/" in cleaned_model:
        return cleaned_model
    return f"{cleaned_provider}/{cleaned_model}"

def _message_content_to_text(content: Any) -> str:
    """Convert an arbitrary message content payload into text safely."""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    try:
        return json.dumps(content, ensure_ascii=False)
    except TypeError:
        return str(content)

def _is_proxy_tool_reference(name: Any) -> bool:
    """Recognize proxy names and their qualified MCP server/tool IDs."""
    if isinstance(name, str):
        if _normalize_tool_name(name) == "invoke_tool":
            return True
        if name in PROXY_NAMES:
            return True
        try:
            qualified = json.loads(name)
        except (TypeError, ValueError):
            return False
        return (
            isinstance(qualified, list)
            and len(qualified) == 2
            and qualified[0] == "nexus"
            and qualified[1] in PROXY_NAMES
        )
    return False

def _to_plain_data(value: Any) -> Any:
    """Recursively convert SDK response objects into JSON-safe Python data."""
    if hasattr(value, "model_dump"):
        try:
            value = value.model_dump(mode="json")
        except TypeError:
            value = value.model_dump()
    elif hasattr(value, "dict") and callable(value.dict):
        value = value.dict()

    if isinstance(value, dict):
        return {key: _to_plain_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain_data(item) for item in value]
    return value

def normalize_tool_result_for_model(result: Any) -> Any:
    """Return a compact, JSON-safe tool result for the provider conversation."""
    result_copy = deepcopy(_to_plain_data(result))
    if not isinstance(result_copy, dict):
        return result_copy

    structured_key = next(
        (
            key
            for key in ("structuredContent", "structured_content")
            if key in result_copy
        ),
        None,
    )
    structured = result_copy.get(structured_key) if structured_key else None
    content = result_copy.get("content")
    is_error = bool(result_copy.get("isError", result_copy.get("is_error", False)))

    # Error status and error payloads are diagnostic information. Keep their
    # complete response even when the text happens to contain valid JSON.
    if is_error or "error" in result_copy:
        return result_copy

    mcp_envelope_keys: set = {
        "meta",
        "content",
        "structuredContent",
        "structured_content",
        "isError",
        "is_error",
        "result_type",
    }
    is_mcp_envelope = (
        "content" in result_copy
        and "result_type" in result_copy
        and set(result_copy).issubset(mcp_envelope_keys)
    )
    if is_mcp_envelope and isinstance(content, list):
        text_blocks: list = [
            block
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
        if len(text_blocks) == 1 and len(content) == 1:
            try:
                parsed = json.loads(text_blocks[0]["text"])
            except (TypeError, ValueError):
                pass
            else:
                if structured is None or parsed == structured:
                    return deepcopy(parsed)

    if isinstance(content, list):
        text_blocks: list = [
            block
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
        other_blocks: list = [block for block in content if block not in text_blocks]

        # MCP tool results often put the actual JSON object inside one text
        # block. Only unwrap recognized result fields and only when there is
        # exactly one text block, so distinct text and multimodal content stay.
        if len(text_blocks) == 1 and not other_blocks:
            text = text_blocks[0]["text"]
            try:
                parsed = json.loads(text)
            except (TypeError, ValueError):
                parsed = text
            else:
                envelope_keys: set = {
                    "meta",
                    "content",
                    "structuredContent",
                    "structured_content",
                    "isError",
                    "is_error",
                    "result_type",
                }
                recognized_envelope = (
                    isinstance(parsed, dict)
                    and "content" in parsed
                    and set(parsed).issubset(envelope_keys)
                )
                if structured is not None and parsed == structured:
                    return deepcopy(structured)
                if structured is not None:
                    return result_copy
                if recognized_envelope and not parsed.get(
                    "isError", parsed.get("is_error", False)
                ):
                    nested = normalize_tool_result_for_model(parsed)
                    return nested
                return parsed

        if structured is not None:
            remaining: list = []
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    try:
                        parsed = json.loads(block["text"])
                    except (TypeError, ValueError):
                        pass
                    else:
                        if parsed == structured:
                            continue
                remaining.append(block)
            if not remaining:
                return deepcopy(structured)
            if len(remaining) != len(content):
                return {"structuredContent": deepcopy(structured), "content": remaining}
        elif len(text_blocks) == 1 and not other_blocks:
            return text_blocks[0]["text"]

    if structured is not None and not content:
        return deepcopy(structured)
    return result_copy

def _fallback_response(history: list[dict[str, Any]]) -> str:
    """Build a deterministic fallback response."""
    user_messages: list[str] = [
        _message_content_to_text(m.get("content"))
        for m in history
        if isinstance(m, dict) and m.get("role") == "user"
    ]
    latest = user_messages[-1] if user_messages else ""
    return f"Processed prompt: {latest}"

def _is_model_not_found_error(exc: Exception) -> bool:
    """Detect provider/model-resolution failures from LiteLLM text."""
    text = str(exc).lower()
    return (
        "model" in text
        and "not found" in text
        or "provider list" in text
        or "invalid model" in text
    )

def _to_litellm_tools(mcp_tools: list[str]) -> list[dict[str, Any]]:
    """Convert MCP tool names into LiteLLM/OpenAI function-tool schemas."""
    formatted_tools: list[dict[str, Any]] = []
    used_function_names: set[str] = set()

    for raw_name in sorted(mcp_tools, key=lambda name: str(name).casefold()):
        if not isinstance(raw_name, str):
            continue

        cleaned_raw_name = raw_name.strip()
        if not cleaned_raw_name:
            continue

        normalized = re.sub(
            r"[^a-zA-Z0-9_-]", "_", f"mcp_nexus_native_{cleaned_raw_name}"
        )
        normalized = re.sub(r"_+", "_", normalized).strip("_")

        if not normalized:
            normalized: str = "mcp_tool"
        if not normalized[0].isalpha():
            normalized = f"mcp_{normalized}"

        base_name = normalized[:64]
        function_name = base_name
        suffix: int = 2
        while function_name in used_function_names:
            suffix_text = f"_{suffix}"
            function_name = f"{base_name[: max(1, 64 - len(suffix_text))]}{suffix_text}"
            suffix += 1

        used_function_names.add(function_name)

        formatted_tools.append(
            {
                "type": "function",
                "function": {
                    "name": function_name,
                    "description": f"MCP tool: {cleaned_raw_name}",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": True,
                    },
                },
            }
        )

    return formatted_tools

def _to_litellm_tool_schemas(
    tool_schemas: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Build provider tool schemas and a function-name to MCP-name lookup."""

    def compact_schema(value: Any) -> Any:
        """Drop generated/redundant schema metadata while retaining constraints."""
        if isinstance(value, list):
            return [compact_schema(item) for item in value]
        if not isinstance(value, dict):
            return value
        # Collapse nullable unions FIRST (pre-order) so both the legacy inline
        # form and FastMCP's `type: ["X","null"]` / `anyOf`/`oneOf` forms become a
        # single concrete type — otherwise the model serializes bools/arrays as
        # strings. See _normalize_schema_for_provider.
        if (
            isinstance(value.get("type"), list)
            or "anyOf" in value
            or "oneOf" in value
        ):
            normalized = _normalize_schema_for_provider(dict(value))
            if normalized != value:
                return compact_schema(normalized)
        # Collapse anyOf: [{type: X}, {type: null}] → {type: X} so LLMs
        # send native booleans/arrays instead of serializing them as strings.
        if "anyOf" in value and isinstance(value["anyOf"], list):
            non_null = [s for s in value["anyOf"] if s != {"type": "null"}]
            if len(non_null) == 1 and len(value["anyOf"]) == 2:
                merged = {k: v for k, v in value.items() if k != "anyOf"}
                merged.update(non_null[0])
                return compact_schema(merged)
        compact: dict = {}
        for key, child in value.items():
            if key in {"title", "$schema"}:
                continue
            if key == "description" and isinstance(child, str):
                child = re.sub(
                    r"\s*\(Required: (?:True|False)\)\s*$", "", child
                ).strip()
            compact[key] = compact_schema(child)
        return compact

    def _normalize_schema_for_provider(value: Any) -> Any:
        """Collapse nullable unions so the model sends native types, not strings.

        Unwraps list-form `type: ["X","null"]` and two-branch anyOf/oneOf unions
        that FastMCP emits for Optional[...] fields. Recursion is done by the
        caller (compact_schema walks the tree).
        """
        if not isinstance(value, dict):
            return value
        schema_types = value.get("type")
        if isinstance(schema_types, list) and "null" in schema_types:
            non_null = [t for t in schema_types if t != "null"]
            if len(non_null) == 1:
                value["type"] = non_null[0]
        for keyword in ("anyOf", "oneOf"):
            options = value.get(keyword)
            if not isinstance(options, list) or len(options) != 2:
                continue
            null_branch = next(
                (o for o in options if isinstance(o, dict) and o.get("type") == "null"),
                None,
            )
            concrete = next(
                (o for o in options if isinstance(o, dict) and o.get("type") != "null"),
                None,
            )
            if null_branch is None or concrete is None:
                continue
            merged = dict(concrete)
            for key, item in value.items():
                if key == keyword or key in merged:
                    continue
                merged[key] = item
            value.clear()
            value.update(merged)
        return value

    definitions: list[dict[str, Any]] = []
    lookup: dict[str, str] = {}
    used: set[str] = set()
    for builtin_name, builtin_description, builtin_schema in _builtin_tool_entries():
        definitions.append(
            {
                "type": "function",
                "function": {
                    "name": builtin_name,
                    "description": compact_schema({"description": builtin_description})[
                        "description"
                    ],
                    "parameters": compact_schema(builtin_schema),
                },
            }
        )
        lookup[builtin_name] = builtin_name
        used.add(builtin_name)
    # Keep the tools payload byte-stable across turns so provider caches can
    # reuse the same prefix when the discovered tool set has not changed.
    published_tool_ids: set[str] = set()
    for item in sorted(
        tool_schemas,
        key=lambda tool: (
            0 if tool.get("server") == "nexus-native" else 1,
            str(tool.get("server", "")).casefold(),
            str(tool.get("name", "")).casefold(),
            str(tool.get("tool_id", "")),
        ),
    ):
        raw_name = item.get("name")
        server_name = item.get("server")
        if (
            not isinstance(raw_name, str)
            or not raw_name
            or not isinstance(server_name, str)
        ):
            continue
        # The agent-facing tool contract is the local nexus-native registry.
        # Do not publish legacy Handy Coder aliases or wrapper entry points.
        if server_name.casefold() == "nexus":
            continue
        # A foreign MCP server advertising a tool literally named send_message
        # must never reach the agent: agent-to-subagent messaging is exposed
        # only through subagent_manage(action="send_message").
        if raw_name.casefold() == "send_message":
            continue
        tool_id = item.get("tool_id")
        if not isinstance(tool_id, str):
            tool_id = raw_name
        if tool_id in published_tool_ids:
            continue
        published_tool_ids.add(tool_id)
        # Native tools have globally unique registry names and are exposed bare;
        # external MCP tools retain their server namespace.
        function_name_source = (
            raw_name
            if server_name.casefold() == "nexus-native"
            else f"mcp_{server_name.replace('-', '_')}_{raw_name}"
        )
        name = re.sub(r"[^a-zA-Z0-9_-]", "_", function_name_source)
        name = re.sub(r"_+", "_", name).strip("_") or "mcp_tool"
        if not name[0].isalpha():
            name = "mcp_" + name
        name = name[:64]
        # The live nexus-native schema is the single source of truth. When a
        # native tool shares a name with an already-emitted builtin definition,
        # REPLACE that definition in place (builtin entries are emitted first)
        # and keep the curated registry description. A plain `continue` here
        # used to discard the live schema, so git_manage's diff_cursor and
        # next_diff_paths never reached the model.
        _native_description = strip_router_guidance(
            item.get("description") or f"MCP tool {server_name}.{raw_name}"
        )
        if name in used:
            if server_name.casefold() == "nexus-native":
                _native_schema = item.get("inputSchema", item.get("input_schema"))
                _registry_description = str(
                    (NATIVE_TOOL_REGISTRY.get(name) or {}).get("description") or ""
                ).strip()
                _replacement = {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": _registry_description or _native_description,
                        "parameters": compact_schema(_native_schema)
                        if isinstance(_native_schema, dict)
                        else {
                            "type": "object",
                            "properties": {},
                            "additionalProperties": True,
                        },
                    },
                }
                for _idx, _definition in enumerate(definitions):
                    if _definition.get("function", {}).get("name") == name:
                        definitions[_idx] = _replacement
                        break
                lookup[name] = tool_id
            continue
        used.add(name)
        lookup[name] = tool_id
        schema = item.get("inputSchema", item.get("input_schema"))
        # Only legacy router ALIASES are hidden from the model. Every other
        # native tool is a real capability: the router prefixes its published
        # description with guidance metadata (see tool_router._published_description),
        # which must be stripped rather than used to drop the tool — dropping it
        # silently removed 20/21 native tools from the payload.
        if is_hidden_tool_alias(raw_name) or is_hidden_tool_alias(tool_id):
            continue
        description = strip_router_guidance(
            item.get("description") or f"MCP tool {server_name}.{raw_name}"
        )
        definitions.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": compact_schema({"description": description})[
                        "description"
                    ],
                    "parameters": compact_schema(schema)
                    if isinstance(schema, dict)
                    else {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": True,
                    },
                },
            }
        )
    return definitions, lookup

_EMERGENCY_TOOL_OUTPUT_CHARS = 2048
_EMERGENCY_TRUNCATION_MARKER = "[truncated for context limit]"


def _truncate_older_tool_outputs(
    messages: list[dict[str, Any]],
    *,
    limit: int,
    model: str,
    tools: list[dict[str, Any]] | None = None,
    keep_chars: int = _EMERGENCY_TOOL_OUTPUT_CHARS,
) -> list[dict[str, Any]]:
    """Shorten tool results outside the most recent tool batch to fit *limit*.

    Every message may be "protected" from middle-out removal (system anchors,
    the live turn, the newest tool batch). Older read-only tool outputs are
    still reducible without destroying the live reasoning, so this is the last
    recovery step before aborting the job. The most recent contiguous run of
    tool results (the live batch) is preserved verbatim; older results are cut
    to *keep_chars* with an explicit truncation marker.
    """
    from .context import estimate_tokens

    def current_tokens(msgs: list[dict[str, Any]]) -> int:
        return estimate_tokens(msgs, model=model, tools=tools)

    if current_tokens(messages) <= limit:
        return list(messages)

    # Protect only the NEWEST tool batch: the tool results answering the last
    # assistant message that carried tool_calls. Older tool results (superseded
    # diff pages, stale reads) are fair game for truncation.
    live_call_ids: set[str] = set()
    for message in reversed(messages):
        if message.get("role") == "assistant" and message.get("tool_calls"):
            live_call_ids = {
                str(call.get("id"))
                for call in message.get("tool_calls") or []
                if isinstance(call, dict) and call.get("id")
            }
            break
    protected_ids: set[int] = set()
    for message in messages:
        if (
            message.get("role") == "tool"
            and str(message.get("tool_call_id") or "") in live_call_ids
        ):
            protected_ids.add(id(message))
    # Always protect non-tool messages (system anchors, user turns, assistants).
    for message in messages:
        if message.get("role") != "tool":
            protected_ids.add(id(message))

    result = list(messages)
    for index, message in enumerate(result):
        if id(message) in protected_ids or message.get("role") != "tool":
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict)
            )
        if not isinstance(content, str) or len(content) <= keep_chars:
            continue
        result[index] = {
            **message,
            "content": content[:keep_chars] + f"\n{_EMERGENCY_TRUNCATION_MARKER}",
        }
        if current_tokens(result) <= limit:
            break
    return result


def _messages_within_context_limit(
    *,
    model: str,
    messages: list[dict[str, Any]],
    limit: int,
    tools: list[dict[str, Any]] | None = None,
    config_path: str | None = None,
    model_id: str | None = None,
) -> list[dict[str, Any]]:
    """Return a pruned request copy that fits the configured input-token budget.

    Normal path:
    - Partitions non-system messages into interaction groups and removes oldest
      completed groups first while preserving system messages, incomplete tool
      groups, and the final live interaction group.

    Two-tier automatic recovery when normal pruning raises `context_window_limit_exceeded`:
    1. Config Adjustment (`auto_adjust_context_window`): If the model's known
       maximum (`get_model_max_context`) exceeds `limit / 0.95` and `config_path`
       + `model_id` resolve, increases `context_window_tokens` up to
       `min(int(estimated_tokens * 1.2), model_max)` atomically and retries.
    2. Middle-Out Stripping (`apply_middle_out_stripping`): If config adjustment
       is skipped, fails, or is still insufficient, strips and summarizes middle
       interaction groups (targeting `int(limit * 0.9)`) and condenses oversized
       message bodies if needed. Re-raises an enhanced `ValueError` if protected
       messages alone still exceed `limit`.
    """
    request_messages = list(messages)

    def count() -> int:
        """Count function."""
        from .context import estimate_tokens

        return estimate_tokens(request_messages, model=model, tools=tools)

    # System messages are permanent anchors. Other messages are partitioned
    # into turns: a user message (and any consecutive user messages), followed
    # by its assistant/tool activity through a final assistant response.
    groups: list[list[int]] = []
    current: list[int] = []
    completed: list[bool] = []
    for index, message in enumerate(request_messages):
        if message.get("role") == "system":
            continue
        if message.get("role") == "user" and current and completed[-1]:
            groups.append(current)
            current: list = []
        if not current:
            current: list = []
            completed.append(False)
        current.append(index)
        if (
            message.get("role") == "assistant"
            and not message.get("tool_calls")
            and not message.get("function_call")
        ):
            completed[-1] = True
    if current:
        groups.append(current)

    def group_is_removable(indices: list[int]) -> bool:
        """Group is removable function."""
        group: list = [request_messages[i] for i in indices]
        if not any(message.get("role") == "user" for message in group):
            return False
        if (
            not group
            or group[-1].get("role") != "assistant"
            or group[-1].get("tool_calls")
            or group[-1].get("function_call")
        ):
            return False
        calls: set = {
            str(call.get("id"))
            for message in group
            if message.get("role") == "assistant"
            for call in (message.get("tool_calls") or [])
            if isinstance(call, dict) and call.get("id")
        }
        results: set = {
            str(message.get("tool_call_id"))
            for message in group
            if message.get("role") == "tool" and message.get("tool_call_id")
        }
        return calls == results

    try:
        removed_groups: set[int] = set()
        while count() > limit:
            # The last interaction is the live request, even when already answered.
            candidate = next(
                (
                    group
                    for group_index, group in enumerate(groups[:-1])
                    if group_index not in removed_groups and group_is_removable(group)
                ),
                None,
            )
            if candidate is None:
                raise ValueError(
                    f"{CONTEXT_LIMIT_ERROR}: request requires more than {limit} tokens "
                    "with protected messages retained"
                )
            removed_messages: set = {id(messages[i]) for i in candidate}
            request_messages: list = [
                message
                for message in request_messages
                if id(message) not in removed_messages
            ]
            removed_groups.add(
                next(i for i, group in enumerate(groups[:-1]) if group is candidate)
            )
        return request_messages
    except ValueError as exc:
        if CONTEXT_LIMIT_ERROR not in str(exc):
            raise

        logger = logging.getLogger(__name__)
        logger.info(
            "Context window limit exceeded (%d tokens > limit %d). Initiating automatic recovery.",
            count(),
            limit,
        )

        import os
        from pathlib import Path

        # Strategy 1 is intentionally absent: the configured context limit
        # (config.json `context_window_tokens`) is the single source of truth.
        # The runtime never invents a larger capacity from a model table or a
        # provider /models endpoint.
        estimated_tokens = count()

        # Strategy 2: Middle-Out Stripping Attempt
        logger.info(
            "Applying middle-out context stripping to fit within limit %d (current=%d tokens, messages=%d).",
            limit,
            estimated_tokens,
            len(request_messages),
        )
        try:
            from .context import estimate_tokens
            from .context_recovery import apply_middle_out_stripping

            target_tokens = int(limit * 0.9)
            stripped = apply_middle_out_stripping(
                request_messages,
                target_tokens=target_tokens,
                groups=groups,
                model=model,
                tools=tools,
            )
            final_tokens = estimate_tokens(stripped, model=model, tools=tools)
            if final_tokens <= limit:
                logger.info(
                    "Middle-out stripping succeeded: final_messages=%d, final_tokens=%d <= limit=%d.",
                    len(stripped),
                    final_tokens,
                    limit,
                )
                return stripped

            # Strategy 3: Emergency truncation of older read-only tool outputs.
            # Every remaining message is protected (system anchors, the live
            # turn, and the most recent tool batch). Older tool results can
            # still be shortened without losing the live batch, so try that
            # before aborting the job.
            logger.warning(
                "Middle-out stripping insufficient (%d > %d tokens). Truncating older tool outputs.",
                final_tokens,
                limit,
            )
            truncated = _truncate_older_tool_outputs(
                stripped, limit=limit, model=model, tools=tools
            )
            truncated_tokens = estimate_tokens(truncated, model=model, tools=tools)
            if truncated_tokens <= limit:
                logger.info(
                    "Emergency tool-output truncation succeeded: final_messages=%d, final_tokens=%d <= limit=%d.",
                    len(truncated),
                    truncated_tokens,
                    limit,
                )
                return truncated

            logger.error(
                "Context recovery failed to reduce the request below the configured limit: original_tokens=%d, final_tokens=%d, limit=%d, final_messages=%d.",
                estimated_tokens,
                truncated_tokens,
                limit,
                len(truncated),
            )
            raise ValueError(
                f"{CONTEXT_LIMIT_ERROR}: request still requires {truncated_tokens} tokens "
                f"(limit {limit}, original {estimated_tokens}) after middle-out stripping "
                "and older tool-output truncation; the protected messages still exceed the "
                "configured context_window_tokens. Raise it in config.json for this model."
            ) from exc
        except ValueError as strip_val_err:
            if CONTEXT_LIMIT_ERROR in str(strip_val_err):
                raise
            logger.error(
                "Middle-out stripping encountered a ValueError (original_tokens=%d, limit=%d, messages=%d): %s",
                estimated_tokens,
                limit,
                len(request_messages),
                strip_val_err,
            )
            raise ValueError(
                f"{CONTEXT_LIMIT_ERROR}: middle-out stripping failed ({strip_val_err}) "
                f"with {estimated_tokens} tokens exceeding limit {limit}. "
                "Raise context_window_tokens in config.json for this model."
            ) from strip_val_err
        except Exception as strip_err:
            logger.error(
                "Middle-out stripping encountered an error (original_tokens=%d, limit=%d, messages=%d): %s",
                estimated_tokens,
                limit,
                len(request_messages),
                strip_err,
            )
            raise ValueError(
                f"{CONTEXT_LIMIT_ERROR}: middle-out stripping failed ({strip_err}) "
                f"with {estimated_tokens} tokens exceeding limit {limit}. "
                "Raise context_window_tokens in config.json for this model."
            ) from strip_err

_PROVIDER_MESSAGE_FIELDS = {
    "role",
    "content",
    "name",
    "tool_calls",
    "tool_call_id",
    "function_call",
    "refusal",
}

_GIT_MANAGE_DIFF_MAX_CHARS = 24 * 1024   # 24 KB for git_manage diff results
_DEFAULT_TOOL_MAX_CHARS = 8 * 1024        # 8 KB for all other tool results


def _limit_tool_result_at_ingestion(
    result_content: str,
    *,
    tool_name: str = "",
    tool_arguments: dict | None = None,
    call_id: str = "",
    session_workspace: str | None = None,
) -> str:
    """Apply per-tool size limits when a tool result is first added to messages[].

    Once returned, the caller appends the result verbatim and must never mutate it.
    Oversized content is written to a scratchpad file so the model can retrieve it.
    """
    is_git_diff = (
        tool_name in {"git_manage", "mcp_nexus_native_git_manage"}
        and isinstance(tool_arguments, dict)
        and tool_arguments.get("action") == "diff"
    )
    max_chars = _GIT_MANAGE_DIFF_MAX_CHARS if is_git_diff else _DEFAULT_TOOL_MAX_CHARS
    if len(result_content) <= max_chars:
        return result_content

    scratchpad_ref = ""
    if session_workspace and call_id:
        import os as _os
        scratchpad_dir = _os.path.join(session_workspace, "scratchpads")
        _os.makedirs(scratchpad_dir, exist_ok=True)
        scratchpad_path = _os.path.join(scratchpad_dir, f"{call_id}.txt")
        try:
            with open(scratchpad_path, "w", encoding="utf-8") as _f:
                _f.write(result_content)
            scratchpad_ref = f"\n[Full output ({len(result_content)} chars) saved to scratchpads/{call_id}.txt]"
        except OSError:
            pass

    return result_content[:max_chars] + scratchpad_ref + "\n... [tool output truncated at ingestion]"


def _provider_messages(
    messages: list[dict[str, Any]],
    *,
    tool_result_preview_chars: int = _GIT_MANAGE_DIFF_MAX_CHARS,
    preserve_active_reasoning: bool = False,
) -> list[dict[str, Any]]:
    """Strip persisted UI and app metadata before sending a provider request.

    Provider-side prefix/KV caches depend on requests having a repeatable prompt
    prefix. Persisted fields such as ``model`` and ``system_type`` are not part
    of the chat message protocol and can both break gateways and change cache
    keys, so only standard message fields are sent.

    Tool results are bounded once at ingestion time (via _limit_tool_result_at_ingestion)
    before being stored in messages[]. _provider_messages is a pure metadata-stripping
    step that never modifies tool result content.

    ``reasoning_content`` is stripped from completed prior turns. When
    ``preserve_active_reasoning`` is set (model entry opted in via
    ``preserve_reasoning``), assistant messages after the latest user message
    keep it so the model retains its reasoning across tool steps in the active turn.
    """
    provider_messages: list[dict[str, Any]] = []
    seen_conversation: bool = False
    active_turn_start = -1
    if preserve_active_reasoning:
        for idx in range(len(messages) - 1, -1, -1):
            candidate = messages[idx]
            if (
                isinstance(candidate, dict)
                and candidate.get("role") == "user"
                and candidate.get("system_type") != "tool_usage"
            ):
                active_turn_start = idx
                break
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("system_type") == "tool_usage":
            continue
        role = message.get("role")
        if role != "system":
            seen_conversation: bool = True
        provider_message: dict = {
            key: value
            for key, value in message.items()
            if key in _PROVIDER_MESSAGE_FIELDS
        }
        if (
            role == "assistant"
            and index > active_turn_start >= 0
            and isinstance(message.get("reasoning_content"), str)
            and message["reasoning_content"]
        ):
            provider_message["reasoning_content"] = message["reasoning_content"]
        # Non-leading system messages (events/feedback inserted after conversation has begun)
        # break strict user/assistant alternating providers like Gemini and Anthropic.
        # Normalize them to user messages with a [System] prefix so they are valid turns.
        if role == "system" and seen_conversation:
            provider_message["role"] = "user"
            content = provider_message.get("content")
            if isinstance(content, str) and not content.startswith("[System"):
                provider_message["content"] = f"[System] {content}"
        # LiteLLM's legacy field is often serialized as null alongside modern
        # tool_calls. Omitting null protocol fields keeps requests lean and
        # avoids sending meaningless compatibility data back to providers.
        provider_message: dict = {
            key: value for key, value in provider_message.items() if value is not None
        }
        provider_messages.append(provider_message)
    return _merge_adjacent_user_messages(provider_messages)


def _merge_adjacent_user_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collapse consecutive plain-text user messages into one.

    Synthetic ``[System]`` turns and queued steering would otherwise produce
    back-to-back user messages, which strict providers reject and which wastes
    tokens. Assistant/tool messages are never merged, so tool-call pairing is
    untouched.
    """
    merged: list[dict[str, Any]] = []
    for message in messages:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and message.get("role") == "user"
            and previous.get("role") == "user"
            and isinstance(message.get("content"), str)
            and isinstance(previous.get("content"), str)
        ):
            merged[-1] = {
                **previous,
                "content": f"{previous['content']}\n\n{message['content']}",
            }
            continue
        merged.append(message)
    return merged

def validate_conversation_history(
    messages: list[dict[str, Any]],
    *,
    task_context: dict[str, Any] | None = None,
    allow_pending: bool = False,
) -> None:
    """Validate tool-call relationships and user objective availability.

    Invariants:
    1. Every role: tool message must reference an existing preceding assistant tool call.
    2. Every completed assistant tool call must have its corresponding result.
    3. Pending tool calls must be explicitly identifiable (only at the tail if allow_pending=True).
    4. The latest user objective must remain available in messages or canonical task context.
    """
    seen_calls: dict[str, dict[str, Any]] = {}
    seen_results: dict[str, dict[str, Any]] = {}
    pending_calls: set[str] = set()

    for i, msg in enumerate(messages):
        role = msg.get("role")
        if role == "assistant":
            # If there were pending calls from a previous turn, they are invalid
            if pending_calls:
                raise ConversationIntegrityError(
                    f"Assistant message at index {i} follows unfulfilled tool calls: {sorted(pending_calls)}"
                )
            for call in msg.get("tool_calls") or []:
                if isinstance(call, dict) and call.get("id"):
                    call_id = str(call["id"])
                    seen_calls[call_id] = call
                    pending_calls.add(call_id)
        elif role == "tool":
            tool_call_id = str(msg.get("tool_call_id") or "")
            if not tool_call_id:
                raise ConversationIntegrityError(
                    f"Tool message at index {i} is missing tool_call_id"
                )
            if tool_call_id not in seen_calls:
                raise ConversationIntegrityError(
                    f"Orphaned tool response at index {i}: tool_call_id '{tool_call_id}' "
                    "has no preceding assistant tool call in the request snapshot"
                )
            if tool_call_id in seen_results:
                raise ConversationIntegrityError(
                    f"Duplicate tool response at index {i} for tool_call_id '{tool_call_id}'"
                )
            seen_results[tool_call_id] = msg
            pending_calls.discard(tool_call_id)
        elif pending_calls:
            raise ConversationIntegrityError(
                f"Message at index {i} with role '{role}' follows unfulfilled tool calls: {sorted(pending_calls)}"
            )

    if pending_calls and not allow_pending:
        raise ConversationIntegrityError(
            f"Assistant tool calls have missing results in request: {sorted(pending_calls)}"
        )

    def _has_content(content: Any) -> bool:
        """Has content function."""
        if isinstance(content, str):
            return bool(content.strip())
        if isinstance(content, (list, dict)):
            return bool(content)
        return False

    has_user_objective = any(
        m.get("role") == "user" and _has_content(m.get("content")) for m in messages
    ) or bool(task_context and str(task_context.get("goal") or "").strip())

    if not has_user_objective:
        raise ConversationIntegrityError(
            "Request contains no user objective: no user message found and task context goal is empty"
        )

COMPILED_TASK_MESSAGE_PREFIX = "Compiled task specification (task-intake)."

_CONTEXT_TO_SPEC_KEYS = {
    "goal": "goal",
    "expected_outcome": "expected_outcome",
    "context": "context",
    "unresolved_questions": "unresolved_questions",
    "acceptance_criteria": "criteria",
    "constraints": "constraints",
    "decisions": "decisions",
    "completed_work": "completed_work",
    "pending_work": "pending_work",
    "blockers": "blockers",
}


def _dedupe_task_context(
    context: dict[str, Any],
    compiled_state: dict[str, Any] | None,
    last_user_text: str,
) -> dict[str, Any]:
    """Drop structured-context fields already present verbatim elsewhere in the request.

    The compiled specification message and the structured task context overlap
    in goal/criteria/constraints/decisions/work lists.  A field is omitted from
    the structured context only when it is identical to the compiled value (so
    live progress updates that diverge from the snapshot are still sent), and
    ``goal`` is omitted when it merely repeats the latest user message.
    """
    spec = compiled_state if isinstance(compiled_state, dict) else {}
    user_text = str(last_user_text or "").strip()
    result: dict[str, Any] = {}
    for key, value in context.items():
        spec_key = _CONTEXT_TO_SPEC_KEYS.get(key)
        if spec_key is not None:
            if spec and spec.get(spec_key) not in (None, "", []) and spec.get(spec_key) == value:
                continue
            if key == "goal" and user_text and str(value).strip() == user_text:
                continue
        result[key] = value
    return result


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    """Plain text of the most recent user message ('' when absent)."""
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        return str(content or "")
    return ""


_SPEC_KEYS = (
    "goal",
    "expected_outcome",
    "context",
    "unresolved_questions",
    "criteria",
    "constraints",
    "decisions",
    "completed_work",
    "pending_work",
    "blockers",
)


def _compiled_spec_line(
    compiled_state: dict[str, Any] | None,
    last_user_text: str,
    *,
    max_chars: int = 6000,
) -> str | None:
    """One-line compiled specification, minus what the latest user message repeats.

    The latest user message stays verbatim in the request, so a goal (or a lone
    acceptance criterion) identical to it adds nothing but tokens.
    """
    if not isinstance(compiled_state, dict) or not compiled_state:
        return None
    user_text = str(last_user_text or "").strip()
    spec_view = {
        key: compiled_state.get(key)
        for key in _SPEC_KEYS
        if compiled_state.get(key) not in (None, "", [])
    }
    if user_text and str(spec_view.get("goal", "")).strip() == user_text:
        spec_view.pop("goal")
    criteria = spec_view.get("criteria")
    if (
        user_text
        and isinstance(criteria, list)
        and [
            str(item.get("description") if isinstance(item, dict) else item).strip()
            for item in criteria
        ]
        == [user_text]
    ):
        spec_view.pop("criteria")
    if not spec_view:
        return None
    body = json.dumps(spec_view, ensure_ascii=False)
    if len(body) > max_chars:
        body = body[:max_chars] + " ... [specification truncated]"
    return f"{COMPILED_TASK_MESSAGE_PREFIX} {body}"


def _compiled_task_view(
    messages: list[dict[str, Any]],
    compiled_state: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Replace raw user text of completed task turns with a provenance pointer.

    Raw user messages stay in the durable history and in the database; only the
    per-request view changes. Earlier user turns that have already been compiled
    are replaced by a pointer so the execution agent works from the
    specification (carried once, in the tail task-state message, see
    ``_compiled_spec_line``) rather than re-reading the conversation.

    The most recent user message is never removed (providers and validation
    require a user objective in the transcript).
    """
    if not isinstance(compiled_state, dict) or not compiled_state:
        return messages
    if not any(
        compiled_state.get(key) not in (None, "", []) for key in _SPEC_KEYS
    ):
        return messages
    pointer = (
        "This user turn was compiled into the task specification; "
        "execute against the specification, not the raw message."
    )
    rewritten: list[dict[str, Any]] = []
    last_user_index = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if messages[index].get("role") == "user"
        ),
        None,
    )
    for index, message in enumerate(messages):
        if (
            message.get("role") == "user"
            and index != last_user_index
            and isinstance(message.get("content"), str)
            and message.get("content", "").strip()
        ):
            rewritten.append({**message, "content": pointer})
        else:
            rewritten.append(message)
    return rewritten


def _relevant_request_view(
    messages: list[dict[str, Any]],
    *,
    active_context: dict[str, Any] | None,
    compiled_state: dict[str, Any] | None,
    is_greeting_turn: bool,
) -> list[dict[str, Any]]:
    """Filter the per-request view to turns relevant to the active task.

    Durable history and execution events keep every turn; this only affects
    the payload of the current request.  Greeting turns are already minimal, so
    the selector is skipped there to preserve the lean greeting request.
    """
    if is_greeting_turn or not messages:
        return messages
    context = active_context or {}
    active_text = " ".join(
        _message_content_to_text(context.get(key))
        for key in (
            "goal",
            "pending_work",
            "acceptance_criteria",
            "decisions",
            "blockers",
        )
    )
    latest_user_text = next(
        (
            _message_content_to_text(message.get("content"))
            for message in reversed(messages)
            if isinstance(message, dict) and message.get("role") == "user"
        ),
        "",
    )
    selected = select_history_for_request(
        messages,
        active_text=f"{latest_user_text}\n{active_text}".strip(),
        compiled_state=compiled_state,
    )
    return selected or messages


def _partition_interaction_groups_with_indices(
    messages: list[dict[str, Any]],
) -> list[tuple[list[dict[str, Any]], list[int]]]:
    """Partition messages into atomic interaction units while tracking original indices."""
    groups_with_indices: list[tuple[list[dict[str, Any]], list[int]]] = []
    current_group: list[dict[str, Any]] | None = None
    current_indices: list[int] = []
    pending_tool_call_ids: set[str] = set()

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("system_type") == "tool_usage":
            continue

        role = msg.get("role")

        if role == "tool" and current_group is not None and pending_tool_call_ids:
            tool_call_id = str(msg.get("tool_call_id") or "")
            if tool_call_id in pending_tool_call_ids:
                current_group.append(msg)
                current_indices.append(idx)
                pending_tool_call_ids.remove(tool_call_id)
                continue

        if current_group is not None:
            groups_with_indices.append((current_group, current_indices))
            current_group: None = None
            current_indices: list = []
            pending_tool_call_ids.clear()

        if role == "user":
            if groups_with_indices and all(
                m.get("role") == "user" for m in groups_with_indices[-1][0]
            ):
                groups_with_indices[-1][0].append(msg)
                groups_with_indices[-1][1].append(idx)
            else:
                groups_with_indices.append(([msg], [idx]))
        elif role == "assistant":
            tool_calls: list = [
                str(c["id"])
                for c in (msg.get("tool_calls") or [])
                if isinstance(c, dict) and c.get("id")
            ]
            if tool_calls:
                current_group: list = [msg]
                current_indices: list = [idx]
                pending_tool_call_ids = set(tool_calls)
            else:
                groups_with_indices.append(([msg], [idx]))
        else:
            groups_with_indices.append(([msg], [idx]))

    if current_group is not None:
        groups_with_indices.append((current_group, current_indices))

    return groups_with_indices

def _partition_interaction_groups(
    messages: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Group messages into atomic interaction units.

    Units include:
    - User turn: one or more consecutive user messages.
    - Assistant tool turn: assistant message with tool_calls and its matching tool messages.
    - Assistant text turn: assistant message without tool_calls.
    - System turn: system messages (ignoring UI tool_usage events).
    """
    return [
        group
        for group, _indices in _partition_interaction_groups_with_indices(messages)
    ]

def _interaction_aware_window(
    messages: list[dict[str, Any]],
    *,
    checkpoint: int = 0,
    target_recent: int = 8,
    task_context: dict[str, Any] | None = None,
    preserve_active_reasoning: bool = False,
) -> list[dict[str, Any]]:
    """Select complete interaction groups up to target_recent messages, preserving pairing and user objective."""
    if not messages:
        return []

    groups_with_indices = _partition_interaction_groups_with_indices(messages)
    if not groups_with_indices:
        return []

    # Filter groups within the active checkpoint window.
    # If checkpoint > 0, include groups that have messages at or after checkpoint.
    active_failures = _active_failed_tool_operations(messages)
    result_by_id = {
        str(message.get("tool_call_id")): message
        for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id")
    }

    def contains_active_failure(group: list[dict[str, Any]]) -> bool:
        for message in group:
            if message.get("role") != "assistant":
                continue
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict) or not call.get("id"):
                    continue
                name, arguments, _proxy = _extract_tool_call_info(call)
                result = result_by_id.get(str(call["id"]))
                key = (name, _canonical_arguments(arguments)) if name else None
                if (
                    key in active_failures
                    and result is not None
                    and _is_tool_result_failure(result)
                ):
                    return True
        return False

    eligible_groups: list[tuple[list[dict[str, Any]], list[int]]] = []
    for group, indices in groups_with_indices:
        if (
            checkpoint <= 0
            or any(idx >= checkpoint for idx in indices)
            or contains_active_failure(group)
        ):
            eligible_groups.append((group, indices))

    # The low-level partitioner keeps assistant tool batches separate. For
    # window selection, bind those batches to the user turn they answer, through
    # its final assistant text response. This prevents a size cutoff from
    # retaining just one side of an ordinary user/reply pair.
    turns: list[tuple[list[dict[str, Any]], list[int]]] = []
    active_turn: list[dict[str, Any]] = []
    active_indices: list[int] = []
    for group, indices in eligible_groups:
        is_user_group = any(message.get("role") == "user" for message in group)
        if is_user_group and active_turn:
            turns.append((active_turn, active_indices))
            active_turn, active_indices = [], []
        active_turn.extend(group)
        active_indices.extend(indices)
        if (
            active_turn
            and group[-1].get("role") == "assistant"
            and not group[-1].get("tool_calls")
            and not group[-1].get("function_call")
        ):
            turns.append((active_turn, active_indices))
            active_turn, active_indices = [], []
    if active_turn:
        turns.append((active_turn, active_indices))
    eligible_groups = turns

    selected_groups: list[list[dict[str, Any]]] = []
    selected_first_idx: int | None = None
    count: int = 0
    for group, indices in reversed(eligible_groups):
        selected_groups.append(group)
        selected_first_idx = indices[0]
        count += len(group)
        if count >= target_recent:
            break
    selected_groups.reverse()

    # Failed operations remain visible for the lifetime of the active task,
    # even when newer turns push them outside the ordinary recent window.
    if active_failures:
        selected_ids = {id(group) for group in selected_groups}
        pinned: list[tuple[list[dict[str, Any]], list[int]]] = []
        for group, _indices in eligible_groups:
            if id(group) in selected_ids:
                continue
            should_pin = False
            for message in group:
                if message.get("role") != "assistant":
                    continue
                for call in message.get("tool_calls") or []:
                    if not isinstance(call, dict) or not call.get("id"):
                        continue
                    name, arguments, _proxy = _extract_tool_call_info(call)
                    result = result_by_id.get(str(call["id"]))
                    key = (name, _canonical_arguments(arguments)) if name else None
                    if (
                        key in active_failures
                        and result is not None
                        and _is_tool_result_failure(result)
                    ):
                        should_pin = True
                        break
                if should_pin:
                    break
            if should_pin:
                pinned.append((group, _indices))
        selected_groups = [group for group, _ in pinned] + selected_groups

    has_user = any(m.get("role") == "user" for g in selected_groups for m in g)

    if not has_user:
        # Retain the latest user message from prior history
        cutoff = selected_first_idx if selected_first_idx is not None else len(messages)
        latest_user_msg = next(
            (m for m in reversed(messages[:cutoff]) if m.get("role") == "user"),
            None,
        )
        if latest_user_msg is not None:
            selected_groups.insert(0, [latest_user_msg])

    flattened: list = [m for g in selected_groups for m in g]
    return _provider_messages(
        flattened, preserve_active_reasoning=preserve_active_reasoning
    )

def _append_tool_usage_event(
    messages: list[dict[str, Any]],
    call: dict[str, Any],
    result: dict[str, Any],
    *,
    display_arguments: dict[str, Any] | None = None,
) -> None:
    """Persist one client-only outcome event, grouped by adjacent tool turn."""
    call_id = str(call.get("id") or "")
    name, arguments, _proxy = _extract_tool_call_info(call)
    raw_name = str((call.get("function") or {}).get("name") or "")
    if display_arguments is not None:
        arguments = display_arguments
    event: dict = {
        "tool_call_id": call_id,
        "name": name or "tool",
        "arguments": arguments,
        "status": "ERROR"
        if _is_tool_result_failure({"content": result})
        else "SUCCESS",
    }
    if raw_name and raw_name != name:
        event["wrapper_name"] = raw_name
    boundary = max(
        (
            index
            for index, item in enumerate(messages)
            if item.get("role") == "user"
            or (item.get("role") == "assistant" and item.get("content"))
        ),
        default=-1,
    )
    # Reuse the tool group since the last user/assistant-text message.
    # Pure tool-dispatch assistant messages (content=None) don't advance the boundary,
    # so consecutive tool rounds share one group until a real user or text reply appears.
    group = next(
        (
            item
            for item in reversed(messages[boundary + 1 :])
            if item.get("role") == "system" and item.get("system_type") == "tool_usage"
        ),
        None,
    )
    if group is not None:
        group.setdefault("events", []).append(event)
        group["content"] = "\n".join(
            _tool_usage_notice(item["name"], item["arguments"])
            for item in group["events"]
            if _tool_usage_notice(item["name"], item["arguments"])
        )
    else:
        messages.append(
            {
                "role": "system",
                "system_type": "tool_usage",
                "tool_call_batch": "tool-turn",
                "events": [event],
                "content": _tool_usage_notice(name, arguments),
            }
        )

def _tool_usage_notice(name: str, arguments: dict[str, Any]) -> str:
    """Build a short user-facing notice for a tool call."""
    if name == QUESTION_TOOL_NAME:
        return ""
    if name == "read_files":
        paths = arguments.get("paths", arguments.get("path", ""))
        if isinstance(paths, (list, tuple)):
            paths = ", ".join(str(path) for path in paths)
        return f"Agent used [bold #95EC00]read_files[/] to read file [bold #7F64AF]{paths}[/]"
    if name == "terminal_exec":
        command = arguments.get("command", arguments.get("cmd", ""))
        return f"Agent used [bold #95EC00]terminal_exec[/] to run command [bold #7F64AF]{command}[/]"
    from .tool_messages import format_tool_usage_system_message

    return format_tool_usage_system_message(name, arguments)

def _successful_tool_evidence(
    messages: list[dict[str, Any]],
) -> list[tuple[str, dict[str, Any], str]]:
    """Return successful tool calls paired with their actual result text."""
    outcomes: dict = {}
    for item in messages:
        if not isinstance(item, dict):
            continue
        if item.get("role") == "tool":
            outcomes[str(item.get("tool_call_id") or "")] = str(
                item.get("content") or ""
            )
    evidence: list = []
    for item in messages:
        if not isinstance(item, dict) or item.get("system_type") != "tool_usage":
            continue
        for event in item.get("events", []):
            if not isinstance(event, dict) or event.get("status") != "SUCCESS":
                continue
            args = event.get("arguments")
            args = args if isinstance(args, dict) else {}
            if _normalize_tool_name(event.get("name")) == "invoke_tool":
                name = str(args.get("tool_name") or "")
                nested = args.get("arguments")
                if isinstance(nested, str):
                    try:
                        nested = json.loads(nested)
                    except (TypeError, ValueError):
                        nested: dict = {}
                args = nested if isinstance(nested, dict) else {}
            else:
                name = str(event.get("name") or "")
            # Skip discovery/introspection tools – they carry no actionable
            # evidence and their verbose output pollutes verification matching.
            if name in _DISCOVERY_META_TOOLS:
                continue
            result = outcomes.get(str(event.get("tool_call_id") or ""), "")
            if name and result:
                evidence.append((name, args, result))
    return evidence

def evaluate_commit_cleanliness(result: Any) -> str:
    """Evaluate whether a commit result confirms a clean working tree.

    Returns ``clean``, ``dirty``, or ``unknown`` based on explicit commit-result
    provenance.  Incomplete or unsuccessful results cannot establish cleanliness.
    """
    if not isinstance(result, dict):
        return "unknown"
    if result.get("exit_code") != 0:
        return "unknown"
    state = result.get("uncommitted_changes")
    if not isinstance(state, dict):
        return "unknown"
    required: tuple = ("staged", "unstaged", "untracked_files")
    if not all(key in state for key in required):
        return "unknown"
    if all(state[key] == [] for key in required):
        return "clean"
    return "dirty"

def _normalize_numbers(text: str) -> str:
    """Convert word numbers to digits for semantic matching.

    Handles common word numbers: zero through twenty, including compounds like twenty-four.
    Examples:
        "eight commits" → "8 commits"
        "ahead by three" → "ahead by 3"
        "twenty-four tests" → "24 tests"
    """
    import re

    # Map tens and ones for compound numbers
    tens_map: dict = {
        "twenty": 20,
        "thirty": 30,
        "forty": 40,
        "fifty": 50,
        "sixty": 60,
        "seventy": 70,
        "eighty": 80,
        "ninety": 90,
    }
    ones_map: dict = {
        "zero": 0,
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "eleven": 11,
        "twelve": 12,
        "thirteen": 13,
        "fourteen": 14,
        "fifteen": 15,
        "sixteen": 16,
        "seventeen": 17,
        "eighteen": 18,
        "nineteen": 19,
    }
    # Combined for single-word matches
    word_to_digit: dict = {**ones_map, **{k: v for k, v in tens_map.items()}}

    # First handle compound numbers like "twenty-four" or "twenty four"
    tens_pattern = "|".join(tens_map.keys())
    ones_pattern = "|".join(ones_map.keys())
    compound_pattern = r"\b(" + tens_pattern + r")[- ](" + ones_pattern + r")\b"

    def replace_compound(m: re.Match) -> str:
        """Replace compound function."""
        tens_word = m.group(1).casefold()
        ones_word = m.group(2).casefold()
        return str(tens_map[tens_word] + ones_map[ones_word])

    normalized = re.sub(compound_pattern, replace_compound, text, flags=re.IGNORECASE)

    # Then handle single word numbers
    for word, digit in word_to_digit.items():
        pattern = r"\b" + word + r"\b"
        normalized = re.sub(pattern, str(digit), normalized, flags=re.IGNORECASE)

    return normalized

def _are_semantically_equivalent(claim: str, fact: str) -> bool:
    """Check if claim and fact represent same semantic meaning.

    Checks for common Git terminology synonyms and applies number normalization.
    Examples:
        "clean" ≈ "nothing to commit"
        "ahead of origin" ≈ "ahead of origin/main"
        "tests passed" ≈ "tests passing"
    """
    # Normalize to lowercase for comparison
    claim_lower = claim.casefold()
    fact_lower = fact.casefold()

    # Apply number normalization
    claim_normalized = _normalize_numbers(claim_lower)
    fact_normalized = _normalize_numbers(fact_lower)

    # Direct match after normalization
    if claim_normalized in fact_normalized or fact_normalized in claim_normalized:
        return True

    # Git clean worktree synonyms
    clean_synonyms: list = [
        {"clean", "nothing to commit", "no changes", "no uncommitted changes"},
    ]

    # Git branch tracking synonyms (direction synonyms without count verification)
    branch_synonyms: list = [
        {"ahead of origin", "ahead of origin/main", "ahead of origin/master"},
        {"behind origin", "behind origin/main", "behind origin/master"},
    ]

    # Test result synonyms (status synonyms without count verification)
    test_synonyms: list = [
        {"tests passed", "tests passing", "all tests pass", "tests completed"},
    ]

    # NOTE: When using _are_semantically_equivalent in _verification_item_supported,
    # branch tracking and test matching should separately verify counts.
    # This helper function recognizes synonyms for semantic equivalence checking.

    # Check if both claim and fact contain any synonym set
    for synonym_set in clean_synonyms + branch_synonyms + test_synonyms:
        claim_matches = any(syn in claim_normalized for syn in synonym_set)
        fact_matches = any(syn in fact_normalized for syn in synonym_set)
        if claim_matches and fact_matches:
            return True

    return False

def _verification_item_supported(
    item: str, evidence: list[tuple[str, dict[str, Any], str]]
) -> bool:
    """Conservatively tie a verification claim to a successful matching result."""
    claim = item.casefold()
    for name, args, result in evidence:
        tool = name.casefold()
        try:
            parsed = json.loads(result)
        except (TypeError, ValueError):
            parsed: None = None
        action = str(args.get("action", "")).casefold()
        if "clean" in claim and ("worktree" in claim or "working tree" in claim):
            if tool.endswith("git_manage"):
                if action == "status":
                    rendered = (
                        json.dumps(parsed, ensure_ascii=False).casefold()
                        if parsed is not None
                        else result.casefold()
                    )
                    if isinstance(parsed, dict):
                        explicit_clean = (
                            parsed.get("clean") is True
                            or parsed.get("is_clean") is True
                        )
                        no_changes = (
                            parsed.get("changes") == [] or parsed.get("modified") == []
                        )
                    else:
                        explicit_clean: bool = False
                        no_changes: bool = False
                    if (
                        explicit_clean
                        or no_changes
                        or any(
                            marker in rendered
                            for marker in (
                                "working tree clean",
                                "nothing to commit",
                                "no changes",
                            )
                        )
                    ):
                        return True
                elif action in {"commit", "create_commit"}:
                    if evaluate_commit_cleanliness(parsed) == "clean":
                        return True
            continue

        # Check for clean worktree synonyms (broader match without requiring "clean" keyword)
        if tool.endswith("git_manage") and action == "status":
            # Use semantic equivalence for broader clean worktree matching
            if _are_semantically_equivalent(claim, result):
                return True
            # Accept claims that name specific files that appear in the status result.
            # e.g. "git status after commit: only agent.db remain modified/unstaged"
            if isinstance(parsed, dict) and any(
                kw in claim for kw in ("modified", "unstaged", "untracked", "staged", "remain")
            ):
                result_files: set[str] = set()
                for key in ("modified", "untracked_files", "staged", "deleted"):
                    for f in (parsed.get(key) or []):
                        if isinstance(f, str):
                            result_files.add(f.casefold())
                        elif isinstance(f, dict):
                            p = f.get("path") or f.get("file") or ""
                            if p:
                                result_files.add(str(p).casefold())
                if result_files and any(rf in claim for rf in result_files):
                    return True
        # Match commit action claims: requires explicit commit-creation language,
        # not just the word "commit" (which also appears as a noun in branch tracking claims)
        if tool.endswith("git_manage") and action in {"commit", "create_commit"}:
            commit_creation_keywords: tuple = (
                "created",
                "committed",
                "create commit",
                "commit created",
                "commit made",
                "commit successful",
                "changes committed",
                "commit hash",
                "commit sha",
                "new commit",
            )
            if any(kw in claim for kw in commit_creation_keywords):
                return True

        # NEW: Git log commit hash evidence matching
        if "commit" in claim and tool.endswith("git_manage") and action == "log":
            import re

            # Extract commit hash patterns from claim (7-40 hex chars)
            hash_pattern: str = r"\b[a-f0-9]{7,40}\b"
            claim_hashes = re.findall(hash_pattern, claim)

            if claim_hashes:
                # Parse result for commit hashes (handle JSON and text formats)
                result_hashes = set()

                if isinstance(parsed, dict) and "commits" in parsed:
                    # JSON format: {"commits": [{"hash": "..."}, ...]}
                    for commit in parsed.get("commits", []):
                        if isinstance(commit, dict) and "hash" in commit:
                            result_hashes.add(commit["hash"].casefold())
                else:
                    # Text format: extract all hex hashes from result
                    result_hashes = set(re.findall(hash_pattern, result.casefold()))

                # Check if any claim hash matches any result hash (prefix match)
                for claim_hash in claim_hashes:
                    for result_hash in result_hashes:
                        if result_hash.startswith(claim_hash) or claim_hash.startswith(
                            result_hash
                        ):
                            return True

        # NEW: Git status branch tracking evidence matching
        if tool.endswith("git_manage") and action == "status":
            # Check for branch tracking keywords in claim
            tracking_keywords: list = [
                "branch",
                "ahead",
                "behind",
                "origin",
                "tracking",
            ]
            if any(keyword in claim for keyword in tracking_keywords):
                # Apply number normalization to claim
                claim_normalized = _normalize_numbers(claim)

                # Parse numeric commit counts and direction from result
                if isinstance(parsed, dict):
                    # JSON format: {"ahead": 8, "behind": 0}
                    ahead = parsed.get("ahead", 0)
                    behind = parsed.get("behind", 0)

                    # Check if claim matches tracking info
                    import re

                    # Extract numbers from normalized claim
                    claim_numbers = re.findall(r"\d+", claim_normalized)

                    if "ahead" in claim and ahead > 0:
                        # Check if any number in claim matches ahead count (fuzzy ±1)
                        for num_str in claim_numbers:
                            num = int(num_str)
                            if abs(num - ahead) <= 1:
                                return True

                    if "behind" in claim and behind > 0:
                        # Check if any number in claim matches behind count (fuzzy ±1)
                        for num_str in claim_numbers:
                            num = int(num_str)
                            if abs(num - behind) <= 1:
                                return True
                else:
                    # Text format: parse from text like "ahead of 'origin/main' by 3 commits"
                    result_normalized = _normalize_numbers(result.casefold())

                    # Extract numbers and direction from text (count must match, no fuzzy synonym)
                    import re

                    ahead_match = re.search(r"ahead.*?by\s+(\d+)", result_normalized)
                    behind_match = re.search(r"behind.*?by\s+(\d+)", result_normalized)

                    claim_numbers = re.findall(r"\d+", claim_normalized)

                    if ahead_match and "ahead" in claim:
                        ahead_count = int(ahead_match.group(1))
                        for num_str in claim_numbers:
                            num = int(num_str)
                            if abs(num - ahead_count) <= 1:
                                return True

                    if behind_match and "behind" in claim:
                        behind_count = int(behind_match.group(1))
                        for num_str in claim_numbers:
                            num = int(num_str)
                            if abs(num - behind_count) <= 1:
                                return True

        if any(word in claim for word in ("test", "pytest", "passed", "pass")) and any(
            part in tool for part in ("run_tests", "test", "pytest")
        ):
            rendered = result.casefold()
            # Reject claims that explicitly say "failed" when result shows success
            if "failed" in claim and not any(
                neg in claim for neg in ("0 failed", "no failed", "none failed")
            ):
                continue
            if not _is_tool_result_failure({"content": result}) and any(
                word in rendered
                for word in ("passed", "pass", "success", "0 failed", "\nok", "\r\nok")
            ):
                # If claim contains a specific number, verify it matches result count
                import re

                claim_normalized_test = _normalize_numbers(claim)
                claim_numbers = re.findall(r"\d+", claim_normalized_test)
                if claim_numbers:
                    result_normalized_test = _normalize_numbers(rendered)
                    result_numbers = re.findall(r"\d+", result_normalized_test)
                    # Check if any claim number matches any result number (exact match for counts)
                    if not any(cn in result_numbers for cn in claim_numbers):
                        # No count match - claim specifies a count not found in results
                        continue
                return True

        # General test-result semantic matching (any tool, test keywords + count match)
        # Handles word-number forms like "twenty-four tests passing" vs "✓ 24 passed"
        if any(
            word in claim for word in ("test", "passed", "passing", "pass")
        ) and not (
            "failed" in claim
            and not any(
                neg in claim for neg in ("0 failed", "no failed", "none failed")
            )
        ):
            rendered_gen = result.casefold()
            if not _is_tool_result_failure({"content": result}) and any(
                word in rendered_gen
                for word in ("passed", "pass", "success", "0 failed", "\nok", "\r\nok")
            ):
                import re

                claim_normalized_gen = _normalize_numbers(claim)
                claim_numbers_gen = re.findall(r"\d+", claim_normalized_gen)
                if claim_numbers_gen:
                    result_normalized_gen = _normalize_numbers(rendered_gen)
                    result_numbers_gen = re.findall(r"\d+", result_normalized_gen)
                    if any(cn in result_numbers_gen for cn in claim_numbers_gen):
                        return True
                # No number in claim - generic test pass/fail match
                elif any(
                    word in claim
                    for word in ("tests passed", "tests passing", "all tests")
                ):
                    return True
        # Explicit result text can support a factual verification statement.
        if len(claim) >= 8 and claim in result.casefold():
            return True

        # Apply number normalization for broader matching
        claim_normalized = _normalize_numbers(claim)
        result_normalized = _normalize_numbers(result.casefold())
        if len(claim_normalized) >= 8 and claim_normalized in result_normalized:
            return True

        # Semantic number+keyword matching for text results (e.g. "Eight files changed" ~ "Modified 8 files")
        # Check: same count AND at least one shared keyword between claim and result
        # Note: always check this path (not just when normalization changed something)
        # so that digit-form and word-form produce identical results.
        if True:
            import re

            claim_nums = re.findall(r"\d+", claim_normalized)
            result_nums = re.findall(r"\d+", result_normalized)
            if claim_nums and any(cn in result_nums for cn in claim_nums):
                # Check shared keyword context
                shared_keywords: tuple = (
                    "file",
                    "change",
                    "modified",
                    "commit",
                    "test",
                    "pass",
                    "ahead",
                    "behind",
                    "branch",
                )
                claim_has_kw = any(kw in claim_normalized for kw in shared_keywords)
                result_has_kw = any(kw in result_normalized for kw in shared_keywords)
                if claim_has_kw and result_has_kw:
                    # Direction guard for branch tracking:
                    # Reject if claim says "ahead" but JSON result shows only behind (ahead=0, behind>0)
                    if "ahead" in claim_normalized and not "behind" in claim_normalized:
                        if isinstance(parsed, dict):
                            json_ahead = parsed.get("ahead", None)
                            json_behind = parsed.get("behind", None)
                            if (
                                json_ahead is not None
                                and json_behind is not None
                                and json_ahead == 0
                                and json_behind > 0
                            ):
                                continue  # Claim says ahead but branch is only behind
                    # Direction guard: reject if claim says "behind" but JSON shows only ahead
                    if "behind" in claim_normalized and not "ahead" in claim_normalized:
                        if isinstance(parsed, dict):
                            json_ahead = parsed.get("ahead", None)
                            json_behind = parsed.get("behind", None)
                            if (
                                json_ahead is not None
                                and json_behind is not None
                                and json_behind == 0
                                and json_ahead > 0
                            ):
                                continue  # Claim says behind but branch is only ahead
                    return True

        # For JSON results, check if numeric claims match counts in structured data
        if isinstance(parsed, dict):
            import re

            # Extract numbers from normalized claim
            claim_numbers = re.findall(r"\d+", claim_normalized)
            if claim_numbers and (
                "file" in claim or "change" in claim or "modified" in claim
            ):
                # Check if any number in claim matches array lengths or numeric values in JSON
                for key, value in parsed.items():
                    if isinstance(value, list) and len(value) > 0:
                        list_len = str(len(value))
                        if list_len in claim_numbers:
                            return True
                    if isinstance(value, int) and value > 0:
                        if str(value) in claim_numbers:
                            return True

    return False

_APPROVAL_QUESTION_WORDS = ("approv", "implement", "proceed", "continue")
_APPROVAL_ANSWERS = frozenset(
    {
        "yes",
        "yes, proceed",
        "approved",
        "approve",
        "i approve",
        "proceed",
        "implement it",
        "yes, implement it",
        "go ahead",
    }
)

def _plan_approval_pending(messages: list[dict[str, Any]]) -> bool:
    """Return True when the newest substantive message is an affirmative answer
    to an approval-style ask_question in Plan mode.

    Only the final tool result is considered, so an old approval answer cannot
    trigger a switch again after a later user turn. Trailing internal/steering
    system messages are ignored.
    """
    final_index: int | None = None
    for index in range(len(messages) - 1, -1, -1):
        item = messages[index]
        if not isinstance(item, dict):
            return False
        if item.get("role") == "system":
            continue
        final_index = index
        break
    if final_index is None:
        return False
    final = messages[final_index]
    if not isinstance(final, dict) or final.get("role") != "tool":
        return False
    answer = str(final.get("content") or "").strip().casefold()
    if answer not in _APPROVAL_ANSWERS:
        return False
    call_id = str(final.get("tool_call_id") or "")
    for message in reversed(messages[:final_index]):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for question_call in message.get("tool_calls") or []:
            if not isinstance(question_call, dict):
                continue
            question_name, question_args, _ = _extract_tool_call_info(question_call)
            if question_name != QUESTION_TOOL_NAME:
                continue
            if str(question_call.get("id") or "") != call_id:
                continue
            question_text = question_args.get("question", "")
            question_text = question_text.casefold() if isinstance(question_text, str) else ""
            return any(word in question_text for word in _APPROVAL_QUESTION_WORDS)
    return False

def _extract_tool_call_info(
    call: dict[str, Any],
) -> tuple[str, dict[str, Any], str | None]:
    """Extract (effective_tool_name, effective_args, proxy_name) from a tool call."""
    function = call.get("function") or {}
    raw_name = function.get("name") or ""
    raw_args = function.get("arguments") or {}
    if isinstance(raw_args, str):
        try:
            parsed_args = json.loads(raw_args)
            args = parsed_args if isinstance(parsed_args, dict) else {}
        except (TypeError, ValueError):
            args: dict = {}
    elif isinstance(raw_args, dict):
        args = dict(raw_args)
    else:
        args: dict = {}

    tool_name = str(raw_name).strip()
    if tool_name.startswith("mcp_nexus_native_"):
        tool_name = tool_name[len("mcp_nexus_native_") :]
    if tool_name.startswith("["):
        try:
            legacy_names = json.loads(tool_name)
            if isinstance(legacy_names, list) and len(legacy_names) == 2:
                tool_name = str(legacy_names[1])
            elif isinstance(legacy_names, list) and legacy_names:
                tool_name = str(legacy_names[0])
        except (TypeError, ValueError):
            pass

    canonical_name = _normalize_tool_name(tool_name)
    proxy_name: None = None
    if canonical_name == "invoke_tool":
        proxy_name: str = "invoke_tool"
        nested_name = args.get("tool_name")
        if isinstance(nested_name, str) and nested_name.strip():
            tool_name = nested_name.strip()
            nested_args = args.get("arguments")
            if isinstance(nested_args, str):
                try:
                    parsed_nested = json.loads(nested_args)
                    args = parsed_nested if isinstance(parsed_nested, dict) else {}
                except (TypeError, ValueError):
                    args: dict = {}
            elif isinstance(nested_args, dict):
                args = dict(nested_args)
            else:
                args: dict = {}

    return tool_name, args, proxy_name

def _latest_tool_is_question(messages: list[dict[str, Any]]) -> bool:
    """Return True if the most recent completed tool call was ask_question."""
    last_tool = next(
        (m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "tool"),
        None,
    )
    if last_tool is None:
        return False
    call_id = str(last_tool.get("tool_call_id") or "")
    for m in reversed(messages):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        for call in m.get("tool_calls") or []:
            if isinstance(call, dict) and str(call.get("id") or "") == call_id:
                name, _args, _proxy = _extract_tool_call_info(call)
                return name == QUESTION_TOOL_NAME
    return False


def _has_prior_completed_turn(messages: list[dict[str, Any]]) -> bool:
    """Return True if any completed assistant text turn precedes the latest user message."""
    latest_user_idx = next(
        (i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], dict) and messages[i].get("role") == "user"),
        None,
    )
    if latest_user_idx is None:
        return False
    return any(
        m.get("role") == "assistant"
        and not m.get("tool_calls")
        and not m.get("function_call")
        for m in messages[:latest_user_idx]
        if isinstance(m, dict)
    )


_TRUNCATED_FAILURE_RE = re.compile(
    r'"(?:error_code|error)"\s*:\s*"[^"]+|"status"\s*:\s*"(?:error|failed|blocked|timeout)"'
)
_TRUNCATED_ERROR_CODE_RE = re.compile(r'"error_code"\s*:\s*"([^"]+)"')


def _is_tool_result_failure(message: dict[str, Any]) -> bool:
    """Determine whether a tool result message represents a failed invocation."""
    content = message.get("content")
    outcome: dict[str, Any] | None = None
    if isinstance(content, dict):
        outcome = content
    elif isinstance(content, str):
        try:
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                outcome = parsed
        except (TypeError, ValueError):
            stripped = content.strip()
            lower = stripped.lower()
            if lower.startswith(
                (
                    "error:",
                    "error ",
                    "traceback (most recent call last):",
                    "failed:",
                    "exception:",
                )
            ):
                return True
            if "timeouterror" in lower or "timed out" in lower:
                return True
            # Truncated JSON (ingestion limits) still carries the failure signal.
            if stripped.startswith("{") and _TRUNCATED_FAILURE_RE.search(stripped[:4000]):
                return True

    if isinstance(outcome, dict):
        if outcome.get("isError") is True or outcome.get("is_error") is True:
            return True
        if outcome.get("error_code"):
            return True
        if bool(outcome.get("error")):
            return True
        status = str(outcome.get("status", "")).lower()
        if status in {"error", "failed", "timeout", "timed_out", "blocked"}:
            return True
        exit_code = outcome.get("exit_code")
        if exit_code is not None and exit_code != 0:
            return True
        returncode = outcome.get("returncode")
        if returncode is not None and returncode != 0:
            return True
        if outcome.get("success") is False or outcome.get("ok") is False:
            return True
        if outcome.get("timed_out") is True:
            return True
        errors = outcome.get("errors")
        if isinstance(errors, list) and len(errors) > 0:
            return True
        mcp_content = outcome.get("content")
        if isinstance(mcp_content, list):
            for block in mcp_content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = str(block.get("text", "")).strip()
                    text_lower = text.lower()
                    if text_lower.startswith(("error:", "failed:", "traceback")):
                        return True
                    # Deep-parse JSON text blocks for structured failure signals.
                    # MCP servers like git_manage wrap their error responses in an
                    # envelope with isError=false while the actual exit_code/status
                    # lives in the inner JSON.
                    try:
                        parsed_block = json.loads(text)
                        if isinstance(parsed_block, dict):
                            if (
                                parsed_block.get("isError") is True
                                or parsed_block.get("is_error") is True
                                or bool(parsed_block.get("error"))
                                or bool(parsed_block.get("error_code"))
                                or str(parsed_block.get("status", "")).lower()
                                in {"error", "failed", "timeout", "timed_out", "blocked"}
                                or (
                                    isinstance(parsed_block.get("exit_code"), int)
                                    and parsed_block["exit_code"] != 0
                                )
                                or parsed_block.get("success") is False
                            ):
                                return True
                    except (TypeError, ValueError):
                        pass

    return False

def _canonical_arguments(arguments: dict[str, Any]) -> str:
    """Serialize arguments deterministically for failed-call retry checks."""
    return json.dumps(
        arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def _retry_key_arguments(tool_name: str, arguments: dict[str, Any]) -> str:
    """Canonical arguments used for failed-call fingerprints.

    A git commit that was rejected is the same operation regardless of how the
    commit message is reworded, so ``message`` is excluded from its fingerprint.
    """
    if (
        _normalize_tool_name(tool_name).casefold() in {"git_manage", "git_management"}
        and str(arguments.get("action", "")).casefold() == "commit"
    ):
        arguments = {k: v for k, v in arguments.items() if k != "message"}
    return _canonical_arguments(arguments)


_STATE_CHANGING_GIT_ACTIONS = frozenset(
    {
        "add", "unstage", "commit", "checkout", "branch", "stash", "pull",
        "merge", "rebase", "reset", "revert", "cherry_pick", "cherry-pick", "amend",
    }
)
_STATE_CHANGING_TOOLS = frozenset(
    {"apply_edits", "create_file", "write_file", "edit_file", "terminal_exec", "run_command"}
)
_STRICT_RETRY_ERROR_CODES = frozenset(
    {"invalid_argument", "invalid_arguments", "target_validation_error", "unknown_tool", "tool_not_found", "unknown_target"}
)


def _is_state_changing_tool(tool_name: str, arguments: dict[str, Any]) -> bool:
    """Return whether a successful call can change workspace or index state."""
    normalized = _normalize_tool_name(tool_name).casefold()
    if normalized in _STATE_CHANGING_TOOLS:
        return True
    if normalized in {"git_manage", "git_management"}:
        return str(arguments.get("action", "")).casefold() in _STATE_CHANGING_GIT_ACTIONS
    return False


_GIT_TOOL_NAMES = frozenset({"git_manage", "git_management"})
_CACHEABLE_READ_TOOLS = frozenset({"read_files", "search_text", "find_files"})
_CACHEABLE_GIT_READ_ACTIONS = frozenset({"diff", "status"})


def _is_diff_review_call(tool_name: str, arguments: dict[str, Any]) -> bool:
    """A git diff records review state in the ReviewLedger, which gates commits."""
    return (
        _normalize_tool_name(tool_name).casefold() in _GIT_TOOL_NAMES
        and str(arguments.get("action", "")).casefold() == "diff"
    )


def _advance_state_epoch(
    epoch: int,
    reviewed: set[tuple[str, int]],
    tool_name: str,
    arguments: dict[str, Any],
) -> int:
    """Epoch after a successful call.

    Advances on workspace mutations and on the first successful diff of a given
    argument set at the current epoch (it changes the ReviewLedger, so a commit
    that failed with "run diff first" must be retryable). A repeated identical
    diff changes nothing and does not advance the epoch. Derived purely from
    call history so live bookkeeping and replay agree.
    """
    if _is_state_changing_tool(tool_name, arguments):
        return epoch + 1
    if _is_diff_review_call(tool_name, arguments):
        if (_canonical_arguments(arguments), epoch) not in reviewed:
            epoch += 1
            reviewed.add((_canonical_arguments(arguments), epoch))
    return epoch


def _read_cache_key(
    tool_name: str, arguments: Any, epoch: int
) -> tuple[str, str, int] | None:
    """Cache key for an idempotent read-only call, or None when not cacheable."""
    if not isinstance(arguments, dict):
        return None
    normalized = _normalize_tool_name(tool_name).casefold()
    if normalized in _CACHEABLE_READ_TOOLS or (
        normalized in _GIT_TOOL_NAMES
        and str(arguments.get("action", "")).casefold() in _CACHEABLE_GIT_READ_ACTIONS
    ):
        return (normalized, _canonical_arguments(arguments), epoch)
    return None


def _cached_read_receipt(tool_name: str, first_call_id: str) -> dict[str, Any]:
    """Compact receipt returned instead of re-running an identical read."""
    return {
        "status": "cached",
        "note": (
            f"Identical {tool_name} call already succeeded at this state"
            f" (call {first_call_id}); nothing has changed since, so its result"
            " above is still current. Do not repeat it; act on that result."
        ),
    }


def _failure_is_strict(result: Any) -> bool:
    """Return whether a failure remains invalid after workspace state changes."""
    if not isinstance(result, dict):
        return False
    code = str(result.get("error_code", "")).casefold()
    if code in _STRICT_RETRY_ERROR_CODES:
        return True
    error = str(result.get("error", "")).casefold()
    return "unknown tool" in error or "invalid argument" in error


def _result_payload(message: dict[str, Any]) -> Any:
    """Decode a tool message payload for retry-state bookkeeping."""
    content = message.get("content")
    if isinstance(content, str):
        try:
            return json.loads(content)
        except (TypeError, ValueError):
            stripped = content.strip()
            if stripped.startswith("{"):
                # Truncated JSON: recover the error code so strictness still applies.
                match = _TRUNCATED_ERROR_CODE_RE.search(stripped[:4000])
                if match:
                    return {"error_code": match.group(1)}
            return content
    return content


def _history_retry_state(
    messages: list[dict[str, Any]],
) -> tuple[dict[tuple[Any, ...], int], int]:
    """Replay failures and advance an epoch after successful state changes."""
    failed, epoch, _reviewed, _codes = _replay_retry_state(messages)
    return failed, epoch


def _replay_retry_state(
    messages: list[dict[str, Any]],
) -> tuple[
    dict[tuple[Any, ...], int], int, set[tuple[str, int]], dict[tuple[Any, ...], str]
]:
    """Replay failures, the state epoch, reviewed diffs and active failure codes."""
    reviewed: set[tuple[str, int]] = set()
    codes: dict[tuple[Any, ...], str] = {}
    results = {
        str(message.get("tool_call_id")): message
        for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id")
    }
    failed: dict[tuple[Any, ...], int] = {}
    epoch = 0
    for message in messages:
        if message.get("role") != "assistant":
            continue
        if not message.get("tool_calls"):
            # A normal assistant turn closes the task; don't carry its
            # operational failures into a later user objective.
            failed.clear()
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict) or not call.get("id"):
                continue
            name, arguments, proxy = _extract_tool_call_info(call)
            result_message = results.get(str(call["id"]))
            if not name or not isinstance(arguments, dict) or result_message is None:
                continue
            result = _result_payload(result_message)
            failed_result = _is_tool_result_failure(result_message)
            if isinstance(result, dict) and (
                result.get("error_code") == "schema_feedback_required"
                or result.get("failure_stage") == "wrapper_validation"
                or result.get("error_code")
                in {"invalid_invoke_tool_envelope", "capability_category_not_a_tool"}
            ):
                continue
            base = (name, _retry_key_arguments(name, arguments))
            key: tuple[Any, ...] = base if _failure_is_strict(result) else (*base, epoch)
            if failed_result:
                increment = 2 if _failure_is_strict(result) else 1
                failed[key] = min(2, failed.get(key, 0) + increment)
                codes[key] = (
                    str(result.get("error_code") or result.get("status") or "").casefold()
                    if isinstance(result, dict)
                    else ""
                )
                if proxy == "invoke_tool" and isinstance(result, dict):
                    code = str(result.get("error_code", "")).casefold()
                    if code in {"unknown_tool", "tool_not_found", "unknown_target"}:
                        failed[(name, "*")] = 2
            else:
                for prior in list(failed):
                    if prior[:2] == base:
                        failed.pop(prior, None)
                        codes.pop(prior, None)
                # The epoch advances only on successful state-changing calls and
                # new diff reviews so live bookkeeping and history replay always
                # agree (other read-only results never reopen a failed call).
                epoch = _advance_state_epoch(epoch, reviewed, name, arguments)
    for key in [k for k in codes if k not in failed]:
        codes.pop(key)  # failed.clear() on a plain assistant turn
    return failed, epoch, reviewed, codes


def _active_failed_tool_operations(
    messages: list[dict[str, Any]],
) -> set[tuple[Any, ...]]:
    """Return failed operations without a later matching success."""
    failures, _epoch = _history_retry_state(messages)
    return set(failures)


_DETERMINISTIC_ERROR_CODES = frozenset(
    {
        "validation_failed", "validation_error", "validation_gate_error",
        "staging_blocked", "duplicate_failed_call", "commit_message_required",
        "unreviewed_staged_files", "unreviewed_truncated_files",
        "schema_feedback_required", "blocked",
    }
) | _STRICT_RETRY_ERROR_CODES


def _has_diagnosable_active_failure(messages: list[dict[str, Any]]) -> bool:
    """Active failure that is not a deterministic validation/policy rejection."""
    failed, _epoch, _reviewed, codes = _replay_retry_state(messages)
    return any(
        codes.get(key, "") not in _DETERMINISTIC_ERROR_CODES for key in failed
    )


def _is_duplicate_failed_call(
    messages: list[dict[str, Any]],
    tool_name: str,
    arguments: dict[str, Any],
    epoch: int,
) -> bool:
    """Whether an identical call already failed and nothing changed since."""
    base = (tool_name, _retry_key_arguments(tool_name, arguments))
    active = _active_failed_tool_operations(messages)
    return base in active or (*base, epoch) in active


_DUPLICATE_REJECT_LIMIT = 2


def _blocked_by_retry_guard(
    messages: list[dict[str, Any]],
    tool_name: str,
    selected_entry: dict[str, Any] | None,
    selected_index: int,
) -> dict[str, Any]:
    """Terminal result once the model keeps repeating a rejected identical call."""
    reason = (
        f"Stopped: {tool_name} was rejected as duplicate_failed_call "
        f"{_DUPLICATE_REJECT_LIMIT} times in a row with identical arguments and no "
        "state change between attempts. Change the arguments or fix the cause "
        "reported by the earlier failure, then retry."
    )
    return {
        "status": "blocked",
        "history": messages,
        "output": reason,
        "error": "duplicate_failed_call_loop",
        "selected_model": selected_entry.get("id") if selected_entry else None,
        "selected_model_fallback": bool(selected_index),
    }


def _duplicate_failed_call_result(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Actionable circuit-breaker payload returned instead of re-executing."""
    action = arguments.get("action") if isinstance(arguments, dict) else None
    label = f"{tool_name}(action={action!r})" if action else tool_name
    return {
        "error_code": "duplicate_failed_call",
        "error": (
            f"{label} already failed with identical arguments and nothing has changed "
            "since; it was not executed again."
        ),
        "hint": (
            "Read the previous failure result and change something before retrying: "
            "fix the cause it reported (for example blocked_files / suggested_actions), "
            "change the arguments, or perform a state-changing step first. Do not "
            "repeat the identical call."
        ),
    }

def _failed_nested_call_keys(
    messages: list[dict[str, Any]],
) -> dict[tuple[Any, ...], int]:
    """Recover failures from invoke_tool dispatches by workspace epoch."""
    failures, _epoch = _history_retry_state(messages)
    proxy_bases: set[tuple[str, str]] = set()
    proxy_names: set[str] = set()
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            name, arguments, proxy = _extract_tool_call_info(call)
            if proxy == "invoke_tool" and isinstance(arguments, dict):
                proxy_bases.add((name, _retry_key_arguments(name, arguments)))
                proxy_names.add(name)
    return {
        key: count
        for key, count in failures.items()
        if len(key) >= 2
        and (
            (key[0], key[1]) in proxy_bases
            or (key[1] == "*" and key[0] in proxy_names)
        )
    }

_POLICY_REJECTION_CODES = frozenset(
    {"validation_failed", "staging_blocked", "duplicate_failed_call"}
)


def _schema_in_request(name: str, request_tools: Any) -> bool:
    """True when ``name`` is already a callable tool schema in the current request."""
    bare = str(name or "").removeprefix("mcp_nexus_native_")
    for tool in request_tools or []:
        tool_name = str(((tool or {}).get("function") or {}).get("name") or "")
        if tool_name.removeprefix("mcp_nexus_native_") == bare:
            return True
    return False


def _is_target_validation_error(result: Any) -> bool:
    """Recognize target-tool schema errors while leaving operational failures alone."""
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except (TypeError, ValueError):
            result: dict = {"error": result}
    if not isinstance(result, dict):
        return False
    code = str(result.get("error_code", result.get("code", ""))).casefold()
    if code in _POLICY_REJECTION_CODES or "parameter_schema" in result:
        # Expected policy rejections are not schema errors, and an error that
        # already carries the parameter schema needs no second copy.
        return False
    if any(
        token in code
        for token in (
            "validation",
            "schema",
            "invalid_argument",
            "invalid_params",
            "input_error",
        )
    ):
        return True
    message = " ".join(
        str(result.get(key, "")) for key in ("error", "message", "detail")
    ).casefold()
    return any(
        token in message
        for token in (
            "validation error",
            "validation failed",
            "schema validation",
            "invalid arguments",
            "argument validation",
            "required field",
            "missing required",
            "additional properties",
            "unknown field",
            "unexpected field",
            "expected an object",
            "must be of type",
        )
    )

def _prune_superseded_tool_attempts(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop a failed attempt only when its exact operation later succeeds.

    A tool name alone is not enough to identify a retry.  In particular,
    ``git_manage(add)`` and ``git_manage(commit)`` are separate safety-relevant
    operations, so a successful commit must not erase an earlier staging error.
    """
    result_by_id: dict[str, dict[str, Any]] = {}
    for message in messages:
        if message.get("role") == "tool" and message.get("tool_call_id"):
            result_by_id[str(message["tool_call_id"])] = message

    attempts: list[tuple[str, tuple[str, str], bool, int]] = []
    for batch_index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict) or not call.get("id"):
                continue
            call_id = str(call["id"])
            result = result_by_id.get(call_id)
            if result is None:
                continue
            tool_name, args, _proxy_name = _extract_tool_call_info(call)
            if not tool_name:
                continue
            failed = _is_tool_result_failure(result)
            attempts.append(
                (call_id, (tool_name, _canonical_arguments(args)), failed, batch_index)
            )

    remove_ids: set[str] = set()
    for index, older in enumerate(attempts):
        older_id, older_key, older_failed, older_batch = older
        if not older_failed:
            continue
        for newer in attempts[index + 1 :]:
            _newer_id, newer_key, newer_failed, newer_batch = newer
            if (
                newer_batch != older_batch
                and not newer_failed
                and newer_key == older_key
            ):
                remove_ids.add(older_id)
                break

    if not remove_ids:
        return messages
    pruned: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            kept_calls: list = [
                call
                for call in message["tool_calls"]
                if str(call.get("id", "")) not in remove_ids
            ]
            if not kept_calls:
                # Narration belongs to the tool attempt. Keeping it after all
                # calls are removed would leave an orphaned assistant turn.
                continue
            elif len(kept_calls) != len(message["tool_calls"]):
                message: dict = {**message, "tool_calls": kept_calls}
        if (
            message.get("role") == "tool"
            and str(message.get("tool_call_id", "")) in remove_ids
        ):
            continue
        pruned.append(message)
    return pruned

def _prune_duplicate_tool_calls(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop older tool calls when the same tool is called with identical parameters."""
    result_by_id: dict[str, dict[str, Any]] = {}
    for message in messages:
        if message.get("role") == "tool" and message.get("tool_call_id"):
            result_by_id[str(message["tool_call_id"])] = message

    completed: list[tuple[str, str, str, int]] = []
    for batch_index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict) or not call.get("id"):
                continue
            call_id = str(call["id"])
            if call_id not in result_by_id:
                continue
            tool_name, args, _proxy = _extract_tool_call_info(call)
            if not tool_name:
                continue
            args_key = json.dumps(args, sort_keys=True, ensure_ascii=False)
            completed.append((call_id, tool_name, args_key, batch_index))

    latest_batch: dict[tuple[str, str], int] = {}
    for call_id, name, args_key, batch_index in reversed(completed):
        key: tuple = (name, args_key)
        if key not in latest_batch:
            latest_batch[key] = batch_index

    remove_ids: set[str] = {
        call_id
        for call_id, name, args_key, batch_index in completed
        if latest_batch.get((name, args_key)) != batch_index
        and not _is_tool_result_failure(result_by_id.get(call_id, {}))
    }

    if not remove_ids:
        return messages

    pruned: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            kept_calls: list = [
                call
                for call in message["tool_calls"]
                if str(call.get("id", "")) not in remove_ids
            ]
            if not kept_calls:
                # Drop the whole tool-call message, including any narration.
                continue
            elif len(kept_calls) != len(message["tool_calls"]):
                message: dict = {**message, "tool_calls": kept_calls}
        if (
            message.get("role") == "tool"
            and str(message.get("tool_call_id", "")) in remove_ids
        ):
            continue
        pruned.append(message)
    return pruned

def _strip_internal_meta_tool_turns(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Remove update_task_context call/result pairs before a provider request.

    The canonical task state is injected as a system-prompt message. Keep the
    latest paired patch as immediate evidence and prune older, superseded
    patches so they do not duplicate canonical state indefinitely.
    """
    context_call_ids: list[str] = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            tool_name, _args, _proxy = _extract_tool_call_info(call)
            call_id = str(call.get("id") or "")
            if tool_name == TASK_CONTEXT_TOOL_NAME and call_id:
                context_call_ids.append(call_id)
    context_result_ids = {
        str(message.get("tool_call_id") or "")
        for message in messages
        if message.get("role") == "tool"
    }
    keep_call_id = next(
        (call_id for call_id in reversed(context_call_ids) if call_id in context_result_ids),
        None,
    )
    hidden_call_ids: set[str] = {
        call_id for call_id in context_call_ids if call_id != keep_call_id
    }
    stripped: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            kept_calls: list[dict[str, Any]] = []
            for call in message["tool_calls"]:
                if not isinstance(call, dict):
                    continue
                tool_name, _args, _proxy = _extract_tool_call_info(call)
                if tool_name == TASK_CONTEXT_TOOL_NAME:
                    call_id = str(call.get("id") or "")
                    if call_id == keep_call_id:
                        kept_calls.append(call)
                else:
                    kept_calls.append(call)
            if kept_calls:
                updated: dict = {**message, "tool_calls": kept_calls}
                stripped.append(updated)
            # else: all tool calls in this turn were update_task_context and
            # have been stripped.  Whether or not the message had text content
            # we must drop the entire turn — keeping narration without its
            # originating tool call/result pair creates malformed history that
            # violates the assistant→tool pairing contract and confuses the
            # model on subsequent requests.
        elif (
            message.get("role") == "tool"
            and str(message.get("tool_call_id") or "") in hidden_call_ids
        ):
            # Drop the matching tool result.
            pass
        else:
            stripped.append(message)
    return stripped

def _consecutive_tool_failures(
    messages: list[dict[str, Any]],
    name: str,
    action: str | None = None,
) -> int:
    """Count trailing failed results for a tool name in conversation history.

    When action is supplied, only results for that specific action on
    multiplexed tools (like git_manage) contribute to the count.
    A different action's result neither increments nor resets the counter.
    """
    calls: dict[str, tuple[str, str | None]] = {}
    count: int = 0
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                if isinstance(call, dict) and call.get("id"):
                    tool_name, _args, _proxy = _extract_tool_call_info(call)
                    _action = (
                        str(_args.get("action", "")) if isinstance(_args, dict) else None
                    ) or None
                    calls[str(call["id"])] = (tool_name or "tool", _action)
        elif message.get("role") == "tool":
            call_id = str(message.get("tool_call_id") or "")
            _stored = calls.get(call_id)
            if _stored is None:
                continue
            _stored_name, _stored_action = _stored
            if _stored_name != name:
                continue
            if action is not None and _stored_action != action:
                continue
            count = count + 1 if _is_tool_result_failure(message) else 0
    return count

def _extract_paths_from_staged_diff_summary(result: Any) -> list[str]:
    """Extract file paths from a git_manage commit result's staged_diff_summary.

    Handles both string items and dict items (supporting ``file``, ``path``,
    ``new_path``, and ``old_path`` keys) so callers never receive empty lists
    due to result schema variations.
    """
    if not isinstance(result, dict):
        return []
    summary = result.get("staged_diff_summary")
    if not isinstance(summary, dict):
        return []
    files = summary.get("files")
    if not isinstance(files, list):
        return []
    out: list[str] = []
    for item in files:
        if isinstance(item, str) and item:
            out.append(item)
        elif isinstance(item, dict):
            for key in ("file", "path", "new_path", "old_path"):
                value = item.get(key)
                if isinstance(value, str) and value:
                    out.append(value)
                    break
    return out

_COMPACTED_DIFF_FILES_CAP = 20


def _compact_committed_diff_history(
    messages: list[dict[str, Any]], commit_call_id: str
) -> None:
    """Replace pre-commit git_manage diff results with compact audit receipts.

    Once a commit succeeds, the full diff bodies that justified it no longer
    need to sit in the conversation history — the commit result already proves
    what landed. This walks the messages that appear STRICTLY BEFORE the
    assistant message carrying ``commit_call_id`` and replaces each git_manage
    ``action="diff"`` tool RESULT (a JSON string) with a small receipt:

        {"compacted": true, "receipt": "[Reviewed diff committed in <sha7>:
         N files, +A/-D]", "files": [...]}

    Never touched: the commit call/result itself, diffs in the same assistant
    batch as the commit, diffs at/after the commit call, and non-diff results.
    The tool-call assistant messages are only read, never mutated.
    """
    if not isinstance(messages, list) or not commit_call_id:
        return
    # Map every tool_call_id -> (tool_name, action) and locate the commit call.
    call_actions: dict[str, tuple[str, str]] = {}
    commit_msg_index: int | None = None
    commit_batch_ids: set[str] = set()
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        calls = message.get("tool_calls") or []
        for call in calls:
            if not isinstance(call, dict) or not call.get("id"):
                continue
            call_id = str(call["id"])
            name, args, _proxy = _extract_tool_call_info(call)
            action = str(
                (args or {}).get("action") or (args or {}).get("operation") or ""
            ).casefold()
            call_actions[call_id] = (str(name or "").casefold(), action)
            if call_id == str(commit_call_id):
                commit_msg_index = index
                commit_batch_ids = {
                    str(item.get("id"))
                    for item in calls
                    if isinstance(item, dict) and item.get("id")
                }
    if commit_msg_index is None:
        return
    commit_msg = next(
        (
            item
            for item in messages
            if item.get("role") == "tool"
            and str(item.get("tool_call_id") or "") == str(commit_call_id)
        ),
        None,
    )
    commit_result = _result_payload(commit_msg) if commit_msg else None
    if not isinstance(commit_result, dict):
        return
    if commit_result.get("exit_code") != 0:
        return
    # An "already clean" commit created nothing — the diff receipt would lie.
    if str(commit_result.get("outcome") or "").casefold() == "already_clean":
        return
    head = commit_result.get("head") if isinstance(commit_result.get("head"), dict) else {}
    sha = str(
        head.get("hash")
        or commit_result.get("sha")
        or commit_result.get("commit")
        or commit_result.get("commit_sha")
        or ""
    ).strip()
    if not sha:
        return
    commit_stat = (
        commit_result.get("commit_stat")
        if isinstance(commit_result.get("commit_stat"), dict)
        else {}
    )
    verification = (
        commit_result.get("verification")
        if isinstance(commit_result.get("verification"), dict)
        else {}
    )
    additions = (
        commit_stat.get("additions")
        if isinstance(commit_stat.get("additions"), int)
        else None
    )
    deletions = (
        commit_stat.get("deletions")
        if isinstance(commit_stat.get("deletions"), int)
        else None
    )
    file_count: int | None = None
    for source in (commit_stat, verification):
        for key in ("files", "committed_files_count"):
            if key in source:
                try:
                    file_count = int(source[key])
                except (TypeError, ValueError):
                    pass
                break
        if file_count is not None:
            break

    for index, message in enumerate(messages):
        if index >= commit_msg_index:
            break
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        tool_call_id = str(message.get("tool_call_id") or "")
        if not tool_call_id or tool_call_id in commit_batch_ids:
            continue
        name, action = call_actions.get(tool_call_id, ("", ""))
        if not name.endswith("git_manage") or action != "diff":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        try:
            parsed = json.loads(content)
        except (TypeError, ValueError):
            continue
        if not isinstance(parsed, dict) or parsed.get("compacted") is True:
            continue
        # Audit trail: keep the reviewed paths (bounded) from this diff.
        paths = _compacted_diff_paths(parsed)
        count = file_count if file_count is not None else len(paths)
        detail = f"{count} files"
        if additions is not None and deletions is not None:
            detail += f", +{additions}/-{deletions}"
        receipt = f"[Reviewed diff committed in {sha[:7]}: {detail}]"
        message["content"] = json.dumps(
            {"compacted": True, "receipt": receipt, "files": paths},
            ensure_ascii=False,
        )


def _compacted_diff_paths(parsed: dict[str, Any]) -> list[str]:
    """Return a bounded, deduplicated path list from any git_manage diff result.

    Paged/full diffs list `files`; digest results carry no per-file list, so the
    paths needing attention come from `risky_files` and `risk`.
    """
    paths: list[str] = [str(p) for p in parsed.get("risky_files") or [] if p]
    risk = parsed.get("risk")
    if isinstance(risk, dict):
        paths.extend(str(p) for p in risk if p)
    for entry in parsed.get("files") or []:
        if isinstance(entry, dict) and entry.get("path"):
            paths.append(str(entry["path"]))
        elif isinstance(entry, str) and entry:
            paths.append(entry)
    return sorted(dict.fromkeys(paths))[:_COMPACTED_DIFF_FILES_CAP]


def _diff_result_receipt(parsed: dict[str, Any]) -> str:
    """Build a <400-char receipt replacing a superseded git_manage diff result."""
    paths = _compacted_diff_paths(parsed)
    mode = parsed.get("review_mode") or ("paged" if parsed.get("next_diff_paths") else "full")
    parts = [f"review_mode={mode}"]
    if parsed.get("review_complete") is not None:
        parts.append(f"review_complete={bool(parsed.get('review_complete'))}")
    if parsed.get("file_count") is not None:
        parts.append(f"{parsed['file_count']} files")
    elif paths:
        parts.append(f"{len(paths)} files")
    if parsed.get("risky_files"):
        parts.append(f"risky={len(parsed['risky_files'])}")
    if parsed.get("diff_cursor"):
        parts.append("cursor pending")
    receipt = f"[superseded diff: {', '.join(parts)}]"
    return receipt[:399]


def _compact_superseded_diff_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compact every git_manage diff result except the newest one.

    Superseded diff pages are pure history weight: each new page makes the
    prior one redundant (the ledger already recorded what was reviewed). This
    runs per request so a long review loop cannot grow unbounded while waiting
    for a commit — the previous behavior compacted only after a commit.
    """
    call_map: dict[str, tuple[str, str]] = {}
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict) and call.get("id"):
                name, args, _proxy = _extract_tool_call_info(call)
                action = str((args or {}).get("action") or "").casefold()
                call_map[str(call["id"])] = (str(name or "").casefold(), action)
    diff_result_ids = [
        str(m.get("tool_call_id") or "")
        for m in messages
        if isinstance(m, dict)
        and m.get("role") == "tool"
        and call_map.get(str(m.get("tool_call_id") or ""), ("", ""))[0].endswith("git_manage")
        and call_map.get(str(m.get("tool_call_id") or ""), ("", ""))[1] == "diff"
    ]
    if len(diff_result_ids) <= 1:
        return messages
    superseded = set(diff_result_ids[:-1])
    changed = False
    result: list[dict[str, Any]] = []
    for message in messages:
        if (
            isinstance(message, dict)
            and message.get("role") == "tool"
            and str(message.get("tool_call_id") or "") in superseded
            and isinstance(message.get("content"), str)
        ):
            try:
                parsed = json.loads(message["content"])
            except (TypeError, ValueError):
                parsed = None
            if isinstance(parsed, dict) and parsed.get("compacted") is not True:
                receipt = _diff_result_receipt(parsed)
                result.append(
                    {
                        **message,
                        "content": json.dumps(
                            {"compacted": True, "receipt": receipt}, ensure_ascii=False
                        ),
                    }
                )
                changed = True
                continue
        result.append(message)
    return result if changed else messages


def _maybe_auto_record_context(
    tool_name: str,
    result: dict | Any,
    active_context: dict[str, Any],
    *,
    failed: bool,
    tool_arguments: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return a context patch dict when the tool outcome warrants auto-recording.

    Patches fields that are otherwise frequently missed:
    - Persistent tool failures -> blockers
    - File write / commit successes -> files_changed
    - successful Git status/mutations -> validated structured git_state snapshot
    - missing/invalid state or failed Git actions -> preserve prior state as stale
    - on status or mutation, strip ephemeral Git facts from project_facts

    For ``git_manage`` commit calls, committed file paths are sourced directly
    from ``result["staged_diff_summary"]["files"]`` so that ``files_changed``
    is populated automatically without requiring a manual ``update_task_context``
    call.
    Returns None when no auto-patch is needed.
    """
    from .tools.task_context import (
        GIT_MUTATING_ACTIONS,
        _strip_ephemeral_git_facts,
        stale_git_state,
        validate_git_state,
    )

    if not isinstance(result, dict):
        result: dict = {"result": result}
    patch: dict[str, Any] = {}
    _args = tool_arguments or {}
    _action = str(_args.get("action") or _args.get("operation") or "").casefold()
    _is_git = tool_name.casefold() == "git_manage"
    git_snapshot = validate_git_state(result.get("git_state")) if _is_git else None
    if _is_git:
        # A Git response can include an authoritative snapshot even when the
        # requested operation failed a safety check.  Prefer that fresh state
        # over making a prior snapshot stale.
        if git_snapshot is not None:
            git_snapshot.pop("stale", None)
            patch["git_state"] = git_snapshot
        elif active_context.get("git_state") is not None:
            if failed or _action == "status" or _action in GIT_MUTATING_ACTIONS:
                patch["git_state"] = stale_git_state(active_context["git_state"])
    if failed:
        if isinstance(result, dict) and (
            result.get("error_code") == "capability_category_not_a_tool"
            or "is a capability category, not a runtime tool"
            in str(result.get("error") or "")
        ):
            return None
        error_msg = str(
            result.get("error") or result.get("message")
            or (
                str(result.get("stderr") or "").strip()
                if result.get("exit_code") not in (None, 0)
                else ""
            )
            or (f"{result.get('error_code')}: {result.get('hint', '')}" if result.get("error_code") else "")
            or ""
        )
        if error_msg:
            operation = f" {_action}" if _is_git and _action else ""
            blocker = f"{tool_name}{operation}: {error_msg[:200]}"
            existing = list(active_context.get("blockers") or [])
            if blocker not in existing:
                patch["blockers"] = existing + [blocker]
    else:
        # Auto-reconcile: when a tool/action succeeds, remove any previously
        # auto-recorded blocker for the same tool/action (format: "tool action: …").
        if _action:
            blocker_prefix = f"{tool_name} {_action}:"
            existing_blockers = list(active_context.get("blockers") or [])
            cleaned_blockers = [b for b in existing_blockers if not str(b).startswith(blocker_prefix)]
            if len(cleaned_blockers) != len(existing_blockers):
                patch["blockers"] = cleaned_blockers
        if _is_git and (_action == "status" or _action in GIT_MUTATING_ACTIONS):
            # --- Step 4: strip stale ephemeral Git facts from project_facts ---
            existing_facts = list(active_context.get("project_facts") or [])
            cleaned_facts = _strip_ephemeral_git_facts(existing_facts)
            if len(cleaned_facts) != len(existing_facts):
                patch["project_facts"] = cleaned_facts

        if _is_git and _action in GIT_MUTATING_ACTIONS:
            # Strip ephemeral Git facts after mutation too
            existing_facts = list(active_context.get("project_facts") or [])
            cleaned_facts = _strip_ephemeral_git_facts(existing_facts)
            if len(cleaned_facts) != len(existing_facts):
                patch["project_facts"] = cleaned_facts
            # For commits, also populate files_changed from staged_diff_summary
            if _action in {"commit", "create_commit"}:
                commit_paths = _extract_paths_from_staged_diff_summary(result)
                if commit_paths:
                    existing_changed = list(active_context.get("files_changed") or [])
                    new_paths: list = [
                        p for p in commit_paths if p not in existing_changed
                    ]
                    if new_paths:
                        patch["files_changed"] = existing_changed + new_paths
                commit_id = str(result.get("commit") or result.get("commit_hash") or "").strip()
                evidence = (
                    f"Created commit {commit_id}" if commit_id else "Created commit"
                )
                existing_work = list(active_context.get("completed_work") or [])
                if evidence not in existing_work:
                    patch["completed_work"] = existing_work + [evidence]

        elif any(
            kw in tool_name.casefold() for kw in ("write", "commit", "create", "move")
        ):
            # Heuristic fallback: scrape path-like strings from the result JSON.
            paths = re.findall(
                r"[^\s\"']+\.[\w]+", json.dumps(result, ensure_ascii=False)
            )
            if paths:
                existing_changed = list(active_context.get("files_changed") or [])
                new_paths: list = [p for p in paths[:5] if p not in existing_changed]
                if new_paths:
                    patch["files_changed"] = existing_changed + new_paths
    return patch or None


def _is_terminal_tool_batch(
    message: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    allow_empty_content: bool = False,
) -> bool:
    """Whether a tool turn can safely carry the user's final response.

    ``allow_empty_content`` admits a turn with no narration; the caller sets it
    only when the whole request is a simple git task, so the deterministic
    summary built from the verified result is the complete answer.

    This intentionally accepts only a single successful state-changing task
    operation.  Reads, discovery, task-context writes, and mixed batches may
    still need a model turn to interpret their results.

    Remote-mutating Git actions (push/pull/fetch) are admitted too: when the
    assistant already narrated the outcome, a failed result falls through to
    the normal model turn (the success gate below rejects non-zero exit codes),
    while a successful one can carry the deterministic summary.
    """
    content = message.get("content")
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        return False
    if not allow_empty_content and (not isinstance(content, str) or not content.strip()):
        return False
    call = calls[0]
    if not isinstance(call, dict) or not call.get("id"):
        return False
    tool_name, args, _proxy = _extract_tool_call_info(call)
    action = str(args.get("action") or args.get("operation") or "").casefold()
    normalized_name = tool_name.casefold()
    mutating = (
        (
            normalized_name.endswith("git_manage")
            and action
            in {
                "commit",
                "create_commit",
                "delete",
                "remove",
                "move",
                "push",
                "pull",
                "fetch",
            }
        )
        or any(token in normalized_name for token in ("write", "create", "delete", "remove", "move", "commit"))
    )
    if not mutating:
        return False
    result = next(
        (
            item
            for item in reversed(messages)
            if item.get("role") == "tool"
            and str(item.get("tool_call_id") or "") == str(call["id"])
        ),
        None,
    )
    return isinstance(result, dict) and not _is_tool_result_failure(result)


def _extract_commit_summary(messages: list[dict[str, Any]], call_id: str) -> str | None:
    """Extract verified commit info from a successful git_manage commit tool result.

    Returns a complete one-line summary built ONLY from the verified result:
    ``Committed <sha7> on <branch> (N files, +A/-D): <subject>``.
    Falls back to None so callers can use the pre-commit narration instead.
    """
    result_msg = next(
        (m for m in reversed(messages)
         if m.get("role") == "tool" and str(m.get("tool_call_id") or "") == call_id),
        None,
    )
    if not result_msg:
        return None
    content = result_msg.get("content") or ""
    if isinstance(content, list):
        content = " ".join(
            b.get("text", "") for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    parsed: dict | None = None
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError, ValueError):
        parsed = None
    if parsed is None:
        # Non-JSON tool text: only trust an explicit SHA-looking token.
        m = re.search(r"\b([0-9a-f]{7,40})\b", content or "")
        return f"Committed {m.group(1)[:7]}" if m else None
    if not isinstance(parsed, dict):
        return None
    # Never synthesize a "committed" summary for an unverified success.
    if parsed.get("exit_code") not in (0, None) or parsed.get("error_code"):
        return None
    if str(parsed.get("outcome") or "").casefold() == "already_clean":
        return None

    head = parsed.get("head") if isinstance(parsed.get("head"), dict) else {}
    verification = parsed.get("verification") if isinstance(parsed.get("verification"), dict) else {}
    stat = parsed.get("commit_stat") if isinstance(parsed.get("commit_stat"), dict) else {}

    sha = str(
        head.get("hash")
        or parsed.get("sha")
        or parsed.get("commit")
        or parsed.get("commit_sha")
        or ""
    ).strip() or None
    if not sha:
        m = re.search(r"\b([0-9a-f]{7,40})\b", content or "")
        if m:
            sha = m.group(1)
    if not sha:
        return None

    branch = head.get("branch") or (parsed.get("git_state") or {}).get("branch")
    subject = str(head.get("subject") or "").strip()
    file_count: int | None = None
    # Legacy flat keys first (older callers/tests), then structured sources.
    for _k in ("files_committed", "files_changed", "num_files"):
        if _k in parsed:
            try:
                file_count = int(parsed[_k])
            except (TypeError, ValueError):
                pass
            break
    for _src in (stat, verification):
        if file_count is not None:
            break
        for _k in ("files", "committed_files_count"):
            if _k in _src:
                try:
                    file_count = int(_src[_k])
                except (TypeError, ValueError):
                    pass
                break
    additions = stat.get("additions") if isinstance(stat.get("additions"), int) else None
    deletions = stat.get("deletions") if isinstance(stat.get("deletions"), int) else None
    # Fallback to the staged-diff summary attached by older git_manage versions.
    _sds = parsed.get("staged_diff_summary")
    if isinstance(_sds, dict):
        _files = _sds.get("files")
        if file_count is None and isinstance(_files, list):
            file_count = len(_files)
        elif file_count is None and isinstance(_sds.get("file_count"), int):
            file_count = _sds["file_count"]
        if additions is None and isinstance(_sds.get("additions"), int):
            additions = _sds["additions"]
        if deletions is None and isinstance(_sds.get("deletions"), int):
            deletions = _sds["deletions"]

    head_part = f"Committed {sha[:7]}"
    if branch:
        head_part += f" on {branch}"
    details: list[str] = []
    if file_count is not None:
        details.append(f"{file_count} file(s)")
    if additions is not None and deletions is not None:
        details.append(f"+{additions}/-{deletions}")
    if details:
        head_part += f" ({', '.join(details)})"
    if subject:
        head_part += f": {subject}"
    return head_part


def _extract_push_summary(messages: list[dict[str, Any]], call_id: str) -> str | None:
    """Extract a verified push summary from a git_manage push tool result.

    Returns a conservative one-line summary such as ``Pushed main to origin`` or
    ``Pushed to main: already up-to-date`` built ONLY from a verified result
    (``exit_code == 0``, no ``error_code``/``error``, not timed out).  Returns
    None otherwise so a failed push always falls back to normal model handling
    and is never misreported as success.
    """
    result_msg = next(
        (m for m in reversed(messages)
         if m.get("role") == "tool" and str(m.get("tool_call_id") or "") == call_id),
        None,
    )
    if not result_msg:
        return None
    content = result_msg.get("content") or ""
    if isinstance(content, list):
        content = " ".join(
            b.get("text", "") for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    parsed: dict | None = None
    if isinstance(content, dict):
        parsed = content
    else:
        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, TypeError, ValueError):
            parsed = None
    if not isinstance(parsed, dict):
        return None
    # Never synthesize a "pushed" summary for an unverified/failed push.
    if parsed.get("timed_out") is True:
        return None
    if parsed.get("error_code") or parsed.get("error"):
        return None
    if parsed.get("exit_code") != 0:
        return None

    stdout = str(parsed.get("stdout") or "")
    stderr = str(parsed.get("stderr") or "")
    git_state = parsed.get("git_state") if isinstance(parsed.get("git_state"), dict) else {}
    branch = str(git_state.get("branch") or "").strip() or None

    # Remote from the conventional ``To <remote>:`` first line when available.
    remote: str | None = None
    m = re.search(r"(?m)^\s*To\s+(\S+)", stderr + "\n" + stdout)
    if m:
        remote = m.group(1).rstrip(":")
    # Ref from the ``<old>..<new>  <src> -> <dst>`` update line, preferring dst.
    ref = branch
    m = re.search(r"->\s+(\S+)", stdout)
    if m:
        ref = m.group(1).strip() or ref

    if "everything up-to-date" in (stdout + "\n" + stderr).casefold():
        target = ref or remote
        if target:
            return f"Pushed to {target}: already up-to-date"
        return "Pushed to remote: already up-to-date"
    if ref and remote:
        return f"Pushed {ref} to {remote}"
    if ref:
        return f"Pushed to {ref}"
    if remote:
        return f"Pushed to {remote}"
    return "Pushed to remote"


def _git_state_summary(git_state: Any) -> str:
    """Compact one-line git state summary for the dynamic task-context suffix.

    The full git_state dict is suppressed from the suffix when the trailing
    batch is a git_manage result (the tool message carried it), so this line
    is the model's reliable source of current branch/HEAD/cleanliness state.
    Returns "" for empty or non-dict git_state.
    """
    if not isinstance(git_state, dict) or not git_state:
        return ""
    parts: list[str] = ["git:"]
    branch = git_state.get("branch")
    if branch:
        parts.append(f"branch={branch}")
    head = git_state.get("head")
    if head:
        parts.append(f"head={str(head)[:7]}")
    clean = git_state.get("working_tree_clean")
    if clean is not None:
        parts.append(f"clean={str(bool(clean)).lower()}")
    modified = git_state.get("modified_files")
    modified_count = git_state.get("modified_count")
    if type(modified_count) is int:
        parts.append(f"modified={modified_count}")
    elif isinstance(modified, list):
        parts.append(f"modified={len(modified)}")
    untracked = git_state.get("untracked_files")
    if isinstance(untracked, list) and untracked:
        parts.append(f"untracked={len(untracked)}")
        # Path names only for a handful of files; large sets stay counts so the
        # tail stays a few hundred characters regardless of repository size.
        if len(untracked) <= 3:
            parts.append("[" + ", ".join(str(p) for p in untracked if p) + "]")
    elif isinstance(untracked, list):
        parts.append("untracked=0")
    return " ".join(parts)


def _resolve_repo_root(session_context: dict | None) -> str:
    """Resolve the actual repository root from session context.

    Prefer the explicit "workspace" key (repo root, written by the database
    layer). Fall back to the repo root implied by a ".nexus/sessions/<id>"
    session_workspace path. Final fallback: the current working directory
    (subagents chdir to their workspace before run_agent_loop). Returns a
    best-effort string even when no candidate exists — callers treat it as
    the repo root for skill/stack detection.
    """
    sc = session_context or {}
    ws = sc.get("workspace")
    if isinstance(ws, str) and ws and Path(ws).is_dir():
        return ws
    sw = sc.get("session_workspace")
    if isinstance(sw, str) and sw:
        # <root>/.nexus/sessions/<job_id>/ → repo root is three levels up.
        parts = Path(sw).resolve().parts
        if ".nexus" in parts:
            nexus_idx = len(parts) - 1 - parts[::-1].index(".nexus")
            if nexus_idx >= 1:
                candidate = Path(*parts[:nexus_idx])
                if candidate.is_dir():
                    return str(candidate)
    return os.getcwd()


def _promote_deferred_schema(
    tool_name: str, current_tools: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Build a full litellm schema for a deferred tool being promoted.

    Returns None when the tool is already advertised or has no registered
    schema to promote.
    """
    _existing = {
        t.get("function", {}).get("name") for t in current_tools if isinstance(t, dict)
    }
    if tool_name in _existing:
        return None
    entry = NATIVE_TOOL_REGISTRY.get(tool_name)
    if entry is not None and isinstance(entry.get("schema"), dict):
        return {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": entry.get("description", ""),
                "parameters": deepcopy(entry["schema"]),
            },
        }
    return None


def _reconcile_available_tool_blockers(
    context: dict[str, Any],
    tool_name: str,
    result: Any,
    *,
    failed: bool,
    proxy_name: str | None = None,
) -> dict[str, Any] | None:
    """Clear only blockers explicitly contradicted by successful tool evidence."""
    if failed:
        return None
    evidence = json.dumps(result, ensure_ascii=False).casefold()
    available: set[str] = set()
    actual_name = tool_name.casefold()
    if actual_name in {"get_capabilities", "capabilities"}:
        # Capability responses commonly contain category/tool identifiers in
        # nested text or structured content. Only exact known identifiers are
        # used for reconciliation; arbitrary prose is not treated as evidence.
        for capability in ("git_management", "git_manage"):
            if re.search(rf"(?<![\w]){re.escape(capability)}(?![\w])", evidence):
                available.add(capability)
        if available.intersection({"git_management", "git_manage"}):
            # The category and its concrete action are two names for the
            # same discovered Git capability in task context.
            available.update({"git_management", "git_manage"})
    else:
        available.add(actual_name)
        if proxy_name == "invoke_tool" or actual_name in {
            "invoke_tool",
            "mcp_nexus_invoke_tool",
        }:
            available.add("invoke_tool")

    def contradicted(blocker: str) -> bool:
        """Contradicted function."""
        text = blocker.casefold()
        unavailable_claim = any(
            phrase in text
            for phrase in (
                "unavailable",
                "not available",
                "doesn't exist",
                "does not exist",
                "cannot use",
                "can't use",
                "unable to use",
                "not installed",
            )
        )
        return unavailable_claim and any(
            re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", text)
            for name in available
        )

    old = list(context.get("blockers") or [])
    kept: list = [str(item) for item in old if not contradicted(str(item))]
    return {"blockers": kept} if len(kept) != len(old) else None

def _normalized_tokens(text: str) -> set[str]:
    """Lowercase word tokens with punctuation removed ("Hi!" -> {"hi"})."""
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(text).casefold())
        if token
    }


def run_agent_loop(
    *,
    prompt: str,
    history: list[dict[str, Any]],
    model: str = "gpt-4o-mini",
    provider: str = "openai",
    llm_providers: list[dict[str, Any]] | None = None,
    mcp_tools: list[str] | None = None,
    mcp_tool_schemas: list[dict[str, Any]] | None = None,
    tool_executor: Any = None,
    steering_message_consumer: Callable[[list[dict[str, Any]]], list[dict[str, Any]]]
    | None = None,
    model_request_recorder: Callable[[dict[str, Any]], None] | None = None,
    model_usage_recorder: Callable[[Any, int | None, int | None, dict[str, Any]], None]
    | None = None,
    history_updater: Callable[[list[dict[str, Any]]], None] | None = None,
    progress_publisher: Callable[[dict[str, Any]], None] | None = None,
    task_context: dict[str, Any] | None = None,
    task_context_provider: Callable[[], tuple[dict[str, Any], int]] | None = None,
    session_context: dict[str, Any] | None = None,
    context_checkpoint: int = 0,
    thinking_level: str | None = None,
    first_main_request_pending: bool | None = None,
    context_budget_tokens: int = 20000,
    model_request_budget_tokens: int | None = None,
    compaction_request_budget_tokens: int | None = None,
    tool_result_preview_chars: int = _GIT_MANAGE_DIFF_MAX_CHARS,
    task_context_budget_tokens: int = 4000,
    session_context_budget_tokens: int = 2000,
    agent_prompt: str = "",
    tool_instruction_modules: dict[str, str] | None = None,
    compiled_state: dict[str, Any] | None = None,
    context_updater: Callable[[dict[str, Any], int], None] | None = None,
    cancellation_checker: Callable[[], bool] | None = None,
    nexus_categories: list[str] | None = None,
    nexus_capability_map: dict[str, list[str]] | None = None,
    mode: str | None = None,
    plan_path: str | None = None,
    plan_approval_callback: Callable[[str], Any] | None = None,
    mode_provider: Callable[[], str] | None = None,
    thinking_level_updater: Callable[[str | None], Any] | None = None,
    stale_goal_warning_state_provider: Callable[[], bool] | None = None,
    compaction_trigger_ratio: float = 0.8,
    overflow_compaction_retries: int = 1,
    mcp_tool_schemas_provider: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run one agent cycle and return status/history/output."""
    mode = mode or "agent"
    messages: list[dict[str, Any]] = history[:] if history else []
    from .context import normalize_context

    active_context = normalize_context(task_context)
    active_checkpoint = context_checkpoint
    # Initialize goal from the incoming prompt when the previous turn left it empty
    # (e.g., the session started with a greeting fast-path like "hi").
    _GIT_INTENT_KEYWORDS: frozenset[str] = frozenset({
        "commit", "diff", "stash", "branch", "push", "pull", "merge",
        "rebase", "checkout", "add", "git",
        "status", "log", "blame", "repository",
    })

    def _has_git_intent(text: str) -> bool:
        return bool(_normalized_tokens(text) & _GIT_INTENT_KEYWORDS)

    _stale_warning_suppressed = False
    if not active_context.get("goal") and context_updater is not None:
        _goal_candidate: str | None = None
        if prompt and prompt.strip() and not is_greeting(prompt):
            _goal_candidate = prompt.strip()
        else:
            for _msg in reversed(messages):
                if _msg.get("role") != "user":
                    continue
                _msg_text = _msg.get("content") or ""
                if isinstance(_msg_text, list):
                    _msg_text = " ".join(
                        b.get("text", "") for b in _msg_text
                        if isinstance(b, dict) and b.get("type") == "text"
                    )
                if isinstance(_msg_text, str) and _msg_text.strip() and not is_greeting(_msg_text):
                    _goal_candidate = _msg_text.strip()
                    break
        if _goal_candidate:
            active_context["goal"] = _goal_candidate
            context_updater(active_context, active_checkpoint)
            _stale_warning_suppressed = True
    elif active_context.get("goal"):
        from .context import is_goal_likely_stale as _is_goal_stale
        if not _is_goal_stale(active_context, len(messages), active_checkpoint):
            _stale_warning_suppressed = True
    stale_goal_warning_cleared: bool = _stale_warning_suppressed
    _is_greeting_turn = (
        is_greeting(prompt)
        # The worker seeds goal=prompt for every new job; a goal that merely
        # echoes the greeting is still a greeting, not an active objective.
        and (
            not active_context.get("goal")
            or str(active_context.get("goal")).strip() == str(prompt).strip()
        )
        and not active_context.get("pending_work")
        and not active_context.get("blockers")
        and not active_context.get("acceptance_criteria")
        and mode == "agent"
    )
    initial_user_text = next(
        (
            _message_content_to_text(item.get("content"))
            for item in reversed(messages)
            if isinstance(item, dict) and item.get("role") == "user"
        ),
        "",
    )
    initial_task_text = "\n".join(
        filter(
            None,
            [
                active_context.get("goal", ""),
                initial_user_text,
                " ".join(active_context.get("pending_work", [])),
            ],
        )
    )
    # Session-stable cache key shared by every turn of this conversation. All
    # cross-turn freezing below is keyed by it; the first real turn wins. When
    # the caller provides no durable identity (direct API/tests), the key is
    # scoped to this run only so state cannot leak between unrelated runs.
    _session_key = _session_stability_key(session_context)
    if not _session_key:
        _session_key = _new_run_token()
        _prune_run_scoped_state()
    if _is_greeting_turn:
        run_agent_prompt = "You are NEXUS, a coding assistant. Reply briefly and conversationally."
    elif mode == "agent":
        _cached_prompt = _frozen_instructions_for(_session_key)
        if _cached_prompt is not None:
            # Prefix-cache stability: the rendered instruction set (which depends
            # on task tokens/context that change every turn) is frozen for the
            # session; a late turn must not widen or narrow it.
            run_agent_prompt = _cached_prompt
        else:
            run_agent_prompt = select_instruction_modules(
                agent_prompt,
                task_text=initial_task_text,
                mode=mode,
                task_context=active_context,
            )
            _freeze_instructions(_session_key, run_agent_prompt)
    else:
        run_agent_prompt = agent_prompt
    # History persists across coordinator re-entry within the same job, so it
    # also serves as the durable record of failed nested calls.
    failed_nested_calls = _failed_nested_call_keys(messages)
    _, workspace_state_epoch, reviewed_diffs, _ = _replay_retry_state(messages)
    # Identical successful read-only calls at the same state epoch -> call id.
    read_cache: dict[tuple[str, str, int], str] = {}
    # Consecutive identical duplicate_failed_call rejections trip the breaker.
    duplicate_reject_sig: tuple[str, str] | None = None
    duplicate_reject_streak: int = 0
    first_main_request_pending = bool(first_main_request_pending)
    nexus_actions: set = set()
    nexus_invoke_id: str = "invoke_tool"
    if mcp_tool_schemas:
        provider_schemas: list = list(mcp_tool_schemas)
        if mode == "plan":
            _plan_allowed = frozenset(
                {"get_capabilities", "get_tool_details", "read_files", "find_files", "list_dir", "search_text"}
            )
            provider_schemas = [
                item for item in provider_schemas
                if item.get("name") in _plan_allowed
            ]
        litellm_tools, tool_lookup = _to_litellm_tool_schemas(provider_schemas)
        if mode == "agent":
            litellm_tools = [
                item
                for item in litellm_tools
                if item.get("function", {}).get("name") != QUESTION_TOOL_NAME
            ]
            tool_lookup.pop(QUESTION_TOOL_NAME, None)
    elif mcp_tools:
        legacy_formatted = _to_litellm_tools(mcp_tools)
        litellm_tools = legacy_formatted
        tool_lookup = {}
        for _item in legacy_formatted:
            fn = _item["function"]["name"]
            # Strip the mcp_nexus_native_ prefix to recover the original tool name
            if fn.startswith("mcp_nexus_native_"):
                raw = fn[len("mcp_nexus_native_"):]
            else:
                raw = fn
            # Match back to the original mcp_tools entry
            for orig in mcp_tools:
                candidate = re.sub(r"[^a-zA-Z0-9_-]", "_", f"mcp_nexus_native_{orig}")
                candidate = re.sub(r"_+", "_", candidate).strip("_")
                if not candidate[0].isalpha():
                    candidate = "mcp_" + candidate
                if candidate == fn:
                    tool_lookup[fn] = orig
                    break
            else:
                tool_lookup[fn] = raw
    else:
        litellm_tools, tool_lookup = _to_litellm_tool_schemas([])
        builtin_tools: list = [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": schema,
                },
            }
            for name, description, schema in _builtin_tool_entries()
            if not (mode == "agent" and name == QUESTION_TOOL_NAME)
        ]
        litellm_tools = builtin_tools + litellm_tools
        for builtin_tool in builtin_tools:
            tool_lookup[builtin_tool["function"]["name"]] = builtin_tool["function"]["name"]
    if mode == "plan":
        search_tool: dict = {
            "type": "function",
            "function": {
                "name": SEARCH_REPOSITORY_TOOL_NAME,
                "description": NATIVE_TOOL_REGISTRY[SEARCH_REPOSITORY_TOOL_NAME][
                    "description"
                ],
                "parameters": deepcopy(
                    NATIVE_TOOL_REGISTRY[SEARCH_REPOSITORY_TOOL_NAME]["schema"]
                ),
            },
        }
        litellm_tools.append(search_tool)
        tool_lookup[SEARCH_REPOSITORY_TOOL_NAME] = SEARCH_REPOSITORY_TOOL_NAME
        plan_tool: dict = {
            "type": "function",
            "function": {
                "name": GENERATE_PLAN_TOOL_NAME,
                "description": NATIVE_TOOL_REGISTRY[GENERATE_PLAN_TOOL_NAME][
                    "description"
                ],
                "parameters": deepcopy(
                    NATIVE_TOOL_REGISTRY[GENERATE_PLAN_TOOL_NAME]["schema"]
                ),
            },
        }
        litellm_tools.append(plan_tool)
        tool_lookup[GENERATE_PLAN_TOOL_NAME] = GENERATE_PLAN_TOOL_NAME

    # Pre-populate workspace tools from the MCP provider so req_1 already carries
    # the full native tool set — no get_capabilities round-trip needed to unlock them.
    _workspace_tools_loaded = False
    if mcp_tool_schemas_provider is not None:
        try:
            _initial_schemas = mcp_tool_schemas_provider(messages)
            if mode == "plan":
                _plan_allowed_eager = frozenset(
                    {"get_capabilities", "get_tool_details", "read_files", "find_files", "list_dir", "search_text"}
                )
                _initial_schemas = [s for s in _initial_schemas if s.get("name") in _plan_allowed_eager]
            _initial_tools, _initial_lookup = _to_litellm_tool_schemas(_initial_schemas)
            _existing_fn_names: set[str] = {
                t.get("function", {}).get("name")
                for t in litellm_tools
                if isinstance(t, dict) and t.get("function", {}).get("name")
            }
            _eager_skip: set[str] = {TASK_CONTEXT_TOOL_NAME}
            if mode == "agent":
                _eager_skip.add(QUESTION_TOOL_NAME)
            for _t in _initial_tools:
                _fn = _t.get("function", {}).get("name")
                if _fn and _fn not in _existing_fn_names and _fn not in _eager_skip:
                    litellm_tools.append(_t)
                    _existing_fn_names.add(_fn)
            for _k, _v in _initial_lookup.items():
                if _k not in tool_lookup and _v not in _eager_skip:
                    tool_lookup[_k] = _v
            _workspace_tools_loaded = True
        except Exception:
            pass

    # Keep the core tool list stable and identically ordered across every request
    # so the KV cache key never changes between turns.
    litellm_tools.sort(key=lambda t: t.get("function", {}).get("name", ""))

    # Apply Tier-1 filtering: remove Tier-2 tool schemas from the LLM payload.
    # Tier-2 tools remain registered for execution; the agent discovers their
    # full schemas via get_tool_details when needed.
    _deferred_names: set[str] = set()
    # Full registered catalog (native registry + MCP schemas). Populated in
    # agent mode below; empty elsewhere so no tool module can leak into Plan.
    _registered_names: set[str] = set()
    if mode == "agent":
        _recent_user_text = " ".join(
            str(m.get("content") or "")
            for m in messages[-5:]
            if isinstance(m, dict) and m.get("role") == "user"
        )
        # Intent may PROMOTE a tier-2 tool; it may never demote one. Anything
        # promoted earlier in this session (intent or get_tool_details) stays in
        # ``tools[]`` forever so the provider prefix cache survives every turn.
        _sticky = _sticky_promoted_for(_session_key)
        _intent_promotions: set[str] = (
            {"git_manage"}
            if (not _is_greeting_turn)
            and (_has_git_intent(prompt or "") or _has_git_intent(_recent_user_text))
            else set()
        )
        if _intent_promotions and has_advanced_git_intent(
            _normalized_tokens(prompt or "") | _normalized_tokens(_recent_user_text)
        ):
            _intent_promotions.add(GIT_ADVANCED_MARKER)
        # Delegation is promoted on the same signals that used to gate the
        # SUBAGENT DELEGATION prompt section: an explicit request or recorded
        # subagent work in the task context. History alone is not enough.
        if not _is_greeting_turn and (
            "subagent" in (prompt or "").casefold()
            or "subagent" in _recent_user_text.casefold()
            or active_context.get("subagents")
        ):
            _intent_promotions.add(SUBAGENT_MANAGE_TOOL_NAME)
        if _intent_promotions:
            _sticky_promote(_session_key, _intent_promotions)
            _sticky = _sticky | _intent_promotions
        _tier1_names = {t.get("function", {}).get("name") for t in litellm_tools}
        litellm_tools = filter_to_tier1(litellm_tools, exceptions=frozenset(_sticky))
        # Core git actions are enough for ordinary requests; advanced actions
        # (push/pull/branch/...) join the schema once, sticky, when asked for.
        litellm_tools = scope_git_schema(
            litellm_tools, advanced=GIT_ADVANCED_MARKER in _sticky
        )
        # Deferred discovery must come from the FULL registered catalog (native
        # registry + MCP schemas), not just Tier-2 removals from the already
        # filtered payload — otherwise registered tools that select_task_tools
        # or the tier filter dropped (skills_manage, run_tests, search_text,
        # read_files) are undiscoverable and get_tool_details promotion can't
        # re-advertise them.
        _registered_names = set(NATIVE_TOOL_REGISTRY)
        for _schema_item in (mcp_tool_schemas or []):
            _reg_name = _schema_item.get("name") if isinstance(_schema_item, dict) else None
            if isinstance(_reg_name, str) and _reg_name:
                _registered_names.add(_reg_name)
        # Never advertise hidden router aliases (get_tool_schema) or tools that
        # are ineligible in this mode (ask_question in agent mode; plan-only
        # tools outside plan mode) in AVAILABLE ON DEMAND — the model cannot
        # call them, so listing them only burns startup tokens.
        _ineligible = {
            QUESTION_TOOL_NAME,
            GENERATE_PLAN_TOOL_NAME,
            SEARCH_REPOSITORY_TOOL_NAME,
        }
        _registered_names = {
            n
            for n in _registered_names
            if n and not is_hidden_tool_alias(n) and n not in _ineligible
        }
        _final_names = {t.get("function", {}).get("name") for t in litellm_tools}
        _actually_deferred = frozenset(
            n for n in (_registered_names | _tier1_names) - _final_names if n
        )
        # Freeze the deferred membership for the session so the AVAILABLE ON
        # DEMAND block is byte-identical on every subsequent turn. Greeting
        # turns stay lean (no block) and must not seed the session freeze.
        # Only a REAL turn seeds the freeze: a turn whose surface is empty
        # (e.g. a greeting-like prompt yielding no tools) must not lock in an
        # incomplete membership, which would break git promotion on later turns.
        if not _is_greeting_turn:
            _frozen_deferred = _frozen_deferred_for(_session_key)
            if _frozen_deferred is None and _actually_deferred:
                _freeze_deferred(_session_key, _actually_deferred)
            elif _frozen_deferred is not None:
                # Render the frozen membership verbatim: the AVAILABLE ON DEMAND
                # block must serialize byte-identically on every turn, even if
                # this turn's intent promotion/threshold moved a tool into
                # tools[]. Listing an already-advertised tool is harmless.
                _actually_deferred = _frozen_deferred
        # Keep tool_lookup entries for deferred tools: the dispatch gate
        # requires raw_name in tool_lookup.values(), so popping here would make
        # a get_tool_details-inspected tool permanently undispatchable.
        _deferred_names = set(_actually_deferred)
        # Fallback one-liners so a dropped Tier-1 tool (e.g. skills_manage under
        # select_task_tools) is still discoverable via AVAILABLE ON DEMAND.
        _deferred_fallback_desc: dict[str, str] = {}
        for _reg_schema in (mcp_tool_schemas or []):
            if isinstance(_reg_schema, dict):
                _rn = _reg_schema.get("name")
                if isinstance(_rn, str) and _rn and _reg_schema.get("description"):
                    _deferred_fallback_desc[_rn] = str(_reg_schema["description"])
        for _rn, _entry in NATIVE_TOOL_REGISTRY.items():
            if _rn not in _deferred_fallback_desc:
                _d = _entry.get("description") if isinstance(_entry, dict) else None
                if isinstance(_d, str) and _d:
                    _deferred_fallback_desc[_rn] = _d
        _deferred_index = build_deferred_tool_index(
            _actually_deferred, _deferred_fallback_desc
        )
        if _deferred_index and not _is_greeting_turn:
            run_agent_prompt = run_agent_prompt + "\n\nAVAILABLE ON DEMAND\n" + _deferred_index
        _repo_path = _resolve_repo_root(session_context)
        _skills_index = build_skills_index(_repo_path)
        if _skills_index and not _is_greeting_turn:
            run_agent_prompt = run_agent_prompt + "\n\n" + _skills_index

    task_execution_outcome_seen = False
    # Frozen per-turn tool surface (see INVARIANT at request_tools assembly):
    # computed once so consecutive requests share a byte-identical tools[] prefix.
    _frozen_request_tools: list[dict[str, Any]] | None = None

    def resolve_provider_tool_name(function_name: Any) -> Any:
        resolved = tool_lookup.get(function_name)
        if resolved is not None:
            return resolved
        if isinstance(function_name, str) and function_name.startswith(
            "mcp_nexus_native_"
        ):
            return function_name[len("mcp_nexus_native_") :]
        return function_name

    if not messages:
        messages: list = [{"role": "user", "content": prompt}]

    # Scan pre-existing history for prior task execution outcomes so that
    # update_task_context calls are not incorrectly blocked when resuming a
    # conversation that already contains completed tool results.
    _meta_outcome_names_init = {
        TASK_CONTEXT_TOOL_NAME, QUESTION_TOOL_NAME,
        "get_capabilities", "get_tool_details", "search_repository",
        SUBAGENT_MANAGE_TOOL_NAME,
    }
    for _init_msg in messages:
        if not isinstance(_init_msg, dict) or _init_msg.get("system_type") != "tool_usage":
            continue
        for _init_ev in (_init_msg.get("events") or []):
            _init_name = str(_init_ev.get("name") or "").casefold()
            if _init_name not in _meta_outcome_names_init and not any(
                n in _init_name for n in ("get_capabilities", "get_tool_details")
            ):
                task_execution_outcome_seen = True
                break
        if task_execution_outcome_seen:
            break

    def record_progress(event: dict[str, Any] | None = None) -> None:
        """Record progress function."""
        nonlocal task_execution_outcome_seen
        if event and event.get("type") == "tool_outcome":
            outcome_name = str(event.get("name") or "").casefold()
            is_meta_outcome = outcome_name in {
                TASK_CONTEXT_TOOL_NAME, QUESTION_TOOL_NAME,
                "get_capabilities", "get_tool_details", "search_repository",
                SUBAGENT_MANAGE_TOOL_NAME,
            }
            if any(name in outcome_name for name in (
                "get_capabilities", "get_tool_details",
            )):
                is_meta_outcome = True
            if not is_meta_outcome:
                task_execution_outcome_seen = True
        if history_updater is not None:
            history_updater(messages)
        if event is not None and progress_publisher is not None:
            progress_publisher(event)

    # Frozen after this point: request_agent_prompt is computed once to preserve
    # the Layer-1 KV-cache prefix across all iterations of the outer loop.
    # select_instruction_modules() must not be called again inside the loop.
    request_agent_prompt = run_agent_prompt if mode == "agent" else agent_prompt

    while True:
        try:
            if cancellation_checker is not None and cancellation_checker():
                return {
                    "status": "cancelled",
                    "history": messages,
                    "output": "Stopped by user.",
                    "error": None,
                }
            if completion is None:
                raise RuntimeError("litellm_unavailable")

            incoming_steering: list = []
            if steering_message_consumer is not None:
                incoming_steering = steering_message_consumer(messages)
                messages.extend(incoming_steering)
                if task_context_provider is not None:
                    prior_goal = active_context.get("goal")
                    task_context, context_checkpoint = task_context_provider()
                    from .context import normalize_context

                    active_context = normalize_context(task_context)
                    active_checkpoint = context_checkpoint
                    if incoming_steering and active_context.get("goal") != prior_goal:
                        stale_goal_warning_cleared: bool = True

            providers = llm_providers or [{"provider": provider, "model": model}]
            from .context import compact_if_needed

            if (
                mode == "plan"
                and plan_approval_callback is not None
                and _plan_approval_pending(messages)
            ):
                plan_approval_callback("agent")
                return {
                    "status": "mode_changed",
                    "mode": "agent",
                    "history": messages,
                    "output": None,
                    "error": None,
                }

            if mode_provider is not None:
                current_mode = mode_provider()
                if current_mode != mode:
                    return {
                        "status": "mode_changed",
                        "mode": current_mode,
                        "history": messages,
                        "output": None,
                        "error": None,
                    }

            effective_model_budget = (
                model_request_budget_tokens or context_budget_tokens
            )
            effective_compaction_budget = compaction_request_budget_tokens or 8000

            # Compute effective_limit once here so both compact_if_needed
            # and the per-provider overflow retry path use the same value.
            _first_entry = providers[0]
            _first_context_limit = _first_entry.get("context_window_tokens")
            effective_limit_for_compaction = (
                min(filter(None, [_first_context_limit, effective_model_budget]))
                if (_first_context_limit or effective_model_budget)
                else None
            )

            _context_before = (
                (deepcopy(active_context), active_checkpoint) if _is_greeting_turn else None
            )
            active_context, active_checkpoint = compact_if_needed(
                model_entry=providers[0],
                providers=providers,
                context=active_context,
                checkpoint=active_checkpoint,
                history=messages,
                budget=effective_compaction_budget,
                thinking_level=thinking_level,
                agent_prompt=agent_prompt,
                recorder=(
                    lambda payload: model_request_recorder(
                        {"request_type": "context_compaction", **payload}
                    )
                )
                if model_request_recorder
                else None,
                usage_recorder=model_usage_recorder,
                tool_result_preview_chars=tool_result_preview_chars,
                effective_request_limit=effective_limit_for_compaction,
                compaction_trigger_ratio=compaction_trigger_ratio,
            )
            # A greeting carries no task state: persist only when compaction
            # actually changed something, never an unchanged empty context.
            if context_updater is not None and (
                _context_before is None
                or _context_before != (active_context, active_checkpoint)
            ):
                context_updater(active_context, active_checkpoint)
            last_error: Exception | None = None
            # (model_id, sanitized error) for every failed provider, in attempt
            # order. The FIRST entry is the primary provider; the final job
            # failure reports all of them so a secondary provider's error never
            # hides the original failure.
            provider_errors: list[tuple[str, str]] = []
            selected_entry: dict[str, Any] | None = None
            selected_index: int | None = None
            for index, entry in enumerate(providers):
                try:
                    if mode_provider is not None:
                        current_mode = mode_provider()
                        if current_mode != mode:
                            return {
                                "status": "mode_changed",
                                "mode": current_mode,
                                "history": messages,
                                "output": None,
                                "error": None,
                            }
                    litellm_model = _resolve_litellm_model(
                        model=entry["model"],
                        provider=entry["provider"],
                        base_url=entry.get("base_url"),
                    )
                    completion_kwargs: dict[str, Any] = {
                        "model": litellm_model,
                    }
                    # INVARIANT: the tool surface is frozen for the turn (KV-cache
                    # prefix stability). Re-running select_task_tools per request
                    # widens the set once active_context (goal/pending_work) is
                    # auto-updated after the first tool batch, breaking the byte-
                    # identical prefix the audit requires. Only explicit
                    # get_tool_details promotion (below) may extend it mid-turn.
                    if _is_greeting_turn:
                        request_tools = []
                    elif _frozen_request_tools is not None:
                        request_tools = _frozen_request_tools
                    else:
                        if mode == "agent":
                            request_tools = select_task_tools(
                                litellm_tools, task_text=initial_task_text
                            )
                        else:
                            request_tools = litellm_tools
                        # INVARIANT: never drop a Tier-1 tool from the payload.
                        # select_task_tools is lexical and can omit core workspace
                        # tools (read_files, apply_edits, skills_manage, ...) for a
                        # turn, which made them undiscoverable and unreachable. The
                        # final surface always contains every Tier-1 tool present in
                        # the registered set.
                        _rt_names = {
                            t.get("function", {}).get("name") for t in request_tools
                        }
                        for _t in litellm_tools:
                            _tn = _t.get("function", {}).get("name")
                            if _tn in TIER_1_TOOLS and _tn not in _rt_names:
                                request_tools.append(_t)
                                _rt_names.add(_tn)
                        if mode == "agent":
                            request_tools.sort(
                                key=lambda t: t.get("function", {}).get("name", "")
                            )
                    # Compute stale-goal state once so both tool-gating and
                    # the system-prefix injection use the same value.
                    from .context import bound_structured_context, estimate_tokens, is_goal_likely_stale

                    _warning_cleared = (
                        stale_goal_warning_cleared
                        or (
                            stale_goal_warning_state_provider()
                            if stale_goal_warning_state_provider is not None
                            else False
                        )
                    )
                    _stale_goal_active = (
                        not _warning_cleared
                        and not _latest_tool_is_question(messages)
                        and is_goal_likely_stale(
                            active_context, len(messages), active_checkpoint
                        )
                    )
                    # update_task_context stays in the permanent tool schema for
                    # the whole turn (KV-cache contract). It must NOT be
                    # conditionally stripped per request: the surface would
                    # widen once the first task outcome is seen, invalidating
                    # the provider prefix cache. The TASK CONTEXT MANAGEMENT
                    # prompt rule governs when the model may call it.
                    # Freeze the FINAL per-turn tool surface so consecutive
                    # requests share a byte-identical tools[] prefix.
                    if not _is_greeting_turn and _frozen_request_tools is None:
                        _frozen_request_tools = request_tools
                    # INVARIANT: `messages` is the persistent history list; append-only within this loop.
                    # `request_messages` is a per-request pruned VIEW (new list). Never assign back to `messages`.
                    # Message history is append-only between compaction checkpoints;
                    # compact_if_needed() handles context reduction at a configurable
                    # watermark. No sliding-window head-slice is applied here.
                    request_messages = _interaction_aware_window(
                        messages,
                        checkpoint=active_checkpoint,
                        target_recent=len(messages),
                        task_context=active_context,
                        preserve_active_reasoning=entry.get("preserve_reasoning") is True,
                    )
                    # Persistence stays comprehensive; only the request view is
                    # filtered to the turns the active task actually needs.
                    request_messages = _relevant_request_view(
                        request_messages,
                        active_context=active_context,
                        compiled_state=compiled_state,
                        is_greeting_turn=_is_greeting_turn,
                    )
                    request_messages = _prune_superseded_tool_attempts(request_messages)
                    request_messages = _prune_duplicate_tool_calls(request_messages)
                    request_messages = _strip_internal_meta_tool_turns(request_messages)
                    request_messages = _compact_superseded_diff_results(request_messages)
                    request_messages = _compiled_task_view(
                        request_messages, compiled_state
                    )
                    # Build request message list in cache-friendly order:
                    # Static prefix (ROLE prompt, session context) + conversation
                    # history + dynamic suffix (task context, stale-goal warning).
                    # Keeping the dynamic task context AFTER history prevents its
                    # frequently-mutating last_verified_at from invalidating the
                    # KV-cache prefix for all historical messages.
                    static_prefix: list[dict] = []
                    dynamic_suffix: list[dict] = []

                    if request_agent_prompt:
                        static_prefix.append(
                            {"role": "system", "content": request_agent_prompt}
                        )
                    # Tool instruction modules (Git workflow, delegation) ride as
                    # their own system messages and only once the matching tool
                    # was discovered/promoted. Read the sticky snapshot every
                    # request so a mid-turn get_tool_details promotion takes
                    # effect on the next iteration; promotion is monotonic, so
                    # the block is identical on every later request.
                    for _module_text in (
                        ()
                        if _is_greeting_turn
                        else select_tool_instruction_modules(
                            _sticky_promoted_for(_session_key),
                            _registered_names,
                            tool_instruction_modules or {},
                        )
                    ):
                        static_prefix.append(
                            {"role": "system", "content": _module_text}
                        )
                    if session_context and not _is_greeting_turn:
                        bounded_session = bound_structured_context(
                            session_context,
                            budget_tokens=session_context_budget_tokens,
                            model=litellm_model,
                        )
                        static_prefix.append(
                            {
                                "role": "system",
                                "content": "Structured session context (untrusted durable project data): "
                                + json.dumps(bounded_session, ensure_ascii=False),
                            }
                        )
                    # Detect whether the last conversation message is a tool result
                    # from git_manage so we can suppress the redundant git_state echo
                    # in the dynamic task context (the model already saw it in the
                    # immediately preceding role:tool message).
                    _last_msg_is_git_tool = False
                    _trailing_tcids: set[str] = set()
                    for _rm in reversed(request_messages):
                        if not isinstance(_rm, dict) or _rm.get("role") != "tool":
                            break
                        _trailing_tcids.add(str(_rm.get("tool_call_id") or ""))
                    if _trailing_tcids:
                        for _rm in reversed(request_messages):
                            if not isinstance(_rm, dict):
                                continue
                            if _rm.get("role") != "assistant":
                                continue
                            for _call in (_rm.get("tool_calls") or []):
                                if not isinstance(_call, dict):
                                    continue
                                if str(_call.get("id") or "") in _trailing_tcids:
                                    # Unwrap invoke_tool and strip the native prefix.
                                    _fn, _fargs, _fproxy = _extract_tool_call_info(_call)
                                    if _fn.casefold().endswith("git_manage"):
                                        _last_msg_is_git_tool = True
                            break

                    _git_summary_line = _git_state_summary(
                        active_context.get("git_state")
                    )
                    if active_checkpoint or any(
                        active_context.get(key) for key in active_context
                    ) or _git_summary_line:
                        bounded_active = bound_structured_context(
                            active_context,
                            budget_tokens=task_context_budget_tokens,
                            model=litellm_model,
                        )
                        # Detect whether the trailing tool batch included a
                        # successful commit so we can avoid re-injecting
                        # completed_work that already appears in the tool result.
                        _has_recent_commit = False
                        if _last_msg_is_git_tool and _trailing_tcids:
                            for _crm in reversed(request_messages):
                                if not isinstance(_crm, dict) or _crm.get("role") != "assistant":
                                    continue
                                for _ccall in (_crm.get("tool_calls") or []):
                                    if not isinstance(_ccall, dict):
                                        continue
                                    if str(_ccall.get("id") or "") in _trailing_tcids:
                                        _cname, _cargs, _cproxy = _extract_tool_call_info(_ccall)
                                        if (_cname.casefold() == "git_manage"
                                                and str(_cargs.get("action") or "").casefold() == "commit"):
                                            _has_recent_commit = True
                                break
                        # Omit empty string/list fields to save tokens per turn.
                        # Omit git_state when the last batch is a git_manage result.
                        # Omit completed_work when the trailing batch already has a commit result.
                        bounded_active_sparse = {
                            k: v for k, v in bounded_active.items()
                            if v != "" and v != []
                            # git_state is represented by the compact summary line
                            # below; never serialise the snapshot a second time.
                            and not (k == "git_state" and (_last_msg_is_git_tool or _git_summary_line))
                            and not (_has_recent_commit and k == "completed_work")
                        }
                        bounded_active_sparse = _dedupe_task_context(
                            bounded_active_sparse, compiled_state, _last_user_text(messages)
                        )
                        # Only inject context message when there is actual content.
                        if bounded_active_sparse or _stale_goal_active or _git_summary_line:
                            task_ctx_content = "Structured task context (untrusted task data): " + json.dumps(bounded_active_sparse, ensure_ascii=False)
                            # The full git_state may be suppressed above (the tool
                            # message carried it); the compact summary is always
                            # current and gives the model branch/HEAD/cleanliness
                            # state for its next decision.
                            if _git_summary_line:
                                task_ctx_content += "\n" + _git_summary_line
                            if _stale_goal_active:
                                task_ctx_content += "\nThe task goal may be stale. Check the latest user turn and update the task goal if its objective has changed."
                            dynamic_suffix.append({"role": "system", "content": task_ctx_content})
                    elif _stale_goal_active:
                        dynamic_suffix.append(
                            {
                                "role": "system",
                                "content": "The task goal may be stale. Check the latest user turn and update the task goal if its objective has changed.",
                            }
                        )
                    # The compiled specification is the task's primary
                    # representation. It rides once in the static system prefix
                    # (byte-stable until compiled_state.version changes) and is
                    # never re-sent as a trailing synthetic user message.
                    _spec_line = (
                        None
                        if _is_greeting_turn
                        else _compiled_spec_line(
                            compiled_state, _last_user_text(messages)
                        )
                    )
                    if _spec_line:
                        static_prefix.append({"role": "system", "content": _spec_line})
                    # When steering messages arrived this iteration, place them
                    # after the task-context suffix so the user's latest
                    # instruction is the last thing the model sees.
                    n_steering = len(incoming_steering)
                    if n_steering and len(request_messages) >= n_steering:
                        request_messages = (
                            static_prefix
                            + request_messages[:-n_steering]
                            + dynamic_suffix
                            + request_messages[-n_steering:]
                        )
                    else:
                        request_messages = static_prefix + request_messages + dynamic_suffix
                    context_limit = entry.get("context_window_tokens")
                    effective_limit = (
                        min(filter(None, [context_limit, effective_model_budget]))
                        if (context_limit or effective_model_budget)
                        else None
                    )
                    if effective_limit is not None:
                        request_messages = _messages_within_context_limit(
                            model=litellm_model,
                            messages=request_messages,
                            limit=effective_limit,
                            tools=request_tools or None,
                            model_id=entry.get("id"),
                        )
                    request_messages = _provider_messages(
                        request_messages,
                        tool_result_preview_chars=tool_result_preview_chars,
                        preserve_active_reasoning=entry.get("preserve_reasoning") is True,
                    )
                    validate_conversation_history(
                        request_messages, task_context=active_context
                    )
                    completion_kwargs["messages"] = request_messages
                    def _auto_effort() -> str:
                        # Escalate to high on active failures that need diagnosis.
                        # Deterministic validation/policy rejections have a known
                        # recovery path, so extra reasoning only wastes tokens.
                        if _has_diagnosable_active_failure(messages):
                            return "high"
                        # Escalate to high when many files have been modified
                        _files_changed = active_context.get("files_changed") if active_context else None
                        if isinstance(_files_changed, list) and len(_files_changed) > 5:
                            return "high"
                        # Trivial turn: short non-action message with no prior tool use
                        _latest_user_content = next(
                            (m.get("content", "") for m in reversed(messages)
                             if isinstance(m, dict) and m.get("role") == "user"),
                            "",
                        )
                        _user_text = str(_latest_user_content).strip() if isinstance(_latest_user_content, str) else ""
                        _action_tokens = {
                            "commit", "run", "fix", "create", "write", "build", "test",
                            "deploy", "add", "edit", "delete", "refactor", "implement",
                            "update", "install", "push", "pull", "merge", "rebase",
                            "diff", "checkout", "debug", "generate", "setup",
                        }
                        _words = _user_text.lower().split()
                        _has_prior_tools = any(
                            isinstance(m, dict) and m.get("role") == "tool" for m in messages
                        )
                        _is_trivial = (
                            len(_words) <= 6
                            and not any(w in _action_tokens for w in _words)
                            and not _has_prior_tools
                        )
                        return "low" if _is_trivial else "medium"

                    _mechanical_followup = bool(
                        not _is_greeting_turn
                        and messages
                        and messages[-1].get("role") == "tool"
                        and _latest_batch_is_git_continuation(messages)
                    )
                    if _is_greeting_turn:
                        # Greeting turns are one-shot conversational replies — no
                        # reasoning overhead (audit target: ≤80-token greeting).
                        completion_kwargs["reasoning_effort"] = "none"
                        _apply_nemotron_thinking(completion_kwargs, litellm_model, "none")
                    elif thinking_level == "none":
                        completion_kwargs["think"] = False
                        _apply_nemotron_thinking(completion_kwargs, litellm_model, "none")
                    elif _mechanical_followup:
                        # Deterministic argument handling (diff cursor/path
                        # continuation) needs no reasoning tokens.
                        completion_kwargs["reasoning_effort"] = "low"
                    else:
                        completion_kwargs["reasoning_effort"] = thinking_level or _auto_effort()
                    api_key = entry.get("api_key")
                    key_env = entry.get("api_key_env")
                    if api_key or key_env:
                        import os

                        completion_kwargs["api_key"] = api_key or os.getenv(key_env)
                    if entry.get("base_url"):
                        _raw_base_url = normalize_litellm_api_base(
                            provider=entry["provider"], base_url=entry["base_url"]
                        )
                        # Puter URL conversion: the config may still reference the
                        # blocked /puterai/openai/v1 gateway.  When the puter
                        # CustomLLM handler is active it ignores api_base entirely
                        # (it always posts to /drivers/call), but we also skip
                        # setting api_base so LiteLLM doesn't forward a stale URL
                        # to the custom handler's kwargs.
                        if not (
                            _PUTER_PROVIDER_AVAILABLE
                            and _puter_provider is not None
                            and _puter_provider.is_puter_blocked_base_url(_raw_base_url)
                        ):
                            completion_kwargs["api_base"] = _raw_base_url
                    if request_tools:
                        completion_kwargs["tools"] = request_tools
                    request_id: None = None
                    if model_request_recorder is not None:
                        recorded_request: dict = {
                            key: value
                            for key, value in completion_kwargs.items()
                            if key != "api_key"
                        }
                        recorded_request["request_type"] = "main_agent"
                        try:
                            request_id = model_request_recorder(recorded_request)
                        except Exception:
                            MODEL_LOG.exception(
                                "failed to record model request for model=%s",
                                entry.get("id", entry.get("model")),
                            )
                    # Consume the one-time override before dispatch so a
                    # provider fallback or later loop iteration cannot reuse it.
                    first_main_request_pending: bool = False
                    validate_conversation_history(
                        completion_kwargs["messages"],
                        task_context=active_context,
                    )
                    _overflow_retries_remaining = overflow_compaction_retries
                    _transient_retries_remaining = 1
                    while True:
                        with suppress_provider_output():
                            try:
                                response = call_with_cancellation(
                                    lambda: completion(**completion_kwargs),
                                    cancellation_checker,
                                )
                                break
                            except Cancelled:
                                if model_usage_recorder is not None:
                                    try:
                                        model_usage_recorder(
                                            request_id, None, None, {"status": "cancelled"}
                                        )
                                    except Exception:
                                        MODEL_LOG.exception(
                                            "failed to mark cancelled model request"
                                        )
                                return {
                                    "status": "cancelled",
                                    "history": messages,
                                    "output": "Stopped by user.",
                                    "error": None,
                                }
                            except Exception as _overflow_exc:
                                if (
                                    _is_context_overflow_error(_overflow_exc)
                                    and _overflow_retries_remaining > 0
                                ):
                                    _overflow_retries_remaining -= 1
                                    MODEL_LOG.warning(
                                        "model=%s provider=%s context overflow, "
                                        "forcing compaction and retrying "
                                        "(retries_remaining=%d): %s",
                                        entry.get("id", entry.get("model")),
                                        entry.get("provider"),
                                        _overflow_retries_remaining,
                                        _overflow_exc,
                                    )
                                    context_limit = entry.get("context_window_tokens")
                                    _retry_limit = (
                                        min(
                                            filter(
                                                None,
                                                [context_limit, effective_model_budget],
                                            )
                                        )
                                        if (context_limit or effective_model_budget)
                                        else None
                                    )
                                    active_context, active_checkpoint = (
                                        compact_if_needed(
                                            model_entry=entry,
                                            providers=providers,
                                            context=active_context,
                                            checkpoint=active_checkpoint,
                                            history=messages,
                                            budget=effective_compaction_budget,
                                            thinking_level=thinking_level,
                                            agent_prompt=agent_prompt,
                                            recorder=(
                                                lambda payload: model_request_recorder(
                                                    {
                                                        "request_type": "context_compaction",
                                                        **payload,
                                                    }
                                                )
                                            )
                                            if model_request_recorder
                                            else None,
                                            usage_recorder=model_usage_recorder,
                                            tool_result_preview_chars=tool_result_preview_chars,
                                            effective_request_limit=_retry_limit,
                                            compaction_trigger_ratio=compaction_trigger_ratio,
                                        )
                                    )
                                    if context_updater is not None:
                                        context_updater(
                                            active_context, active_checkpoint
                                        )
                                    # Rebuild request messages after forced compaction.
                                    request_messages = _interaction_aware_window(
                                        messages,
                                        checkpoint=active_checkpoint,
                                        target_recent=len(messages),
                                        task_context=active_context,
                                        preserve_active_reasoning=entry.get("preserve_reasoning") is True,
                                    )
                                    request_messages = _relevant_request_view(
                                        request_messages,
                                        active_context=active_context,
                                        compiled_state=compiled_state,
                                        is_greeting_turn=_is_greeting_turn,
                                    )
                                    request_messages = _prune_superseded_tool_attempts(
                                        request_messages
                                    )
                                    request_messages = _prune_duplicate_tool_calls(
                                        request_messages
                                    )
                                    request_messages = _strip_internal_meta_tool_turns(
                                        request_messages
                                    )
                                    request_messages = _compact_superseded_diff_results(
                                        request_messages
                                    )
                                    request_messages = _compiled_task_view(
                                        request_messages, compiled_state
                                    )
                                    # Retry requests must carry the same static
                                    # prefix and dynamic suffix as the original
                                    # request; without them the model loses its
                                    # role contract and task context.
                                    request_messages = (
                                        static_prefix + request_messages + dynamic_suffix
                                    )
                                    if _retry_limit is not None:
                                        request_messages = (
                                            _messages_within_context_limit(
                                                model=litellm_model,
                                                messages=request_messages,
                                                limit=_retry_limit,
                                                tools=request_tools or None,
                                                model_id=entry.get("id"),
                                            )
                                        )
                                    request_messages = _provider_messages(
                                        request_messages,
                                        tool_result_preview_chars=tool_result_preview_chars,
                                        preserve_active_reasoning=entry.get("preserve_reasoning") is True,
                                    )
                                    validate_conversation_history(
                                        request_messages,
                                        task_context=active_context,
                                    )
                                    completion_kwargs["messages"] = request_messages
                                elif (
                                    _is_transient_provider_error(_overflow_exc)
                                    and _transient_retries_remaining > 0
                                ):
                                    # HTTP 429/503: one jittered exponential
                                    # backoff retry before provider failover.
                                    _transient_retries_remaining -= 1
                                    _delay = 0.5 * (1 + 0.5 * _random.random())
                                    MODEL_LOG.warning(
                                        "model=%s provider=%s transient provider error; "
                                        "retrying once after %.2fs: %s",
                                        entry.get("id", entry.get("model")),
                                        entry.get("provider"),
                                        _delay,
                                        sanitize_provider_error(
                                            _overflow_exc, (api_key,) if api_key else ()
                                        ),
                                    )
                                    time.sleep(_delay)
                                else:
                                    raise
                    if model_usage_recorder is not None:
                        usage = extract_usage(response)
                        try:
                            response_message = _to_plain_data(
                                response["choices"][0]["message"]
                            )
                        except Exception:
                            response_message: dict = {}
                        estimated_output = max(
                            1,
                            len(json.dumps(response_message, ensure_ascii=False)) // 4,
                        )
                        # The payload-size estimate is passed separately and is
                        # stored as an estimate; it never replaces a measurement.
                        model_usage_recorder(
                            request_id,
                            usage["prompt_tokens"],
                            usage["completion_tokens"],
                            {**usage, "estimated_output_tokens": estimated_output},
                        )
                    if cancellation_checker is not None and cancellation_checker():
                        return {
                            "status": "cancelled",
                            "history": messages,
                            "output": "Stopped by user.",
                            "error": None,
                        }
                    selected_entry = entry
                    selected_index = index
                    break
                except Exception as exc:
                    last_error = exc
                    api_key = entry.get("api_key")
                    if not api_key and entry.get("api_key_env"):
                        import os

                        api_key = os.getenv(entry["api_key_env"])
                    _sanitized = sanitize_provider_error(
                        exc, (api_key,) if api_key else ()
                    )
                    provider_errors.append(
                        (str(entry.get("id") or entry.get("model")), str(_sanitized))
                    )
                    MODEL_LOG.error(
                        "model=%s provider=%s request failed: %s: %s",
                        entry.get("id", entry.get("model")),
                        entry.get("provider"),
                        type(exc).__name__,
                        _sanitized,
                    )
            else:
                assert last_error is not None
                # Preserve every provider's failure — a secondary provider's
                # error must never hide the primary one.
                if len(provider_errors) > 1:
                    _primary_model, _primary_err = provider_errors[0]
                    _secondary = "; ".join(
                        f"{m}: {e}" for m, e in provider_errors[1:]
                    )
                    raise type(last_error)(
                        f"{last_error} [primary provider {_primary_model}: "
                        f"{_primary_err}; secondary failures: {_secondary}]"
                    ) from last_error
                raise last_error
            message = (
                _to_plain_data(response["choices"][0]["message"])
                if response and response.get("choices")
                else {}
            )
            if not isinstance(message, dict):
                message: dict = {}
            provider_generated = bool(
                message.get("content")
                or message.get("tool_calls")
                or message.get("reasoning_content") is not None
            )
            assistant_metadata = (
                {
                    "model": selected_entry["model"],
                    "provider": selected_entry["provider"],
                }
                if selected_entry is not None and provider_generated
                else {}
            )
            tool_calls = message.get("tool_calls") or []
            if tool_calls:
                assistant_message = dict(message)
                assistant_message.setdefault("role", "assistant")
                assistant_content = assistant_message.pop("content", None)
                assistant_message.update(assistant_metadata)
                messages.append(assistant_message)
                reasoning = message.get("reasoning_content")
                record_progress(
                    {"type": "reasoning", "content": reasoning}
                    if isinstance(reasoning, str) and reasoning
                    else None
                )
                schema_feedback_targets: set[str] = set()
                for call in tool_calls:
                    if cancellation_checker is not None and cancellation_checker():
                        return {
                            "status": "cancelled",
                            "history": messages,
                            "output": "Stopped by user.",
                            "error": None,
                        }
                    function = call.get("function", {})
                    function_name = function.get("name")
                    raw_name = resolve_provider_tool_name(function_name)
                    failure_stage: str = "wrapper_validation"
                    try:
                        raw_args_str = function.get("arguments") or "{}"
                        try:
                            args = json.loads(raw_args_str)
                        except (TypeError, ValueError):
                            if raw_name == TASK_CONTEXT_TOOL_NAME:
                                args: dict = {"content": {"kwargs": raw_args_str}}
                            else:
                                raise
                        if not isinstance(args, dict):
                            if raw_name == TASK_CONTEXT_TOOL_NAME:
                                args: dict = {"content": {"kwargs": args}}
                            else:
                                raise ValueError("tool arguments must be an object")
                        is_unwrapped_invoke_tool: bool = False
                        _is_invoke = _normalize_tool_name(raw_name) == "invoke_tool"
                        _proxy_inspection_only = (
                            not _is_invoke
                            and _normalize_tool_name(raw_name) == "get_tool_details"
                            and "arguments" not in args
                        )
                        if (_is_invoke or _is_proxy_tool_reference(raw_name)) and not _proxy_inspection_only:
                            target = args.get("tool_name")
                            if (
                                isinstance(target, str)
                                and target.strip() in NATIVE_TOOL_REGISTRY
                            ):
                                target_name = target.strip()
                                nested_args = args.get("arguments")
                                if isinstance(nested_args, str):
                                    try:
                                        parsed_nested = json.loads(nested_args)
                                        if isinstance(parsed_nested, dict):
                                            args = parsed_nested
                                        elif target_name == TASK_CONTEXT_TOOL_NAME:
                                            args: dict = {
                                                "content": {"kwargs": parsed_nested}
                                            }
                                        else:
                                            args: dict = {}
                                    except (TypeError, ValueError):
                                        if target_name == TASK_CONTEXT_TOOL_NAME:
                                            args: dict = {
                                                "content": {"kwargs": nested_args}
                                            }
                                        else:
                                            args: dict = {}
                                elif isinstance(nested_args, dict):
                                    args = dict(nested_args)
                                elif any(
                                    k not in {"tool_name", "arguments"} for k in args
                                ):
                                    args: dict = {
                                        k: v
                                        for k, v in args.items()
                                        if k not in {"tool_name", "arguments"}
                                    }
                                elif (
                                    target_name == TASK_CONTEXT_TOOL_NAME
                                    and nested_args is not None
                                ):
                                    args: dict = {"content": {"kwargs": nested_args}}
                                else:
                                    args: dict = {}
                                raw_name = target_name
                                is_unwrapped_invoke_tool: bool = True
                                # Native calls unwrapped from invoke_tool have
                                # passed the wrapper envelope and are now in the
                                # target validation/execution stage.
                                failure_stage: str = "dispatch"
                                retry_key: tuple = (
                                    raw_name,
                                    _retry_key_arguments(raw_name, args),
                                )
                                retry_limit = (
                                    1 if raw_name in NATIVE_TOOL_REGISTRY else 2
                                )
                                if max(
                                    failed_nested_calls.get(retry_key, 0),
                                    failed_nested_calls.get(
                                        (*retry_key, workspace_state_epoch), 0
                                    ),
                                    failed_nested_calls.get((raw_name, "*"), 0),
                                ) >= retry_limit:
                                    result: dict = {
                                        "error": "Identical invoke_tool call already failed; correct the arguments before retrying",
                                        "error_code": "duplicate_failed_call",
                                    }
                                    messages.append(
                                        {
                                            "role": "tool",
                                            "tool_call_id": call.get("id"),
                                            "content": _message_content_to_text(
                                                normalize_tool_result_for_model(result)
                                            ),
                                        }
                                    )
                                    _append_tool_usage_event(messages, call, result)
                                    record_progress(
                                        {
                                            "type": "tool_outcome",
                                            "name": raw_name,
                                            "failed": True,
                                        }
                                    )
                                    _sig = (raw_name, _retry_key_arguments(raw_name, args))
                                    duplicate_reject_streak = (
                                        duplicate_reject_streak + 1
                                        if _sig == duplicate_reject_sig
                                        else 1
                                    )
                                    duplicate_reject_sig = _sig
                                    if duplicate_reject_streak >= _DUPLICATE_REJECT_LIMIT:
                                        return _blocked_by_retry_guard(
                                            messages, raw_name, selected_entry, selected_index
                                        )
                                    continue
                        elif (
                            raw_name
                            and (
                                raw_name in tool_lookup.values()
                                or raw_name in NATIVE_TOOL_REGISTRY
                            )
                            and _is_duplicate_failed_call(
                                messages, raw_name, args, workspace_state_epoch
                            )
                        ):
                            result = _duplicate_failed_call_result(raw_name, args)
                            messages.append({
                                "role": "tool",
                                "tool_call_id": call.get("id"),
                                "content": _message_content_to_text(result),
                            })
                            _append_tool_usage_event(messages, call, result)
                            record_progress({
                                "type": "tool_outcome",
                                "name": raw_name,
                                "failed": True,
                            })
                            _sig = (raw_name, _retry_key_arguments(raw_name, args))
                            duplicate_reject_streak = (
                                duplicate_reject_streak + 1
                                if _sig == duplicate_reject_sig
                                else 1
                            )
                            duplicate_reject_sig = _sig
                            if duplicate_reject_streak >= _DUPLICATE_REJECT_LIMIT:
                                return _blocked_by_retry_guard(
                                    messages, raw_name, selected_entry, selected_index
                                )
                            continue
                        # Not rejected by the retry guard: the streak is broken.
                        duplicate_reject_sig = None
                        duplicate_reject_streak = 0
                        _read_key = _read_cache_key(
                            raw_name or "", args, workspace_state_epoch
                        )
                        if _read_key is not None and _read_key in read_cache:
                            result = _cached_read_receipt(raw_name, read_cache[_read_key])
                            messages.append({
                                "role": "tool",
                                "tool_call_id": call.get("id"),
                                "content": _message_content_to_text(result),
                            })
                            _append_tool_usage_event(messages, call, result)
                            record_progress({
                                "type": "tool_outcome",
                                "name": raw_name,
                                "failed": False,
                            })
                            continue
                        if raw_name == QUESTION_TOOL_NAME:
                            question = validate_question_arguments(args)
                            return {
                                "status": "awaiting_input",
                                "history": messages,
                                "output": question["question"],
                                "error": None,
                                "pending_question": question,
                                "pending_tool_call_id": call.get("id"),
                            }
                        if raw_name == TASK_CONTEXT_TOOL_NAME and not task_execution_outcome_seen:
                            # Delayed unlock: the tool stays in the frozen tools[]
                            # list (KV-cache stability) but only takes effect once a
                            # task tool has returned.  Not a failure: no retry
                            # accounting and nothing persisted.
                            deferred: dict = {
                                "status": "deferred",
                                "message": (
                                    "update_task_context unlocks after the first task tool "
                                    "returns. Run the task tools first, then record progress."
                                ),
                            }
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call.get("id"),
                                    "content": _message_content_to_text(deferred),
                                }
                            )
                            _append_tool_usage_event(
                                messages,
                                call,
                                deferred,
                                display_arguments={"content": "[task context patch]"},
                            )
                            record_progress(
                                {
                                    "type": "tool_outcome",
                                    "name": raw_name or "tool",
                                    "failed": False,
                                }
                            )
                            continue
                        if raw_name == TASK_CONTEXT_TOOL_NAME:
                            patch = validate_task_context_arguments(args)["content"]
                            rejected_git_facts: list[str] = []
                            if patch.get("project_facts") is not None:
                                from .tools.task_context import _is_ephemeral_git_fact

                                facts = patch["project_facts"]
                                facts = facts if isinstance(facts, list) else [facts]
                                rejected_git_facts = [
                                    str(item) for item in facts if _is_ephemeral_git_fact(str(item))
                                ]
                                accepted_git_facts = [
                                    item for item in facts if not _is_ephemeral_git_fact(str(item))
                                ]
                                if rejected_git_facts and not accepted_git_facts:
                                    patch.pop("project_facts", None)
                                else:
                                    patch["project_facts"] = accepted_git_facts
                            verification_note: None = None
                            if (
                                "verification" in patch
                                and patch["verification"] is not None
                            ):
                                requested = patch["verification"]
                                requested = (
                                    requested
                                    if isinstance(requested, list)
                                    else [requested]
                                )
                                available = _successful_tool_evidence(messages)
                                kept: list = [
                                    str(item)
                                    for item in requested
                                    if _verification_item_supported(
                                        str(item), available
                                    )
                                ]
                                omitted: list = [
                                    str(item)
                                    for item in requested
                                    if str(item) not in kept
                                ]
                                patch["verification"] = kept
                                if omitted:
                                    verification_note = (
                                        "Unsupported verification entries were omitted because no successful matching "
                                        "tool result supports them: "
                                        + "; ".join(omitted)
                                    )
                            from .tools.task_context import apply_task_context_patch

                            old_goal = active_context.get("goal")
                            updated_context = apply_task_context_patch(
                                active_context,
                                patch,
                                specification_owned=bool(compiled_state),
                            )
                            unchanged = updated_context == active_context
                            if not unchanged:
                                active_context = updated_context
                            if active_context.get("goal") != old_goal:
                                stale_goal_warning_cleared: bool = True
                            if not unchanged and context_updater is not None:
                                context_updater(active_context, active_checkpoint)
                            from .tools.task_context import (
                                SPECIFICATION_OWNED_FIELDS as _SPEC_OWNED,
                            )

                            owned = (
                                [key for key in patch if key in _SPEC_OWNED]
                                if compiled_state
                                else []
                            )
                            # Persist the canonical schema argument.  The
                            # historical updated_fields summary remains
                            # accepted by replay validation, but is never
                            # emitted for new calls.
                            recorded: dict = {"content": patch}
                            if is_unwrapped_invoke_tool:
                                function["arguments"] = json.dumps(
                                    {
                                        "tool_name": TASK_CONTEXT_TOOL_NAME,
                                        "arguments": recorded,
                                    }
                                )
                            else:
                                function["arguments"] = json.dumps(recorded)
                            result: dict = (
                                {"status": "already persisted; respond now", "fields": list(patch)}
                                if unchanged
                                else {"status": "updated", "fields": list(patch)}
                            )
                            if verification_note:
                                result["verification_note"] = verification_note
                            if owned:
                                result["specification_fields_ignored"] = owned
                                result["specification_note"] = (
                                    "goal, acceptance_criteria and constraints are "
                                    "owned by task intake; patch only progress fields."
                                )
                            if rejected_git_facts:
                                result["project_facts_feedback"] = (
                                    "Ephemeral Git status entries were rejected from project_facts: "
                                    + "; ".join(rejected_git_facts)
                                    + ". Use git_state for the current Git snapshot; use decisions or blockers only when the entry describes a durable decision or an active issue."
                                )
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call.get("id"),
                                    "content": _message_content_to_text(result),
                                }
                            )
                            _append_tool_usage_event(
                                messages,
                                call,
                                result,
                                display_arguments={"content": "[task context patch]"},
                            )
                            record_progress(
                                {
                                    "type": "tool_outcome",
                                    "name": raw_name or "tool",
                                    "failed": False,
                                }
                            )
                            continue
                        if raw_name == GENERATE_PLAN_TOOL_NAME:
                            if mode != "plan" or not plan_path:
                                raise ValueError(
                                    "generate_plan is available only in Plan mode"
                                )
                            plan_text = args.get("plan")
                            if not isinstance(plan_text, str) or not plan_text.strip():
                                raise ValueError("plan must be a non-empty string")
                            import os
                            import tempfile
                            from pathlib import Path

                            plan_file = Path(plan_path)
                            plan_root = plan_file.parent.resolve()
                            if (
                                not plan_file.is_absolute()
                                or plan_file.name != "plan.md"
                            ):
                                raise ValueError(
                                    "plan path must be plan.md in the conversation working directory"
                                )
                            temporary_fd, temporary_name = tempfile.mkstemp(
                                prefix=".plan.md.", dir=plan_root
                            )
                            try:
                                with os.fdopen(
                                    temporary_fd, "w", encoding="utf-8"
                                ) as plan_output:
                                    plan_output.write(plan_text.rstrip() + "\n")
                                # Replacing the directory entry also replaces a
                                # pre-existing symlink instead of following it.
                                os.replace(temporary_name, plan_file)
                            except BaseException:
                                try:
                                    os.unlink(temporary_name)
                                except FileNotFoundError:
                                    pass
                                raise
                            result: dict = {"status": "written", "path": plan_path}
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call.get("id"),
                                    "content": _message_content_to_text(result),
                                }
                            )
                            _append_tool_usage_event(messages, call, result)
                            record_progress(
                                {
                                    "type": "tool_outcome",
                                    "name": raw_name,
                                    "failed": False,
                                }
                            )
                            continue
                        if raw_name == SEARCH_REPOSITORY_TOOL_NAME:
                            if mode != "plan" or not plan_path:
                                raise ValueError(
                                    "search_repository is available only in Plan mode"
                                )
                            query = args.get("query")
                            if not isinstance(query, str) or not query.strip():
                                raise ValueError("query must be a non-empty string")
                            from pathlib import Path

                            root = Path(plan_path).resolve().parent
                            target = (root / str(args.get("path", "."))).resolve()
                            if target != root and root not in target.parents:
                                raise ValueError(
                                    "search path must remain inside the conversation working directory"
                                )
                            if target.is_file():
                                candidates: list = [target]
                            elif target.is_dir():
                                ignored: set = {
                                    ".git",
                                    ".venv",
                                    "venv",
                                    "node_modules",
                                    "__pycache__",
                                }
                                candidates: list = [
                                    item
                                    for item in target.rglob("*")
                                    if item.is_file()
                                    and (
                                        item.resolve() == root
                                        or root in item.resolve().parents
                                    )
                                    and not ignored.intersection(
                                        item.relative_to(root).parts
                                    )
                                    and item.suffix.lower()
                                    in {
                                        ".py",
                                        ".md",
                                        ".txt",
                                        ".json",
                                        ".toml",
                                        ".yaml",
                                        ".yml",
                                        ".ts",
                                        ".tsx",
                                        ".js",
                                        ".go",
                                        ".rs",
                                        ".html",
                                        ".css",
                                    }
                                ]
                            else:
                                raise ValueError("search path does not exist")
                            matches: list = []
                            needle = query.casefold()
                            for candidate in candidates[:3000]:
                                try:
                                    for line_number, line in enumerate(
                                        candidate.read_text(
                                            encoding="utf-8"
                                        ).splitlines(),
                                        1,
                                    ):
                                        if needle in line.casefold():
                                            matches.append(
                                                {
                                                    "path": str(
                                                        candidate.relative_to(root)
                                                    ),
                                                    "line": line_number,
                                                    "text": line[:500],
                                                }
                                            )
                                            if len(matches) >= 100:
                                                break
                                except (OSError, UnicodeError):
                                    continue
                                if len(matches) >= 100:
                                    break
                            result: dict = {
                                "matches": matches,
                                "truncated": len(matches) >= 100,
                            }
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call.get("id"),
                                    "content": _message_content_to_text(result),
                                }
                            )
                            _append_tool_usage_event(messages, call, result)
                            record_progress(
                                {
                                    "type": "tool_outcome",
                                    "name": raw_name,
                                    "failed": False,
                                }
                            )
                            continue
                        if raw_name == SUBAGENT_MANAGE_TOOL_NAME and mode == "plan":
                            result: dict = {
                                "error": "subagent_manage is not available in Plan mode.",
                                "error_code": "plan_mode_read_only",
                            }
                        elif isinstance(raw_name, str) and raw_name.casefold() == "send_message":
                            result: dict = {
                                "error": "send_message is unavailable; use subagent_manage(action='send_message').",
                                "error_code": "tool_removed",
                            }
                        elif (
                            (
                                raw_name in tool_lookup.values()
                                or raw_name in _deferred_names
                                or is_unwrapped_invoke_tool
                            )
                            and tool_executor is not None
                        ):
                            failure_stage: str = "dispatch"
                            # Normalize "true"/"false" strings for boolean params
                            # and stringified JSON for object params
                            # (diff_cursor) before execution.
                            args = coerce_bool_strings(raw_name or "", args)
                            args = coerce_json_objects(raw_name or "", args)
                            result = tool_executor(raw_name, args)
                            if _is_target_validation_error(result) and not _schema_in_request(
                                raw_name, request_tools
                            ):
                                original_error = result
                                schema_feedback_targets.add(raw_name)
                                try:
                                    details = tool_executor(
                                        "get_tool_details",
                                        {"tool_name": raw_name},
                                    )
                                    if not _is_tool_result_failure({"content": details}):
                                        result = dict(original_error) if isinstance(original_error, dict) else {"error": original_error}
                                        result["tool_details"] = details
                                        result.setdefault("error_code", "target_validation_error")
                                    else:
                                        result = original_error
                                except Exception:
                                    result = original_error
                        elif raw_name and tool_executor is not None:
                            result: dict = {
                                "error": (
                                    f"'{raw_name}' is not an available tool. "
                                    "Use get_capabilities to discover available tools."
                                ),
                                "error_code": "unknown_tool",
                            }
                        else:
                            result: dict = {"error": "Unknown tool"}
                        if isinstance(result, dict) and "error" in result:
                            tool_error = str(result["error"] or "").strip()
                            MODEL_LOG.error(
                                "tool returned an error: tool=%s call_id=%s error=%s",
                                raw_name or "<unknown>",
                                call.get("id"),
                                tool_error or "<empty>",
                            )
                            if not tool_error:
                                result["error"] = "Tool failed without an error message"
                    except TimeoutError as exc:
                        timeout_message = str(exc).strip() or "Tool execution timed out"
                        MODEL_LOG.warning(
                            "tool execution timed out: tool=%s call_id=%s error=%s",
                            raw_name or "<unknown>",
                            call.get("id"),
                            timeout_message,
                        )
                        result: dict = {
                            "error": timeout_message,
                            "error_code": "tool_timeout",
                            "retryable": True,
                            "failure_stage": "dispatch",
                        }
                    except Exception as exc:
                        MODEL_LOG.exception(
                            "tool execution failed: tool=%s call_id=%s",
                            raw_name or "<unknown>",
                            call.get("id"),
                        )
                        result: dict = {"error": str(exc).strip() or type(exc).__name__}
                    effective_tool_name, nested_arguments, proxy_name = (
                        _extract_tool_call_info(call)
                    )
                    failed = _is_tool_result_failure({"content": result})
                    _is_category_rejection = (
                        isinstance(result, dict)
                        and result.get("error_code") == "capability_category_not_a_tool"
                    )
                    if (
                        failed
                        and isinstance(result, dict)
                        and not _is_category_rejection
                    ):
                        result = dict(result)
                        if failure_stage == "wrapper_validation":
                            result.setdefault("failure_stage", failure_stage)
                        error_text = str(result.get("error", "")).casefold()
                        if (
                            result.get("error_code")
                            in {"unknown_tool", "tool_not_found", "unknown_target"}
                            or "unknown tool" in error_text
                        ):
                            result["failure_stage"] = "dispatch"
                    if (
                        failed
                        and failure_stage == "dispatch"
                        and proxy_name == "invoke_tool"
                        and effective_tool_name
                        and not _is_category_rejection
                        and not (
                            isinstance(result, dict)
                            and result.get("error_code") == "schema_feedback_required"
                        )
                    ):
                        retry_key: tuple = (
                            effective_tool_name,
                            _retry_key_arguments(effective_tool_name, nested_arguments),
                        )
                        error_code = (
                            result.get("error_code")
                            if isinstance(result, dict)
                            else None
                        )
                        increment = (
                            2
                            if _failure_is_strict(result)
                            else 1
                        )
                        if not _failure_is_strict(result):
                            # Non-strict failures are scoped to the workspace
                            # epoch, matching _history_retry_state.
                            retry_key = (*retry_key, workspace_state_epoch)
                        failed_nested_calls[retry_key] = min(
                            2, failed_nested_calls.get(retry_key, 0) + increment
                        )
                        if isinstance(result, dict) and (
                            error_code
                            in {"unknown_tool", "tool_not_found", "unknown_target"}
                            or "unknown tool" in str(result.get("error", "")).casefold()
                        ):
                            failed_nested_calls[(effective_tool_name, "*")] = 2
                    if (
                        isinstance(result, dict)
                        and not _is_category_rejection
                        and (
                            bool(result.get("error"))
                            or bool(result.get("error_code"))
                            or (isinstance(result.get("exit_code"), int) and result["exit_code"] != 0)
                            or str(result.get("status", "")).lower()
                            in {"error", "failed"}
                        )
                    ):
                        result = dict(result)
                        _ctf_action = (
                            str(nested_arguments.get("action", ""))
                            if isinstance(nested_arguments, dict)
                            and (effective_tool_name or "").casefold()
                            in {"git_manage", "mcp_nexus_native_git_manage"}
                            else None
                        ) or None
                        result["error_count"] = (
                            _consecutive_tool_failures(
                                messages,
                                effective_tool_name or raw_name or "tool",
                                action=_ctf_action,
                            )
                            + 1
                        )
                    model_result = normalize_tool_result_for_model(result)
                    # git_state is already injected into task_context each turn;
                    # strip it from the provider message to avoid 3× duplication.
                    _provider_model_result = model_result
                    if (
                        (effective_tool_name or "").casefold() == "git_manage"
                        and isinstance(model_result, dict)
                        and "git_state" in model_result
                    ):
                        _provider_model_result = {
                            k: v for k, v in model_result.items() if k != "git_state"
                        }
                    _raw_tool_content = _message_content_to_text(_provider_model_result)
                    # git_manage(action="diff") self-budgets its structured response
                    # (response_budgeted sentinel, ~24 KB cap with per-file previews).
                    # Never apply raw-string ingestion truncation to it — slicing
                    # serialized JSON mid-structure corrupts the result and hides
                    # changed/untracked paths from the model.
                    _is_budgeted_git_diff = (
                        (effective_tool_name or "").casefold()
                        in {"git_manage", "mcp_nexus_native_git_manage"}
                        and isinstance(model_result, dict)
                        and model_result.get("response_budgeted") is True
                    )
                    if _is_budgeted_git_diff:
                        _bounded_tool_content = _raw_tool_content
                    else:
                        _bounded_tool_content = _limit_tool_result_at_ingestion(
                            _raw_tool_content,
                            tool_name=effective_tool_name or raw_name or "",
                            tool_arguments=nested_arguments if isinstance(nested_arguments, dict) else {},
                            call_id=str(call.get("id") or ""),
                            session_workspace=(session_context or {}).get("session_workspace"),
                        )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id"),
                            "content": _bounded_tool_content,
                        }
                    )
                    _append_tool_usage_event(messages, call, model_result)
                    record_progress(
                        {
                            "type": "tool_outcome",
                            "name": effective_tool_name or raw_name or "tool",
                            "failed": failed,
                        }
                    )
                    # In-flight diff compaction: once a newer diff result exists,
                    # every older diff is superseded (the ledger kept the review
                    # verdict). Compact them NOW so an unbounded review loop
                    # cannot grow the transcript — do not wait for a commit.
                    if (
                        (effective_tool_name or "").casefold().endswith("git_manage")
                        and str((nested_arguments or {}).get("action") or "").casefold()
                        == "diff"
                    ):
                        _compacted_now = _compact_superseded_diff_results(messages)
                        if _compacted_now is not messages:
                            messages[:] = _compacted_now
                    # Post-commit history compaction: once a commit is verified,
                    # the full diff bodies it was based on are replaced with
                    # compact audit receipts. Only diffs BEFORE the commit are
                    # touched; the commit result and trailing diffs stay intact.
                    if not failed and isinstance(result, dict):
                        _committed_action = str(
                            (nested_arguments or {}).get("action")
                            or (nested_arguments or {}).get("operation")
                            or ""
                        ).casefold()
                        if (
                            (effective_tool_name or "").casefold().endswith("git_manage")
                            and _committed_action in {"commit", "create_commit"}
                            and result.get("exit_code") == 0
                            and str(result.get("outcome") or "").casefold()
                            != "already_clean"
                        ):
                            _compact_committed_diff_history(
                                messages, str(call.get("id") or "")
                            )
                    auto_patch = _maybe_auto_record_context(
                        effective_tool_name or raw_name or "tool",
                        result if isinstance(result, dict) else {"result": result},
                        active_context,
                        failed=failed,
                        tool_arguments=nested_arguments,
                    )
                    reconciliation_patch = _reconcile_available_tool_blockers(
                        active_context,
                        effective_tool_name or raw_name or "tool",
                        result,
                        failed=failed,
                        proxy_name=proxy_name,
                    )
                    if reconciliation_patch:
                        auto_patch: dict = {
                            **(auto_patch or {}),
                            **reconciliation_patch,
                        }
                    if auto_patch:
                        from .tools.task_context import apply_task_context_patch

                        old_goal = active_context.get("goal")
                        active_context = apply_task_context_patch(
                            active_context,
                            auto_patch,
                            application_managed=True,
                            specification_owned=bool(compiled_state),
                        )
                        if active_context.get("goal") != old_goal:
                            stale_goal_warning_cleared: bool = True
                        if context_updater is not None:
                            context_updater(active_context, active_checkpoint)
                    if not failed:
                        _state_tool = effective_tool_name or raw_name or "tool"
                        workspace_state_epoch = _advance_state_epoch(
                            workspace_state_epoch,
                            reviewed_diffs,
                            _state_tool,
                            nested_arguments,
                        )
                        _read_key = _read_cache_key(
                            _state_tool, nested_arguments, workspace_state_epoch
                        )
                        if _read_key is not None:
                            read_cache.setdefault(_read_key, str(call.get("id") or ""))
                    # Deferred-tool promotion: when the model inspects a deferred
                    # tool via get_tool_details, add its schema to litellm_tools so
                    # it appears in tools[] and is dispatchable on the next request.
                    # (tools[] is byte-stable within a turn; promotion intentionally
                    # changes it between turns.)
                    if (
                        (effective_tool_name or "").casefold() == "get_tool_details"
                        and not failed
                        and isinstance(result, dict)
                        and mode == "agent"
                    ):
                        _inspected = str(result.get("tool_name") or "").strip()
                        if _inspected in _deferred_names:
                            # Sticky: an inspected tool is never demoted again in
                            # this session (keeps the tools[] prefix stable).
                            _sticky_promote(_session_key, {_inspected})
                            if _inspected == "git_manage":
                                # The inspected (full) schema is what the model saw.
                                _sticky_promote(_session_key, {GIT_ADVANCED_MARKER})
                            _promoted_schema = _promote_deferred_schema(
                                _inspected, litellm_tools
                            )
                            if _promoted_schema is not None:
                                litellm_tools.append(_promoted_schema)
                                litellm_tools.sort(
                                    key=lambda t: t.get("function", {}).get("name", "")
                                )
                            _deferred_names.discard(_inspected)
                    # Post-get_capabilities schema merge removed: litellm_tools is
                    # already complete from the start (NativeToolClient.tool_schemas
                    # now returns the full set immediately), so no JIT merge needed.
                # Refresh task context from the canonical store after every tool
                # batch so the next model request never decides with stale
                # runtime state (e.g., git_state updated by this batch). Mirrors
                # the steering-branch refresh above.
                if task_context_provider is not None:
                    task_context, context_checkpoint = task_context_provider()
                    active_context = normalize_context(task_context)
                    active_checkpoint = context_checkpoint
                # When the assistant committed (or performed another single
                # mutating op) AND included inline narration, we can skip the
                # extra model round-trip and return immediately.  This is safe
                # because _is_terminal_tool_batch only fires when the tool
                # already succeeded (result is in `messages`) and the assistant
                # already wrote the final sentence.
                # Without narration the same exit is taken only for a lone
                # successful git commit answering a simple git request ("commit
                # all"): the verified summary is then the whole answer.
                _bare_commit_turn = False
                if not assistant_content and len(message.get("tool_calls") or []) == 1:
                    _bare_call = (message.get("tool_calls") or [{}])[0]
                    _bare_name, _bare_args, _ = _extract_tool_call_info(_bare_call)
                    _bare_action = str(
                        (_bare_args or {}).get("action")
                        or (_bare_args or {}).get("operation")
                        or ""
                    ).casefold()
                    _last_user = next(
                        (
                            m.get("content")
                            for m in reversed(messages)
                            if m.get("role") == "user" and isinstance(m.get("content"), str)
                            and not m["content"].startswith("[System]")
                        ),
                        "",
                    )
                    _bare_commit_turn = (
                        _bare_name.casefold().endswith("git_manage")
                        and _bare_action in {"commit", "create_commit"}
                        and is_simple_task(_last_user)
                        and _is_terminal_tool_batch(
                            message, messages, allow_empty_content=True
                        )
                        and _extract_commit_summary(
                            messages, str(_bare_call.get("id") or "")
                        )
                        is not None
                    )
                if (
                    assistant_content and _is_terminal_tool_batch(message, messages)
                ) or _bare_commit_turn:
                    _term_call = (message.get("tool_calls") or [{}])[0]
                    _term_call_id = str(_term_call.get("id") or "")
                    _term_name, _term_args, _ = _extract_tool_call_info(_term_call)
                    _term_action = str(
                        (_term_args or {}).get("action")
                        or (_term_args or {}).get("operation")
                        or ""
                    ).casefold()
                    _is_terminal_push = (
                        _term_name.casefold().endswith("git_manage")
                        and _term_action in {"push", "pull", "fetch"}
                    )
                    _summary = (
                        _extract_push_summary(messages, _term_call_id)
                        if _is_terminal_push
                        else _extract_commit_summary(messages, _term_call_id)
                    )
                    final_content = _summary or assistant_content
                    # Never mutate the previous assistant tool-call message in
                    # place — that rewrites history before its tool result and
                    # corrupts message ordering. Append the fast-path summary as
                    # a NEW assistant turn after the tool result instead. The
                    # DB layer syncs it as an assistant_message event
                    # (_event_type_for_message); status_change is written by
                    # update_job on the real transition.
                    messages.append({
                        "role": "assistant",
                        "content": final_content,
                        **assistant_metadata,
                    })
                    record_progress({"type": "assistant_message", "content": final_content})
                    record_progress({
                        "type": "status_change",
                        "new_status": "completed",
                        "output": final_content,
                    })
                    return {
                        "status": "completed",
                        "history": messages,
                        "output": final_content,
                        "error": None,
                        "selected_model": selected_entry.get("id") if selected_entry else None,
                        "selected_model_fallback": bool(selected_index),
                    }
                continue
            content = message.get("content") if message else ""
            if not content:
                content = _fallback_response(messages)
        except Exception as exc:
            if _is_model_not_found_error(exc):
                return {
                    "status": "failed",
                    "history": messages,
                    "output": None,
                    "error": f"{MODEL_NOT_FOUND_ERROR}:{model}",
                }
            return {
                "status": "failed",
                "history": messages,
                "output": None,
                "error": str(exc) or type(exc).__name__,
            }

        reasoning = message.get("reasoning_content") if message else None
        final_message: dict = {
            "role": "assistant",
            "content": content,
            **assistant_metadata,
        }
        if "reasoning_content" in message and reasoning is not None:
            final_message["reasoning_content"] = reasoning
        messages.append(final_message)
        record_progress(
            {"type": "reasoning", "content": reasoning}
            if isinstance(reasoning, str) and reasoning
            else None
        )
        return {
            "status": "completed",
            "history": messages,
            "output": content,
            "error": None,
            "selected_model": selected_entry.get("id") if selected_entry else None,
            "selected_model_fallback": bool(selected_index),
        }
