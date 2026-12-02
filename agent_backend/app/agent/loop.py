"""Lightweight agent loop with optional LiteLLM integration."""

import json
import logging
import os
import re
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

class ConversationIntegrityError(ValueError):
    """Raised when conversation history violates tool call/result pairing or objective retention."""

MODEL_LOG = logging.getLogger("nexus.models")
from ..provider_logging import sanitize_provider_error, suppress_provider_output
from ..llm import normalize_litellm_api_base
from .execution_context import select_instruction_modules, select_task_tools
from .native_tool_registry import (
    CHANGE_MODE_TOOL_NAME,
    EXECUTION_REGISTRY_TOOL_NAME,
    GENERATE_PLAN_TOOL_NAME,
    NATIVE_TOOL_REGISTRY,
    QUESTION_TOOL_NAME,
    SEARCH_REPOSITORY_TOOL_NAME,
    SEND_MESSAGE_TOOL_NAME,
    SPAWN_SUBAGENT_TOOL_NAME,
    SPAWN_SUBAGENT_TOOL_SCHEMA,
    TASK_CONTEXT_TOOL_NAME,
)
from .toolset_tiers import build_deferred_tool_index, filter_to_tier1
from .skill_tiers import build_skills_index
from .tool_arg_coercion import coerce_bool_strings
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
from ..tools.lib.utils.tool_router import _ROUTER_ONLY_GUIDANCE

PROXY_NAMES = frozenset(
    {"get_capabilities", "get_tool_details", "invoke_tool"}
)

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

def _is_subagent_only_proxy_tool(name: Any) -> bool:
    """Return whether a tool reference targets a subagent-only Handy Coder tool."""
    if _normalize_tool_name(name) in {"invoke_tool", "get_tool_details"}:
        return True
    if not isinstance(name, str):
        return False
    try:
        qualified = json.loads(name)
    except (TypeError, ValueError):
        return False
    return (
        isinstance(qualified, list)
        and len(qualified) == 2
        and qualified[0] == "nexus"
        and qualified[1] in {"invoke_tool", "get_tool_details"}
    )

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
        if raw_name.casefold() == SEND_MESSAGE_TOOL_NAME:
            continue
        # The agent-facing tool contract is the local nexus-native registry.
        # Do not publish legacy Handy Coder aliases or wrapper entry points.
        if server_name.casefold() == "nexus":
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
        base, suffix = name, 2
        while name in used:
            tail = f"_{suffix}"
            name = f"{base[: 64 - len(tail)]}{tail}"
            suffix += 1
        used.add(name)
        lookup[name] = tool_id
        schema = item.get("inputSchema", item.get("input_schema"))
        description = item.get("description") or f"MCP tool {server_name}.{raw_name}"
        if description.startswith(_ROUTER_ONLY_GUIDANCE):
            continue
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

        # Strategy 1: Config Adjustment Attempt
        estimated_tokens = count()
        resolved_config_path = config_path or os.getenv(
            "NEXUS_CONFIG_PATH", os.path.join(os.getcwd(), "config.json")
        )

        from ..llm import auto_adjust_context_window, get_model_max_context

        resolved_model_id = model_id
        provider: str = ""
        model_name = model

        if not resolved_config_path or not os.path.exists(resolved_config_path):
            logger.warning(
                "Config file not found at %r; using default model maximums for %s.",
                resolved_config_path,
                model,
            )
        else:
            try:
                raw_cfg = json.loads(
                    Path(resolved_config_path).read_text(encoding="utf-8-sig")
                )
                if not isinstance(raw_cfg, dict):
                    raise ValueError("Config root must be a JSON object")
                llm_list = raw_cfg.get("llm", [])
                model_no_prefix = (
                    model.split("/")[-1]
                    if isinstance(model, str) and "/" in model
                    else model
                )
                for entry in llm_list:
                    if isinstance(entry, dict):
                        entry_model = entry.get("model")
                        entry_id = entry.get("id")
                        if resolved_model_id and entry_id == resolved_model_id:
                            provider = entry.get("provider", "")
                            model_name = entry_model or model
                            break
                        elif not resolved_model_id and (
                            entry_model in (model, model_no_prefix)
                            or entry_id in (model, model_no_prefix)
                        ):
                            resolved_model_id = entry_id
                            provider = entry.get("provider", "")
                            model_name = entry_model or model
                            break
                if not resolved_model_id and raw_cfg.get("selected_model"):
                    sel_id = raw_cfg.get("selected_model")
                    for entry in llm_list:
                        if isinstance(entry, dict) and entry.get("id") == sel_id:
                            if (
                                entry.get("model") in (model, model_no_prefix)
                                or not model
                            ):
                                resolved_model_id = sel_id
                                provider = entry.get("provider", "")
                                model_name = entry.get("model", model)
                                break
            except (json.JSONDecodeError, ValueError) as cfg_err:
                logger.error(
                    "Corrupted or invalid config JSON at %s; using safe defaults: %s",
                    resolved_config_path,
                    cfg_err,
                )
                provider: str = ""
                model_name = model
                resolved_model_id = model_id
            except Exception as cfg_err:
                logger.error(
                    "Failed to inspect config at %s; using safe defaults: %s",
                    resolved_config_path,
                    cfg_err,
                )
                provider: str = ""
                model_name = model
                resolved_model_id = model_id

        model_max = get_model_max_context(model_name, provider)
        if model_max is None and model != model_name:
            model_max = get_model_max_context(model, provider)

        if model_max is None:
            logger.info(
                "Unknown model %r (provider=%r); skipping config adjustment and proceeding to middle-out stripping.",
                model_name,
                provider,
            )
        elif limit >= model_max * 0.95:
            logger.info(
                "Context limit (%d) is already near or at model maximum (%d) for %r; skipping config adjustment.",
                limit,
                model_max,
                model_name,
            )
        elif not resolved_model_id:
            logger.info(
                "No model_id resolved for %r; skipping config adjustment and proceeding to middle-out stripping.",
                model_name,
            )
        elif not resolved_config_path or not os.path.exists(resolved_config_path):
            logger.info(
                "Config file unavailable at %r; skipping config adjustment and proceeding to middle-out stripping.",
                resolved_config_path,
            )
        else:
            new_limit = min(int(estimated_tokens * 1.2), model_max)
            if new_limit > limit:
                logger.info(
                    "Attempting to auto-adjust context window for %s from %d to %d (max: %d)",
                    resolved_model_id,
                    limit,
                    new_limit,
                    model_max,
                )
                success = auto_adjust_context_window(
                    resolved_config_path, resolved_model_id, new_limit
                )
                if success:
                    logger.info(
                        "Successfully adjusted context window for %s to %d tokens. Retrying with new limit.",
                        resolved_model_id,
                        new_limit,
                    )
                    try:
                        return _messages_within_context_limit(
                            model=model,
                            messages=messages,
                            limit=new_limit,
                            tools=tools,
                            config_path=resolved_config_path,
                            model_id=resolved_model_id,
                        )
                    except ValueError:
                        logger.warning(
                            "Pruning still failed after config adjustment. Falling back to middle-out stripping."
                        )
                        limit = new_limit
                else:
                    logger.warning(
                        "Auto-adjustment of context window for %s to %d failed or was rejected; falling back to middle-out stripping.",
                        resolved_model_id,
                        new_limit,
                    )
            else:
                logger.info(
                    "Calculated new_limit (%d) does not exceed current limit (%d); proceeding to middle-out stripping.",
                    new_limit,
                    limit,
                )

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

            logger.error(
                "Middle-out stripping failed to reduce context below limit: original_tokens=%d, final_tokens=%d, limit=%d, final_messages=%d. All remaining messages are protected and cannot be reduced further.",
                estimated_tokens,
                final_tokens,
                limit,
                len(stripped),
            )
            raise ValueError(
                f"{CONTEXT_LIMIT_ERROR}: request still requires {final_tokens} tokens "
                f"(limit {limit}, original {estimated_tokens}) after middle-out stripping; "
                "all remaining messages are protected and cannot be reduced further. "
                "Consider upgrading to a model with a larger context window."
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
                "Consider upgrading to a model with a larger context window."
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
                "Consider upgrading to a model with a larger context window."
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
) -> list[dict[str, Any]]:
    """Strip persisted UI and app metadata before sending a provider request.

    Provider-side prefix/KV caches depend on requests having a repeatable prompt
    prefix. Persisted fields such as ``model`` and ``system_type`` are not part
    of the chat message protocol and can both break gateways and change cache
    keys, so only standard message fields are sent.

    Tool results are bounded once at ingestion time (via _limit_tool_result_at_ingestion)
    before being stored in messages[]. _provider_messages is a pure metadata-stripping
    step that never modifies tool result content.
    """
    provider_messages: list[dict[str, Any]] = []
    seen_conversation: bool = False
    for message in messages:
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
    return provider_messages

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
    return _provider_messages(flattened)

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


def _has_spawned_subagents(
    messages: list[dict[str, Any]],
    active_context: dict[str, Any] | None = None,
) -> bool:
    """Determine whether any subagents have been spawned in context or message history."""
    if active_context and bool(active_context.get("subagents")):
        return True
    for message in messages:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict):
                tool_name, _args, _proxy = _extract_tool_call_info(call)
                if tool_name == SPAWN_SUBAGENT_TOOL_NAME:
                    return True
        func_call = message.get("function_call")
        if (
            isinstance(func_call, dict)
            and func_call.get("name") == SPAWN_SUBAGENT_TOOL_NAME
        ):
            return True
        if (
            message.get("role") == "tool_usage_event"
            and message.get("tool_name") == SPAWN_SUBAGENT_TOOL_NAME
        ):
            return True
        if (
            message.get("role") == "tool"
            and message.get("name") == SPAWN_SUBAGENT_TOOL_NAME
        ):
            return True
    return False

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

    if isinstance(outcome, dict):
        if outcome.get("isError") is True or outcome.get("is_error") is True:
            return True
        if outcome.get("error_code"):
            return True
        if bool(outcome.get("error")):
            return True
        status = str(outcome.get("status", "")).lower()
        if status in {"error", "failed", "timeout", "timed_out"}:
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

def _git_commit_policy_failure_key(arguments: dict[str, Any], result: dict[str, Any]) -> str:
    """Stable retry key for git_manage commit validation_failed — keyed on blocked files, not message."""
    blocked = sorted(
        str(f.get("path", f) if isinstance(f, dict) else f)
        for f in (result.get("blocked_files") or [])
    )
    return json.dumps(
        {"action": "commit", "repo_path": arguments.get("repo_path"), "blocked_files": blocked},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    )


def _canonical_arguments(arguments: dict[str, Any]) -> str:
    """Serialize arguments deterministically for failed-call retry checks."""
    return json.dumps(
        arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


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
    {"invalid_argument", "invalid_arguments", "target_validation_error", "unknown_tool", "tool_not_found", "unknown_target", "validation_failed"}
)


def _is_state_changing_tool(tool_name: str, arguments: dict[str, Any]) -> bool:
    """Return whether a successful call can change workspace or index state."""
    normalized = _normalize_tool_name(tool_name).casefold()
    if normalized in _STATE_CHANGING_TOOLS:
        return True
    if normalized in {"git_manage", "git_management"}:
        return str(arguments.get("action", "")).casefold() in _STATE_CHANGING_GIT_ACTIONS
    return False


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
            return content
    return content


def _history_retry_state(
    messages: list[dict[str, Any]],
) -> tuple[dict[tuple[Any, ...], int], int]:
    """Replay failures and advance an epoch after successful mutations."""
    results = {
        str(message.get("tool_call_id")): message
        for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id")
    }
    failed: dict[tuple[Any, ...], int] = {}
    epoch = 0
    last_git_state: str | None = None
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
            if (
                isinstance(result, dict)
                and result.get("error_code") == "validation_failed"
                and name == "git_manage"
                and isinstance(arguments, dict)
                and arguments.get("action") == "commit"
            ):
                _canon = _git_commit_policy_failure_key(arguments, result)
            else:
                _canon = _canonical_arguments(arguments)
            base = (name, _canon)
            key: tuple[Any, ...] = base if _failure_is_strict(result) else (*base, epoch)
            if failed_result:
                increment = 2 if _failure_is_strict(result) else 1
                failed[key] = min(2, failed.get(key, 0) + increment)
                if proxy == "invoke_tool" and isinstance(result, dict):
                    code = str(result.get("error_code", "")).casefold()
                    if code in {"unknown_tool", "tool_not_found", "unknown_target"}:
                        failed[(name, "*")] = 2
            else:
                for prior in list(failed):
                    if prior[:2] == base:
                        failed.pop(prior, None)
                git_state = result.get("git_state") if isinstance(result, dict) else None
                fingerprint = (
                    json.dumps(git_state, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                    if isinstance(git_state, dict) else None
                )
                if _is_state_changing_tool(name, arguments) or (
                    fingerprint is not None and fingerprint != last_git_state
                ):
                    epoch += 1
                if fingerprint is not None:
                    last_git_state = fingerprint
    return failed, epoch


def _active_failed_tool_operations(
    messages: list[dict[str, Any]],
) -> set[tuple[Any, ...]]:
    """Return failed operations without a later matching success."""
    failures, _epoch = _history_retry_state(messages)
    return set(failures)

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
                proxy_bases.add((name, _canonical_arguments(arguments)))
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
    message: dict[str, Any], messages: list[dict[str, Any]]
) -> bool:
    """Whether a tool turn can safely carry the user's final response.

    This intentionally accepts only a single successful state-changing task
    operation.  Reads, discovery, task-context writes, and mixed batches may
    still need a model turn to interpret their results.
    """
    content = message.get("content")
    calls = message.get("tool_calls") or []
    if not isinstance(content, str) or not content.strip() or len(calls) != 1:
        return False
    call = calls[0]
    if not isinstance(call, dict) or not call.get("id"):
        return False
    tool_name, args, _proxy = _extract_tool_call_info(call)
    action = str(args.get("action") or args.get("operation") or "").casefold()
    normalized_name = tool_name.casefold()
    mutating = (
        (normalized_name.endswith("git_manage") and action in {"commit", "create_commit", "delete", "remove", "move"})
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

    Returns 'Committed N file(s) [<sha7>]' or None if no SHA is found.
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
        pass
    sha: str | None = None
    file_count: int | None = None
    if isinstance(parsed, dict):
        sha = (
            str(parsed.get("sha") or parsed.get("commit") or parsed.get("commit_sha") or "").strip()
            or None
        )
        for fc_key in ("files_committed", "files_changed", "num_files"):
            if fc_key in parsed:
                try:
                    file_count = int(parsed[fc_key])
                except (TypeError, ValueError):
                    pass
                break
    if not sha:
        m = re.search(r'\b([0-9a-f]{7,40})\b', content or "")
        if m:
            sha = m.group(1)
    if not sha:
        return None
    parts = [f"Committed {file_count} file(s)" if file_count is not None else "Committed"]
    parts.append(f"[{sha[:7]}]")
    return " ".join(parts)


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
    if isinstance(modified, list):
        parts.append(f"modified={len(modified)}")
    untracked = git_state.get("untracked_files")
    if isinstance(untracked, list) and untracked:
        parts.append(f"untracked={len(untracked)}")
        shown = [str(p) for p in untracked[:10] if p]
        if shown:
            parts.append("[" + ", ".join(shown) + "]")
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
    if entry is not None:
        return {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": entry.get("description", ""),
                "parameters": deepcopy(entry.get("schema") or {}),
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

_MODULE_GREETING_TOKENS = frozenset({
    "hi", "hello", "hey", "howdy", "yo", "sup", "hiya",
    "thanks", "thank", "ok", "okay", "cool", "great", "good",
})

def _is_greeting_text(text: str) -> bool:
    """Module-level greeting check (mirrors the in-loop _is_greeting closure)."""
    _tokens = set(str(text).strip().lower().split())
    return bool(_tokens) and _tokens.issubset(_MODULE_GREETING_TOKENS)

def _strip_greeting_exchanges(messages: list[dict[str, Any]]) -> None:
    """Drop leading pure-greeting user/assistant pairs from a coding-request history.

    A greeting exchange is a user message whose tokens are all greeting tokens
    followed by a short conversational assistant reply (no tool_calls, no
    reasoning). Never drops the only exchange, never strips past a
    non-conforming pair, and mutates `messages` in place so the caller's
    reference stays valid.
    """
    while len(messages) > 2:
        user_msg = messages[0] if isinstance(messages[0], dict) else None
        if user_msg is None or user_msg.get("role") != "user":
            return
        if not _is_greeting_text(_message_content_to_text(user_msg.get("content"))):
            return
        if user_msg.get("tool_calls"):
            return
        reply = messages[1] if isinstance(messages[1], dict) else None
        if reply is None or reply.get("role") != "assistant":
            return
        if reply.get("tool_calls") or reply.get("reasoning_content"):
            return
        reply_text = _message_content_to_text(reply.get("content"))
        if len(reply_text) >= 200:
            return
        del messages[:2]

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
    model_usage_recorder: Callable[[Any, int | None, int | None], None] | None = None,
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
    context_updater: Callable[[dict[str, Any], int], None] | None = None,
    cancellation_checker: Callable[[], bool] | None = None,
    is_parent_agent: bool = False,
    spawn_subagent_callback: Callable[[dict[str, Any]], Any] | None = None,
    defer_user_messages_pending: Callable[[], bool] | None = None,
    wait_for_result_pending: Callable[[], bool] | None = None,
    execution_registry_callback: Callable[[dict[str, Any]], Any] | None = None,
    execution_registry_conversation_id: str | None = None,
    nexus_categories: list[str] | None = None,
    nexus_capability_map: dict[str, list[str]] | None = None,
    coordinator_working_path: str | None = None,
    mode: str | None = None,
    plan_path: str | None = None,
    mode_change_callback: Callable[[str], Any] | None = None,
    allow_subagents: bool = False,
    mode_provider: Callable[[], str] | None = None,
    thinking_level_updater: Callable[[str | None], Any] | None = None,
    stale_goal_warning_state_provider: Callable[[], bool] | None = None,
    compaction_trigger_ratio: float = 0.8,
    overflow_compaction_retries: int = 1,
    mcp_tool_schemas_provider: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run one agent cycle and return status/history/output."""
    # Legacy direct callers that identify a root coordinator retain that role;
    # persisted jobs pass their explicit mode from the worker.
    mode = mode or ("multiagent" if is_parent_agent else "agent")
    messages: list[dict[str, Any]] = history[:] if history else []
    from .context import normalize_context

    active_context = normalize_context(task_context)
    active_checkpoint = context_checkpoint
    # Initialize goal from the incoming prompt when the previous turn left it empty
    # (e.g., the session started with a greeting fast-path like "hi").
    _GREETING_TOKENS = frozenset({
        "hi", "hello", "hey", "howdy", "yo", "sup", "hiya",
        "thanks", "thank", "ok", "okay", "cool", "great", "good",
    })

    def _is_greeting(text: str) -> bool:
        _tokens = set(text.strip().lower().split())
        return bool(_tokens) and _tokens.issubset(_GREETING_TOKENS)

    _GIT_INTENT_KEYWORDS: frozenset[str] = frozenset({
        "commit", "diff", "stash", "branch", "push", "pull", "merge",
        "rebase", "checkout", "add", "git",
        "status", "log", "blame", "repository",
    })

    def _has_git_intent(text: str) -> bool:
        return bool(set(text.lower().split()) & _GIT_INTENT_KEYWORDS)

    _stale_warning_suppressed = False
    if not active_context.get("goal") and context_updater is not None:
        _goal_candidate: str | None = None
        if prompt and prompt.strip() and not _is_greeting(prompt):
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
                if isinstance(_msg_text, str) and _msg_text.strip() and not _is_greeting(_msg_text):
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
        _is_greeting(prompt)
        and not active_context.get("goal")
        and not active_context.get("pending_work")
        and not active_context.get("blockers")
        and not active_context.get("acceptance_criteria")
        and mode == "agent"
    )
    has_spawned_subagents = _has_spawned_subagents(messages, active_context)
    # A coding request following a pure greeting exchange should not carry the
    # dead greeting pair in its history (wasted tokens, no task relevance).
    if not _is_greeting_turn:
        _strip_greeting_exchanges(messages)
    # Detect whether git_manage is available so TASK CONTEXT MANAGEMENT is kept
    # stable across all requests (not conditionally injected per turn).
    _has_git_manage: bool = bool(
        (mcp_tools and any("git_manage" in t for t in mcp_tools))
        or (mcp_tool_schemas and any("git_manage" in s.get("name", "") for s in mcp_tool_schemas))
        or "git_manage" in NATIVE_TOOL_REGISTRY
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
    if _is_greeting_turn:
        run_agent_prompt = "You are NEXUS, a coding assistant. Reply briefly and conversationally."
    elif mode == "agent":
        run_agent_prompt = select_instruction_modules(
            agent_prompt,
            task_text=initial_task_text,
            mode=mode,
            task_context=active_context,
            has_spawned_subagents=(
                has_spawned_subagents if mode == "multiagent" else False
            ),
            has_git_manage=_has_git_manage,
        )
    else:
        run_agent_prompt = agent_prompt
    # History persists across coordinator re-entry within the same job, so it
    # also serves as the durable record of failed nested calls.
    failed_nested_calls = _failed_nested_call_keys(messages)
    _, workspace_state_epoch = _history_retry_state(messages)
    first_main_request_pending = (
        is_parent_agent
        if first_main_request_pending is None
        else bool(
            first_main_request_pending
            and (is_parent_agent or mode in {"agent", "plan"})
        )
    )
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
        if mode in {"agent", "multiagent"}:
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
            if not (mode in {"agent", "multiagent"} and name == QUESTION_TOOL_NAME)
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
    mode_tool: dict = {
        "type": "function",
        "function": {
            "name": CHANGE_MODE_TOOL_NAME,
            "description": NATIVE_TOOL_REGISTRY[CHANGE_MODE_TOOL_NAME]["description"],
            "parameters": deepcopy(
                NATIVE_TOOL_REGISTRY[CHANGE_MODE_TOOL_NAME]["schema"]
            ),
        },
    }
    if mode == "plan" and mode_change_callback is not None:
        litellm_tools.append(mode_tool)
        tool_lookup[CHANGE_MODE_TOOL_NAME] = CHANGE_MODE_TOOL_NAME
    if is_parent_agent and mode == "multiagent":
        litellm_tools.append(
            {
                "type": "function",
                "function": {
                    "name": EXECUTION_REGISTRY_TOOL_NAME,
                    "description": NATIVE_TOOL_REGISTRY[EXECUTION_REGISTRY_TOOL_NAME][
                        "description"
                    ],
                    "parameters": deepcopy(
                        NATIVE_TOOL_REGISTRY[EXECUTION_REGISTRY_TOOL_NAME]["schema"]
                    ),
                },
            }
        )
        tool_lookup[EXECUTION_REGISTRY_TOOL_NAME] = EXECUTION_REGISTRY_TOOL_NAME
        # Coordinators retain their assembled tools and may delegate bounded tasks.
        coordinator_schema = deepcopy(SPAWN_SUBAGENT_TOOL_SCHEMA)
        category_note: str = (
            " Choose relevant capability categories to guide the child's work; "
            "the child receives and calls native tools directly. Wait for child completion and "
            "report only its actual result or failure."
        )
        if coordinator_working_path:
            coordinator_schema["properties"]["working_path"]["default"] = (
                coordinator_working_path
            )
            coordinator_schema["properties"]["working_path"]["description"] = (
                "Absolute working directory for the child. Use the coordinator's "
                f"backend working directory: {coordinator_working_path}."
            )
        litellm_tools.append(
            {
                "type": "function",
                "function": {
                    "name": SPAWN_SUBAGENT_TOOL_NAME,
                    "description": "Start a child agent. wait_for_result=true pauses the parent until its report is available; defer_user_messages=true lets tools continue while withholding assistant replies. At least one must be true."
                    + category_note,
                    "parameters": coordinator_schema,
                },
            }
        )
        tool_lookup[SPAWN_SUBAGENT_TOOL_NAME] = SPAWN_SUBAGENT_TOOL_NAME
    elif allow_subagents and mode == "agent":
        coordinator_schema = deepcopy(SPAWN_SUBAGENT_TOOL_SCHEMA)
        if coordinator_working_path:
            coordinator_schema["properties"]["working_path"]["default"] = (
                coordinator_working_path
            )
        litellm_tools.append(
            {
                "type": "function",
                "function": {
                    "name": SPAWN_SUBAGENT_TOOL_NAME,
                    "description": "Delegate a bounded task to a subagent. Use when delegation improves execution; direct work remains available.",
                    "parameters": coordinator_schema,
                },
            }
        )
        tool_lookup[SPAWN_SUBAGENT_TOOL_NAME] = SPAWN_SUBAGENT_TOOL_NAME
    if mode in {"agent", "plan"}:
        litellm_tools: list = [
            item
            for item in litellm_tools
            if item.get("function", {}).get("name") != EXECUTION_REGISTRY_TOOL_NAME
        ]
        tool_lookup.pop(EXECUTION_REGISTRY_TOOL_NAME, None)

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
            if mode in {"agent", "multiagent"}:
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
    if mode in {"agent", "multiagent"}:
        _recent_user_text = " ".join(
            str(m.get("content") or "")
            for m in messages[-5:]
            if isinstance(m, dict) and m.get("role") == "user"
        )
        _git_exceptions: frozenset[str] = (
            frozenset({"git_manage"})
            if (_has_git_intent(prompt or "") or _has_git_intent(_recent_user_text))
            else frozenset()
        )
        _tier1_names = {t.get("function", {}).get("name") for t in litellm_tools}
        litellm_tools = filter_to_tier1(litellm_tools, exceptions=_git_exceptions)
        _removed = _tier1_names - {t.get("function", {}).get("name") for t in litellm_tools}
        # Deferred discovery must come from the FULL registered catalog (native
        # registry + MCP schemas), not just Tier-2 removals from the already
        # filtered payload — otherwise registered tools that select_task_tools
        # or the tier filter dropped (skills_manage, run_tests, search_text,
        # read_files) are undiscoverable and get_tool_details promotion can't
        # re-advertise them.
        _registered_names: set[str] = set(NATIVE_TOOL_REGISTRY)
        for _schema_item in (mcp_tool_schemas or []):
            _reg_name = _schema_item.get("name") if isinstance(_schema_item, dict) else None
            if isinstance(_reg_name, str) and _reg_name:
                _registered_names.add(_reg_name)
        _final_names = {t.get("function", {}).get("name") for t in litellm_tools}
        _actually_deferred = frozenset(
            n for n in (_registered_names | _tier1_names) - _final_names if n
        )
        # Keep tool_lookup entries for deferred tools: the dispatch gate
        # requires raw_name in tool_lookup.values(), so popping here would make
        # a get_tool_details-inspected tool permanently undispatchable.
        _deferred_names: set[str] = set(_actually_deferred)
        _deferred_index = build_deferred_tool_index(_actually_deferred)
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
        CHANGE_MODE_TOOL_NAME,
        EXECUTION_REGISTRY_TOOL_NAME,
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
                CHANGE_MODE_TOOL_NAME,
                EXECUTION_REGISTRY_TOOL_NAME,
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
            if (
                is_parent_agent
                and wait_for_result_pending
                and wait_for_result_pending()
            ):
                record_progress()
                return {
                    "status": "waiting_for_children",
                    "history": messages,
                    "output": None,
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
                tool_result_preview_chars=tool_result_preview_chars,
                effective_request_limit=effective_limit_for_compaction,
                compaction_trigger_ratio=compaction_trigger_ratio,
            )
            if context_updater is not None:
                context_updater(active_context, active_checkpoint)
            last_error: Exception | None = None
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
                    # update_task_context stays in the stable litellm_tools list
                    # (KV-cache contract) but is filtered OUT of the per-request
                    # payload until the first task-execution tool result exists —
                    # matching the TASK CONTEXT MANAGEMENT prompt rule.  Blocked
                    # when: no outcome yet AND no blockers to persist AND the
                    # goal is not stale (stale-goal turns need context updates).
                    # Never strip below a minimal viable surface: a request with
                    # zero tools is unusable (the model cannot discover or execute
                    # anything), so keep the tool in that degenerate case.
                    if (
                        request_tools
                        and not _is_greeting_turn
                        and not (
                            task_execution_outcome_seen
                            or bool(active_context.get("blockers"))
                            or _stale_goal_active
                        )
                        and len(request_tools) > 1
                    ):
                        request_tools = [
                            item for item in request_tools
                            if item.get("function", {}).get("name") != TASK_CONTEXT_TOOL_NAME
                        ]
                    # Freeze the FINAL per-turn tool surface so consecutive
                    # requests share a byte-identical tools[] prefix. The gate
                    # above is dynamic (widens after the first task outcome), so
                    # freezing must happen here, after it — matching how the
                    # prompt is frozen for Layer-1 cache stability.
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
                    )
                    request_messages = _prune_superseded_tool_attempts(request_messages)
                    request_messages = _prune_duplicate_tool_calls(request_messages)
                    request_messages = _strip_internal_meta_tool_turns(request_messages)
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
                                    _fn = ((_call.get("function") or {}).get("name") or "")
                                    if _fn.casefold() == "git_manage":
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
                            and not (_last_msg_is_git_tool and k == "git_state")
                            and not (_has_recent_commit and k == "completed_work")
                        }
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
                    )
                    validate_conversation_history(
                        request_messages, task_context=active_context
                    )
                    completion_kwargs["messages"] = request_messages
                    def _auto_effort() -> str:
                        # Escalate to high on any active tool failure
                        if _active_failed_tool_operations(messages):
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

                    if _is_greeting_turn:
                        # Greeting turns are one-shot conversational replies — no
                        # reasoning overhead (audit target: ≤80-token greeting).
                        completion_kwargs["reasoning_effort"] = "none"
                    elif thinking_level == "none":
                        completion_kwargs["think"] = False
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
                    while True:
                        with suppress_provider_output():
                            try:
                                response = completion(**completion_kwargs)
                                break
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
                                    )
                                    completion_kwargs["messages"] = request_messages
                                else:
                                    raise
                    if model_usage_recorder is not None:
                        usage = (
                            response.get("usage", {})
                            if isinstance(response, dict)
                            else getattr(response, "usage", {})
                        )
                        if hasattr(usage, "model_dump"):
                            usage = usage.model_dump()
                        prompt_count = (
                            usage.get("prompt_tokens", usage.get("input_tokens"))
                            if isinstance(usage, dict)
                            else None
                        )
                        completion_count = (
                            usage.get("completion_tokens", usage.get("output_tokens"))
                            if isinstance(usage, dict)
                            else None
                        )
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
                        model_usage_recorder(
                            request_id,
                            int(prompt_count) if prompt_count is not None else None,
                            int(completion_count)
                            if completion_count is not None
                            else estimated_output,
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
                    MODEL_LOG.error(
                        "model=%s provider=%s request failed: %s: %s",
                        entry.get("id", entry.get("model")),
                        entry.get("provider"),
                        type(exc).__name__,
                        sanitize_provider_error(exc, (api_key,) if api_key else ()),
                    )
            else:
                assert last_error is not None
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
            deferred_pending = bool(
                defer_user_messages_pending and defer_user_messages_pending()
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
            deferred_spawn_requested: bool = False
            if mode != "plan" and (is_parent_agent or allow_subagents):
                for call in tool_calls:
                    function = call.get("function", {})
                    function_name = function.get("name")
                    raw_name = resolve_provider_tool_name(function_name)
                    if raw_name != SPAWN_SUBAGENT_TOOL_NAME:
                        continue
                    try:
                        spawn_args = json.loads(function.get("arguments") or "{}")
                    except (TypeError, ValueError):
                        continue
                    if isinstance(spawn_args, dict) and (
                        spawn_args.get("wait_for_result", True)
                        or spawn_args.get("defer_user_messages", False)
                    ):
                        deferred_spawn_requested: bool = True
                        break
            suppress_assistant_text = deferred_pending or deferred_spawn_requested
            if tool_calls:
                assistant_message = dict(message)
                assistant_message.setdefault("role", "assistant")
                assistant_content = assistant_message.pop("content", None)
                if suppress_assistant_text:
                    assistant_message.pop("reasoning_content", None)
                assistant_message.update(assistant_metadata)
                messages.append(assistant_message)
                reasoning = message.get("reasoning_content")
                record_progress(
                    {"type": "reasoning", "content": reasoning}
                    if not suppress_assistant_text
                    and isinstance(reasoning, str)
                    and reasoning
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
                        if _normalize_tool_name(
                            raw_name
                        ) == "invoke_tool" or _is_proxy_tool_reference(raw_name):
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
                                    _canonical_arguments(args),
                                )
                                retry_limit = (
                                    1 if raw_name in NATIVE_TOOL_REGISTRY else 2
                                )
                                if max(
                                    failed_nested_calls.get(
                                        (raw_name, _canonical_arguments(args)), 0
                                    ),
                                    failed_nested_calls.get(
                                        (raw_name, _canonical_arguments(args), workspace_state_epoch), 0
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
                                    continue
                        elif (
                            raw_name
                            and (
                                raw_name in tool_lookup.values()
                                or raw_name in NATIVE_TOOL_REGISTRY
                            )
                            and (
                                (raw_name, _canonical_arguments(args))
                                in _active_failed_tool_operations(messages)
                                or (
                                    raw_name,
                                    _canonical_arguments(args),
                                    workspace_state_epoch,
                                )
                                in _active_failed_tool_operations(messages)
                            )
                        ):
                            result = {
                                "error_code": "duplicate_failed_call",
                                "error": "This operation already failed with identical arguments in the active task.",
                                "hint": "Correct the arguments or inspect the prior result before trying again.",
                            }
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
                            updated_context = apply_task_context_patch(active_context, patch)
                            unchanged = updated_context == active_context
                            if not unchanged:
                                active_context = updated_context
                            if active_context.get("goal") != old_goal:
                                stale_goal_warning_cleared: bool = True
                            if active_context.get("subagents"):
                                has_spawned_subagents: bool = True
                            if not unchanged and context_updater is not None:
                                context_updater(active_context, active_checkpoint)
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
                        if raw_name == CHANGE_MODE_TOOL_NAME:
                            target_mode = args.get("mode")
                            if (
                                mode != "plan"
                                or target_mode not in {"agent", "multiagent"}
                                or mode_change_callback is None
                            ):
                                raise ValueError(
                                    "mode change is unavailable or invalid"
                                )
                            if mode == "plan":
                                latest_question: tuple[str, str] | None = None
                                for message_index in range(len(messages) - 1, -1, -1):
                                    item = messages[message_index]
                                    if (
                                        not isinstance(item, dict)
                                        or item.get("role") != "assistant"
                                    ):
                                        continue
                                    for question_call in item.get("tool_calls", []):
                                        question_name, question_args, _ = (
                                            _extract_tool_call_info(question_call)
                                        )
                                        if question_name != QUESTION_TOOL_NAME:
                                            continue
                                        question_text = question_args.get(
                                            "question", ""
                                        )
                                        question_text = (
                                            question_text
                                            if isinstance(question_text, str)
                                            else ""
                                        )
                                        question_response = next(
                                            (
                                                str(later.get("content", ""))
                                                .strip()
                                                .casefold()
                                                for later in messages[
                                                    message_index + 1 :
                                                ]
                                                if isinstance(later, dict)
                                                and later.get("role") == "tool"
                                                and str(later.get("tool_call_id") or "")
                                                == str(question_call.get("id") or "")
                                            ),
                                            "",
                                        )
                                        latest_question: tuple = (
                                            question_text.casefold(),
                                            question_response,
                                        )
                                        break
                                    if latest_question is not None:
                                        break
                                question_text, approval_response = latest_question or (
                                    "",
                                    "",
                                )
                                approval_question = any(
                                    word in question_text
                                    for word in (
                                        "approv",
                                        "implement",
                                        "proceed",
                                        "continue",
                                    )
                                )
                                approval = approval_response in {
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
                                if not approval_question or not approval:
                                    raise ValueError(
                                        "Plan mode requires explicit user approval through the question flow before implementation"
                                    )
                            mode_change_callback(target_mode)
                            result: dict = {
                                "status": "mode_changed",
                                "mode": target_mode,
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
                            return {
                                "status": "mode_changed",
                                "mode": target_mode,
                                "history": messages,
                                "output": None,
                                "error": None,
                            }
                        if (
                            raw_name == SPAWN_SUBAGENT_TOOL_NAME
                            and mode != "plan"
                            and (is_parent_agent or allow_subagents)
                        ):
                            if "blocking" in args:
                                raise ValueError(
                                    "blocking is no longer supported; use wait_for_result and defer_user_messages"
                                )
                            if spawn_subagent_callback is None:
                                raise ValueError("subagent execution is unavailable")
                            goal = args.get("goal")
                            categories = args.get("categories")
                            working_path = (
                                args.get("working_path") or coordinator_working_path
                            )
                            effort = args.get("thinking_level")
                            wait_for_result = args.get("wait_for_result", True)
                            defer_user_messages = args.get("defer_user_messages", False)
                            if not isinstance(goal, str) or not goal.strip():
                                raise ValueError("goal must be a non-empty string")
                            if not isinstance(categories, list) or not all(
                                isinstance(item, str) and item.strip()
                                for item in categories
                            ):
                                raise ValueError(
                                    "categories must be an array of category names"
                                )
                            if not isinstance(working_path, str) or not working_path:
                                raise ValueError(
                                    "working_path must be an absolute path"
                                )
                            from pathlib import Path

                            if not Path(working_path).is_absolute():
                                raise ValueError(
                                    "working_path must be an absolute path"
                                )
                            if effort not in {"none", "low", "medium", "high"}:
                                raise ValueError(
                                    "thinking_level must be none, low, medium, or high"
                                )
                            if not isinstance(wait_for_result, bool) or not isinstance(
                                defer_user_messages, bool
                            ):
                                raise ValueError(
                                    "wait_for_result and defer_user_messages must be booleans"
                                )
                            if not wait_for_result and not defer_user_messages:
                                raise ValueError(
                                    "at least one of wait_for_result and defer_user_messages must be true"
                                )
                            result = spawn_subagent_callback(
                                {
                                    "goal": goal.strip(),
                                    "categories": categories,
                                    "working_path": working_path,
                                    "thinking_level": effort,
                                    "wait_for_result": wait_for_result,
                                    "defer_user_messages": defer_user_messages,
                                }
                            )
                            has_spawned_subagents: bool = True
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
                                    "failed": False,
                                }
                            )
                            continue
                        if raw_name == EXECUTION_REGISTRY_TOOL_NAME:
                            if execution_registry_callback is None:
                                raise ValueError("execution_registry_unavailable")
                            provided_conv_id = args.get("conversation_id")
                            if provided_conv_id is None:
                                resolved_conv_id = execution_registry_conversation_id
                            elif provided_conv_id != execution_registry_conversation_id:
                                raise ValueError("invalid_conversation_id")
                            else:
                                resolved_conv_id = provided_conv_id
                            if not resolved_conv_id:
                                raise ValueError("invalid_conversation_id")
                            resolved_args = dict(args)
                            resolved_args["conversation_id"] = resolved_conv_id
                            result = execution_registry_callback(resolved_args)
                            if isinstance(result, dict) and result.get("error"):
                                tool_result = dict(result)
                                tool_result["error_count"] = (
                                    _consecutive_tool_failures(
                                        messages, raw_name or "tool"
                                    )
                                    + 1
                                )
                            else:
                                tool_result = result
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call.get("id"),
                                    "content": _message_content_to_text(tool_result),
                                }
                            )
                            _append_tool_usage_event(messages, call, tool_result)
                            record_progress(
                                {
                                    "type": "tool_outcome",
                                    "name": raw_name,
                                    "failed": _is_tool_result_failure(
                                        {"content": tool_result}
                                    ),
                                }
                            )
                            continue
                        if raw_name == SEND_MESSAGE_TOOL_NAME:
                            result: dict = {
                                "error": "send_message is unavailable; use assistant replies for user messages.",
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
                            # (open-weight models) before execution.
                            args = coerce_bool_strings(raw_name or "", args)
                            result = tool_executor(raw_name, args)
                            if _is_target_validation_error(result):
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
                            _canonical_arguments(nested_arguments),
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
                            active_context, auto_patch, application_managed=True
                        )
                        if active_context.get("goal") != old_goal:
                            stale_goal_warning_cleared: bool = True
                        if context_updater is not None:
                            context_updater(active_context, active_checkpoint)
                    if not failed and (
                        _is_state_changing_tool(
                            effective_tool_name or raw_name or "tool", nested_arguments
                        )
                        or (isinstance(result, dict) and isinstance(result.get("git_state"), dict))
                    ):
                        workspace_state_epoch += 1
                    # Deferred-tool promotion: when the model inspects a deferred
                    # tool via get_tool_details, add its schema to litellm_tools so
                    # it appears in tools[] and is dispatchable on the next request.
                    # (tools[] is byte-stable within a turn; promotion intentionally
                    # changes it between turns.)
                    if (
                        (effective_tool_name or "").casefold() == "get_tool_details"
                        and not failed
                        and isinstance(result, dict)
                    ):
                        _inspected = str(result.get("tool_name") or "").strip()
                        if _inspected in _deferred_names:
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
                if wait_for_result_pending and wait_for_result_pending():
                    record_progress()
                    return {
                        "status": "waiting_for_children",
                        "history": messages,
                        "output": None,
                        "error": None,
                    }
                deferred_pending = bool(
                    defer_user_messages_pending and defer_user_messages_pending()
                )
                # When the assistant committed (or performed another single
                # mutating op) AND included inline narration, we can skip the
                # extra model round-trip and return immediately.  This is safe
                # because _is_terminal_tool_batch only fires when the tool
                # already succeeded (result is in `messages`) and the assistant
                # already wrote the final sentence.
                if assistant_content and _is_terminal_tool_batch(message, messages):
                    _term_call_id = str((message.get("tool_calls") or [{}])[0].get("id") or "")
                    _commit_summary = _extract_commit_summary(messages, _term_call_id)
                    final_content = _commit_summary or assistant_content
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
            if wait_for_result_pending and wait_for_result_pending():
                record_progress()
                return {
                    "status": "waiting_for_children",
                    "history": messages,
                    "output": None,
                    "error": None,
                }
            if deferred_pending:
                record_progress()
                return {
                    "status": "waiting_for_children",
                    "history": messages,
                    "output": None,
                    "error": None,
                }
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
