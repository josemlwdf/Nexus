"""Configuration loading for Nexus backend."""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .provider_logging import (
    provider_exception_chain,
    provider_request_context,
    sanitize_provider_error,
    suppress_provider_output,
)
from .llm import normalize_litellm_api_base

MODEL_LOG = logging.getLogger("nexus.models")

@dataclass(slots=True)
class RuntimeConfig:
    """Runtime configuration values used by the application."""

    db_path: str
    worker_count: int
    llm_model: str
    llm_provider: str
    llm_api_key_env: str
    llm_api_key: str | None
    llm_base_url: str | None
    mcp_servers: dict[str, dict[str, Any]]
    llm_providers: list[dict[str, Any]]
    selected_model: str | None
    context_budget_tokens: int
    model_request_budget_tokens: int
    compaction_request_budget_tokens: int
    task_context_budget_tokens: int
    session_context_budget_tokens: int
    tool_result_preview_chars: int
    compaction_trigger_ratio: float
    overflow_compaction_retries: int
    extras: dict[str, Any]

def _read_json_file(path: Path) -> dict[str, Any]:
    """Read a JSON file and return a dictionary."""
    if not path.exists():
        return {}

    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise TypeError("config root must be a JSON object")
    return raw

def _resolve_path(path_value: str, base_dir: Path) -> str:
    """Resolve relative paths from the config file directory."""
    path = Path(path_value)
    if path.is_absolute():
        return str(path)
    return str((base_dir / path).resolve())

def _validate_mcp_servers(value: Any) -> dict[str, dict[str, Any]]:
    """Validate MCP array and normalize it for the named registry."""
    if not isinstance(value, list):
        raise TypeError("config.mcp must be an array of server entries")

    normalized: dict[str, dict[str, Any]] = {}
    for server in value:
        if not isinstance(server, dict):
            raise TypeError("config.mcp entries must be objects")
        name = server.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("config.mcp entry name must be a non-empty string")
        if re.fullmatch(r"[A-Za-z0-9_-]+", name, flags=re.ASCII) is None:
            raise ValueError(
                f"config.mcp entry name '{name}' may contain only ASCII letters, digits, underscores, and hyphens"
            )
        if name in normalized:
            raise ValueError(f"config.mcp contains duplicate server name '{name}'")
        if not isinstance(server, dict):
            raise TypeError(f"config.mcp entry '{name}' must be an object")

        command = server.get("command")
        args = server.get("args", [])
        tools = server.get("tools", [])

        if not isinstance(command, str) or not command:
            raise ValueError(f"config.mcp.servers.{name}.command must be a string")
        if not isinstance(args, list):
            raise TypeError(f"config.mcp.servers.{name}.args must be an array")
        if not isinstance(tools, list):
            raise TypeError(f"config.mcp.servers.{name}.tools must be an array")
        if not all(isinstance(tool, str) and tool for tool in tools):
            raise ValueError(
                f"config.mcp.servers.{name}.tools must contain non-empty strings"
            )

        normalized[name] = {"command": command, "args": args, "tools": tools}

    return normalized

def load_runtime_config(config_path: str) -> RuntimeConfig:
    """Load runtime configuration from file with safe defaults."""
    config_file = Path(config_path)
    config = _read_json_file(config_file)

    app_cfg = config.get("app", {})
    llm_cfg = config.get("llm", [])
    mcp_cfg = config.get("mcp", [])
    extras = config.get("extras", {})

    if not isinstance(app_cfg, dict):
        raise ValueError("config.app must be an object")
    if not isinstance(llm_cfg, list) or not llm_cfg:
        raise ValueError("config.llm must be a non-empty array of provider entries")
    if not isinstance(extras, dict):
        raise ValueError("config.extras must be an object")

    base_dir = config_file.parent if config_file.parent != Path("") else Path.cwd()

    default_db_path = os.path.join(os.getcwd(), "agent_backend", "agent.db")
    db_path_raw = app_cfg.get("db_path") or default_db_path
    if not isinstance(db_path_raw, str):
        raise TypeError("config.app.db_path must be a string")

    worker_count_raw = app_cfg.get("worker_threads", 2)
    if not isinstance(worker_count_raw, int):
        raise TypeError("config.app.worker_threads must be an integer")

    def positive_app_int(name: str, default: int) -> int:
        """Positive app int function."""
        value = app_cfg.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"config.app.{name} must be a positive integer")
        return value

    context_budget_tokens = positive_app_int("context_budget_tokens", 20000)
    model_request_budget_tokens = positive_app_int(
        "model_request_budget_tokens", context_budget_tokens
    )
    compaction_request_budget_tokens = positive_app_int(
        "compaction_request_budget_tokens", 8000
    )
    task_context_budget_tokens = positive_app_int("task_context_budget_tokens", 4000)
    session_context_budget_tokens = positive_app_int(
        "session_context_budget_tokens", 2000
    )
    tool_result_preview_chars = positive_app_int("tool_result_preview_chars", 8000)

    # compaction_trigger_ratio: fraction of effective limit at which compaction fires.
    _ctr_raw = app_cfg.get("compaction_trigger_ratio", 0.8)
    if (
        isinstance(_ctr_raw, bool)
        or not isinstance(_ctr_raw, (int, float))
        or not (0 < _ctr_raw < 1)
    ):
        raise ValueError(
            "config.app.compaction_trigger_ratio must be a float strictly between 0 and 1"
        )
    compaction_trigger_ratio = float(_ctr_raw)

    # overflow_compaction_retries: how many times the loop may force-compact and
    # retry after a provider context-overflow error (min 0, max 3).
    _ocr_raw = app_cfg.get("overflow_compaction_retries", 1)
    if (
        isinstance(_ocr_raw, bool)
        or not isinstance(_ocr_raw, int)
        or not (0 <= _ocr_raw <= 3)
    ):
        raise ValueError(
            "config.app.overflow_compaction_retries must be an integer between 0 and 3"
        )
    overflow_compaction_retries = int(_ocr_raw)

    llm_providers: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    changed: bool = False
    for index, entry in enumerate(llm_cfg):
        label = f"config.llm[{index}]"
        if not isinstance(entry, dict):
            raise TypeError(f"{label} must be an object")
        for key in ("provider", "model"):
            if not isinstance(entry.get(key), str) or not entry[key].strip():
                raise ValueError(f"{label}.{key} must be a non-empty string")
        normalized = dict(entry)
        model_id = normalized.get("id")
        if "id" not in normalized:
            model_id = uuid.uuid4().hex
            while model_id in seen_ids:
                model_id = uuid.uuid4().hex
            normalized["id"] = model_id
            changed: bool = True
        if (
            not isinstance(model_id, str)
            or not model_id.strip()
            or model_id.strip() != model_id
        ):
            raise ValueError(
                f"{label}.id must be a non-empty string without surrounding whitespace"
            )
        if model_id in seen_ids:
            raise ValueError(f"config.llm contains duplicate id '{model_id}'")
        seen_ids.add(model_id)
        context_window_tokens = normalized.get("context_window_tokens")
        if "context_window_tokens" in normalized and (
            isinstance(context_window_tokens, bool)
            or not isinstance(context_window_tokens, int)
            or context_window_tokens <= 0
        ):
            raise ValueError(
                f"{label}.context_window_tokens must be a positive integer"
            )
        if "preserve_reasoning" in normalized and not isinstance(
            normalized["preserve_reasoning"], bool
        ):
            raise ValueError(f"{label}.preserve_reasoning must be a boolean")
        normalized.setdefault("api_key_env", "OPENAI_API_KEY")
        for key in ("api_key_env", "api_key", "base_url"):
            if normalized.get(key) is not None and not isinstance(normalized[key], str):
                raise ValueError(f"{label}.{key} must be a string")
        llm_providers.append(normalized)

    configured_selection = config.get("selected_model")
    selected_model = (
        configured_selection
        if isinstance(configured_selection, str) and configured_selection in seen_ids
        else llm_providers[0]["id"]
    )
    if changed or configured_selection != selected_model:
        config["llm"] = llm_providers
        config["selected_model"] = selected_model
        config_file.write_text(f"{json.dumps(config, indent=2)}\n", encoding="utf-8")

    selected = next(
        (entry for entry in llm_providers if entry["id"] == selected_model),
        llm_providers[0],
    )
    llm_model = selected["model"]
    llm_provider = selected["provider"]
    llm_api_key_env = selected["api_key_env"]
    llm_api_key = selected.get("api_key") or None
    llm_base_url = selected.get("base_url") or None
    mcp_servers = _validate_mcp_servers(mcp_cfg)

    return RuntimeConfig(
        db_path=_resolve_path(db_path_raw, base_dir),
        worker_count=max(1, worker_count_raw),
        llm_model=llm_model,
        llm_provider=llm_provider,
        llm_api_key_env=llm_api_key_env,
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        mcp_servers=mcp_servers,
        llm_providers=llm_providers,
        selected_model=selected_model,
        context_budget_tokens=context_budget_tokens,
        model_request_budget_tokens=model_request_budget_tokens,
        compaction_request_budget_tokens=compaction_request_budget_tokens,
        task_context_budget_tokens=task_context_budget_tokens,
        session_context_budget_tokens=session_context_budget_tokens,
        tool_result_preview_chars=tool_result_preview_chars,
        compaction_trigger_ratio=compaction_trigger_ratio,
        overflow_compaction_retries=overflow_compaction_retries,
        extras=extras,
    )

def _probe_provider_ids(providers: list[dict[str, Any]]) -> str | None:
    """Return the first configured entry that completes the startup probe."""
    try:
        from litellm import completion
    except Exception:
        return None
    for entry in providers:
        kwargs: dict[str, Any] = {
            "model": f"{entry['provider']}/{entry['model']}",
            "messages": [{"role": "user", "content": "Answer Literally with `OK`"}],
            "timeout": 10,
        }
        if entry.get("api_key") or entry.get("api_key_env"):
            kwargs["api_key"] = entry.get("api_key") or os.getenv(entry["api_key_env"])
        if entry.get("base_url"):
            kwargs["api_base"] = normalize_litellm_api_base(
                provider=entry["provider"], base_url=entry["base_url"]
            )
        try:
            with suppress_provider_output():
                completion(**kwargs)
            return entry["id"]
        except Exception as exc:
            key = entry.get("api_key") or (
                os.getenv(entry["api_key_env"]) if entry.get("api_key_env") else None
            )
            secrets = (key,) if key else ()
            MODEL_LOG.error(
                "model=%s provider=%s startup probe failed: %s: %s; request={%s}; exception_chain=%s",
                entry.get("id"),
                entry.get("provider"),
                type(exc).__name__,
                sanitize_provider_error(exc, secrets),
                provider_request_context(entry, 10, secrets),
                provider_exception_chain(exc, secrets),
            )
            continue
    return None
