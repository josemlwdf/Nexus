"""Utilities for LiteLLM model discovery and model configuration updates."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

_CONFIG_LOCK = threading.Lock()


def normalize_litellm_api_base(*, provider: str, base_url: str | None) -> str | None:
    """Return the endpoint shape expected by LiteLLM for a provider.

    Cohere's v2 LiteLLM adapter treats ``api_base`` as the complete chat
    endpoint, whereas a Cohere configuration conventionally stores the API
    root (``https://api.cohere.com/v2``).  Preserve explicit ``/chat`` URLs
    and normalize only Cohere v2 roots.
    """
    if not base_url:
        return base_url

    normalized = base_url.rstrip("/")
    if (
        provider.strip().casefold() == "cohere"
        and normalized.casefold().endswith("/v2")
    ):
        return f"{normalized}/chat"
    return normalized

def get_model_max_context(model: str, provider: str = "") -> int | None:
    """Deprecated: model context limits are owned exclusively by config.json.

    The runtime never guesses a model's real capacity. ``context_window_tokens``
    in config.json is the single source of truth; this returns None so callers
    cannot invent a higher limit than the user configured.
    """
    return None


def auto_adjust_context_window(config_path: str, model_id: str, new_limit: int) -> bool:
    """Validate and atomically persist updated context_window_tokens for a model in config.json.

    Thread-safety guarantees:
    - Acquires module-level `_CONFIG_LOCK` (`threading.Lock`) to serialize concurrent
      read-modify-write cycles across worker threads.
    - Writes to a `NamedTemporaryFile` in the same directory, flushes and calls
      `os.fsync()` before atomically replacing `config_path` via `os.replace()`.
    - Cleans up the temporary file on any write failure so `config.json` is never
      left partially written.

    Validates:
    - new_limit is a positive integer
    - config_path exists and is valid JSON
    - model_id exists in config.llm (matching id or model)
    - new_limit > current context_window_tokens

    The configured value is the single source of truth: no external model
    capacity is consulted, so a configured limit is never silently capped by a
    guessed table value.

    Returns True if successfully updated, False otherwise.
    """
    if not isinstance(new_limit, int) or new_limit <= 0:
        return False
    if not config_path or not os.path.exists(config_path):
        return False

    cleaned_id = model_id.strip() if isinstance(model_id, str) else ""
    if not cleaned_id:
        return False

    with _CONFIG_LOCK:
        try:
            config_file = Path(config_path)
            raw = json.loads(config_file.read_text(encoding="utf-8-sig"))
            if not isinstance(raw, dict):
                return False
            llm_entries = raw.get("llm")
            if not isinstance(llm_entries, list):
                return False

            target_entry = None
            for entry in llm_entries:
                if isinstance(entry, dict) and (
                    entry.get("id") == cleaned_id or entry.get("model") == cleaned_id
                ):
                    target_entry = entry
                    break

            if target_entry is None:
                return False

            current_limit = target_entry.get("context_window_tokens", 0)
            if not isinstance(current_limit, int):
                current_limit = 0

            if new_limit <= current_limit:
                return False

            target_entry["context_window_tokens"] = new_limit

            parent_dir = config_file.parent
            parent_dir.mkdir(parents=True, exist_ok=True)
            temp_file = tempfile.NamedTemporaryFile(
                "w",
                dir=str(parent_dir),
                delete=False,
                encoding="utf-8",
                suffix=".tmp",
            )
            try:
                temp_file.write(f"{json.dumps(raw, indent=2)}\n")
                temp_file.flush()
                os.fsync(temp_file.fileno())
                temp_file.close()
                os.replace(temp_file.name, config_path)
            except Exception:
                if os.path.exists(temp_file.name):
                    try:
                        os.unlink(temp_file.name)
                    except OSError:
                        pass
                raise
            return True
        except Exception as exc:
            logger.warning("auto_adjust_context_window failed: %s", exc)
            return False

def list_available_models(
    *,
    base_url: str | None,
    api_key_env: str,
    api_key: str | None,
    timeout_seconds: float = 10.0,
) -> list[str]:
    """Fetch available model IDs from an OpenAI-compatible `/models` endpoint."""
    resolved_base_url = (base_url or os.getenv("OPENAI_API_BASE") or "").rstrip("/")
    if not resolved_base_url:
        raise ValueError("llm_base_url_not_configured")

    resolved_api_key = api_key or os.getenv(api_key_env)
    headers: dict[str, str] = {"Accept": "application/json"}
    if resolved_api_key:
        headers["Authorization"] = f"Bearer {resolved_api_key}"

    response = httpx.get(
        f"{resolved_base_url}/models",
        headers=headers,
        timeout=timeout_seconds,
    )
    response.raise_for_status()

    payload = response.json()
    items = payload.get("data", []) if isinstance(payload, dict) else []

    models: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if isinstance(model_id, str) and model_id.strip():
            models.append(model_id.strip())

    seen: set[str] = set()
    unique_models: list[str] = []
    for model in models:
        if model in seen:
            continue
        seen.add(model)
        unique_models.append(model)
    return unique_models

def register_model_to_config(*, config_path: str, entry: dict) -> bool:
    """Append a new provider entry to config.json if its id is not already present.

    Thread-safe; uses the module-level _CONFIG_LOCK. Returns True if written.
    """
    if not config_path or not os.path.exists(config_path):
        return False
    new_id = entry.get("id", "")
    if not new_id:
        return False

    with _CONFIG_LOCK:
        try:
            config_file = Path(config_path)
            raw = json.loads(config_file.read_text(encoding="utf-8-sig"))
            if not isinstance(raw, dict):
                return False
            llm_entries = raw.get("llm")
            if not isinstance(llm_entries, list):
                return False
            if any(isinstance(e, dict) and e.get("id") == new_id for e in llm_entries):
                return False
            # Strip internal-only keys before persisting
            persisted = {
                k: v for k, v in entry.items()
                if k not in {"autodiscovered", "source_provider_id", "label", "available"}
            }
            llm_entries.append(persisted)
            raw["llm"] = llm_entries

            parent_dir = config_file.parent
            parent_dir.mkdir(parents=True, exist_ok=True)
            temp_file = tempfile.NamedTemporaryFile(
                "w",
                dir=str(parent_dir),
                delete=False,
                encoding="utf-8",
                suffix=".tmp",
            )
            try:
                temp_file.write(f"{json.dumps(raw, indent=2)}\n")
                temp_file.flush()
                os.fsync(temp_file.fileno())
                temp_file.close()
                os.replace(temp_file.name, config_path)
            except Exception:
                if os.path.exists(temp_file.name):
                    try:
                        os.unlink(temp_file.name)
                    except OSError:
                        pass
                raise
            return True
        except Exception as exc:
            logger.warning("register_model_to_config failed: %s", exc)
            return False


def update_configured_model(*, config_path: str, model_id: str) -> None:
    """Persist the selected configured LLM entry ID in config.json."""
    cleaned_id = model_id.strip()
    if not cleaned_id:
        raise ValueError("model_id must be non-empty")

    config_file = Path(config_path)
    raw = json.loads(config_file.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise TypeError("config root must be an object")

    llm = raw.get("llm")
    if not isinstance(llm, list) or not llm:
        raise ValueError("config.llm must be a non-empty array of provider entries")
    if not any(
        isinstance(entry, dict) and entry.get("id") == cleaned_id for entry in llm
    ):
        raise ValueError("unknown model ID")
    raw["selected_model"] = cleaned_id
    config_file.write_text(f"{json.dumps(raw, indent=2)}\n", encoding="utf-8")
