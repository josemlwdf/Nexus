"""Utilities for LiteLLM model discovery and model configuration updates."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx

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
