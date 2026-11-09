"""Configuration loader for Nexus TUI."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class TUISettings:
    """Runtime settings consumed by the TUI app."""

    api_base_url: str
    poll_seconds: float
    refresh_seconds: float
    healthcheck_seconds: float
    max_consecutive_failures_before_disconnect: int | None
    theme: str | None
    config_file: Path


def _validate_number(value: Any, *, key: str, default: float) -> float:
    """Return a validated numeric config value."""
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    raise ValueError(f"{key} must be a number")


def _get_config_value(raw: dict[str, Any], key: str, default: Any) -> Any:
    """Read lowercase config key first, then uppercase fallback."""
    return raw.get(key, raw.get(key.upper(), default))


def _validate_optional_int(value: Any, *, key: str, default: int | None) -> int | None:
    """Return a validated optional integer config value."""
    if value is None:
        return default
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{key} must be >= 0")
        return value
    raise ValueError(f"{key} must be an integer or null")


def _resolve_config_file(config_path: str | None = None) -> Path:
    """Resolve the active TUI config path."""
    resolved_config_path = config_path or os.getenv("NEXUS_TUI_CONFIG_PATH")
    if resolved_config_path is None:
        return Path(__file__).resolve().parent.parent / "tui.json"
    return Path(resolved_config_path)


def _load_raw_config(config_file: Path) -> dict[str, Any]:
    """Read and validate the root TUI config object."""
    raw = json.loads(config_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("tui.json root must be an object")
    return raw


def load_tui_settings(config_path: str | None = None) -> TUISettings:
    """Load TUI settings from `nexus_tui/tui.json` by default."""
    config_file = _resolve_config_file(config_path)
    raw = _load_raw_config(config_file)

    api_url = _get_config_value(raw, "nexus_api_url", "http://127.0.0.1:8000")
    if not isinstance(api_url, str) or not api_url.strip():
        raise ValueError("nexus_api_url must be a non-empty string")

    theme_value = _get_config_value(raw, "nexus_theme", None)
    if theme_value is not None and (
        not isinstance(theme_value, str) or not theme_value.strip()
    ):
        raise ValueError("nexus_theme must be a non-empty string when provided")

    poll_seconds = _validate_number(
        _get_config_value(raw, "nexus_poll_seconds", None),
        key="nexus_poll_seconds",
        default=1.5,
    )
    refresh_seconds = _validate_number(
        _get_config_value(raw, "nexus_refresh_seconds", None),
        key="nexus_refresh_seconds",
        default=2.5,
    )
    healthcheck_seconds = _validate_number(
        _get_config_value(raw, "nexus_healthcheck_seconds", None),
        key="nexus_healthcheck_seconds",
        default=2.5,
    )
    max_consecutive_failures_before_disconnect = _validate_optional_int(
        _get_config_value(
            raw, "nexus_max_consecutive_failures_before_disconnect", None
        ),
        key="nexus_max_consecutive_failures_before_disconnect",
        default=3,
    )

    return TUISettings(
        api_base_url=api_url.rstrip("/"),
        poll_seconds=max(0.1, poll_seconds),
        refresh_seconds=max(0.1, refresh_seconds),
        healthcheck_seconds=max(0.1, healthcheck_seconds),
        max_consecutive_failures_before_disconnect=max_consecutive_failures_before_disconnect,
        theme=theme_value.strip() if isinstance(theme_value, str) else None,
        config_file=config_file,
    )


def save_tui_theme(theme: str, *, config_path: str | None = None) -> None:
    """Persist the selected TUI theme into tui.json."""
    if not isinstance(theme, str) or not theme.strip():
        raise ValueError("theme must be a non-empty string")

    config_file = _resolve_config_file(config_path)
    raw = _load_raw_config(config_file)
    raw["nexus_theme"] = theme.strip()
    config_file.write_text(f"{json.dumps(raw, indent=2)}\n", encoding="utf-8")
