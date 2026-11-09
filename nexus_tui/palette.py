"""Resolve Rich rendering colors from the TUI stylesheet palette."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re


def _resolve_palette_path() -> Path:
    ui_path = Path(__file__).with_name("app") / "ui" / "nexus.tcss"
    if ui_path.exists():
        return ui_path
    return Path(__file__).with_name("app") / "nexus.tcss"


_PALETTE_PATH = _resolve_palette_path()


@lru_cache(maxsize=1)
def _load_palette() -> dict[str, str]:
    content = _PALETTE_PATH.read_text(encoding="utf-8")
    return dict(
        re.findall(
            r"^\$palette-([a-zA-Z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})\s*;",
            content,
            re.MULTILINE,
        )
    )


def palette_color(name: str) -> str:
    """Return a named palette color defined in nexus.tcss."""
    try:
        return _load_palette()[name]
    except KeyError as exc:
        raise ValueError(f"Unknown TUI palette color: {name}") from exc
