"""Shared risk reporting used by ``diff``, ``add`` and ``commit``.

All three actions derive content risk from ``patterns.find_sensitive_content``
(including its documented-dummy-credential rule), so a path is never "safe" for
``diff`` yet "blocked" for ``add``. Authorization of a reviewed false positive
is explicit (``allow_risky_paths``), content-only, and bound to the exact file
content and HEAD that the review observed.
"""

from __future__ import annotations

import hashlib
from typing import Any

from .patterns import find_sensitive_content

MAX_RISKY_LINES_PER_FILE = 20

REASON_FILENAME = "sensitive_filename"
REASON_CONTENT = "sensitive_content"
REASON_BINARY = "binary"


def matching_risk_lines(text_lines: list[tuple[int, str]]) -> list[dict[str, Any]]:
    """Return genuine sensitive lines (with line numbers) from ``(lineno, text)`` pairs."""
    hits: list[dict[str, Any]] = []
    for lineno, text in text_lines:
        if text and find_sensitive_content(text)[0]:
            hits.append({"line": lineno, "text": text.strip()[:240]})
            if len(hits) >= MAX_RISKY_LINES_PER_FILE:
                break
    return hits


def content_authorizable(reasons: list[str] | tuple[str, ...]) -> bool:
    """Only content-based findings may be authorized; filename risks never."""
    return REASON_CONTENT in reasons and REASON_FILENAME not in reasons


def risk_fingerprint(path: str, sha: str, reasons: list[str] | tuple[str, ...]) -> str:
    """Stable digest binding a risk finding to a path, blob SHA and reason set."""
    raw = f"{path}\0{sha}\0{','.join(sorted(set(reasons)))}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def classification_is_content_sensitive(fc: Any) -> bool:
    """Whether a ``FileClassification`` is sensitive purely by content."""
    signals = getattr(fc, "signals", None)
    return bool(
        getattr(fc, "category", "") == "sensitive"
        and signals is not None
        and signals.matched_content_patterns
        and not signals.matched_path_patterns
    )


def normalize_rel_path(path: str) -> str:
    """POSIX-normalize a repo-relative path, dropping only leading ``./`` segments."""
    norm = str(path).replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm
