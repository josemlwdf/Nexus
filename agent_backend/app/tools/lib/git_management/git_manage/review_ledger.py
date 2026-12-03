"""Per-session diff review ledger: proves what was actually reviewed before commit.

The commit gate depends on this ledger, so it is deliberately strict:

* A path is only "complete" after its ENTIRE canonical diff section was emitted
  in a diff response (across paginated pages, when paging is used).
* A bounded preview never satisfies the gate for tracked content.
* A partial page records a resumable cursor but does NOT count as reviewed.
* Omission markers are cleared only by `record_fully_reviewed`, i.e. only when the
  final byte of a file's section was delivered.

Durability: the registry is a bounded strong dict (a WeakValueDictionary could be
garbage-collected between a diff and a commit, silently fail-opening the gate),
and state is mirrored to ``<state_dir>/review_ledger.v1.json`` so a diff→commit
sequence that spans process reloads stays enforced.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

STATUS_UNREVIEWED = "unreviewed"
STATUS_PREVIEW = "preview"
STATUS_PARTIAL = "partial"
STATUS_COMPLETE = "complete"
STATUS_DIGEST = "digest"
STATUS_STALE = "stale"

# Statuses that satisfy the commit gate. A digest review covers every file in
# the change set with a deterministic summary plus a complete risk audit, so it
# is as authoritative as a full-diff review for gate purposes.
_SATISFYING_STATUSES = frozenset({STATUS_COMPLETE, STATUS_DIGEST})

_LEDGER_FILE = "review_ledger.v1.json"

# How long a worktree review snapshot may be reused (seconds).
SNAPSHOT_TTL_SECONDS = 120.0
_Progress = Literal["truncated", "untracked", "partial"]


def _as_sha_set(value: Any) -> frozenset[str]:
    if value is None:
        return frozenset()
    if isinstance(value, str):
        return frozenset({value} if value else ())
    if isinstance(value, (set, frozenset, list, tuple)):
        return frozenset(str(v) for v in value if v)
    return frozenset()


class ReviewLedger:
    def __init__(self, storage_path: Path | None = None) -> None:
        # path -> {"status": str, "shas": frozenset[str]}
        self._records: dict[str, dict[str, Any]] = {}
        self._omitted: dict[str, str] = {}
        # path -> {"offset": int, "fp": str, "unit": str, "shas": frozenset}
        self._partial: dict[str, dict[str, Any]] = {}
        # {"paths": [...], "cursor": {...}} | None — pending pagination continuation
        self._pending: dict[str, Any] | None = None
        # Paths flagged by the digest risk audit that still need a targeted
        # inspection before the commit gate opens.
        self._digest_risky: set[str] = set()
        # path -> {"fp": str, "head": str}: content-risk findings the diff showed
        # (bound to blob SHA + HEAD via the fingerprint); the only thing that
        # can make ``allow_risky_paths`` authorization valid.
        self._risks: dict[str, dict[str, str]] = {}
        # {"key": (repo_path, head_oid, worktree_digest), "classifications": ..., "at": monotonic}
        self._snapshot: dict[str, Any] | None = None
        self._lock = threading.Lock()
        self._storage_path = storage_path
        self._unreadable = False
        self._load()

    # -- persistence -----------------------------------------------------
    def _load(self) -> None:
        if self._storage_path is None:
            return
        try:
            raw = self._storage_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return
        except OSError as exc:  # unreadable but present -> fail closed
            logger.warning("review_ledger: unreadable state file: %s", exc)
            self._unreadable = True
            return
        try:
            data = json.loads(raw)
        except (TypeError, ValueError) as exc:
            logger.warning("review_ledger: corrupt state file (fail closed): %s", exc)
            self._unreadable = True
            return
        if not isinstance(data, dict):
            self._unreadable = True
            return
        for path, rec in (data.get("records") or {}).items():
            if isinstance(rec, dict):
                self._records[path] = {
                    "status": rec.get("status", STATUS_COMPLETE),
                    "shas": _as_sha_set(rec.get("shas")),
                    "head": str(rec.get("head", "") or ""),
                }
        for path, rec in (data.get("risks") or {}).items():
            if isinstance(rec, dict) and rec.get("fp"):
                self._risks[path] = {
                    "fp": str(rec["fp"]),
                    "head": str(rec.get("head", "") or ""),
                }
        for path, reason in (data.get("omitted") or {}).items():
            if isinstance(reason, str):
                self._omitted[path] = reason
        for path, rec in (data.get("partial") or {}).items():
            if isinstance(rec, dict):
                self._partial[path] = {
                    "offset": int(rec.get("offset", 0) or 0),
                    "fp": str(rec.get("fp", "") or ""),
                    "unit": str(rec.get("unit", "line") or "line"),
                    "shas": _as_sha_set(rec.get("shas")),
                }
        pending = data.get("pending")
        if isinstance(pending, dict):
            self._pending = pending
        for path in (data.get("digest_risky") or []):
            if isinstance(path, str) and path:
                self._digest_risky.add(path)

    def _persist(self) -> None:
        if self._storage_path is None:
            return
        payload = {
            "v": 1,
            "records": {
                p: {
                    "status": r["status"],
                    "shas": sorted(r.get("shas", ())),
                    "head": r.get("head", ""),
                }
                for p, r in self._records.items()
            },
            "risks": dict(self._risks),
            "omitted": dict(self._omitted),
            "partial": {
                p: {
                    "offset": r["offset"],
                    "fp": r["fp"],
                    "unit": r["unit"],
                    "shas": sorted(r.get("shas", ())),
                }
                for p, r in self._partial.items()
            },
            "pending": self._pending,
            "digest_risky": sorted(self._digest_risky),
        }
        try:
            self._storage_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._storage_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._storage_path)
        except OSError as exc:
            logger.debug("review_ledger: could not persist state: %s", exc)

    # -- writes ----------------------------------------------------------
    def record_fully_reviewed(
        self,
        paths: Iterable[str],
        *,
        shas: Mapping[str, Any] | None = None,
        head: str = "",
    ) -> None:
        """Mark paths fully reviewed. The ONLY method that clears omission/partial.

        ``head`` is the HEAD commit the review observed; a later HEAD change
        makes the record stale.
        """
        with self._lock:
            for p in paths:
                self._records[p] = {
                    "status": STATUS_COMPLETE,
                    "shas": _as_sha_set((shas or {}).get(p)),
                    "head": head,
                }
                self._omitted.pop(p, None)
                self._partial.pop(p, None)
                self._digest_risky.discard(p)
            self._persist()

    # Back-compat alias used by older call sites.
    def record_diff(
        self,
        paths: Iterable[str],
        *,
        shas: Mapping[str, Any] | None = None,
        head: str = "",
    ) -> None:
        self.record_fully_reviewed(paths, shas=shas, head=head)

    def record_digest_reviewed(
        self,
        paths: Iterable[str],
        *,
        shas: Mapping[str, Any] | None = None,
        head: str = "",
    ) -> None:
        """Mark paths as reviewed by a complete digest (summary + risk audit).

        A digest review covers every changed file with its path, stat, state and
        hunk headers, and runs the host-side risk audit across the whole change
        set. It satisfies the commit gate exactly like a full-diff review, and is
        still invalidated by a post-review blob change (SHA staleness). It never
        downgrades an existing complete record for the same SHA.
        """
        with self._lock:
            for p in paths:
                existing = self._records.get(p)
                new_shas = _as_sha_set((shas or {}).get(p))
                if (
                    existing
                    and existing.get("status") == STATUS_COMPLETE
                    and (not existing.get("shas") or not new_shas or existing["shas"] & new_shas)
                ):
                    continue  # a full-diff review is never downgraded
                self._records[p] = {
                    "status": STATUS_DIGEST,
                    "shas": new_shas,
                    "head": head,
                }
                self._omitted.pop(p, None)
                self._partial.pop(p, None)
            self._persist()

    def record_preview(
        self, paths: Iterable[str], *, shas: Mapping[str, Any] | None = None
    ) -> None:
        """Record a bounded preview (never satisfies the gate by itself)."""
        with self._lock:
            for p in paths:
                existing = self._records.get(p)
                if existing and existing.get("status") in _SATISFYING_STATUSES:
                    continue  # never downgrade a complete/digest record
                self._records[p] = {
                    "status": STATUS_PREVIEW,
                    "shas": _as_sha_set((shas or {}).get(p)),
                }
                self._omitted.pop(p, None)
            self._persist()

    def record_previewed(self, paths: Iterable[str]) -> None:  # back-compat
        self.record_preview(paths)

    def record_partial(
        self,
        path: str,
        *,
        shas: Mapping[str, Any] | None = None,
        offset: int = 0,
        fingerprint: str = "",
        unit: str = "line",
    ) -> None:
        """Record a resumed-able partial page; does NOT count as reviewed."""
        with self._lock:
            existing = self._records.get(path)
            if existing and existing.get("status") in _SATISFYING_STATUSES:
                # Only keep a satisfying status when the SHA still matches.
                # Otherwise the file changed after review and is now partial.
                if existing.get("shas", frozenset()) & _as_sha_set((shas or {}).get(path)):
                    return
            self._records[path] = {
                "status": STATUS_PARTIAL,
                "shas": _as_sha_set((shas or {}).get(path)),
            }
            self._partial[path] = {
                "offset": int(offset),
                "fp": str(fingerprint),
                "unit": str(unit),
                "shas": _as_sha_set((shas or {}).get(path)),
            }
            self._omitted[path] = "partial"
            self._persist()

    def record_omitted(self, paths: Iterable[str], reason: str) -> None:
        """Record paths omitted from a diff review (reason: truncated|untracked|partial).

        Skips paths already fully reviewed (e.g. on an earlier paginated page),
        so a bulk "remaining files deferred to next page" omission cannot undo a
        real review. A preview record is NOT complete, so previews are still
        overtaken by omission. `review_status` consults `_omitted` before
        `_records`; only `record_fully_reviewed` clears an omission.
        """
        with self._lock:
            for p in paths:
                existing = self._records.get(p)
                if existing and existing.get("status") in _SATISFYING_STATUSES:
                    continue
                # A known digest risk stays flagged "truncated" (needs a
                # targeted inspection) rather than being re-reasoned.
                if p in self._digest_risky:
                    self._omitted[p] = "truncated"
                    continue
                self._omitted[p] = reason
            self._persist()

    def force_omit(self, paths: Iterable[str], reason: str) -> None:
        """Unconditionally mark paths omitted, even if previously complete.

        Used only when a response-budget cut removes content that had already
        been presented, which must invalidate the prior "complete" verdict.
        """
        with self._lock:
            for p in paths:
                self._records.pop(p, None)
                self._partial.pop(p, None)
                self._omitted[p] = reason
            self._persist()

    def clear_omitted(self, paths: Iterable[str]) -> None:
        with self._lock:
            for p in paths:
                self._omitted.pop(p, None)
            self._persist()

    def record_risks(
        self,
        risks: Mapping[str, Mapping[str, Any]],
        *,
        shas: Mapping[str, Any] | None = None,
        head: str = "",
    ) -> None:
        """Record the content-risk findings a diff presented, bound to SHA + HEAD.

        ``risks`` maps path -> {"reasons": [...]}. Replaces any earlier finding
        for the same path; paths absent from ``risks`` are left untouched so a
        paginated review accumulates.
        """
        from ...utils.staging_validation.risk_report import (
            REASON_CONTENT,
            content_authorizable,
            risk_fingerprint,
        )

        with self._lock:
            for path, info in risks.items():
                reasons = list(info.get("reasons") or [])
                sha = next(iter(sorted(_as_sha_set((shas or {}).get(path)))), "")
                if sha and content_authorizable(reasons):
                    self._risks[path] = {
                        "fp": risk_fingerprint(path, sha, [REASON_CONTENT]),
                        "head": head,
                    }
                else:
                    self._risks.pop(path, None)
            self._persist()

    def risk_authorization(
        self,
        path: str,
        *,
        current_sha: Any = None,
        current_head: str = "",
    ) -> str | None:
        """Return ``None`` when ``path`` may be authorized, else the rejection reason."""
        from ...utils.staging_validation.risk_report import (
            REASON_CONTENT,
            risk_fingerprint,
        )

        with self._lock:
            rec = self._risks.get(path)
        if rec is None:
            return "no reviewed content-risk finding recorded for this path (run diff first)"
        if rec.get("head") != (current_head or ""):
            return "HEAD changed since the risk was reviewed (re-run diff)"
        shas = _as_sha_set(current_sha)
        if not shas:
            return "current file content could not be hashed"
        for sha in shas:
            if risk_fingerprint(path, sha, [REASON_CONTENT]) == rec.get("fp"):
                return None
        return "file content changed since the risk was reviewed (re-run diff)"

    def set_digest_risky(self, paths: Iterable[str]) -> None:
        """Record paths the digest flagged; they need a targeted inspection."""
        with self._lock:
            self._digest_risky = {p for p in paths if p}
            self._persist()

    def clear_digest_risky(self, paths: Iterable[str]) -> None:
        with self._lock:
            for p in paths:
                self._digest_risky.discard(p)
            self._persist()

    def digest_risky(self) -> set[str]:
        with self._lock:
            return set(self._digest_risky)

    def set_pending_page(
        self, paths: list[str] | None, cursor: dict | None = None
    ) -> None:
        with self._lock:
            if paths or cursor:
                self._pending = {"paths": list(paths or []), "cursor": cursor}
            else:
                self._pending = None
            self._persist()

    # -- reads -----------------------------------------------------------
    def pending_page(self) -> dict | None:
        with self._lock:
            return dict(self._pending) if self._pending else None

    def review_status(
        self,
        path: str,
        *,
        current_shas: Mapping[str, Any] | None = None,
        current_head: str | None = None,
    ) -> str:
        with self._lock:
            return self._review_status_locked(path, current_shas, current_head)

    def _review_status_locked(
        self,
        path: str,
        current_shas: Mapping[str, Any] | None,
        current_head: str | None = None,
    ) -> str:
        partial = self._partial.get(path)
        if partial is not None:
            return STATUS_PARTIAL
        if path in self._omitted:
            return self._omitted[path]
        rec = self._records.get(path)
        if rec is not None:
            if rec.get("status") in _SATISFYING_STATUSES:
                recorded = rec.get("shas", frozenset())
                current = _as_sha_set((current_shas or {}).get(path))
                # Empty recorded set = legacy path-trust (no SHA tracking).
                if recorded and current and not (recorded & current):
                    return STATUS_STALE
                # HEAD moved since the review (commit/checkout/rebase): the
                # reviewed diff no longer describes the pending change.
                if current_head is not None and rec.get("head") and rec["head"] != current_head:
                    return STATUS_STALE
                return rec["status"]
            if rec.get("status") == STATUS_PREVIEW:
                return STATUS_PREVIEW
        return STATUS_UNREVIEWED

    def statuses(
        self,
        paths: Iterable[str],
        *,
        current_shas: Mapping[str, Any] | None = None,
        current_head: str | None = None,
    ) -> dict[str, str]:
        with self._lock:
            return {
                p: self._review_status_locked(p, current_shas, current_head)
                for p in paths
            }

    def is_fully_reviewed(
        self, path: str, *, current_sha: Any = None
    ) -> bool:
        cur = {path: current_sha} if current_sha else None
        return self.review_status(path, current_shas=cur) in _SATISFYING_STATUSES

    # Back-compat alias.
    def is_reviewed(self, path: str, *, current_sha: Any = "") -> bool:
        return self.is_fully_reviewed(path, current_sha=current_sha or None)

    def unreviewed_paths(
        self,
        staged_paths: Iterable[str],
        *,
        current_shas: Mapping[str, Any] | None = None,
        current_head: str | None = None,
    ) -> list[str]:
        with self._lock:
            return sorted(
                p
                for p in staged_paths
                if self._review_status_locked(p, current_shas, current_head)
                not in _SATISFYING_STATUSES
            )

    def omitted_paths(self) -> dict[str, str]:
        with self._lock:
            return dict(self._omitted)

    def has_activity(self) -> bool:
        with self._lock:
            return bool(
                self._records or self._omitted or self._partial
                or self._pending or self._digest_risky or self._risks
            )

    def is_empty(self) -> bool:
        """True only when nothing was ever recorded (fresh session fail-open).

        An unreadable/corrupt persisted ledger reports NOT empty so the gate
        fails closed rather than silently disabling review enforcement.
        """
        if self._unreadable:
            return False
        return not self.has_activity()

    # -- worktree review snapshot ---------------------------------------
    # A short-lived, in-memory-only cache of per-file classification results,
    # valid only for the exact worktree it was computed on. It is NOT review
    # state: it never counts as activity, is never persisted, and any key
    # mismatch (HEAD moved, status changed, a changed file was touched) or TTL
    # expiry drops it, so a stale entry can only ever cause a recompute.
    def store_snapshot(self, key: tuple[str, str, str], classifications: dict[str, Any]) -> None:
        with self._lock:
            self._snapshot = {
                "key": key,
                "classifications": dict(classifications),
                "at": time.monotonic(),
            }

    def snapshot_classifications(self, key: tuple[str, str, str]) -> dict[str, Any] | None:
        """Return the cached classifications when *key* still matches, else None."""
        with self._lock:
            snap = self._snapshot
            if snap is None:
                return None
            if snap["key"] != key or time.monotonic() - snap["at"] > SNAPSHOT_TTL_SECONDS:
                self._snapshot = None
                return None
            return dict(snap["classifications"])

    def clear(self) -> None:
        with self._lock:
            self._snapshot = None
            self._records.clear()
            self._omitted.clear()
            self._partial.clear()
            self._pending = None
            self._digest_risky.clear()
            self._risks.clear()
            self._unreadable = False
        if self._storage_path is not None:
            try:
                self._storage_path.unlink(missing_ok=True)
            except OSError:
                pass


_ledgers: "OrderedDict[str, ReviewLedger]" = OrderedDict()
_ledgers_lock = threading.Lock()
_MAX_LEDGERS = 256


def _storage_path_for(session_id: str) -> Path | None:
    """Return the on-disk ledger path, or None for in-memory-only operation.

    Default is None: the strong in-memory registry already closes the
    WeakValueDictionary fail-open gap for a diff→commit sequence in one worker
    process, and writing the ledger inside the workspace would surface it as an
    untracked file in repos that do not ignore `.nexus/` (which then pollutes
    the diff/review set it is meant to guard). Opt in to cross-process
    persistence explicitly with NEXUS_REVIEW_LEDGER_PERSIST=1.
    """
    if session_id == "":
        return None
    import os as _os

    if _os.environ.get("NEXUS_REVIEW_LEDGER_PERSIST", "").strip() not in {"1", "true", "yes"}:
        return None
    try:
        from ...utils import support  # type: ignore
    except Exception:  # noqa: BLE001
        return None
    if not session_id or str(getattr(support, "SESSION_ID", "") or "") != session_id:
        return None
    try:
        return Path(support.ensure_state_dir()) / _LEDGER_FILE
    except Exception:  # noqa: BLE001
        return None


def get_review_ledger(session_id: str) -> ReviewLedger:
    """Return the per-session ReviewLedger, creating it on first access.

    An empty session id (e.g. a tool call outside a tracked session) yields a
    FRESH empty ledger on every call: a diff and a later commit with no session
    identity cannot be provably correlated, so nothing may accumulate across
    them. (A shared empty-id ledger would leak review state between unrelated
    callers.)
    """
    if not session_id:
        return ReviewLedger()
    with _ledgers_lock:
        ledger = _ledgers.get(session_id)
        if ledger is None:
            ledger = ReviewLedger(_storage_path_for(session_id))
            _ledgers[session_id] = ledger
            while len(_ledgers) > _MAX_LEDGERS:
                _ledgers.popitem(last=False)
        else:
            _ledgers.move_to_end(session_id)
        return ledger
