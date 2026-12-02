import threading
from collections.abc import Iterable
from weakref import WeakValueDictionary


class ReviewLedger:
    def __init__(self) -> None:
        self._reviewed: dict[str, str] = {}  # path -> blob SHA ("" if not tracked)
        self._omitted: dict[str, str] = {}  # path -> reason ("truncated" | "untracked")
        # Paths deliberately shown as bounded previews (an explicit diff_paths
        # review request). They count as reviewed — the model asked for them and
        # received a representative bounded excerpt — but a later full-body diff
        # promotes them out of this set.
        self._previewed: set[str] = set()
        self._lock = threading.Lock()

    def record_diff(self, paths: Iterable[str], *, shas: dict[str, str] | None = None) -> None:
        """Record reviewed paths. When shas is provided, records the blob SHA per path
        so staleness can be detected if a file changes after review."""
        with self._lock:
            for p in paths:
                self._reviewed[p] = (shas or {}).get(p, "")
                # A path now fully visible in a diff is no longer omitted.
                self._omitted.pop(p, None)
                self._previewed.discard(p)

    def record_previewed(self, paths: Iterable[str]) -> None:
        """Record paths deliberately reviewed as bounded previews (explicit
        diff_paths request). They count as reviewed and are no longer omitted."""
        with self._lock:
            for p in paths:
                self._reviewed.setdefault(p, "")
                self._omitted.pop(p, None)
                self._previewed.add(p)

    def is_reviewed(self, path: str, *, current_sha: str = "") -> bool:
        """Return True if path was reviewed and its SHA matches (or SHA tracking is off).

        A path marked omitted (truncated/untracked, never fully shown) is NOT
        considered reviewed even if an earlier diff touched it."""
        if path in self._omitted:
            return False
        if path in self._previewed:
            return True
        if path not in self._reviewed:
            return False
        recorded = self._reviewed[path]
        if recorded and current_sha:
            return recorded == current_sha
        return True  # no SHA to compare — trust path record


    def unreviewed_paths(
        self,
        staged_paths: Iterable[str],
        *,
        current_shas: dict[str, str] | None = None,
    ) -> list[str]:
        return sorted(
            p for p in staged_paths
            if not self.is_reviewed(p, current_sha=(current_shas or {}).get(p, ""))
        )

    def record_omitted(self, paths: Iterable[str], reason: str) -> None:
        """Record paths omitted from a diff review (reason: "truncated" | "untracked")."""
        with self._lock:
            for p in paths:
                self._omitted[p] = reason

    def clear_omitted(self, paths: Iterable[str]) -> None:
        """Clear omission markers for paths that have since been fully reviewed."""
        with self._lock:
            for p in paths:
                self._omitted.pop(p, None)

    def omitted_paths(self) -> dict[str, str]:
        """Return a copy of the omitted path → reason map."""
        with self._lock:
            return dict(self._omitted)

    def is_empty(self) -> bool:
        """True when no diff has ever been recorded (fail-open for fresh sessions)."""
        with self._lock:
            return not self._reviewed and not self._omitted

    def clear(self) -> None:
        with self._lock:
            self._reviewed.clear()
            self._omitted.clear()
            self._previewed.clear()


_ledgers: WeakValueDictionary[str, ReviewLedger] = WeakValueDictionary()
_ledgers_lock = threading.Lock()
_noop_ledger = ReviewLedger()


def get_review_ledger(session_id: str) -> ReviewLedger:
    """Return the per-session ReviewLedger, creating it on first access."""
    if not session_id:
        return _noop_ledger
    with _ledgers_lock:
        ledger = _ledgers.get(session_id)
        if ledger is None:
            ledger = ReviewLedger()
            _ledgers[session_id] = ledger
        return ledger
