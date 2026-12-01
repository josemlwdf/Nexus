import threading
from collections.abc import Iterable
from weakref import WeakValueDictionary


class ReviewLedger:
    def __init__(self) -> None:
        self._reviewed: dict[str, str] = {}  # path -> blob SHA ("" if not tracked)
        self._lock = threading.Lock()

    def record_diff(self, paths: Iterable[str], *, shas: dict[str, str] | None = None) -> None:
        """Record reviewed paths. When shas is provided, records the blob SHA per path
        so staleness can be detected if a file changes after review."""
        with self._lock:
            for p in paths:
                self._reviewed[p] = (shas or {}).get(p, "")

    def is_reviewed(self, path: str, *, current_sha: str = "") -> bool:
        """Return True if path was reviewed and its SHA matches (or SHA tracking is off)."""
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

    def clear(self) -> None:
        with self._lock:
            self._reviewed.clear()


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
