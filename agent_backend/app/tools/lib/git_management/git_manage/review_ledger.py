import threading
from collections.abc import Iterable
from weakref import WeakValueDictionary


class ReviewLedger:
    def __init__(self) -> None:
        self._reviewed: set[str] = set()
        self._lock = threading.Lock()

    def record_diff(self, paths: Iterable[str]) -> None:
        with self._lock:
            self._reviewed.update(paths)

    def is_reviewed(self, path: str) -> bool:
        return path in self._reviewed

    def unreviewed_paths(self, staged_paths: Iterable[str]) -> list[str]:
        return sorted(p for p in staged_paths if p not in self._reviewed)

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
