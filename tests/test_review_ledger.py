"""Tests for the per-session review ledger."""
import threading

import pytest

from agent_backend.app.tools.lib.git_management.git_manage.review_ledger import (
    ReviewLedger,
    _noop_ledger,
    get_review_ledger,
)


def test_ledger_records_and_queries():
    ledger = ReviewLedger()
    ledger.record_diff(["a.py", "b.py"])
    assert ledger.is_reviewed("a.py")
    assert ledger.is_reviewed("b.py")
    assert not ledger.is_reviewed("c.py")


def test_ledger_unreviewed_paths():
    ledger = ReviewLedger()
    ledger.record_diff(["a.py"])
    result = ledger.unreviewed_paths(["a.py", "b.py"])
    assert result == ["b.py"]


def test_ledger_unreviewed_paths_all_reviewed():
    ledger = ReviewLedger()
    ledger.record_diff(["a.py", "b.py"])
    assert ledger.unreviewed_paths(["a.py", "b.py"]) == []


def test_ledger_clear_resets_state():
    ledger = ReviewLedger()
    ledger.record_diff(["a.py"])
    ledger.clear()
    assert not ledger.is_reviewed("a.py")
    assert ledger.unreviewed_paths(["a.py"]) == ["a.py"]


def test_ledger_thread_safety():
    ledger = ReviewLedger()
    barrier = threading.Barrier(10)

    def worker(i: int) -> None:
        barrier.wait()
        ledger.record_diff([f"file_{i}.py"])

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for i in range(10):
        assert ledger.is_reviewed(f"file_{i}.py")


def test_get_review_ledger_per_session():
    ledger_a = get_review_ledger("session-a")
    ledger_a2 = get_review_ledger("session-a")
    ledger_b = get_review_ledger("session-b")

    assert ledger_a is ledger_a2, "same session_id must return same ledger"
    assert ledger_a is not ledger_b, "different session_ids must return different ledgers"


def test_get_review_ledger_no_session_returns_noop():
    ledger = get_review_ledger("")
    assert ledger is _noop_ledger
    # noop ledger should not raise on any operation
    ledger.record_diff(["a.py"])
    ledger.unreviewed_paths(["a.py"])
    ledger.clear()


def test_ledger_unreviewed_paths_sorted():
    ledger = ReviewLedger()
    result = ledger.unreviewed_paths(["z.py", "a.py", "m.py"])
    assert result == ["a.py", "m.py", "z.py"]
