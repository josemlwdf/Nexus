"""Tests for the per-session review ledger."""
import subprocess
import threading
import uuid

import pytest

from agent_backend.app.tools.lib.git_management.git_manage.review_ledger import (
    ReviewLedger,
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


def test_get_review_ledger_no_session_returns_fresh_ledger():
    ledger = get_review_ledger("")
    # A session-less call yields a fresh, isolated ledger and never raises.
    ledger.record_diff(["a.py"])
    ledger.unreviewed_paths(["a.py"])
    ledger.clear()
    # It is not shared across calls (no cross-caller state accumulation).
    assert get_review_ledger("") is not ledger


def test_ledger_unreviewed_paths_sorted():
    ledger = ReviewLedger()
    result = ledger.unreviewed_paths(["z.py", "a.py", "m.py"])
    assert result == ["a.py", "m.py", "z.py"]


# ---------------------------------------------------------------------------
# SHA-based staleness detection (item 4)
# ---------------------------------------------------------------------------


def test_ledger_invalidates_on_sha_change():
    ledger = ReviewLedger()
    ledger.record_diff(["foo.py"], shas={"foo.py": "abc123"})
    # same SHA — still reviewed
    assert ledger.unreviewed_paths(["foo.py"], current_shas={"foo.py": "abc123"}) == []
    # different SHA — file changed after review, needs re-inspection
    assert ledger.unreviewed_paths(["foo.py"], current_shas={"foo.py": "def456"}) == ["foo.py"]


def test_ledger_no_sha_tracking_trusts_path():
    ledger = ReviewLedger()
    ledger.record_diff(["foo.py"])  # no shas provided
    # without SHA tracking, path record is sufficient
    assert ledger.unreviewed_paths(["foo.py"]) == []


def test_ledger_sha_tracking_no_current_sha_trusts_record():
    ledger = ReviewLedger()
    # recorded WITH sha, but no current_sha supplied at check time — still trusted
    ledger.record_diff(["foo.py"], shas={"foo.py": "abc123"})
    assert ledger.unreviewed_paths(["foo.py"]) == []


def test_ledger_no_recorded_sha_with_current_sha_trusts_path():
    ledger = ReviewLedger()
    # recorded without sha, checked with sha — trusts path record (backward compat)
    ledger.record_diff(["foo.py"])
    assert ledger.unreviewed_paths(["foo.py"], current_shas={"foo.py": "any123"}) == []


def test_ledger_is_reviewed_with_sha():
    ledger = ReviewLedger()
    ledger.record_diff(["bar.py"], shas={"bar.py": "aaa111"})
    assert ledger.is_reviewed("bar.py", current_sha="aaa111")
    assert not ledger.is_reviewed("bar.py", current_sha="bbb222")


# ---------------------------------------------------------------------------
# Commit blocked without review (item 3)
# ---------------------------------------------------------------------------


def _init_git_repo(path) -> None:
    for cmd in (
        ["git", "init"],
        ["git", "config", "user.email", "test@test.com"],
        ["git", "config", "user.name", "Tester"],
    ):
        subprocess.run(cmd, cwd=str(path), check=True, capture_output=True)


def test_commit_blocked_without_review(tmp_path, monkeypatch):
    """Commit must be rejected with error_code='unreviewed_staged_files' when the
    ledger has no record of the staged files for the current session."""
    from agent_backend.app.tools.lib.utils import support as _support
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    # Set up a real minimal git repo.
    _init_git_repo(tmp_path)
    (tmp_path / "foo.py").write_text("print('hello')\n")
    subprocess.run(["git", "add", "foo.py"], cwd=str(tmp_path), check=True, capture_output=True)

    session_id = f"test-no-review-{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(_support, "ROOT", tmp_path)
    monkeypatch.setattr(_support, "SESSION_ID", session_id)

    result = git_manage(action="commit", message="add foo", repo_path=str(tmp_path))

    assert result.get("error_code") == "unreviewed_staged_files", (
        f"Expected ledger to block commit; got: {result}"
    )
    assert "foo.py" in result.get("unreviewed_files", []), (
        f"Expected foo.py in unreviewed_files; got: {result.get('unreviewed_files')}"
    )


def test_commit_passes_after_review(tmp_path, monkeypatch):
    """After the ledger records foo.py as reviewed, commit must NOT be blocked by the
    ledger gate (it may still fail for other reasons, but not 'unreviewed_staged_files')."""
    from agent_backend.app.tools.lib.utils import support as _support
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    _init_git_repo(tmp_path)
    (tmp_path / "foo.py").write_text("print('hello')\n")
    subprocess.run(["git", "add", "foo.py"], cwd=str(tmp_path), check=True, capture_output=True)

    session_id = f"test-after-review-{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(_support, "ROOT", tmp_path)
    monkeypatch.setattr(_support, "SESSION_ID", session_id)

    # Manually populate the ledger — keep a strong reference so WeakValueDictionary
    # does not GC it before git_manage's ledger lookup.
    _ledger_ref = get_review_ledger(session_id)
    _ledger_ref.record_diff(["foo.py"])

    result = git_manage(action="commit", message="add foo", repo_path=str(tmp_path))
    del _ledger_ref  # release after the call

    assert result.get("error_code") != "unreviewed_staged_files", (
        f"Ledger gate must not block after review; got: {result}"
    )


# ---------------------------------------------------------------------------
# stage_all + diff_reviewed bypasses ledger gate (Defect 2)
# ---------------------------------------------------------------------------


def test_stage_all_diff_reviewed_bypasses_ledger_gate(tmp_path, monkeypatch):
    """commit(stage_all=True, diff_reviewed=True) skips the ledger unreviewed check.

    A file that has NOT been recorded in the ledger must still be committable
    when diff_reviewed=True signals that the caller has already reviewed the diff.
    """
    import uuid
    from agent_backend.app.tools.lib.utils import support as _support
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    _init_git_repo(tmp_path)

    # Create initial commit so HEAD exists
    (tmp_path / "init.txt").write_text("init\n")
    subprocess.run(["git", "add", "init.txt"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    # Modify the file — NOT recorded in the ledger
    (tmp_path / "init.txt").write_text("changed\n")

    session_id = f"test-bypass-{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(_support, "ROOT", tmp_path)
    monkeypatch.setattr(_support, "SESSION_ID", session_id)

    result = git_manage(
        action="commit",
        stage_all=True,
        diff_reviewed=True,
        message="direct change after diff review",
    )

    assert result.get("error_code") != "unreviewed_staged_files", (
        f"diff_reviewed=True must bypass ledger gate; got: {result}"
    )
