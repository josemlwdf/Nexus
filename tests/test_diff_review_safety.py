"""Regression tests for F1 git-diff review safety (audit issue: P0 diff truncation).

Covers:
- Structure-aware diff budgeting: metadata (tracked_files, stat_summary,
  untracked_files, untracked_previews, truncation) is always preserved and the
  response stays within budget even for large multi-file diffs.
- Server-side commit gate: commit(stage_all=True, diff_reviewed=True) is
  rejected while any eligible path was omitted/truncated from the latest
  review, and succeeds after a batched diff_paths follow-up review.
- Fail-open on an empty ledger (fresh session) for diff_reviewed/stage_all.
- Review ledger omission tracking invariants (strong-ref held so the
  WeakValueDictionary does not GC the ledger mid-test).
"""

from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path

import pytest

from agent_backend.app.tools.lib.utils import support as _support
from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage
from agent_backend.app.tools.lib.git_management.git_manage.review_ledger import (
    ReviewLedger,
    get_review_ledger,
)


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

def _init_git_repo(path: Path) -> None:
    for cmd in (
        ["git", "init"],
        ["git", "config", "user.email", "test@test.com"],
        ["git", "config", "user.name", "Test"],
        ["git", "config", "core.autocrlf", "false"],
    ):
        subprocess.run(cmd, cwd=str(path), check=True, capture_output=True)


def _commit_all(path: Path, message: str = "baseline") -> None:
    subprocess.run(["git", "add", "."], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", message], cwd=str(path), check=True, capture_output=True)


@pytest.fixture()
def review_session(tmp_path, monkeypatch):
    """Git repo + session id with a strongly-held review ledger.

    The ledger registry is a WeakValueDictionary: without a strong reference
    the ledger is garbage-collected between calls and the commit gate
    fail-opens on an empty ledger. Tests keep the returned reference alive.
    """
    _init_git_repo(tmp_path)
    session_id = f"test-review-{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(_support, "ROOT", tmp_path)
    monkeypatch.setattr(_support, "SESSION_ID", session_id)
    ledger = get_review_ledger(session_id)
    return {"repo": tmp_path, "session_id": session_id, "ledger": ledger}


def _write_large(repo: Path, name: str, lines: int, tag: str) -> None:
    repo.joinpath(name).write_text(
        "\n".join(f"{tag} line {i} content that keeps on going" for i in range(lines)) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Unit: ledger omission tracking
# ---------------------------------------------------------------------------

def test_ledger_record_omitted_and_clear():
    ledger = ReviewLedger()
    ledger.record_omitted(["a.py", "b.py"], "truncated")
    assert ledger.omitted_paths() == {"a.py": "truncated", "b.py": "truncated"}
    # Omitted paths are not considered reviewed
    assert not ledger.is_reviewed("a.py")
    # record_diff clears omissions for fully-visible paths and marks them reviewed
    ledger.record_diff(["a.py", "b.py", "c.py"])
    assert ledger.omitted_paths() == {}
    assert ledger.is_reviewed("a.py")
    assert ledger.is_reviewed("b.py")
    assert not ledger.is_reviewed("d.py")


def test_ledger_is_empty_and_clear():
    ledger = ReviewLedger()
    assert ledger.is_empty()
    ledger.record_omitted(["a.py"], "untracked")
    assert not ledger.is_empty()
    ledger.clear()
    assert ledger.is_empty()


# ---------------------------------------------------------------------------
# A. Large-diff structure: metadata preserved, response within budget
# ---------------------------------------------------------------------------

def test_large_diff_preserves_metadata_within_budget(review_session):
    """12 large tracked diffs + 3 untracked files: every filename visible,
    previews bounded, serialized response within the 24 KB budget (+ slack)."""
    repo = review_session["repo"]
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 300, "original")
    (repo / "keep.txt").write_text("keep\n", encoding="utf-8")
    _commit_all(repo)
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 300, "changed")
    (repo / "untracked_a.txt").write_text("alpha\n", encoding="utf-8")
    (repo / "untracked_b.txt").write_text("beta\n", encoding="utf-8")
    (repo / "untracked_c.txt").write_text("gamma\n", encoding="utf-8")

    result = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))

    assert result.get("response_budgeted") is True
    assert len(result.get("tracked_files", [])) == 12
    assert {s["path"] for s in result.get("stat_summary", [])} == {
        f"f{n:02d}.txt" for n in range(12)
    }
    assert sorted(result.get("untracked_files", [])) == [
        "untracked_a.txt", "untracked_b.txt", "untracked_c.txt",
    ]
    previews = {p["path"]: p for p in result.get("untracked_previews", [])}
    assert set(previews) == {"untracked_a.txt", "untracked_b.txt", "untracked_c.txt"}
    for p in previews.values():
        assert p.get("lines_total") == 1
        assert len(p.get("preview", "").splitlines()) <= 80
    assert "=== diff --stat ===" in (result.get("stdout") or "")
    serialized = json.dumps(result, ensure_ascii=False)
    assert len(serialized) <= 26 * 1024, (
        f"Serialized diff response must stay within budget; got {len(serialized)} chars"
    )
    # Large multi-file diff must report truncation and list omitted files
    trunc = result.get("truncated_files", [])
    assert trunc, "12 x 300-line diffs must overflow the per-file/stdout budgets"
    assert set(trunc) <= {f"f{n:02d}.txt" for n in range(12)}
    assert result.get("response_truncated") is True
    assert result.get("truncation", {}).get("budget_chars") == 24 * 1024


# ---------------------------------------------------------------------------
# B. Commit rejection on incomplete review + recovery
# ---------------------------------------------------------------------------

def test_commit_rejected_until_batched_diff_paths_review(review_session):
    """After a truncated diff, commit(stage_all=True, diff_reviewed=True) must be
    rejected; a single batched diff_paths review of all omitted paths unblocks it."""
    repo = review_session["repo"]
    ledger = review_session["ledger"]
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 300, "original")
    (repo / "keep.txt").write_text("keep\n", encoding="utf-8")
    _commit_all(repo)
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 300, "changed")

    diff1 = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))
    trunc = list(diff1.get("truncated_files", []))
    assert trunc, "expected the first diff to truncate some files"

    commit1 = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="add reviewed batch change", repo_path=str(repo),
    )
    assert commit1.get("error_code") == "unreviewed_truncated_files", (
        f"Commit must be rejected while omissions exist; got: {commit1.get('error_code')}"
    )
    omitted = commit1.get("omitted_files") or {}
    assert omitted, "rejection must list omitted files with reasons"
    assert set(omitted.values()) <= {"truncated", "untracked"}
    assert set(omitted) & set(trunc), "omitted set must include the truncated paths"
    # Staging must be untouched by the rejected commit
    staged_r = subprocess.run(
        ["git", "diff", "--cached", "--name-only"], cwd=str(repo),
        check=True, capture_output=True, text=True,
    )
    assert staged_r.stdout.strip() == "", "rejected commit must not mutate the index"
    assert ledger.omitted_paths(), "ledger must retain omissions after rejection"

    # Recovery: ONE batched diff_paths review covering all omitted paths
    diff2 = git_manage(
        action="diff", mode="both", include_status=True,
        diff_paths=sorted(omitted), repo_path=str(repo),
    )
    assert not diff2.get("truncated_files"), (
        f"Batched review of the omitted set must be complete; got: {diff2.get('truncated_files')}"
    )
    commit2 = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="add reviewed batch change", repo_path=str(repo),
    )
    assert commit2.get("error_code") is None, (
        f"Commit must succeed after complete review; got: {commit2}"
    )
    assert commit2.get("exit_code") == 0


def test_fresh_session_commit_diff_reviewed_fail_open(tmp_path, monkeypatch):
    """No prior diff in this session (empty ledger) + diff_reviewed=True must NOT
    be rejected by the review gate (fail-open for fresh sessions)."""
    _init_git_repo(tmp_path)
    (tmp_path / "solo.txt").write_text("original\n", encoding="utf-8")
    _commit_all(tmp_path)
    (tmp_path / "solo.txt").write_text("changed\n", encoding="utf-8")

    session_id = f"test-failopen-{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(_support, "ROOT", tmp_path)
    monkeypatch.setattr(_support, "SESSION_ID", session_id)
    ledger = get_review_ledger(session_id)
    assert ledger.is_empty()

    result = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="add solo change", repo_path=str(tmp_path),
    )
    assert result.get("error_code") not in (
        "unreviewed_staged_files", "unreviewed_truncated_files",
    ), f"Empty-ledger fail-open violated; got: {result}"
    assert result.get("exit_code") == 0


# ---------------------------------------------------------------------------
# C. Untracked previews: line counts, truncation, binary handling
# ---------------------------------------------------------------------------

def test_untracked_previews_line_counts_and_binary(review_session):
    """Untracked text file with >80 lines: bounded preview + correct lines_total.
    Binary untracked file: reported (binary flag or preview_error), never raises."""
    repo = review_session["repo"]
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    _commit_all(repo)

    long_text = "\n".join(f"row {i} of the long untracked file" for i in range(150)) + "\n"
    (repo / "long_new.txt").write_text(long_text, encoding="utf-8")
    (repo / "blob_new.bin").write_bytes(b"\x00\x01\x02binary-ish\x00" + b"A" * 100)

    result = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))

    assert "long_new.txt" in result.get("untracked_files", [])
    assert "blob_new.bin" in result.get("untracked_files", [])
    previews = {p["path"]: p for p in result.get("untracked_previews", [])}
    long_prev = previews.get("long_new.txt")
    assert long_prev is not None, f"long_new.txt preview missing: {previews}"
    assert long_prev.get("lines_total") == 150
    assert len(long_prev.get("preview", "").splitlines()) <= 80
    binary_prev = previews.get("blob_new.bin")
    assert binary_prev is not None, "binary untracked file must be reported, not skipped"
    assert binary_prev.get("binary") is True or "preview_error" in binary_prev
    assert "preview" not in binary_prev or not binary_prev.get("preview")


# ---------------------------------------------------------------------------
# G. Failed commit does not clear the ledger
# ---------------------------------------------------------------------------

def test_failed_commit_preserves_ledger_success_clears_it(review_session):
    """A gate-blocked or otherwise failed commit must leave the ledger intact;
    only a SUCCESSFUL commit clears it."""
    repo = review_session["repo"]
    ledger = review_session["ledger"]
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 300, "original")
    (repo / "keep.txt").write_text("keep\n", encoding="utf-8")
    _commit_all(repo)
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 300, "changed")

    diff = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))
    assert diff.get("truncated_files")  # review is partial

    commit1 = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="add partial review change", repo_path=str(repo),
    )
    assert commit1.get("error_code") == "unreviewed_truncated_files"
    assert not ledger.is_empty(), "gate-blocked commit must not clear the ledger"

    # Complete the review, then a successful commit clears the ledger
    git_manage(
        action="diff", mode="both", include_status=True,
        diff_paths=sorted(commit1.get("omitted_files") or {}), repo_path=str(repo),
    )
    commit2 = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="add partial review change", repo_path=str(repo),
    )
    assert commit2.get("exit_code") == 0
    assert ledger.is_empty(), "successful commit must clear the ledger"


def test_untracked_files_reviewed_via_preview_unblock_commit(review_session):
    """Untracked files never appear in `git diff`; their bounded preview IS the
    review. A stage_all commit after an include_status diff (previews shown) must
    succeed with the untracked files committed — no review deadlock."""
    repo = review_session["repo"]
    (repo / "app.py").write_text("print('x')\n", encoding="utf-8")
    _commit_all(repo)
    (repo / "app.py").write_text("print('changed')\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_new.py").write_text(
        "\n".join(f"line {i}" for i in range(40)) + "\n", encoding="utf-8"
    )

    diff = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))
    assert "tests/test_new.py" in diff.get("untracked_files", [])
    paths = {p["path"] for p in diff.get("untracked_previews", [])}
    assert "tests/test_new.py" in paths, "untracked file must be previewed for review"

    commit = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="add app change and new test", repo_path=str(repo),
    )
    assert commit.get("error_code") is None, f"commit must succeed; got: {commit}"
    assert commit.get("exit_code") == 0
    verified = (commit.get("verification") or {}).get("committed_files") or []
    assert "tests/test_new.py" in str(verified), f"new test file must be committed: {verified}"


def test_blind_commit_on_truncated_diff_still_blocked(review_session):
    """Core P0 guarantee: a large truncated diff must block a blind
    diff_reviewed=True stage_all commit (no silent blind commit)."""
    repo = review_session["repo"]
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 300, "original")
    _commit_all(repo)
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 300, "changed")

    diff = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))
    assert diff.get("truncated_files"), "large diff must report truncated files"
    commit = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="blind", repo_path=str(repo),
    )
    assert commit.get("error_code") == "unreviewed_truncated_files"
    # Index untouched by the rejected commit
    staged = subprocess.run(
        ["git", "diff", "--cached", "--name-only"], cwd=str(repo),
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    assert staged == "", "rejected commit must not mutate the index"
