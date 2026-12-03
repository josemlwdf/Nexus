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


def _digest_paths(diff: dict) -> set[str]:
    """Paths covered by a digest: ` name ...` lines grouped under `dir/` headers."""
    paths: set[str] = set()
    current = ""
    for line in (diff.get("stdout") or "").splitlines():
        if line.startswith("==="):
            continue
        if line.startswith(" "):
            paths.add(current + line[1:].split(" ", 1)[0])
        else:
            current = "" if line == "./" else line
    return paths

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

def test_large_diff_returns_complete_digest(review_session):
    """A change set whose unified diff exceeds the response budget returns ONE
    complete digest: every file named (canonical `files` list), a host-side
    risk audit, and review_complete — without exhaustive pagination."""
    repo = review_session["repo"]
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 600, "original")
    (repo / "keep.txt").write_text("keep\n", encoding="utf-8")
    _commit_all(repo)
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 600, "changed")
    (repo / "untracked_a.txt").write_text("alpha\n", encoding="utf-8")
    (repo / "untracked_b.txt").write_text("beta\n", encoding="utf-8")
    (repo / "untracked_c.txt").write_text("gamma\n", encoding="utf-8")

    result = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))

    assert result.get("review_mode") == "digest_complete"
    assert result.get("digest_complete") is True
    assert result.get("review_complete") is True
    assert not result.get("next_diff_paths") and not result.get("diff_cursor")
    files = result.get("files", [])
    paths = _digest_paths(result)
    assert {f"f{n:02d}.txt" for n in range(12)} <= paths
    assert {"untracked_a.txt", "untracked_b.txt", "untracked_c.txt"} <= paths
    by_path = {entry["path"]: entry for entry in files}
    assert by_path["untracked_a.txt"]["state"] == "untracked"
    assert "=== change digest:" in (result.get("stdout") or "")
    # Risk audit runs across the whole (benign) change set: nothing risky.
    assert result.get("risky_files") == []
    serialized = json.dumps(result, ensure_ascii=False)
    assert len(serialized) <= 26 * 1024, (
        f"Serialized digest must stay within budget; got {len(serialized)} chars"
    )


def test_diff_response_exposes_canonical_files_array(review_session):
    """Every diff response carries one canonical `files` list with a per-file
    {path, state, stat, review_status} record; targeted diff_paths follow-ups
    keep it scoped to the requested paths without re-enumerating the change set."""
    repo = review_session["repo"]
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 600, "original")
    (repo / "keep.txt").write_text("keep\n", encoding="utf-8")
    _commit_all(repo)
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 600, "changed")
    (repo / "brand_new.txt").write_text("new\n", encoding="utf-8")

    result = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))

    files = result.get("files")
    assert isinstance(files, list) and files, "diff must expose a canonical files array"
    for entry in files:
        assert set(entry) >= {"path", "state", "stat", "review_status"}
        assert entry["state"] in {
            "tracked", "untracked", "crlf_only", "renamed", "deleted",
        }
        assert entry["review_status"] in {
            "complete", "partial", "omitted", "not_requested", "digest",
        }
        assert isinstance(entry["path"], str) and entry["path"]
    by_path = {entry["path"]: entry for entry in files}
    assert by_path["brand_new.txt"]["state"] == "untracked"
    # Redundant bulk arrays were removed: `files` is the single source of truth.
    assert "tracked_files" not in result
    assert "stat_summary" not in result

    # Targeted follow-up (diff_paths-scoped) must still work and keep the
    # canonical files view scoped to the requested paths.
    page2 = git_manage(
        action="diff", mode="both", include_status=True, repo_path=str(repo),
        diff_paths=["brand_new.txt"],
    )
    assert page2.get("files"), "follow-up page must still expose files"
    requested = {"brand_new.txt"}
    for entry in page2["files"]:
        assert entry["path"] in requested
        assert set(entry) >= {"path", "state", "stat", "review_status"}
        assert entry["review_status"] in {
            "complete", "partial", "omitted", "not_requested", "digest",
        }
    final = _paginate_to_completion(repo, result)
    assert final.get("review_complete")
    assert isinstance(final.get("files"), list)


# ---------------------------------------------------------------------------
# B. Commit rejection on incomplete review + recovery
# ---------------------------------------------------------------------------

def _paginate_to_completion(repo, first_result, *, max_pages=64):
    """Drive the diff pagination loop the way the agent must: follow
    next_diff_paths/diff_cursor until review_complete is true."""
    result = first_result
    pages = 0
    while not result.get("review_complete") and pages < max_pages:
        pages += 1
        kwargs = {"action": "diff", "mode": "both", "include_status": True, "repo_path": str(repo)}
        if result.get("next_diff_paths"):
            kwargs["diff_paths"] = result["next_diff_paths"]
        if result.get("diff_cursor"):
            kwargs["diff_cursor"] = result["diff_cursor"]
        result = git_manage(**kwargs)
    return result


def test_risky_lines_shown_make_content_risk_reviewable(review_session):
    """A secret in a changed file is returned as explicit risky LINES in the
    digest. Showing those lines satisfies the review, so the commit is NOT
    blocked and the agent is never forced to open the whole file."""
    repo = review_session["repo"]
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 600, "original")
    (repo / "keep.txt").write_text("keep\n", encoding="utf-8")
    _commit_all(repo)
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 600, "changed")
    (repo / "f03.txt").write_text(
        "changed line 0\n"
        "aws_access_key_id = AKIAJ5QWERTYUIOPASDF\n",
        encoding="utf-8",
    )

    diff1 = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))
    assert diff1.get("review_mode") == "digest_complete"
    risk = diff1.get("risk") or {}
    assert risk.get("f03.txt", {}).get("lines"), "the offending line must be returned"
    assert "AKIAJ5QWERTYUIOPASDF" in risk["f03.txt"]["lines"][0]["text"]
    assert risk["f03.txt"]["lines"][0]["line"] == 2
    assert risk["f03.txt"]["staging"] == "blocked_unless_authorized"
    assert "risky_lines" not in diff1 and "risk_details" not in diff1
    # The exact line lives only in `risk`; the digest just flags the path.
    assert "AKIAJ5QWERTYUIOPASDF" not in (diff1.get("stdout") or "")
    assert " f03.txt " in (diff1.get("stdout") or "") and " !" in (diff1.get("stdout") or "")
    # Sensitive-content-only risks do not block the REVIEW gate: the offending
    # lines are presented, so no whole-file inspection is required. (Staging a
    # real secret is refused separately by the pre-commit safety gate; that is
    # an unrelated policy layer, so this test stops at the review verdict.)
    assert diff1.get("risky_files") == []
    assert diff1.get("review_complete") is True
    # Digest-reviewed files are the default and appear only in the digest text;
    # `files` lists exceptions, so f03 must be covered and not an exception.
    assert "f03.txt" in _digest_paths(diff1)
    assert all(e["path"] != "f03.txt" for e in diff1["files"])
    assert diff1["risk"]["f03.txt"]["reasons"] == ["sensitive_content"]

def test_whole_file_risk_blocks_until_inspected(review_session):
    """A sensitive-filename change is a whole-file risk that cannot be expressed
    as risky lines, so it stays a blocking risky_file until inspected."""
    repo = review_session["repo"]
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    (repo / "credentials.json").write_bytes(b"\x00\x01\x02" + b"A" * 4096)
    _commit_all(repo)
    for n in range(30):
        _write_large(repo, f"f{n:02d}.txt", 400, "original")
    _commit_all(repo, "baseline")
    for n in range(30):
        _write_large(repo, f"f{n:02d}.txt", 400, "changed")
    (repo / "credentials.json").write_bytes(b"\x00\x01\x02" + b"Z" * 8192)

    diff = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))
    assert diff.get("review_mode") == "digest_complete"
    assert "credentials.json" in (diff.get("risky_files") or [])
    assert diff.get("review_complete") is False
    blob = next(e for e in diff["files"] if e["path"] == "credentials.json")
    assert blob["review_status"] == "omitted"

    # A whole-file risk blocks the REVIEW gate until it is inspected.
    commit1 = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="add reviewed batch change", repo_path=str(repo),
    )
    assert commit1.get("error_code") == "unreviewed_truncated_files"
    assert "credentials.json" in (commit1.get("unreviewed_files") or [])


def test_whole_file_risk_satisfied_by_targeted_inspection(review_session):
    """Inspecting a whole-file risk with diff_paths satisfies the review gate, so
    a subsequent commit is no longer blocked by review (staging may still apply
    its own sensitive-filename policy)."""
    repo = review_session["repo"]
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    (repo / "credentials.json").write_bytes(b"\x00\x01\x02" + b"A" * 4096)
    _commit_all(repo)
    for n in range(30):
        _write_large(repo, f"f{n:02d}.txt", 400, "original")
    _commit_all(repo, "baseline")
    for n in range(30):
        _write_large(repo, f"f{n:02d}.txt", 400, "changed")
    (repo / "credentials.json").write_bytes(b"\x00\x01\x02" + b"Q" * 8192)

    git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))
    git_manage(
        action="diff", mode="both", include_status=True, repo_path=str(repo),
        diff_paths=["credentials.json"],
    )
    ledger = review_session["ledger"]
    assert "credentials.json" not in ledger.digest_risky()
    assert ledger.unreviewed_paths({"credentials.json"}) == []
    assert "credentials.json" not in ledger.omitted_paths()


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

    _paths = {e["path"] for e in result.get("files", [])}
    assert "long_new.txt" in _paths
    assert "blob_new.bin" in _paths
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
        _write_large(repo, f"f{n:02d}.txt", 600, "original")
    (repo / "keep.txt").write_text("keep\n", encoding="utf-8")
    (repo / "credentials.json").write_bytes(b"\x00\x01\x02" + b"B" * 4096)
    _commit_all(repo)
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 600, "changed")
    (repo / "credentials.json").write_bytes(b"\x00\x01\x02" + b"W" * 8192)

    diff = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))
    assert "credentials.json" in (diff.get("risky_files") or [])  # sensitive filename needs inspection

    # A gate-blocked commit leaves the ledger intact.
    commit1 = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="add partial review change", repo_path=str(repo),
    )
    assert commit1.get("error_code") == "unreviewed_truncated_files"
    assert not ledger.is_empty(), "gate-blocked commit must not clear the ledger"

    # Inspect the risky (sensitive-name) file, stage manually, and commit; the review
    # gate is now satisfied and a successful commit clears the ledger.
    git_manage(
        action="diff", mode="both", include_status=True, repo_path=str(repo),
        diff_paths=["credentials.json"],
    )
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True, capture_output=True)
    # The inspected sensitive file stays out of this commit (policy blocks it).
    subprocess.run(
        ["git", "reset", "-q", "--", "credentials.json"],
        cwd=str(repo), check=True, capture_output=True,
    )
    commit2 = git_manage(
        action="commit", message="add partial review change", repo_path=str(repo),
    )
    assert commit2.get("exit_code") == 0, commit2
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
    assert "tests/test_new.py" in {e["path"] for e in diff.get("files", [])}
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


def test_digest_with_shown_secret_still_commits(review_session):
    """A password in a changed file is reported as a risky line in the digest;
    because that line is shown, no whole-file review is required and the review
    gate is satisfied (the digest reports review_complete)."""
    repo = review_session["repo"]
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 600, "original")
    _commit_all(repo)
    for n in range(12):
        _write_large(repo, f"f{n:02d}.txt", 600, "changed")
    (repo / "f02.txt").write_text(
        "changed\npassword = 'hunter2-should-be-secret'\n", encoding="utf-8"
    )

    diff = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))
    assert diff.get("review_mode") == "digest_complete"
    assert (diff.get("risk") or {}).get("f02.txt", {}).get("lines")
    assert diff.get("risky_files") == []
    assert diff.get("review_complete") is True
    assert "f02.txt" in _digest_paths(diff)
    assert all(e["path"] != "f02.txt" for e in diff["files"])
    # The review ledger proves the file was covered — the commit is not blocked
    # by the REVIEW gate. (The separate staging safety gate may still refuse a
    # real secret; that is out of scope for the review-gate guarantee.)
    ledger = review_session["ledger"]
    assert "f02.txt" not in ledger.unreviewed_paths(["f02.txt"])
    assert "f02.txt" not in ledger.omitted_paths()


# ---------------------------------------------------------------------------
# H. Pagination: oversized files, many files, >10 untracked, post-review edits
# ---------------------------------------------------------------------------

def test_single_huge_file_via_targeted_digest(review_session):
    """A single file whose diff exceeds the response budget is covered by the
    digest (path + stat) and can still be inspected with diff_paths; the commit
    proceeds in one round without reading the whole file."""
    repo = review_session["repo"]
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    _commit_all(repo)
    _write_large(repo, "huge.txt", 12000, "original")
    _commit_all(repo, "add huge")
    _write_large(repo, "huge.txt", 12000, "changed")

    diff = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))
    assert diff.get("review_mode") == "digest_complete"
    assert diff.get("review_complete") is True
    assert "huge.txt" in _digest_paths(diff)
    assert all(e["path"] != "huge.txt" for e in diff.get("files", []))

    # Targeted inspection pages the file with diff_cursor if requested.
    targeted = git_manage(
        action="diff", mode="both", include_status=True, repo_path=str(repo),
        diff_paths=["huge.txt"],
    )
    assert "huge.txt" in (targeted.get("stdout") or "")
    if targeted.get("diff_cursor"):
        assert targeted["diff_cursor"]["path"] == "huge.txt"

    commit = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="apply huge reviewed change", repo_path=str(repo),
    )
    assert commit.get("error_code") is None, commit
    assert commit.get("exit_code") == 0


def test_commit_allowed_after_complete_digest_of_many_files(review_session):
    """A large change set returns a complete digest (no pagination) and a
    diff_reviewed stage_all commit succeeds in one round — the core P0 fix."""
    repo = review_session["repo"]
    for n in range(20):
        _write_large(repo, f"f{n:02d}.txt", 200, "original")
    (repo / "keep.txt").write_text("keep\n", encoding="utf-8")
    _commit_all(repo)
    for n in range(20):
        _write_large(repo, f"f{n:02d}.txt", 200, "changed")

    diff = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))
    assert diff.get("review_mode") == "digest_complete"
    assert not diff.get("next_diff_paths") and not diff.get("diff_cursor")
    assert diff.get("review_complete") is True
    assert len(_digest_paths(diff)) == 20

    commit = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="apply reviewed change", repo_path=str(repo),
    )
    assert commit.get("error_code") is None, commit
    assert commit.get("exit_code") == 0


def test_more_than_ten_untracked_files_no_deadlock(review_session):
    """>10 untracked files must all be reviewable and must not deadlock the gate."""
    repo = review_session["repo"]
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    _commit_all(repo)
    for n in range(15):
        (repo / f"new_{n:02d}.txt").write_text(f"content {n}\n", encoding="utf-8")

    diff = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))
    if not diff.get("review_complete"):
        diff = _paginate_to_completion(repo, diff)
    assert diff.get("review_complete")
    commit = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="add fifteen new files", repo_path=str(repo),
    )
    assert commit.get("error_code") is None, commit
    assert commit.get("exit_code") == 0


def test_post_review_edit_invalidates_review(review_session):
    """Editing a file after it was marked fully reviewed must invalidate the
    review (SHA staleness) and block the commit."""
    repo = review_session["repo"]
    (repo / "a.txt").write_text("original\n", encoding="utf-8")
    _commit_all(repo)
    (repo / "a.txt").write_text("reviewed change\n", encoding="utf-8")

    final = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))
    if not final.get("review_complete"):
        final = _paginate_to_completion(repo, final)
    assert final.get("review_complete")

    # Edit again AFTER review but with the same staged blob would be needed to
    # trick an index-only check; here we change the worktree content outright.
    (repo / "a.txt").write_text("edited after review\n", encoding="utf-8")
    commit = git_manage(
        action="commit", stage_all=True, diff_reviewed=True, message="apply reviewed change", repo_path=str(repo),
    )
    assert commit.get("error_code") in {
        "unreviewed_truncated_files", "unreviewed_staged_files",
    }, f"post-review edit must invalidate review; got {commit}"
    assert commit.get("exit_code") == 1
    assert "a.txt" in (commit.get("unreviewed_files") or [])
