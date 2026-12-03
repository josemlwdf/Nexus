"""Review snapshot reuse, single-call staging, and the commit-all subprocess budget."""

from __future__ import annotations

import subprocess
import time
import uuid

import pytest

from agent_backend.app.tools.lib.git_management.git_manage import review_ledger as rl
from agent_backend.app.tools.lib.git_management.git_manage.git_manage import (
    _worktree_snapshot_key,
    git_manage,
)
from agent_backend.app.tools.lib.git_management.git_manage.review_ledger import (
    ReviewLedger,
    get_review_ledger,
)
from agent_backend.app.tools.lib.utils import support as _support
from agent_backend.app.tools.lib.utils.staging_validation import (
    FileClassifier,
    PolicyManager,
    StagingOrchestrator,
)
from agent_backend.app.tools.lib.utils.staging_validation.policy_manager import RiskPolicy


def _git(repo, *args) -> str:
    return subprocess.run(
        ["git", *args], cwd=str(repo), check=True, capture_output=True, text=True
    ).stdout.strip()


def _init(repo) -> None:
    for cmd in (
        ["init"],
        ["config", "user.email", "t@t.com"],
        ["config", "user.name", "T"],
        ["config", "core.autocrlf", "false"],
    ):
        _git(repo, *cmd)


def _write_modules(repo, count: int, tag: str, lines: int = 60) -> list[str]:
    paths = []
    for i in range(count):
        rel = f"pkg{i % 5}/mod_{i:03d}.py"
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(f"{tag} {j} module {i}\n" for j in range(lines)))
        paths.append(rel)
    return paths


@pytest.fixture()
def session_repo(tmp_path, monkeypatch):
    _init(tmp_path)
    sid = f"snap-{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(_support, "ROOT", tmp_path)
    monkeypatch.setattr(_support, "SESSION_ID", sid)
    return tmp_path, get_review_ledger(sid)


@pytest.fixture()
def big_dirty_repo(session_repo):
    repo, ledger = session_repo
    paths = _write_modules(repo, 60, "original")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "baseline")
    _write_modules(repo, 60, "changed")
    (repo / "pkg0" / "brand_new.py").write_text("x = 1\n")
    return repo, ledger, paths


class _Spy:
    """Count every `git` process started in this interpreter."""

    def __init__(self, monkeypatch) -> None:
        self.commands: list[list[str]] = []
        spy = self
        real_popen = subprocess.Popen

        class CountingPopen(real_popen):  # type: ignore[misc, valid-type]
            def __init__(self, args, *a, **kw):
                if isinstance(args, (list, tuple)) and args and str(args[0]).endswith("git"):
                    spy.commands.append([str(x) for x in args])
                super().__init__(args, *a, **kw)

        monkeypatch.setattr(subprocess, "Popen", CountingPopen)

    def matching(self, *needles: str) -> list[list[str]]:
        return [c for c in self.commands if all(n in c for n in needles)]


# --------------------------------------------------------------------------
# Ledger snapshot unit behaviour
# --------------------------------------------------------------------------

KEY = ("/repo", "abc123", "digest-1")


def test_snapshot_hit_returns_stored_classifications():
    ledger = ReviewLedger()
    ledger.store_snapshot(KEY, {"a.py": (True, object())})
    assert set(ledger.snapshot_classifications(KEY)) == {"a.py"}


@pytest.mark.parametrize(
    "other",
    [
        ("/repo", "abc123", "digest-2"),  # worktree changed
        ("/repo", "def456", "digest-1"),  # HEAD moved
        ("/other", "abc123", "digest-1"),  # different repo
    ],
)
def test_snapshot_key_mismatch_misses_and_drops(other):
    ledger = ReviewLedger()
    ledger.store_snapshot(KEY, {"a.py": (True, object())})
    assert ledger.snapshot_classifications(other) is None
    # A miss discards the stale entry: the original key no longer hits either.
    assert ledger.snapshot_classifications(KEY) is None


def test_snapshot_expires_after_ttl(monkeypatch):
    ledger = ReviewLedger()
    ledger.store_snapshot(KEY, {"a.py": (True, object())})
    monkeypatch.setattr(rl, "SNAPSHOT_TTL_SECONDS", -1.0)
    assert ledger.snapshot_classifications(KEY) is None


def test_clear_drops_snapshot_and_snapshot_is_not_review_activity():
    ledger = ReviewLedger()
    ledger.store_snapshot(KEY, {"a.py": (True, object())})
    assert ledger.is_empty(), "a snapshot must not count as review activity"
    ledger.clear()
    assert ledger.snapshot_classifications(KEY) is None


# --------------------------------------------------------------------------
# Worktree fingerprint invalidation
# --------------------------------------------------------------------------

def test_fingerprint_changes_on_every_kind_of_worktree_mutation(session_repo):
    repo, _ledger = session_repo
    (repo / "a.py").write_text("one\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "base")
    (repo / "a.py").write_text("two\n")  # tracked + modified

    def key():
        return _worktree_snapshot_key("git", repo)

    first = key()
    assert first == key(), "fingerprint must be stable for an unchanged worktree"

    # A second edit leaves the porcelain status line identical (" M a.py").
    time.sleep(0.02)
    (repo / "a.py").write_text("two plus a longer second edit\n")
    after_edit = key()
    assert after_edit != first

    (repo / "new.py").write_text("n\n")  # new untracked file
    after_new = key()
    assert after_new != after_edit

    _git(repo, "add", "-A")
    assert key() != after_new  # staging changes the status records

    _git(repo, "commit", "-m", "next")
    assert key()[1] != first[1]  # HEAD moved


# --------------------------------------------------------------------------
# Orchestrator: single `git add`, cached classification
# --------------------------------------------------------------------------

def _orchestrator(repo):
    classifier = FileClassifier(repo, policy_override=PolicyManager.load_override(repo))
    return StagingOrchestrator(repo, classifier, RiskPolicy.BALANCED), classifier


def test_staging_runs_one_git_add_for_the_whole_set(session_repo, monkeypatch):
    repo, _ledger = session_repo
    _write_modules(repo, 25, "v1", lines=3)
    (repo / "debug.log").write_text("noise\n")
    orchestrator, _ = _orchestrator(repo)
    spy = _Spy(monkeypatch)

    result = orchestrator.prepare_staging(preview_only=False, exclude_paths=["*.log"])

    adds = spy.matching("add")
    assert len(adds) == 1, adds
    staged = set(_git(repo, "diff", "--cached", "--name-only").splitlines())
    assert len(staged) == 25 and "debug.log" not in staged
    assert set(result.staging_token.staged_files) == staged


def test_staging_stages_deletions_and_literal_glob_names(session_repo):
    repo, _ledger = session_repo
    (repo / "gone.py").write_text("x = 1\n")
    (repo / "keep[1].py").write_text("y = 1\n")
    (repo / "keep1.py").write_text("z = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "base")
    (repo / "gone.py").unlink()
    (repo / "keep[1].py").write_text("y = 2\n")
    orchestrator, _ = _orchestrator(repo)

    orchestrator.prepare_staging(preview_only=False, include_paths=["gone.py", "keep[1].py"])

    staged = set(_git(repo, "diff", "--cached", "--name-only").splitlines())
    assert staged == {"gone.py", "keep[1].py"}  # keep1.py was not matched by the glob


def test_unapproved_index_entries_are_rolled_back(session_repo, monkeypatch):
    repo, _ledger = session_repo
    (repo / "ok.py").write_text("x = 1\n")
    (repo / "extra.py").write_text("y = 1\n")
    orchestrator, _ = _orchestrator(repo)
    real = orchestrator._run_git

    def sneaky(args, timeout=30, input_text=None):
        out = real(args, timeout=timeout, input_text=input_text)
        if "add" in args:
            real(["add", "--", "extra.py"])  # something outside the approved set
        return out

    monkeypatch.setattr(orchestrator, "_run_git", sneaky)
    with pytest.raises(RuntimeError, match="unapproved paths"):
        orchestrator.prepare_staging(preview_only=False, include_paths=["ok.py"])
    assert "extra.py" not in _git(repo, "diff", "--cached", "--name-only").splitlines()


def test_cached_classifications_skip_classification(session_repo, monkeypatch):
    repo, _ledger = session_repo
    _write_modules(repo, 8, "v1", lines=3)
    orchestrator, classifier = _orchestrator(repo)
    orchestrator.prepare_staging(preview_only=True)
    cached = dict(orchestrator.last_classifications)
    assert len(cached) == 8

    calls: list[list] = []
    real = classifier.classify_batch
    monkeypatch.setattr(
        classifier, "classify_batch", lambda files: calls.append(list(files)) or real(files)
    )
    orchestrator.prepare_staging(preview_only=True, cached_classifications=cached)
    assert calls == [] and orchestrator.classification_cache_hits == 8

    # A path under content-risk authorization is always re-classified.
    orchestrator.prepare_staging(
        preview_only=True,
        cached_classifications=cached,
        authorized_paths=["pkg0/mod_000.py"],
    )
    assert [p for batch in calls for p, _ in batch] == ["pkg0/mod_000.py"]


def test_batched_added_lines_still_find_secrets_in_tracked_files(session_repo):
    repo, _ledger = session_repo
    for i in range(4):
        (repo / f"m{i}.py").write_text("a = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "base")
    for i in range(4):
        (repo / f"m{i}.py").write_text("a = 1\nb = 2\n")
    (repo / "m2.py").write_text('a = 1\nKEY = "AKIAJ5QWERTYUIOPASDF"\n')
    classifier = FileClassifier(repo)
    found = {
        fc.path: fc.category
        for fc in classifier.classify_batch([(f"m{i}.py", "M") for i in range(4)])
    }
    assert found["m2.py"] == "sensitive"
    assert {found[p] for p in ("m0.py", "m1.py", "m3.py")} == {"normal"}


# --------------------------------------------------------------------------
# End to end: diff digest primes the snapshot, commit reuses it
# --------------------------------------------------------------------------

def _count_classification(monkeypatch) -> list[int]:
    sizes: list[int] = []
    real = FileClassifier.classify_batch

    def counting(self, files):
        sizes.append(len(files))
        return real(self, files)

    monkeypatch.setattr(FileClassifier, "classify_batch", counting)
    return sizes


def test_commit_reuses_digest_snapshot_without_reclassifying(big_dirty_repo, monkeypatch):
    repo, _ledger, _paths = big_dirty_repo
    diff = git_manage(action="diff", mode="both", repo_path=str(repo))
    assert diff.get("review_mode") == "digest_complete", diff.get("review_mode")
    sizes = _count_classification(monkeypatch)
    spy = _Spy(monkeypatch)

    commit = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="update all modules", repo_path=str(repo),
    )

    assert commit.get("exit_code") == 0, commit
    assert sizes == [], f"commit re-classified files: {sizes}"
    assert len(spy.matching("add")) == 1
    assert _git(repo, "status", "--porcelain") == ""


def test_touching_a_file_after_the_digest_forces_reclassification(big_dirty_repo, monkeypatch):
    repo, _ledger, paths = big_dirty_repo
    git_manage(action="diff", mode="both", repo_path=str(repo))
    time.sleep(0.02)
    target = repo / paths[0]
    target.write_bytes(target.read_bytes())  # same content, new mtime: ledger gate passes
    import os

    os.utime(target, ns=(time.time_ns(), time.time_ns() + 5_000_000))
    sizes = _count_classification(monkeypatch)

    commit = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="update all modules", repo_path=str(repo),
    )

    assert commit.get("exit_code") == 0, commit
    assert sum(sizes) >= 61, f"expected a full re-classification, saw {sizes}"


def test_edited_file_after_digest_is_not_committed_on_a_stale_review(big_dirty_repo):
    repo, _ledger, paths = big_dirty_repo
    git_manage(action="diff", mode="both", repo_path=str(repo))
    (repo / paths[3]).write_text('KEY = "AKIAJ5QWERTYUIOPASDF"\n')

    commit = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="update all modules", repo_path=str(repo),
    )

    assert commit.get("exit_code") != 0
    assert commit.get("error_code") in {"unreviewed_staged_files", "staging_blocked"}
    assert _git(repo, "log", "--oneline").count("\n") == 0  # still only the baseline


def test_commit_all_subprocess_budget(big_dirty_repo, monkeypatch):
    repo, _ledger, _paths = big_dirty_repo
    git_manage(action="diff", mode="both", repo_path=str(repo))
    spy = _Spy(monkeypatch)

    commit = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="update all modules", repo_path=str(repo),
    )

    assert commit.get("exit_code") == 0, commit
    per_file_scans = [c for c in spy.commands if "--unified=0" in c]
    assert per_file_scans == [], per_file_scans
    # Independent of the 61 changed files: the count is a fixed pipeline.
    assert len(spy.commands) <= 24, [" ".join(c[1:4]) for c in spy.commands]
    # Post-commit facts come from exactly two `git show` calls.
    assert len(spy.matching("show")) == 2
    assert commit["verification"]["committed_files_count"] == 61
    assert commit["head"]["subject"] == "update all modules"
    assert commit["uncommitted_changes"] == {"staged": [], "unstaged": [], "untracked_files": []}
