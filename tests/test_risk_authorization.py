"""Shared risk classification across diff/add/commit and explicit risk authorization."""

from __future__ import annotations

import subprocess
import uuid

import pytest

from agent_backend.app.tools.lib.git_management.git_manage.review_ledger import (
    ReviewLedger,
)

REAL_KEY = "AKIAJ5QWERTYUIOPASDF"  # shaped like a live AWS key id, no dummy marker
DUMMY_KEY = "AKIAIOSFODNN7EXAMPLE"  # AWS documentation key


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    import agent_backend.app.tools.lib.utils.support as support

    monkeypatch.setattr(support, "ROOT", tmp_path)
    monkeypatch.setattr(support, "SESSION_ID", f"test-risk-{uuid.uuid4().hex[:8]}")
    for cmd in (
        ["git", "init"],
        ["git", "config", "user.email", "t@t.com"],
        ["git", "config", "user.name", "T"],
        ["git", "config", "core.autocrlf", "false"],
    ):
        subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "a.txt").write_text("one\n")
    subprocess.run(["git", "add", "a.txt"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)
    return tmp_path


def _gm(**kwargs):
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    return git_manage(**kwargs)


def _head(repo) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _write_test_file(repo, key: str, name: str = "tests/test_creds.py") -> str:
    path = repo / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(f'AWS_KEY = "{key}"\n')
    return name


def test_dummy_credential_consistent_across_diff_add_commit(repo):
    name = _write_test_file(repo, DUMMY_KEY)

    diff = _gm(action="diff", mode="both", include_status=True)
    assert name not in (diff.get("risk") or {})

    added = _gm(action="add", all=True)
    assert added.get("error_code") is None
    assert added["staged_count"] == 2  # test file + seeded .gitignore
    assert name in [f["file"] for f in added["staged_diff_summary"]["files"]]

    # add also stages .gitignore; review the staged set once more, then commit.
    _gm(action="diff", mode="both", include_status=True)
    committed = _gm(action="commit", message="test: add dummy fixture", diff_reviewed=True)
    assert committed.get("exit_code") == 0, committed


def test_dummy_credential_commit_stage_all(repo):
    _write_test_file(repo, DUMMY_KEY)
    _gm(action="diff", mode="both", include_status=True)
    before = _head(repo)
    result = _gm(action="commit", stage_all=True, message="test: dummy", diff_reviewed=True)
    assert result.get("exit_code") == 0, result
    assert _head(repo) != before


def test_genuine_credential_in_tests_dir_is_reported_and_blocked(repo):
    name = _write_test_file(repo, REAL_KEY)

    diff = _gm(action="diff", mode="both", include_status=True)
    entry = diff["risk"][name]
    assert entry["staging"] == "blocked_unless_authorized"
    assert entry["lines"][0]["line"] == 1

    added = _gm(action="add", all=True)
    assert added["error_code"] == "staging_blocked"
    assert any(f["path"] == name for f in added["blocked_files"])
    assert any("allow_risky_paths" in a for a in added["suggested_actions"])


def test_genuine_credential_blocks_commit_stage_all(repo):
    _write_test_file(repo, REAL_KEY)
    _gm(action="diff", mode="both", include_status=True)
    before = _head(repo)
    committed = _gm(action="commit", stage_all=True, message="x", diff_reviewed=True)
    assert committed["error_code"] == "staging_blocked"
    assert _head(repo) == before


def test_allow_risky_paths_authorizes_reviewed_content_risk(repo):
    name = _write_test_file(repo, REAL_KEY)
    _gm(action="diff", mode="both", include_status=True)

    before = _head(repo)
    result = _gm(
        action="commit",
        stage_all=True,
        message="test: reviewed fixture",
        diff_reviewed=True,
        allow_risky_paths=[name],
    )
    assert result.get("exit_code") == 0, result
    assert result["authorized_risky"] == [name]
    assert _head(repo) != before


def test_allow_risky_paths_requires_prior_diff(repo):
    name = _write_test_file(repo, REAL_KEY)
    result = _gm(action="add", all=True, allow_risky_paths=[name])
    assert result["error_code"] == "staging_blocked"
    assert name in result["unauthorized_risky_paths"]


def test_allow_risky_paths_rejected_after_content_change(repo):
    name = _write_test_file(repo, REAL_KEY)
    _gm(action="diff", mode="both", include_status=True)
    (repo / name).write_text(f'AWS_KEY = "{REAL_KEY}"\nOTHER = 1\n')

    result = _gm(action="add", all=True, allow_risky_paths=[name])
    assert result["error_code"] == "staging_blocked"
    assert "content changed" in result["unauthorized_risky_paths"][name]


def test_allow_risky_paths_rejected_after_head_change(repo):
    name = _write_test_file(repo, REAL_KEY)
    _gm(action="diff", mode="both", include_status=True)
    (repo / "b.txt").write_text("b\n")
    subprocess.run(["git", "add", "b.txt"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "move head"], cwd=repo, check=True, capture_output=True)

    result = _gm(action="add", all=True, allow_risky_paths=[name])
    assert result["error_code"] == "staging_blocked"
    assert "HEAD changed" in result["unauthorized_risky_paths"][name]


def test_sensitive_filename_can_never_be_authorized(repo):
    (repo / ".env").write_text("API_KEY=abcdefghijklmnop\n")
    _gm(action="diff", mode="both", include_status=True)

    result = _gm(action="add", all=True, allow_risky_paths=[".env"])
    assert result["error_code"] == "staging_blocked"
    assert "never be authorized" in result["unauthorized_risky_paths"][".env"]


def test_ledger_review_stale_when_head_changes():
    ledger = ReviewLedger()
    ledger.record_fully_reviewed(["a.py"], shas={"a.py": "s1"}, head="h1")
    assert ledger.review_status("a.py", current_shas={"a.py": "s1"}, current_head="h1") == "complete"
    assert ledger.review_status("a.py", current_shas={"a.py": "s1"}, current_head="h2") == "stale"
    assert ledger.review_status("a.py", current_shas={"a.py": "s2"}, current_head="h1") == "stale"
