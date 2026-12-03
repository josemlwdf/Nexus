"""Diff review, staging validation and commit gate must agree on which lines are risky."""

from __future__ import annotations

import subprocess
import uuid

import pytest

REAL_KEY = "AKIAJ5QWERTYUIOPASDF"  # shaped like a live AWS key id, no dummy marker


def _git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    import agent_backend.app.tools.lib.utils.support as support

    monkeypatch.setattr(support, "ROOT", tmp_path)
    monkeypatch.setattr(support, "SESSION_ID", f"test-parity-{uuid.uuid4().hex[:8]}")
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "t@t.com")
    _git(tmp_path, "config", "user.name", "T")
    _git(tmp_path, "config", "core.autocrlf", "false")
    return tmp_path


def _gm(**kwargs):
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    return git_manage(**kwargs)


def _seed_tracked_file_with_historic_secret(repo) -> str:
    name = "tests/test_goals.py"
    (repo / "tests").mkdir()
    (repo / name).write_text(f'KEY = "{REAL_KEY}"\n\ndef test_a():\n    assert 1\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "seed fixture with historic secret-shaped line")
    return name


def test_unchanged_historic_secret_does_not_deadlock_commit_all(repo):
    name = _seed_tracked_file_with_historic_secret(repo)
    (repo / name).write_text(f'KEY = "{REAL_KEY}"\n\ndef test_a():\n    assert 2\n')

    diff = _gm(action="diff", mode="both", include_status=True)
    assert name not in (diff.get("risk") or {})

    before = _git(repo, "rev-parse", "HEAD")
    result = _gm(action="commit", stage_all=True, message="test: tweak assertion")
    assert result.get("exit_code") == 0, result
    assert _git(repo, "rev-parse", "HEAD") != before


def test_added_risky_line_in_tracked_file_detected_by_diff_and_staging(repo):
    name = _seed_tracked_file_with_historic_secret(repo)
    (repo / name).write_text(
        f'KEY = "{REAL_KEY}"\nOTHER = "{REAL_KEY}"\n\ndef test_a():\n    assert 1\n'
    )

    diff = _gm(action="diff", mode="both", include_status=True)
    assert diff["risk"][name]["lines"][0]["line"] == 2

    added = _gm(action="add", all=True)
    assert added["error_code"] == "staging_blocked"
    assert any(f["path"] == name for f in added["blocked_files"])


def test_crlf_rewrite_with_historic_secret_does_not_deadlock_commit_all(repo):
    """EOL-only churn must not turn unchanged lines into 'added' lines for staging."""
    name = "tests/test_goals.py"
    (repo / "tests").mkdir()
    original = f'KEY = "{REAL_KEY}"\n\ndef test_a():\n    assert 1\n'
    (repo / name).write_bytes(original.encode())
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "seed LF fixture with historic secret-shaped line")

    changed = original.replace("assert 1", "assert 2")
    (repo / name).write_bytes(changed.replace("\n", "\r\n").encode())  # full CRLF rewrite

    diff = _gm(action="diff", mode="both", include_status=True)
    assert name not in (diff.get("risk") or {})

    before = _git(repo, "rev-parse", "HEAD")
    result = _gm(action="commit", stage_all=True, message="test: tweak assertion")
    assert result.get("exit_code") == 0, result
    assert _git(repo, "rev-parse", "HEAD") != before
