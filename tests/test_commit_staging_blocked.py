"""commit(stage_all=True) must return structured validation_failed when staging is blocked."""

from __future__ import annotations

import subprocess
import uuid

import pytest


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    import agent_backend.app.tools.lib.utils.support as support

    monkeypatch.setattr(support, "ROOT", tmp_path)
    monkeypatch.setattr(support, "SESSION_ID", f"test-blocked-{uuid.uuid4().hex[:8]}")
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


def _head(repo) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_commit_stage_all_blocked_returns_structured_validation_failed(repo):
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    (repo / "a.txt").write_text("two\n")
    (repo / ".env").write_text("API_KEY=abcdefghijklmnop\n")
    before = _head(repo)

    result = git_manage(action="commit", stage_all=True, message="feat: update a", diff_reviewed=True)

    assert result.get("error_code") != "tool_error"
    assert result["error"] == "validation_failed"
    assert result["error_code"] == "staging_blocked"
    assert any(f["path"] == ".env" for f in result["blocked_files"])
    assert result["suggested_actions"]
    assert _head(repo) == before  # nothing was committed
