"""End-to-end 'commit all' flow on a large dirty repository (git_manage level)."""

from __future__ import annotations

import json
import subprocess
import uuid

import pytest

N_FILES = 138


def _git(repo, *args) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture()
def dirty_repo(tmp_path, monkeypatch):
    import agent_backend.app.tools.lib.utils.support as support

    monkeypatch.setattr(support, "ROOT", tmp_path)
    monkeypatch.setattr(support, "SESSION_ID", f"test-e2e-{uuid.uuid4().hex[:8]}")
    for cmd in (
        ["git", "init"],
        ["git", "config", "user.email", "t@t.com"],
        ["git", "config", "user.name", "T"],
        ["git", "config", "core.autocrlf", "false"],
    ):
        subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "pkg").mkdir()
    for i in range(N_FILES):
        (tmp_path / "pkg" / f"mod_{i:03d}.py").write_text(f"VALUE = {i}\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-m", "init")
    for i in range(N_FILES):
        (tmp_path / "pkg" / f"mod_{i:03d}.py").write_text(
            f"VALUE = {i}\n" + "".join(f"EXTRA_{j} = {i * j}\n" for j in range(20))
        )
    return tmp_path


def test_commit_all_on_138_modified_files(dirty_repo):
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    before = _git(dirty_repo, "rev-parse", "HEAD").strip()

    diff = git_manage(action="diff", mode="both", include_status=True)
    assert "error_code" not in diff, diff
    assert diff.get("review_complete") is True
    assert len(json.dumps(diff)) < 14_000

    result = git_manage(
        action="commit", stage_all=True, diff_reviewed=True, message="feat(pkg): add EXTRA to all modules"
    )
    assert result.get("error_code") != "tool_error", result
    assert "error" not in result and result.get("exit_code", 0) == 0, result

    after = _git(dirty_repo, "rev-parse", "HEAD").strip()
    assert after != before
    assert _git(dirty_repo, "rev-list", "--count", f"{before}..{after}").strip() == "1"
    changed = [p for p in _git(dirty_repo, "show", "--name-only", "--format=", "HEAD").splitlines() if p]
    assert {f"pkg/mod_{i:03d}.py" for i in range(N_FILES)} <= set(changed)
    # Nothing excluded: the working tree has no remaining modifications to tracked files.
    assert not [l for l in _git(dirty_repo, "status", "--porcelain").splitlines() if not l.startswith("??")]
