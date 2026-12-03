"""Commit message validation/sanitizing and exclude_paths on commit(stage_all)."""

from __future__ import annotations

import subprocess
import uuid

import pytest

from agent_backend.app.tools.lib.git_management.git_manage.git_manage import (
    _is_trivial_commit_subject,
    _sanitize_commit_message,
)


@pytest.mark.parametrize("subject", ["commit", "Update", "WIP.", "misc", "changes"])
def test_trivial_subjects_rejected(subject):
    assert _is_trivial_commit_subject(subject)


@pytest.mark.parametrize(
    "subject",
    ["commit these changes", "fix commit gate deadlock", "update login validation"],
)
def test_word_commit_is_allowed_in_real_messages(subject):
    assert not _is_trivial_commit_subject(subject)


def test_pseudo_trailers_are_stripped():
    message = (
        "feat: add login validation\n\nBody line stays.\n"
        "stage_all: true\ndiff_reviewed=True\n  allow_risky_paths: ['a']\n"
    )
    assert _sanitize_commit_message(message) == (
        "feat: add login validation\n\nBody line stays."
    )


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    import agent_backend.app.tools.lib.utils.support as support

    monkeypatch.setattr(support, "ROOT", tmp_path)
    monkeypatch.setattr(support, "SESSION_ID", f"test-msg-{uuid.uuid4().hex[:8]}")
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


def _git(repo, *args) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout


def test_commit_strips_pseudo_trailers_from_recorded_message(repo):
    (repo / "b.txt").write_text("b\n")
    _gm(action="diff", mode="both", include_status=True)
    result = _gm(
        action="commit",
        stage_all=True,
        message="feat: add b\n\nstage_all: true\ndiff_reviewed: true",
    )
    assert result.get("exit_code") == 0, result
    body = _git(repo, "log", "-1", "--format=%B")
    assert "stage_all" not in body and "diff_reviewed" not in body
    assert body.startswith("feat: add b")


def test_commit_stage_all_honors_exclude_paths(repo):
    (repo / "keep.txt").write_text("keep\n")
    (repo / "skip.log").write_text("skip\n")
    (repo / "scratch").mkdir()
    (repo / "scratch" / "n.txt").write_text("n\n")
    _gm(action="diff", mode="both", include_status=True)

    result = _gm(
        action="commit",
        stage_all=True,
        exclude_paths=["*.log", "scratch/**"],
        message="feat: add keep file",
    )
    assert result.get("exit_code") == 0, result
    committed = _git(repo, "show", "--name-only", "--format=", "HEAD").split()
    assert "keep.txt" in committed
    assert "skip.log" not in committed and "scratch/n.txt" not in committed
    assert "skip.log" in _git(repo, "status", "--porcelain")
