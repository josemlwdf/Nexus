"""End-to-end: 75+ file / 10k+ line change reviews and commits in one diff call.

This is the headline P0 regression: a large changeset must NOT require
exhaustive unified-diff pagination, and a diff_reviewed stage_all commit must
succeed in the same turn.
"""

from __future__ import annotations

import subprocess
import uuid
from pathlib import Path

import pytest

from agent_backend.app.tools.lib.utils import support as _support
from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage
from agent_backend.app.tools.lib.git_management.git_manage.review_ledger import (
    get_review_ledger,
)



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

@pytest.fixture()
def big_session(tmp_path, monkeypatch):
    for cmd in (
        ["git", "init"],
        ["git", "config", "user.email", "t@t.com"],
        ["git", "config", "user.name", "T"],
        ["git", "config", "core.autocrlf", "false"],
    ):
        subprocess.run(cmd, cwd=str(tmp_path), check=True, capture_output=True)
    sid = f"big-{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(_support, "ROOT", tmp_path)
    monkeypatch.setattr(_support, "SESSION_ID", sid)
    ledger = get_review_ledger(sid)
    return {"repo": tmp_path, "ledger": ledger}


def test_77_file_change_is_digest_reviewed_and_committed_in_one_call(big_session):
    repo = big_session["repo"]
    files = [f"pkg/mod_{i:02d}.py" for i in range(77)]
    for i, f in enumerate(files):
        p = repo / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(f"original {j} module {i}" for j in range(160)) + "\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=str(repo), check=True, capture_output=True)
    for i, f in enumerate(files):
        (repo / f).write_text("\n".join(f"changed {j} module {i}" for j in range(160)) + "\n", encoding="utf-8")

    diff = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))
    assert diff.get("review_mode") == "digest_complete"
    assert diff.get("review_complete") is True
    assert not diff.get("next_diff_paths") and not diff.get("diff_cursor")
    assert len(_digest_paths(diff)) == 77
    assert diff.get("risky_files") == []
    # Envelope stays well under the response budget — no exhaustive pagination.
    import json

    assert len(json.dumps(diff)) < 32 * 1024

    commit = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="update all module lines", repo_path=str(repo),
    )
    assert commit.get("error_code") is None, commit
    assert commit.get("exit_code") == 0
    sha = (commit.get("head") or {}).get("hash") or commit.get("sha")
    assert sha and len(sha) >= 7
    # A real commit exists.
    log = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True
    )
    assert log.stdout.strip().startswith(sha[:7])


# ---------------------------------------------------------------------------
# P0: binary detection, parse-safe status, deleted-file SHAs, risk clearance
# ---------------------------------------------------------------------------


def test_binary_detection_ignores_marker_text_in_source_lines():
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import (
        _is_binary_diff_section,
    )

    source = (
        "diff --git a/x.py b/x.py\nindex 1..2 100644\n--- a/x.py\n+++ b/x.py\n"
        '@@ -1 +1 @@\n-m = "Binary files "\n+m = "GIT binary patch"\n'
        "+Binary files a and b differ\n+GIT binary patch\n"
    )
    assert _is_binary_diff_section(source) is False
    assert _is_binary_diff_section(
        "diff --git a/i.png b/i.png\nindex 1..2\nBinary files a/i.png and b/i.png differ\n"
    )
    assert _is_binary_diff_section(
        "diff --git a/i.png b/i.png\nindex 1..2\nGIT binary patch\nliteral 3\nabc\n"
    )


def test_run_git_parsed_fails_closed_on_truncation(monkeypatch, tmp_path):
    from agent_backend.app.tools.lib.git_management.git_manage import git_manage as gm

    monkeypatch.setattr(gm, "_GIT_PARSE_MAX_BYTES", 16)
    monkeypatch.setattr(_support, "ROOT", tmp_path)
    r = gm._run_git_parsed(["git", "--version"], cwd=tmp_path)
    assert r["exit_code"] == 1 and r["stdout"] == "" and r["error"]


def test_path_blob_shas_handles_deleted_paths(big_session):
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import (
        _DELETED_SHA,
        _path_blob_shas,
    )

    repo = big_session["repo"]
    (repo / "keep.txt").write_text("a\n", encoding="utf-8")
    (repo / "gone.txt").write_text("b\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=str(repo), check=True, capture_output=True)
    (repo / "gone.txt").unlink()
    shas = _path_blob_shas("git", repo, ["keep.txt", "gone.txt"], worktree=True)
    assert shas["gone.txt"] == _DELETED_SHA
    assert len(shas["keep.txt"]) == 40


def test_mixed_dirty_worktree_digest_then_commit_without_pagination(big_session):
    repo = big_session["repo"]
    base = {f"src/m_{i:03d}.py": f"v0 {i}\n" for i in range(130)}
    base["src/big.py"] = "".join(f"line {i} original\n" for i in range(6000))
    base["src/gone.py"] = "gone\n"
    base["src/old_name.py"] = "rename me\n" * 20
    base["assets/logo.bin"] = bytes(range(256)) * 4
    for name, content in base.items():
        p = repo / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content if isinstance(content, bytes) else content.encode())
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=str(repo), check=True, capture_output=True)

    for i in range(130):
        (repo / f"src/m_{i:03d}.py").write_text(f"v1 {i}\n", encoding="utf-8")
    (repo / "src/big.py").write_text(
        "".join(f"line {i} changed\n" for i in range(6000)), encoding="utf-8"
    )
    (repo / "src/gone.py").unlink()
    (repo / "src/gitmod.py").write_text(
        'MARK = "Binary files "\nPATCH = "GIT binary patch"\n', encoding="utf-8"
    )
    (repo / "assets/logo.bin").write_bytes(bytes(reversed(range(256))) * 4)
    (repo / "assets/new.bin").write_bytes(b"\x00\x01\x02" * 100)
    subprocess.run(
        ["git", "mv", "src/old_name.py", "src/new_name.py"],
        cwd=str(repo), check=True, capture_output=True,
    )
    for i in range(20):
        (repo / f"untracked_{i:02d}.txt").write_text(f"u{i}\n", encoding="utf-8")

    diff = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))
    assert diff.get("review_mode") == "digest_complete"
    assert not diff.get("diff_cursor") and not diff.get("next_diff_paths")
    by_path = {f["path"]: f for f in diff["files"]}
    risk = diff.get("risk") or {}
    assert "binary" not in risk.get("src/gitmod.py", {}).get("reasons", [])
    assert by_path["assets/new.bin"]["stat"] == "binary" or "binary" in risk.get("assets/new.bin", {}).get("reasons", [])
    assert "src/gone.py" in by_path
    assert diff["risky_files"] == []
    status = diff["status"]
    # status is counts only (the digest/files already carry every path once).
    assert not any(isinstance(v, list) for v in status.values())
    reported = _digest_paths(diff)
    assert not [p for p in reported if "/" not in p and not p.startswith("untracked_")]
    assert status["modified_count"] >= 133
    assert status["deleted_count"] >= 1
    assert status["untracked_count"] >= 20

    commit = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="update mixed worktree", repo_path=str(repo),
    )
    assert commit.get("error_code") is None, commit
    assert commit.get("exit_code") == 0
    porcelain = subprocess.run(
        ["git", "status", "--porcelain"], cwd=str(repo), check=True, capture_output=True, text=True
    )
    assert porcelain.stdout.strip() == ""
