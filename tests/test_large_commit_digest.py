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
    assert "files" not in diff
    risk = diff.get("risk") or {}
    stdout = diff.get("stdout") or ""
    assert "binary" not in risk.get("src/gitmod.py", {}).get("reasons", [])
    assert "new.bin [untracked] binary" in stdout or "binary" in risk.get("assets/new.bin", {}).get("reasons", [])
    assert "gone.py [deleted]" in stdout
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


def test_167_file_digest_fits_hard_response_budget(big_session):
    import json

    repo = big_session["repo"]
    tracked = [f"services/component_{i // 20:02d}/module_{i:03d}.py" for i in range(151)]
    for i, name in enumerate(tracked):
        p = repo / name
        p.parent.mkdir(parents=True, exist_ok=True)
        body = "".join(
            f"def handler_{i}_{k}_with_a_deliberately_long_symbol_name(arg):\n    return {k}\n\n"
            for k in range(6)
        )
        p.write_text(body, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=str(repo), check=True, capture_output=True)
    for i, name in enumerate(tracked):
        text = (repo / name).read_text(encoding="utf-8")
        (repo / name).write_text(text.replace("return", "result =", 3 + i % 3), encoding="utf-8")
    # A risky line stays fully reported in `risk` whatever the digest does.
    (repo / "services/component_00/module_000.py").write_text(
        "def handler_0_0():\n    password = 'hunter2-should-be-secret'\n" * 40, encoding="utf-8"
    )
    for i in range(16):
        (repo / f"untracked_{i:02d}.txt").write_text(f"u{i}\n" * 30, encoding="utf-8")

    diff = git_manage(action="diff", mode="both", include_status=True, repo_path=str(repo))

    assert diff.get("review_mode") == "digest_complete"
    assert diff["file_count"] == 167
    assert "files" not in diff
    assert len(json.dumps(diff)) <= 9600
    # Risk findings and authorization information are complete.
    risk = diff["risk"]["services/component_00/module_000.py"]
    assert risk["staging"] == "blocked_unless_authorized"
    assert risk["lines"]
    assert diff["review_complete"] is True and diff["risky_files"] == []
    assert "hunter2-should-be-secret" not in diff["stdout"]
    # The digest still names every file (previews shrink before paths are dropped).
    assert len(_digest_paths(diff)) == 167
    # ~4 chars per token upper bound keeps consumption below 2,400 tokens.
    assert len(json.dumps(diff)) / 4 < 2400


def test_digest_drops_tail_files_when_even_bare_listing_exceeds_budget():
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import _fit_digest_text

    entries = [
        {
            "dir": f"very/long/directory/path/segment_{i:04d}/",
            "name": f"file_{i:04d}.py",
            "state": "tracked",
            "stat": "+1/-1",
            "risky": False,
            "headers": [],
            "churn": 2,
        }
        for i in range(600)
    ]
    text = _fit_digest_text("=== header ===", entries, budget=3000)
    assert len(text) <= 3000
    assert "more files not listed" in text


# ---------------------------------------------------------------------------
# Change statistics: one counting semantics for digest, diff and commit
# ---------------------------------------------------------------------------


def _run(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True)


def test_change_stats_counts_partially_staged_path_once_against_head(big_session):
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import _change_stats

    repo = big_session["repo"]
    target = repo / "a.txt"
    target.write_text("".join(f"l{i}\n" for i in range(10)))
    _run(repo, "add", ".")
    _run(repo, "commit", "-m", "base")
    target.write_text(target.read_text() + "s1\ns2\ns3\n")
    _run(repo, "add", "a.txt")
    target.write_text(target.read_text() + "u1\nu2\n")

    stats = _change_stats("git", repo, mode="both")
    assert stats["per_path"]["a.txt"] == (5, 0)
    assert (stats["additions"], stats["deletions"]) == (5, 0)
    assert _change_stats("git", repo, mode="staged")["per_path"]["a.txt"] == (3, 0)
    assert _change_stats("git", repo, mode="unstaged")["per_path"]["a.txt"] == (2, 0)


def test_change_stats_counts_untracked_text_and_flags_binary(big_session):
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import (
        _change_stats,
        _format_stat,
    )

    repo = big_session["repo"]
    (repo / "base.txt").write_text("x\n")
    _run(repo, "add", ".")
    _run(repo, "commit", "-m", "base")
    (repo / "new.txt").write_text("one\ntwo\nthree\nfour")  # unterminated last line
    (repo / "blob.bin").write_bytes(b"\x00\x01\x02")
    (repo / "empty.txt").write_text("")

    stats = _change_stats("git", repo, mode="both", untracked=["new.txt", "blob.bin", "empty.txt"])
    assert stats["per_path"]["new.txt"] == (4, 0)
    assert stats["per_path"]["empty.txt"] == (0, 0)
    assert _format_stat(stats["per_path"]["blob.bin"]) == "binary"
    assert (stats["additions"], stats["deletions"]) == (4, 0)


def test_change_stats_reports_crlf_normalization_separately(big_session):
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import _change_stats

    repo = big_session["repo"]
    (repo / "eol.txt").write_bytes(b"a\nb\nc\n")
    (repo / "real.txt").write_bytes(b"a\nb\n")
    _run(repo, "add", ".")
    _run(repo, "commit", "-m", "base")
    (repo / "eol.txt").write_bytes(b"a\r\nb\r\nc\r\n")  # line endings only
    (repo / "real.txt").write_bytes(b"a\r\nb\r\nnew\r\n")  # real line + CRLF

    stats = _change_stats("git", repo, mode="both")
    assert "eol.txt" not in stats["per_path"]
    assert stats["per_path"]["real.txt"] == (1, 0)
    assert stats["crlf_normalized"] == ["eol.txt", "real.txt"]


def test_digest_stats_match_commit_stat_including_untracked(big_session):
    repo = big_session["repo"]
    files = [f"pkg/mod_{i:02d}.py" for i in range(60)]
    for i, f in enumerate(files):
        p = repo / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(f"original {j} module {i}\n" for j in range(160)))
    _run(repo, "add", ".")
    _run(repo, "commit", "-m", "baseline")
    for i, f in enumerate(files):
        (repo / f).write_text("".join(f"changed {j} module {i}\n" for j in range(160)))
    # Partially staged tracked file plus untracked text files.
    _run(repo, "add", files[0])
    (repo / files[0]).write_text((repo / files[0]).read_text() + "extra\n")
    for k in range(3):
        (repo / f"pkg/new_{k}.txt").write_text("".join(f"n{j}\n" for j in range(20)))

    diff = git_manage(action="diff", mode="both", repo_path=str(repo))
    assert diff.get("review_mode") == "digest_complete"
    assert diff["additions"] >= 3 * 20  # untracked additions are not dropped

    commit = git_manage(
        action="commit", stage_all=True, diff_reviewed=True,
        message="update all", repo_path=str(repo),
    )
    assert commit.get("exit_code") == 0, commit
    stat = commit["commit_stat"]
    assert (stat["additions"], stat["deletions"]) == (diff["additions"], diff["deletions"])
    assert stat["files"] == diff["file_count"]
    assert stat["crlf_normalized"] == diff["crlf_normalized"] == []


def test_small_diff_totals_match_commit_stat(big_session):
    repo = big_session["repo"]
    (repo / "a.txt").write_text("".join(f"l{i}\n" for i in range(10)))
    _run(repo, "add", ".")
    _run(repo, "commit", "-m", "base")
    (repo / "a.txt").write_text((repo / "a.txt").read_text() + "s1\ns2\n")
    _run(repo, "add", "a.txt")
    (repo / "a.txt").write_text((repo / "a.txt").read_text() + "u1\n")
    (repo / "new.txt").write_text("x\ny\nz")

    diff = git_manage(action="diff", mode="both", repo_path=str(repo))
    assert diff.get("review_mode") != "digest_complete"
    assert (diff["additions"], diff["deletions"]) == (6, 0)

    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import (
        _numstat_with_crlf,
    )

    _run(repo, "add", "-A")
    _run(repo, "commit", "-m", "small")
    committed, _crlf = _numstat_with_crlf(
        ["git", "show", "--numstat", "-z", "--format=", "HEAD"], cwd=repo
    )
    assert sum(a or 0 for a, _d in committed.values()) == diff["additions"]
    assert sum(d or 0 for _a, d in committed.values()) == diff["deletions"]
