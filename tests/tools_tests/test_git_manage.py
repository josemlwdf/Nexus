"""Backend integration test for the git_manage native tool."""

from __future__ import annotations

import subprocess

import agent_backend.app.agent.loop as loop_module

from tests.tools_tests.conftest import (
    get_tool_messages,
    parse_tool_result,
    tool_completion,
    wait_job,
)


def _init_repo(path) -> None:
    """Initialize a bare git repo suitable for status queries."""
    for cmd in (
        ["git", "init"],
        ["git", "config", "user.email", "test@test.com"],
        ["git", "config", "user.name", "Test"],
    ):
        subprocess.run(cmd, cwd=str(path), check=True, capture_output=True)


def test_git_manage_status_through_backend(backend, monkeypatch, tmp_path):
    """git_manage(action='status') must return status info through the backend job."""
    _init_repo(tmp_path)

    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("git_manage", {"action": "status", "repo_path": str(tmp_path)}),
    )

    app, client = backend
    resp = client.post(
        "/jobs",
        json={"prompt": "Get git status", "working_directory": str(tmp_path)},
    )
    assert resp.status_code == 202
    job = wait_job(client, resp.get_json()["job_id"])

    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job={job}"
    result = parse_tool_result(tool_msgs[0])
    assert isinstance(result, dict), f"Expected dict, got: {result!r}"
    assert "error_code" not in result, f"Tool returned error: {result!r}"
    # Status response includes branch or porcelain data
    assert any(k in result for k in ("branch", "files", "stdout", "staged", "unstaged", "clean")), (
        f"Unexpected status shape: {result!r}"
    )


# ---------------------------------------------------------------------------
# Helpers shared by the new regression tests below
# ---------------------------------------------------------------------------


def _setup_repo_with_initial_commit(path, files=None) -> None:
    """Initialize a repo and create an initial commit with the given files."""
    _init_repo(path)
    files = files or {"placeholder.txt": "placeholder\n"}
    for name, content in files.items():
        filepath = path / name
        filepath.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            filepath.write_bytes(content)
        else:
            filepath.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=str(path), check=True, capture_output=True)


def _run_git_manage_job(backend, monkeypatch, tmp_path, tool_args: dict) -> dict:
    """Submit a git_manage job and return the parsed tool result dict."""
    app, client = backend
    monkeypatch.setattr(
        loop_module,
        "completion",
        tool_completion("git_manage", {"repo_path": str(tmp_path), **tool_args}),
    )
    resp = client.post(
        "/jobs",
        json={"prompt": "run git op", "working_directory": str(tmp_path)},
    )
    assert resp.status_code == 202
    job = wait_job(client, resp.get_json()["job_id"])
    tool_msgs = get_tool_messages(job)
    assert tool_msgs, f"No tool messages in history; job={job}"
    return parse_tool_result(tool_msgs[0])


# ---------------------------------------------------------------------------
# CRLF-only detection: deleted empty file must not be flagged
# ---------------------------------------------------------------------------


def test_git_manage_deleted_empty_file_not_crlf_flagged(backend, monkeypatch, tmp_path):
    """Deleting an empty committed file must not trigger the CRLF-only staging gate."""
    _setup_repo_with_initial_commit(tmp_path, {
        "real.txt": "some content\n",
        "empty.txt": "",
    })
    # Remove the empty file from disk — stage_all=True will stage the deletion.
    (tmp_path / "empty.txt").unlink()

    result = _run_git_manage_job(backend, monkeypatch, tmp_path, {
        "action": "commit",
        "stage_all": True,
        "message": "remove empty placeholder file",
    })

    assert isinstance(result, dict), f"Expected dict result: {result!r}"
    assert result.get("error_code") != "unreviewed_truncated_files", (
        f"Deleted empty file incorrectly flagged as CRLF-only: {result!r}"
    )
    assert result.get("exit_code") == 0, f"Commit failed unexpectedly: {result!r}"
    assert "verification" in result, f"No verification key in result: {result!r}"
    assert isinstance(result["verification"]["committed_files_count"], int)


# ---------------------------------------------------------------------------
# CRLF-only detection: mode-only change must not be flagged
# ---------------------------------------------------------------------------


def test_git_manage_mode_only_change_not_crlf_flagged(backend, monkeypatch, tmp_path):
    """A pure mode-change staged via stage_all must not trigger the CRLF gate."""
    _init_repo(tmp_path)
    subprocess.run(
        ["git", "config", "core.fileMode", "true"],
        cwd=str(tmp_path), check=True, capture_output=True,
    )
    (tmp_path / "script.sh").write_text("echo hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=str(tmp_path), check=True, capture_output=True)
    # Change only the file's execute permission on disk; stage_all picks it up.
    subprocess.run(
        ["chmod", "755", str(tmp_path / "script.sh")],
        check=True, capture_output=True,
    )

    result = _run_git_manage_job(backend, monkeypatch, tmp_path, {
        "action": "commit",
        "stage_all": True,
        "message": "make script executable",
    })

    assert isinstance(result, dict), f"Expected dict result: {result!r}"
    assert result.get("error_code") != "unreviewed_truncated_files", (
        f"Mode-only change incorrectly flagged as CRLF-only: {result!r}"
    )
    assert result.get("exit_code") == 0, f"Commit failed unexpectedly: {result!r}"
    assert "verification" in result, f"No verification key: {result!r}"


# ---------------------------------------------------------------------------
# Rename detection in staged diff
# ---------------------------------------------------------------------------


def test_git_manage_rename_detected_in_staged_diff(backend, monkeypatch, tmp_path):
    """git_manage diff (staged) must report pure renames in result['renames']."""
    _setup_repo_with_initial_commit(tmp_path, {"old_name.txt": "content line\n"})
    subprocess.run(
        ["git", "mv", "old_name.txt", "new_name.txt"],
        cwd=str(tmp_path), check=True, capture_output=True,
    )

    result = _run_git_manage_job(backend, monkeypatch, tmp_path, {
        "action": "diff",
        "mode": "staged",
    })

    assert isinstance(result, dict), f"Expected dict result: {result!r}"
    assert "error_code" not in result, f"Unexpected error: {result!r}"
    assert "renames" in result, f"Expected 'renames' key in result: {result!r}"
    renames = result["renames"]
    assert isinstance(renames, list) and renames, f"Expected non-empty renames: {renames!r}"
    combined = " ".join(renames)
    assert "old_name.txt" in combined and "new_name.txt" in combined, (
        f"Rename entries don't mention both names: {renames!r}"
    )


# ---------------------------------------------------------------------------
# stdout CRLF normalization
# ---------------------------------------------------------------------------


def test_git_manage_diff_stdout_no_carriage_returns(backend, monkeypatch, tmp_path):
    """git_manage diff stdout must not contain bare carriage returns."""
    _setup_repo_with_initial_commit(tmp_path, {"file.txt": "initial line\n"})
    (tmp_path / "file.txt").write_text("modified line\n", encoding="utf-8")

    result = _run_git_manage_job(backend, monkeypatch, tmp_path, {
        "action": "diff",
        "mode": "unstaged",
    })

    assert isinstance(result, dict), f"Expected dict result: {result!r}"
    stdout = result.get("stdout", "")
    assert "\r" not in stdout, f"stdout contains carriage return: {stdout!r}"


# ---------------------------------------------------------------------------
# truncated_files reflects the final sliced output
# ---------------------------------------------------------------------------


def test_git_manage_truncated_files_reflects_final_output(backend, monkeypatch, tmp_path):
    """When diff output is truncated at 32 KB, truncated_files must be non-empty."""
    _setup_repo_with_initial_commit(tmp_path, {"seed.txt": "seed\n"})
    # 15 files × ~4.3 KB each ≈ 65 KB of diff — well above the 32 KB slice budget.
    for i in range(15):
        (tmp_path / f"large_{i:02d}.txt").write_text(
            f"file {i}\n" + ("x" * 70 + "\n") * 60,
            encoding="utf-8",
        )
    subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), check=True, capture_output=True)

    result = _run_git_manage_job(backend, monkeypatch, tmp_path, {
        "action": "diff",
        "mode": "staged",
    })

    assert isinstance(result, dict), f"Expected dict result: {result!r}"
    assert "error_code" not in result, f"Unexpected error: {result!r}"
    if result.get("stdout_truncated"):
        assert "truncated_files" in result, (
            f"stdout_truncated=True but truncated_files missing: {result!r}"
        )
        assert result["truncated_files"], f"truncated_files is empty: {result!r}"


# ---------------------------------------------------------------------------
# committed_files_count is always present
# ---------------------------------------------------------------------------


def test_git_manage_committed_files_count_always_present(backend, monkeypatch, tmp_path):
    """verification.committed_files_count must always be an int after a successful commit."""
    _setup_repo_with_initial_commit(tmp_path, {"seed.txt": "seed\n"})
    (tmp_path / "new_file.txt").write_text("new content\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), check=True, capture_output=True)

    result = _run_git_manage_job(backend, monkeypatch, tmp_path, {
        "action": "commit",
        "message": "add new file",
        "diff_reviewed": True,
    })

    assert isinstance(result, dict), f"Expected dict result: {result!r}"
    assert result.get("exit_code") == 0, f"Commit failed: {result!r}"
    assert "verification" in result, f"No verification in result: {result!r}"
    assert "committed_files_count" in result["verification"], (
        f"committed_files_count missing: {result['verification']!r}"
    )
    assert isinstance(result["verification"]["committed_files_count"], int)


# ---------------------------------------------------------------------------
# committed_files absent when >20 files
# ---------------------------------------------------------------------------


def test_git_manage_committed_files_absent_for_large_commit(backend, monkeypatch, tmp_path):
    """verification.committed_files must be absent when more than 20 files are committed."""
    _setup_repo_with_initial_commit(tmp_path, {"seed.txt": "seed\n"})
    for i in range(21):
        (tmp_path / f"file_{i:02d}.txt").write_text(f"content {i}\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), check=True, capture_output=True)

    result = _run_git_manage_job(backend, monkeypatch, tmp_path, {
        "action": "commit",
        "message": "add many files",
        "diff_reviewed": True,
    })

    assert isinstance(result, dict), f"Expected dict result: {result!r}"
    assert result.get("exit_code") == 0, f"Commit failed: {result!r}"
    assert "verification" in result
    assert result["verification"]["committed_files_count"] > 20
    assert "committed_files" not in result["verification"], (
        f"committed_files should be absent for large commits: {result['verification']!r}"
    )


# ---------------------------------------------------------------------------
# committed_files present and accurate when <=20 files
# ---------------------------------------------------------------------------


def test_git_manage_committed_files_present_for_small_commit(backend, monkeypatch, tmp_path):
    """verification.committed_files must be present and list exactly the committed files."""
    _setup_repo_with_initial_commit(tmp_path, {"seed.txt": "seed\n"})
    files_added = ["alpha.txt", "beta.txt", "gamma.txt"]
    for fname in files_added:
        (tmp_path / fname).write_text(f"content of {fname}\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), check=True, capture_output=True)

    result = _run_git_manage_job(backend, monkeypatch, tmp_path, {
        "action": "commit",
        "message": "add small set of files",
        "diff_reviewed": True,
    })

    assert isinstance(result, dict), f"Expected dict result: {result!r}"
    assert result.get("exit_code") == 0, f"Commit failed: {result!r}"
    assert "verification" in result
    verification = result["verification"]
    assert "committed_files" in verification, (
        f"committed_files should be present for small commits: {verification!r}"
    )
    assert verification["committed_files_count"] == len(files_added)
    for fname in files_added:
        assert any(fname in f for f in verification["committed_files"]), (
            f"{fname!r} not found in committed_files: {verification['committed_files']!r}"
        )
