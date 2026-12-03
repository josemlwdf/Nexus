"""Tests for the git_manage native tool — CRLF safety, diff caps, status format, and dispatch."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import agent_backend.app.agent.loop as agent_loop
from agent_backend.app.agent.loop import run_agent_loop
from agent_backend.app.agent.native_tool_client import NativeToolClient


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

@pytest.fixture()
def git_repo(tmp_path, monkeypatch):
    """Create a minimal git repo that the tool can operate on."""
    import uuid

    import agent_backend.app.tools.lib.utils.support as support
    monkeypatch.setattr(support, "ROOT", tmp_path)
    # Fresh per-test session so the (process-global) review ledger cannot carry
    # state over from other tests that ran earlier in the same process.
    monkeypatch.setattr(support, "SESSION_ID", f"test-git-{uuid.uuid4().hex[:8]}")
    repo = tmp_path
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "core.autocrlf", "false"], cwd=repo, check=True, capture_output=True)
    return repo


def _write_and_stage(repo: Path, filename: str, content: str | bytes) -> None:
    path = repo / filename
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", filename], cwd=repo, check=True, capture_output=True)


# ---------------------------------------------------------------------------
# CRLF diff and commit safety gate
# ---------------------------------------------------------------------------

def test_diff_capture_budget_never_silently_truncates(git_repo):
    """The diff subprocess capture budget must be comfortably larger than the
    24 KB response budget so capture is never the truncation authority — every
    file section reaches the structure-aware budgeter, which truncates per-file
    with explicit markers (audit P0: no silent raw-string truncation)."""
    source = Path("agent_backend/app/tools/lib/git_management/git_manage/git_manage.py").read_text()
    assert "_diff_max_bytes = 8 * 1024 * 1024" in source, (
        "_diff_max_bytes must be 8 MB so capture never silently drops files"
    )


def test_crlf_only_file_replaced_with_notice(git_repo):
    """A file whose only change is LF→CRLF must appear as a one-line notice, not a full hunk."""
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    lf_content = "line one\nline two\nline three\n"
    (git_repo / "sample.txt").write_text(lf_content, encoding="utf-8")
    subprocess.run(["git", "add", "sample.txt"], cwd=git_repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "add sample"], cwd=git_repo, check=True, capture_output=True)

    crlf_content = lf_content.replace("\n", "\r\n").encode("utf-8")
    (git_repo / "sample.txt").write_bytes(crlf_content)
    subprocess.run(["git", "add", "sample.txt"], cwd=git_repo, check=True, capture_output=True)

    result = git_manage(action="diff", mode="staged")

    stdout = result.get("stdout", "")
    assert "@@" not in stdout or "sample.txt: line-ending" in stdout
    assert "line-ending" in stdout or result.get("crlf_only_files")
    if result.get("crlf_only_files"):
        assert "sample.txt" in result["crlf_only_files"]


def test_crlf_only_files_not_in_truncated_files(git_repo):
    """CRLF-only files must appear in crlf_only_files, not truncated_files."""
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    lf_content = "\n".join(f"line {i}" for i in range(50)) + "\n"
    (git_repo / "eol_file.txt").write_text(lf_content, encoding="utf-8")
    subprocess.run(["git", "add", "eol_file.txt"], cwd=git_repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=git_repo, check=True, capture_output=True)

    crlf = lf_content.replace("\n", "\r\n").encode("utf-8")
    (git_repo / "eol_file.txt").write_bytes(crlf)
    subprocess.run(["git", "add", "eol_file.txt"], cwd=git_repo, check=True, capture_output=True)

    result = git_manage(action="diff", mode="staged")
    # CRLF-only files belong in crlf_only_files, not truncated_files
    assert "eol_file.txt" in result.get("crlf_only_files", [])
    assert "eol_file.txt" not in result.get("truncated_files", [])


def test_commit_safety_gate_blocks_crlf_only_staged_files(git_repo):
    """commit with stage_all=True must return error_code=unreviewed_truncated_files for CRLF-only staged files."""
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    lf_content = "alpha\nbeta\ngamma\n"
    (git_repo / "crlf_test.txt").write_text(lf_content, encoding="utf-8")
    subprocess.run(["git", "add", "crlf_test.txt"], cwd=git_repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=git_repo, check=True, capture_output=True)

    crlf = lf_content.replace("\n", "\r\n").encode("utf-8")
    (git_repo / "crlf_test.txt").write_bytes(crlf)
    subprocess.run(["git", "add", "crlf_test.txt"], cwd=git_repo, check=True, capture_output=True)

    result = git_manage(action="commit", stage_all=True, message="add whitespace changes")
    assert result.get("error_code") == "unreviewed_truncated_files"
    assert "crlf_test.txt" in result.get("truncated_files", [])


def test_real_changes_not_blocked_by_commit_safety_gate(git_repo):
    """Files with real content changes must pass the commit safety gate."""
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    (git_repo / "real.txt").write_text("original content\n", encoding="utf-8")
    subprocess.run(["git", "add", "real.txt"], cwd=git_repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=git_repo, check=True, capture_output=True)

    (git_repo / "real.txt").write_text("changed content\n", encoding="utf-8")
    subprocess.run(["git", "add", "real.txt"], cwd=git_repo, check=True, capture_output=True)

    result = git_manage(action="commit", stage_all=True, message="update real content")
    assert result.get("error_code") != "unreviewed_truncated_files"
    assert result.get("exit_code") == 0


# ---------------------------------------------------------------------------
# Parallel git batch detection
# ---------------------------------------------------------------------------

def test_diff_both_path_issues_few_subprocesses(git_repo, monkeypatch):
    """mode='both' must derive names from ONE status snapshot and capture both
    patch passes as combined numstat+patch calls — no separate --name-only
    name discovery calls and at most one status call."""
    import sys

    import agent_backend.app.tools.lib.utils.support as support
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    monkeypatch.setattr(support, "SESSION_ID", "")
    git = ["git"]

    def run(*args):
        subprocess.run([*git, *args], cwd=git_repo, check=True, capture_output=True)

    (git_repo / "a.txt").write_text("one\n", encoding="utf-8")
    (git_repo / "b.txt").write_text("two\n", encoding="utf-8")
    run("add", ".")
    run("commit", "-m", "baseline")
    (git_repo / "a.txt").write_text("one\nstaged\n", encoding="utf-8")
    run("add", "a.txt")
    (git_repo / "b.txt").write_text("two\nunstaged\n", encoding="utf-8")
    (git_repo / "untracked.txt").write_text("new\n", encoding="utf-8")

    gm_module = sys.modules[
        "agent_backend.app.tools.lib.git_management.git_manage.git_manage"
    ]
    seen: list[str] = []
    real_run = gm_module.run_process

    def spy(cmd, **kwargs):
        seen.append(" ".join(str(c) for c in cmd) if not isinstance(cmd, str) else cmd)
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(gm_module, "run_process", spy)
    result = git_manage(
        action="diff", mode="both", include_status=True, repo_path=str(git_repo)
    )

    assert result.get("exit_code") == 0, result
    # Every changed path is still named correctly (canonical `files` list).
    files = {e["path"]: e for e in result.get("files", [])}
    assert {"a.txt", "b.txt", "untracked.txt"} <= set(files)
    assert files["untracked.txt"]["state"] == "untracked"
    assert result.get("status", {}).get("branch")

    # No standalone `diff --name-only` discovery calls remain.
    name_only_diff = [c for c in seen if " diff " in f" {c} " and "--name-only" in c]
    assert not name_only_diff, f"unexpected name-only diff calls: {name_only_diff}"
    # At most ONE status call in the whole path.
    status_calls = [c for c in seen if " status " in f" {c} "]
    assert len(status_calls) <= 1, f"expected <=1 status call, got: {status_calls}"
    # Both patch passes are combined numstat+patch captures.
    numstat_patch = [c for c in seen if "--numstat" in c and " -p" in c]
    assert len(numstat_patch) == 2, numstat_patch
    # Materially fewer git invocations overall than the previous 8-call path.
    assert len(seen) <= 6, f"expected <=6 git invocations, saw {len(seen)}: {seen}"


def test_parallel_git_batch_detection_sets_flag(monkeypatch):
    """git_state must be suppressed when git_manage is in a parallel trailing batch."""
    captured: list[dict] = []

    def _fake_completion(**kwargs) -> dict:
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(agent_loop, "completion", _fake_completion)

    git_call_id = "g1"
    ctx_call_id = "c1"
    history = [
        {"role": "user", "content": "commit all"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": git_call_id, "type": "function",
                 "function": {"name": "git_manage", "arguments": json.dumps({"action": "diff"})}},
                {"id": ctx_call_id, "type": "function",
                 "function": {"name": "update_task_context", "arguments": json.dumps({"content": {"goal": "test"}})}},
            ],
        },
        {"role": "tool", "tool_call_id": git_call_id, "content": json.dumps({"git_state": "clean"})},
        {"role": "tool", "tool_call_id": ctx_call_id, "content": json.dumps({"ok": True})},
    ]

    result = run_agent_loop(
        prompt="commit all",
        history=history,
        task_context={"git_state": "some git state", "goal": "test"},
    )
    assert result["status"] == "completed"

    if captured:
        last_messages = captured[-1]["messages"]
        combined_content = " ".join(
            str(m.get("content", "")) for m in last_messages
            if isinstance(m, dict) and m.get("role") == "system"
        )
        assert "git_state" not in combined_content


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_native_value_error_keeps_structured_commit_guidance(tmp_path) -> None:
    client = NativeToolClient(str(tmp_path))
    result = client.call_tool(
        "git_manage", {"action": "commit", "message": "wip"}
    )
    assert result["error_code"] == "invalid_argument"
    assert "is too generic" in result["message"]
    assert "imperative summary" in result["hint"]
    assert result["parameter_schema"]["type"] == "object"

    schema_error = client.call_tool("git_manage", {"action": "not-an-action"})
    assert schema_error["error_code"] == "invalid_argument"
    assert schema_error["message"]
    assert schema_error["parameter_schema"]["properties"]


# ---------------------------------------------------------------------------
# Status format
# ---------------------------------------------------------------------------

def test_git_status_is_compact_and_keeps_labeled_change_categories(tmp_path) -> None:
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test User")
    (tmp_path / "tracked.txt").write_text("base\n")
    (tmp_path / "deleted.txt").write_text("base\n")
    (tmp_path / "staged.txt").write_text("base\n")
    git("add", ".")
    git("commit", "-m", "initial")
    (tmp_path / "tracked.txt").write_text("changed\n")
    (tmp_path / "deleted.txt").unlink()
    (tmp_path / "staged.txt").write_text("staged change\n")
    git("add", "staged.txt")
    (tmp_path / "new.txt").write_text("untracked\n")

    result = NativeToolClient(str(tmp_path)).call_tool("git_manage", {"action": "status"})
    assert result["staged"] == ["staged.txt"]
    assert result["modified"] == ["tracked.txt"]
    assert result["deleted"] == ["deleted.txt"]
    assert result["untracked_files"] == ["new.txt"]
    assert "_porcelain_v2" not in result and "working_tree" not in result
    assert result["git_state"]["working_tree_clean"] is False
    assert result["git_state"]["branch"]


# ---------------------------------------------------------------------------
# Capability-triggered dispatch
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# already_clean commit provenance (Defect 5)
# ---------------------------------------------------------------------------

def test_commit_nothing_to_commit_returns_already_clean_outcome(git_repo):
    """Commit on a clean tree returns structured already_clean outcome with HEAD metadata."""
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    # Create an initial commit so the repo has HEAD
    (git_repo / "file.txt").write_text("hello")
    subprocess.run(["git", "add", "."], cwd=git_repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial commit"], cwd=git_repo, check=True, capture_output=True)

    # Now commit on an already-clean tree
    result = git_manage(action="commit", message="should not create this")

    assert result.get("outcome") == "already_clean", f"Expected already_clean, got: {result}"
    assert result.get("working_tree_clean") is True
    assert result.get("exit_code") != 0, "A no-op commit must have non-zero exit code"
    head = result.get("head") or {}
    assert head.get("hash"), "head.hash must be non-empty"
    assert head.get("subject"), "head.subject must be non-empty"
    assert "NOT created by this operation" in result.get("hint", ""), (
        f"hint must warn that commit was not created; got: {result.get('hint')}"
    )


def test_commit_failed_provenance_never_reported_success(git_repo):
    """A failed commit (already_clean) must not have outcome indicating success."""
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    (git_repo / "file.txt").write_text("hello")
    subprocess.run(["git", "add", "."], cwd=git_repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=git_repo, check=True, capture_output=True)

    result = git_manage(action="commit", message="phantom no-op change")

    assert result.get("exit_code") != 0, "Clean-tree commit must fail"
    assert result.get("outcome") != "committed", (
        f"outcome must not claim 'committed' on a no-op; got: {result}"
    )
    assert result.get("success") is not True, (
        "success must not be True on a no-op commit"
    )
    assert result.get("verification", {}).get("status") != "passed", (
        "verification.status must not be 'passed' on a no-op commit"
    )


def test_capability_then_discovered_git_call_dispatches_on_next_request(monkeypatch) -> None:
    client = NativeToolClient(str(Path.cwd()))
    history = [
        {"role": "user", "content": "Check the repository status."},
        {
            "role": "assistant",
            "tool_calls": [{
                "id": "cap-call",
                "type": "function",
                "function": {
                    "name": "mcp_nexus_native_get_capabilities",
                    "arguments": "{}",
                },
            }],
        },
        {"role": "tool", "tool_call_id": "cap-call", "content": "{}"},
    ]
    requests = []
    calls = []

    def completion(**kwargs):
        requests.append(kwargs)
        if len(requests) == 1:
            return {"choices": [{"message": {
                "role": "assistant",
                "tool_calls": [{
                    "id": "git-call",
                    "type": "function",
                    "function": {
                        "name": "git_manage",
                        "arguments": json.dumps({"action": "status"}),
                    },
                }],
            }}]}
        return {"choices": [{"message": {"content": "Status checked."}}]}

    def dispatch(name, arguments):
        calls.append((name, arguments))
        return client.call_tool(name, arguments)

    monkeypatch.setattr(agent_loop, "completion", completion)
    result = agent_loop.run_agent_loop(
        prompt="Check the repository status.",
        history=history,
        mode="agent",
        mcp_tool_schemas=client.tool_schemas(history),
        tool_executor=dispatch,
    )
    assert result["status"] == "completed"
    assert "git_manage" in {
        tool["function"]["name"] for tool in requests[0]["tools"]
    }
    assert calls == [("git_manage", {"action": "status"})]
