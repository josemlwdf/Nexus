"""End-to-end 'commit all' on a 150-file worktree through the real loop and git_manage.

Reproduces the audited failure shape (session e88fd5da): a large dirty worktree
that includes a tracked file whose line endings were rewritten (CRLF) and that
holds a secret-shaped fixture on an UNCHANGED line. The loop must finish in
two model requests (diff -> commit) with bounded tokens.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import pytest

import agent_backend.app.agent.loop as agent_loop
from agent_backend.app.agent.context import estimate_tokens
from agent_backend.app.agent.native_tool_client import NativeToolClient

REAL_KEY = "AKIAJ5QWERTYUIOPASDF"
FILES = 150  # + test_goals.py + 16 untracked files = the audited 167-file worktree
UNTRACKED = 16
# Set NEXUS_BENCH_ROOT to a directory on the filesystem under test (for example
# /mnt/d/... on WSL2) to time the real, slow mount instead of the default tmp dir.
BENCH_ROOT = os.environ.get("NEXUS_BENCH_ROOT")
STAGING_BUDGET_S = 5.0
COMMIT_ALL_BUDGET_S = 20.0


def _git(repo, *args) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture()
def dirty_repo(tmp_path, monkeypatch):
    import agent_backend.app.tools.lib.utils.support as support

    if BENCH_ROOT:
        tmp_path = Path(tempfile.mkdtemp(prefix="bench-", dir=BENCH_ROOT))

    monkeypatch.setattr(support, "ROOT", tmp_path)
    monkeypatch.setattr(support, "SESSION_ID", f"bench-{uuid.uuid4().hex[:8]}")
    for cmd in (
        ["init"],
        ["config", "user.email", "t@t.com"],
        ["config", "user.name", "T"],
        ["config", "core.autocrlf", "false"],
    ):
        _git(tmp_path, *cmd)
    for i in range(FILES):
        d = tmp_path / f"pkg{i % 9}"
        d.mkdir(exist_ok=True)
        (d / f"module_{i}.py").write_text("".join(f"line {j}\n" for j in range(30)))
    (tmp_path / "tests").mkdir()
    fixture = f'KEY = "{REAL_KEY}"\n\ndef test_a():\n    assert 1\n'
    (tmp_path / "tests" / "test_goals.py").write_bytes(fixture.encode())
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-m", "baseline")
    for i in range(FILES):
        p = tmp_path / f"pkg{i % 9}" / f"module_{i}.py"
        p.write_text(p.read_text() + "".join(f"added {j}\n" for j in range(12)))
    changed = fixture.replace("assert 1", "assert 2").replace("\n", "\r\n")
    (tmp_path / "tests" / "test_goals.py").write_bytes(changed.encode())  # CRLF rewrite
    (tmp_path / "newpkg").mkdir()
    for i in range(UNTRACKED):
        (tmp_path / "newpkg" / f"added_{i}.py").write_text(f"VALUE = {i}\n" * 5)
    yield tmp_path
    if BENCH_ROOT:
        shutil.rmtree(tmp_path, ignore_errors=True)


def _call(call_id: str, args: dict) -> dict:
    return {"choices": [{"message": {"role": "assistant", "tool_calls": [{
        "id": call_id, "type": "function",
        "function": {"name": "git_manage", "arguments": json.dumps(args)},
    }]}}]}


def test_commit_all_on_167_files_finishes_in_two_requests_within_budget(monkeypatch, dirty_repo):
    import agent_backend.app.tools.lib.utils.support as support
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage
    from agent_backend.app.tools.lib.utils.staging_validation import StagingOrchestrator

    timings: dict[str, float] = {}
    real_execute = StagingOrchestrator.execute_staging

    def timed_execute(self, staging_result):
        started = time.perf_counter()
        try:
            return real_execute(self, staging_result)
        finally:
            timings["staging"] = time.perf_counter() - started

    monkeypatch.setattr(StagingOrchestrator, "execute_staging", timed_execute)

    def timed_tool(name, args):
        started = time.perf_counter()
        try:
            return git_manage(**args)
        finally:
            timings[args["action"]] = time.perf_counter() - started

    # NativeToolClient(<workspace>) re-roots the tool layer: it MUST be built on
    # the temp repo, never on "." (which is the real checkout).
    schemas = NativeToolClient(str(dirty_repo)).tool_schemas()
    monkeypatch.setattr(support, "SESSION_ID", f"bench-{uuid.uuid4().hex[:8]}")
    assert support.ROOT.resolve() == dirty_repo.resolve()

    script = [
        _call("c1", {"action": "diff", "mode": "both", "include_status": True}),
        _call("c2", {"action": "commit", "stage_all": True, "diff_reviewed": True,
                     "message": "feat: extend modules and tweak goals test"}),
    ]
    requests: list[dict] = []

    def completion(**kwargs):
        requests.append(kwargs)
        return script[len(requests) - 1]

    monkeypatch.setattr(agent_loop, "completion", completion)
    agent_loop.reset_session_stability()
    before = _git(dirty_repo, "rev-parse", "HEAD")

    result = agent_loop.run_agent_loop(
        prompt="commit all",
        history=[{"role": "user", "content": "commit all"}],
        mode="agent",
        mcp_tool_schemas=schemas,
        tool_executor=timed_tool,
    )

    assert result["status"] == "completed"
    assert len(requests) == 2  # diff digest -> commit; the verified summary is the answer
    print(
        f"\ncommit-all timings ({FILES + 1 + UNTRACKED} files, root={BENCH_ROOT or 'tmp'}): "
        + ", ".join(f"{k}={v:.2f}s" for k, v in sorted(timings.items()))
    )
    assert timings["staging"] <= STAGING_BUDGET_S, timings
    assert timings["commit"] < COMMIT_ALL_BUDGET_S, timings
    tool_payloads = [json.loads(m["content"]) for m in result["history"] if m.get("role") == "tool"]
    codes = [p.get("error_code") for p in tool_payloads if isinstance(p, dict)]
    assert "duplicate_failed_call" not in codes and "staging_blocked" not in codes, codes
    assert tool_payloads[1].get("exit_code") == 0, tool_payloads[1]

    # Git state verified: new HEAD, nothing left to commit.
    assert _git(dirty_repo, "rev-parse", "HEAD") != before
    assert _git(dirty_repo, "status", "--porcelain") == ""

    total = sum(
        estimate_tokens(r["messages"], tools=r.get("tools") or None) for r in requests
    )
    assert total < 25_000, total
    agent_loop.reset_session_stability()
