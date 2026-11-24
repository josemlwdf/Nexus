"""Tests for structured context lifecycle hardening."""

import pytest

from agent_backend.app.agent.context import (
    empty_context,
    is_goal_likely_stale,
)
from agent_backend.app.agent.loop import (
    _extract_paths_from_staged_diff_summary,
    _maybe_auto_record_context,
    run_agent_loop,
)
from agent_backend.app.agent.tools.task_context import (
    GIT_MUTATING_ACTIONS,
    _is_ephemeral_git_fact,
    _strip_ephemeral_git_facts,
    apply_task_context_patch,
    parse_git_state_from_status,
)
from agent_backend.app.database import (
    create_job,
    get_job,
    init_db,
    update_goal_in_episode,
    update_task_context,
)
from agent_backend.app.worker import (
    _is_actionable_followup,
)

@pytest.fixture
def tmp_db(tmp_path):
    """Tmp db function."""
    db_path = str(tmp_path / "test_lifecycle.db")
    init_db(db_path)
    return db_path

# ---------------------------------------------------------------------------
# Existing tests (unchanged behaviour)
# ---------------------------------------------------------------------------

def test_goal_updated_on_actionable_followup(tmp_db) -> None:
    """Goal field reflects the latest follow-up message when it is actionable."""
    job = create_job(tmp_db, prompt="commit all")
    job_id = job["id"]

    # Prepopulate pending_work to confirm it gets cleared
    ctx = dict(job["task_context"])
    ctx["pending_work"] = ["old task item"]
    update_task_context(tmp_db, job_id, ctx, 1)

    # Send a follow-up that is not a new task
    assert update_goal_in_episode(tmp_db, job_id, "commit the new changes") is True

    updated = get_job(tmp_db, job_id)
    assert updated["task_context"]["goal"] == "commit the new changes"
    # pending_work is cleared
    assert updated["task_context"]["pending_work"] == []
    # active_task objective is also updated
    assert updated["active_task"]["objective"] == "commit the new changes"

def test_auto_blocker_recorded_on_tool_failure() -> None:
    """Failed tool calls are auto-recorded in blockers without update_task_context."""
    ctx = empty_context()
    result: dict = {"error": "timeout after 30s"}
    patch = _maybe_auto_record_context("find_files", result, ctx, failed=True)
    assert patch is not None
    assert any("find_files" in b for b in patch["blockers"])

def test_auto_files_changed_on_write_success() -> None:
    """Successful file write tools auto-patch files_changed."""
    ctx = empty_context()
    result: dict = {
        "path": "/workspace/agent_backend/app/worker.py",
        "status": "written",
    }
    patch = _maybe_auto_record_context("write_file", result, ctx, failed=False)
    assert patch is not None
    assert any("worker.py" in p for p in patch["files_changed"])

def test_extract_paths_from_staged_diff_summary_string_items() -> None:
    """staged_diff_summary.files with plain string entries are extracted correctly."""
    result: dict = {
        "commit": "abc1234",
        "staged_diff_summary": {
            "files": ["prompts/prompts.md", "agent_backend/app/agent/loop.py"],
        },
    }
    paths = _extract_paths_from_staged_diff_summary(result)
    assert paths == ["prompts/prompts.md", "agent_backend/app/agent/loop.py"]

def test_extract_paths_from_staged_diff_summary_dict_items() -> None:
    """staged_diff_summary.files with dict entries are resolved by key priority."""
    result: dict = {
        "staged_diff_summary": {
            "files": [
                {"file": "a.py", "insertions": 10},
                {"path": "b.md"},
                {"new_path": "c.ts", "old_path": "c_old.ts"},
            ]
        }
    }
    paths = _extract_paths_from_staged_diff_summary(result)
    assert paths == ["a.py", "b.md", "c.ts"]

def test_extract_paths_from_staged_diff_summary_missing_key() -> None:
    """Returns empty list when staged_diff_summary or files key is absent."""
    assert _extract_paths_from_staged_diff_summary({}) == []
    assert _extract_paths_from_staged_diff_summary({"staged_diff_summary": {}}) == []
    assert (
        _extract_paths_from_staged_diff_summary(
            {"staged_diff_summary": {"files": None}}
        )
        == []
    )

def test_auto_files_changed_on_git_manage_commit_with_staged_diff_summary() -> None:
    """git_manage commit auto-populates files_changed from staged_diff_summary.files."""
    ctx = empty_context()
    result: dict = {
        "exit_code": 0,
        "commit": "abc1234",
        "staged_diff_summary": {
            "files": ["prompts/prompts.md", "README.md"],
        },
    }
    patch = _maybe_auto_record_context(
        "git_manage",
        result,
        ctx,
        failed=False,
        tool_arguments={"action": "commit", "message": "update prompts"},
    )
    assert patch is not None, "Expected a patch but got None"
    assert "prompts/prompts.md" in patch["files_changed"]
    assert "README.md" in patch["files_changed"]

def test_auto_files_changed_git_manage_commit_deduplicates_existing() -> None:
    """Paths already in files_changed are not duplicated."""
    ctx = empty_context()
    ctx["files_changed"] = ["prompts/prompts.md"]
    result: dict = {
        "staged_diff_summary": {
            "files": ["prompts/prompts.md", "NEW.md"],
        },
    }
    patch = _maybe_auto_record_context(
        "git_manage",
        result,
        ctx,
        failed=False,
        tool_arguments={"action": "commit"},
    )
    assert patch is not None
    assert patch["files_changed"].count("prompts/prompts.md") == 1
    assert "NEW.md" in patch["files_changed"]

def test_git_manage_commit_no_staged_diff_summary_produces_no_patch() -> None:
    """git_manage commit without staged_diff_summary does not produce a git_state
    patch but DOES invalidate git_state if one existed."""
    ctx = empty_context()
    # No pre-existing git_state, no staged_diff_summary -> no patch at all
    result: dict = {"exit_code": 0, "commit": "abc1234"}
    patch = _maybe_auto_record_context(
        "git_manage",
        result,
        ctx,
        failed=False,
        tool_arguments={"action": "commit"},
    )
    # No files_changed, no git_state to invalidate -> None
    assert patch is None

def test_git_manage_commit_invalidates_existing_git_state() -> None:
    """git_manage commit invalidates an existing git_state snapshot."""
    ctx = empty_context()
    ctx["git_state"] = {"branch": "main", "ahead": 0, "working_tree_clean": True}
    result: dict = {"exit_code": 0, "commit": "abc1234"}
    patch = _maybe_auto_record_context(
        "git_manage",
        result,
        ctx,
        failed=False,
        tool_arguments={"action": "commit"},
    )
    assert patch is not None
    assert patch["git_state"] is None, "commit should invalidate git_state"

# ---------------------------------------------------------------------------
# Step 2: git_manage status -> git_state snapshot (replace semantics)
# ---------------------------------------------------------------------------

def test_git_manage_status_produces_git_state_patch() -> None:
    """Successful git_manage status auto-produces a git_state snapshot patch."""
    ctx = empty_context()
    result: dict = {
        "branch": "main",
        "ahead": 3,
        "behind": 0,
        "clean": True,
    }
    patch = _maybe_auto_record_context(
        "git_manage",
        result,
        ctx,
        failed=False,
        tool_arguments={"action": "status"},
    )
    assert patch is not None
    assert "git_state" in patch
    gs = patch["git_state"]
    assert gs["branch"] == "main"
    assert gs["ahead"] == 3
    assert gs["behind"] == 0
    assert gs["working_tree_clean"] is True
    assert "last_verified_at" in gs

def test_git_manage_status_replaces_previous_git_state() -> None:
    """A second status call completely replaces the previous git_state snapshot."""
    ctx = empty_context()
    # Set a stale git_state with old ahead count
    ctx["git_state"] = {
        "branch": "main",
        "ahead": 8,
        "behind": 0,
        "working_tree_clean": True,
        "modified_files": [],
        "last_verified_at": "2024-01-01T00:00:00Z",
    }
    # New status returns updated ahead count
    result: dict = {"branch": "main", "ahead": 10, "behind": 0, "clean": True}
    patch = _maybe_auto_record_context(
        "git_manage",
        result,
        ctx,
        failed=False,
        tool_arguments={"action": "status"},
    )
    assert patch is not None
    assert patch["git_state"]["ahead"] == 10, "ahead count must be updated to 10"
    # Apply and verify full replacement
    new_ctx = apply_task_context_patch(ctx, patch)
    assert new_ctx["git_state"]["ahead"] == 10
    assert new_ctx["git_state"]["branch"] == "main"

def test_git_manage_status_failed_does_not_produce_git_state_patch() -> None:
    """A failed git_manage status call does NOT update git_state."""
    ctx = empty_context()
    ctx["git_state"] = {"branch": "main", "ahead": 5}
    result: dict = {"error": "not a git repository"}
    patch = _maybe_auto_record_context(
        "git_manage",
        result,
        ctx,
        failed=True,
        tool_arguments={"action": "status"},
    )
    # failed=True goes into blocker path, not git_state path
    assert patch is None or "git_state" not in patch

def test_git_manage_status_text_fallback_parsing() -> None:
    """parse_git_state_from_status falls back to text patterns when dict lacks keys."""
    result: dict = {}  # empty dict — no structured fields
    snapshot = parse_git_state_from_status(
        result,
        raw_text="On branch develop\nahead of 'origin/develop' by 2 commits\nworking tree clean",
    )
    assert snapshot["branch"] == "develop"
    assert snapshot["ahead"] == 2
    assert snapshot["working_tree_clean"] is True

def test_parse_git_state_from_status_structured() -> None:
    """parse_git_state_from_status correctly maps all structured JSON fields."""
    result: dict = {
        "branch": "feature/xyz",
        "head": "a1b2c3d",
        "ahead": 1,
        "behind": 2,
        "is_clean": False,
        "modified": ["src/main.py", "tests/test_foo.py"],
    }
    snapshot = parse_git_state_from_status(result)
    assert snapshot["branch"] == "feature/xyz"
    assert snapshot["head"] == "a1b2c3d"
    assert snapshot["ahead"] == 1
    assert snapshot["behind"] == 2
    assert snapshot["working_tree_clean"] is False
    assert "src/main.py" in snapshot["modified_files"]

# ---------------------------------------------------------------------------
# Step 3: mutating git_manage actions -> invalidate git_state
# ---------------------------------------------------------------------------

def test_git_mutating_actions_set_completeness() -> None:
    """GIT_MUTATING_ACTIONS contains the expected high-level git operations."""
    for action in ("commit", "push", "pull", "merge", "rebase", "stage", "reset"):
        assert action in GIT_MUTATING_ACTIONS, f"{action!r} should be in GIT_MUTATING_ACTIONS"

@pytest.mark.parametrize("action", ["push", "pull", "merge", "rebase", "stage", "reset", "revert"])
def test_git_mutating_action_invalidates_git_state(action: str) -> None:
    """Each mutating git_manage action clears an existing git_state snapshot."""
    ctx = empty_context()
    ctx["git_state"] = {"branch": "main", "ahead": 1, "working_tree_clean": True}
    result: dict = {"exit_code": 0, "output": "done"}
    patch = _maybe_auto_record_context(
        "git_manage",
        result,
        ctx,
        failed=False,
        tool_arguments={"action": action},
    )
    assert patch is not None, f"Expected patch for mutating action {action!r}"
    assert patch["git_state"] is None, f"git_state should be invalidated for {action!r}"

def test_git_mutating_action_no_existing_git_state_produces_no_git_state_key() -> None:
    """Mutating action when git_state is absent does not add a git_state key."""
    ctx = empty_context()
    # No git_state in context
    result: dict = {"exit_code": 0}
    patch = _maybe_auto_record_context(
        "git_manage",
        result,
        ctx,
        failed=False,
        tool_arguments={"action": "push"},
    )
    # patch may be None or may contain project_facts but NOT git_state: None
    if patch is not None:
        assert "git_state" not in patch, "should not add git_state: None when none existed"

# ---------------------------------------------------------------------------
# Step 4: strip ephemeral Git facts from project_facts
# ---------------------------------------------------------------------------

def test_ephemeral_git_fact_detection() -> None:
    """_is_ephemeral_git_fact correctly identifies transient Git status strings."""
    ephemeral = [
        "branch is ahead by 3 commits",
        "8 commits ahead of origin/main",
        "working tree clean",
        "nothing to commit, working directory clean",
        "unstaged changes detected",
        "untracked files present",
        "modified files: src/app.py",
        "git status shows no changes",
        "clean working tree",
    ]
    for fact in ephemeral:
        assert _is_ephemeral_git_fact(fact), f"Expected ephemeral: {fact!r}"

    durable = [
        "uses Python 3.11",
        "SQLite database at agent.db",
        "main entry point is agent_backend/app/worker.py",
        "tests use pytest",
        "LiteLLM used for LLM calls",
    ]
    for fact in durable:
        assert not _is_ephemeral_git_fact(fact), f"Expected durable (not ephemeral): {fact!r}"

def test_strip_ephemeral_git_facts_removes_only_transient() -> None:
    """_strip_ephemeral_git_facts only removes ephemeral entries, keeping durable ones."""
    facts = [
        "uses Python 3.11",
        "branch is ahead by 3 commits",
        "SQLite database at agent.db",
        "working tree clean",
        "tests use pytest",
    ]
    cleaned = _strip_ephemeral_git_facts(facts)
    assert "uses Python 3.11" in cleaned
    assert "SQLite database at agent.db" in cleaned
    assert "tests use pytest" in cleaned
    assert not any("ahead" in f for f in cleaned)
    assert not any("working tree clean" in f for f in cleaned)
    assert len(cleaned) == 3

def test_git_manage_status_strips_stale_project_facts() -> None:
    """On status success, ephemeral Git facts in project_facts are stripped."""
    ctx = empty_context()
    ctx["project_facts"] = [
        "uses Python 3.11",
        "branch is ahead by 8 commits",  # stale
        "working tree clean",             # stale
        "SQLite at agent.db",
    ]
    result: dict = {"branch": "main", "ahead": 10, "clean": True}
    patch = _maybe_auto_record_context(
        "git_manage",
        result,
        ctx,
        failed=False,
        tool_arguments={"action": "status"},
    )
    assert patch is not None
    assert "project_facts" in patch, "stale facts should be stripped"
    cleaned = patch["project_facts"]
    assert "uses Python 3.11" in cleaned
    assert "SQLite at agent.db" in cleaned
    assert not any("ahead" in f for f in cleaned)
    assert not any("working tree clean" in f for f in cleaned)

def test_git_manage_status_no_ephemeral_facts_no_project_facts_patch() -> None:
    """If project_facts has no ephemeral entries, no project_facts key in patch."""
    ctx = empty_context()
    ctx["project_facts"] = ["uses Python 3.11", "SQLite database at agent.db"]
    result: dict = {"branch": "main", "ahead": 1, "clean": True}
    patch = _maybe_auto_record_context(
        "git_manage",
        result,
        ctx,
        failed=False,
        tool_arguments={"action": "status"},
    )
    assert patch is not None
    # git_state updated but project_facts not changed
    assert "git_state" in patch
    assert "project_facts" not in patch

# ---------------------------------------------------------------------------
# apply_task_context_patch: git_state replace semantics
# ---------------------------------------------------------------------------

def test_apply_patch_git_state_replace_semantics() -> None:
    """git_state uses full-replace semantics: new dict completely replaces old."""
    ctx = empty_context()
    ctx["git_state"] = {"branch": "old", "ahead": 5}
    new_state = {"branch": "main", "ahead": 10, "working_tree_clean": True}
    updated = apply_task_context_patch(ctx, {"git_state": new_state})
    assert updated["git_state"] == new_state
    assert updated["git_state"]["ahead"] == 10
    assert "branch" in updated["git_state"]

def test_apply_patch_git_state_none_removes_snapshot() -> None:
    """Setting git_state to None removes the snapshot from context."""
    ctx = empty_context()
    ctx["git_state"] = {"branch": "main", "ahead": 3}
    updated = apply_task_context_patch(ctx, {"git_state": None})
    assert "git_state" not in updated

def test_apply_patch_git_state_absent_no_effect() -> None:
    """A patch without git_state key leaves any existing git_state untouched."""
    ctx = empty_context()
    ctx["git_state"] = {"branch": "main", "ahead": 2}
    updated = apply_task_context_patch(ctx, {"goal": "do something"})
    assert updated.get("git_state") == {"branch": "main", "ahead": 2}

# ---------------------------------------------------------------------------
# Regression: stale Git facts scenario (the original defect)
# ---------------------------------------------------------------------------

def test_regression_stale_git_facts_replaced_on_clean_status() -> None:
    """Regression: stale ahead/clean facts in project_facts are removed when a
    new clean status result arrives with an updated ahead count.

    Scenario:
    1. Agent previously recorded 'branch is ahead by 8 commits' in project_facts.
    2. More commits are made; git_manage status returns ahead=10, clean=True.
    3. After auto-patching:
       - git_state.ahead should be 10 (new snapshot)
       - old stale ahead/clean facts are removed from project_facts
       - durable project_facts are preserved
    """
    ctx = empty_context()
    ctx["project_facts"] = [
        "Python 3.11 required",
        "branch is ahead by 8 commits",   # stale - old ahead count
        "working tree clean",              # stale - clean status
        "main entry: agent_backend/app/worker.py",
    ]
    ctx["git_state"] = {
        "branch": "main",
        "ahead": 8,
        "behind": 0,
        "working_tree_clean": True,
        "modified_files": [],
        "last_verified_at": "2024-01-01T00:00:00Z",
    }

    # New status: 2 more commits pushed, still clean
    new_status_result: dict = {
        "branch": "main",
        "ahead": 10,
        "behind": 0,
        "clean": True,
    }
    patch = _maybe_auto_record_context(
        "git_manage",
        new_status_result,
        ctx,
        failed=False,
        tool_arguments={"action": "status"},
    )
    assert patch is not None

    # git_state replaced with new snapshot
    assert "git_state" in patch
    assert patch["git_state"]["ahead"] == 10

    # stale facts removed
    assert "project_facts" in patch
    cleaned = patch["project_facts"]
    assert "Python 3.11 required" in cleaned
    assert "main entry: agent_backend/app/worker.py" in cleaned
    assert not any("ahead" in f for f in cleaned), "stale ahead fact must be removed"
    assert not any("working tree clean" in f for f in cleaned), "stale clean fact must be removed"

    # Apply patch and verify final context
    final_ctx = apply_task_context_patch(ctx, patch)
    assert final_ctx["git_state"]["ahead"] == 10
    assert final_ctx["git_state"]["working_tree_clean"] is True
    assert len(final_ctx["project_facts"]) == 2

# ---------------------------------------------------------------------------
# Existing tests (unchanged)
# ---------------------------------------------------------------------------

def test_is_actionable_followup() -> None:
    """Action verb detection classifies substantive follow-ups vs general messages."""
    assert _is_actionable_followup("commit the new changes") is True
    assert _is_actionable_followup("investigate the test failure") is True
    assert _is_actionable_followup("please fix this bug") is True
    assert _is_actionable_followup("update your goal and keep working") is True
    assert _is_actionable_followup("what is the weather today?") is False
    assert _is_actionable_followup("hello") is False

def test_is_goal_likely_stale() -> None:
    """Stale goal heuristic triggers after 6 turns without milestone updates."""
    ctx = empty_context()
    ctx["goal"] = "commit all"

    # Fewer than 6 turns: not stale
    assert is_goal_likely_stale(ctx, history_length=5, checkpoint=0) is False

    # 6 turns without progress: stale
    assert is_goal_likely_stale(ctx, history_length=6, checkpoint=0) is True

    # Progress made: not stale
    ctx_with_progress = dict(ctx)
    ctx_with_progress["completed_work"] = ["did something"]
    assert (
        is_goal_likely_stale(ctx_with_progress, history_length=8, checkpoint=0) is False
    )

    ctx_with_blocker = dict(ctx)
    ctx_with_blocker["blockers"] = ["hit blocker"]
    assert (
        is_goal_likely_stale(ctx_with_blocker, history_length=8, checkpoint=0) is False
    )

def test_loop_keeps_staleness_heuristic_out_of_task_state_correction(
    monkeypatch,
) -> dict:
    """Stale-goal detection remains diagnostic and does not ask the model to repair state."""
    captured_messages: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        captured_messages.append(kwargs["messages"])
        return {"choices": [{"message": {"role": "assistant", "content": "ack"}}]}

    import agent_backend.app.agent.loop as loop_mod

    monkeypatch.setattr(loop_mod, "completion", fake_completion)

    # 6 turns history with stale context
    history: list = [{"role": "user", "content": f"msg {i}"} for i in range(6)]
    ctx = empty_context()
    ctx["goal"] = "original goal"

    run_agent_loop(
        prompt="original goal",
        history=history,
        task_context=ctx,
        context_checkpoint=0,
    )

    assert len(captured_messages) > 0
    system_msg = captured_messages[0][0]["content"]
    assert "WARNING: goal may be stale" not in system_msg
