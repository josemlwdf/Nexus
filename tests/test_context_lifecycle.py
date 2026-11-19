"""Tests for structured context lifecycle hardening."""

import json
from unittest.mock import MagicMock
import pytest

from agent_backend.app.database import (
    init_db,
    create_job,
    get_job,
    update_task_context,
    update_goal_in_episode,
)
from agent_backend.app.agent.context import (
    empty_context,
    is_goal_likely_stale,
)
from agent_backend.app.agent.loop import (
    _maybe_auto_record_context,
    run_agent_loop,
)
from agent_backend.app.worker import (
    _is_actionable_followup,
)


@pytest.fixture
def tmp_db(tmp_path):
    db_path = str(tmp_path / "test_lifecycle.db")
    init_db(db_path)
    return db_path


def test_goal_updated_on_actionable_followup(tmp_db):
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


def test_auto_blocker_recorded_on_tool_failure():
    """Failed tool calls are auto-recorded in blockers without update_task_context."""
    ctx = empty_context()
    result = {"error": "timeout after 30s"}
    patch = _maybe_auto_record_context("find_files", result, ctx, failed=True)
    assert patch is not None
    assert any("find_files" in b for b in patch["blockers"])


def test_auto_files_changed_on_write_success():
    """Successful file write tools auto-patch files_changed."""
    ctx = empty_context()
    result = {"path": "/workspace/agent_backend/app/worker.py", "status": "written"}
    patch = _maybe_auto_record_context("write_file", result, ctx, failed=False)
    assert patch is not None
    assert any("worker.py" in p for p in patch["files_changed"])


def test_is_actionable_followup():
    """Action verb detection classifies substantive follow-ups vs general messages."""
    assert _is_actionable_followup("commit the new changes") is True
    assert _is_actionable_followup("investigate the test failure") is True
    assert _is_actionable_followup("please fix this bug") is True
    assert _is_actionable_followup("update your goal and keep working") is True
    assert _is_actionable_followup("what is the weather today?") is False
    assert _is_actionable_followup("hello") is False


def test_is_goal_likely_stale():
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
    assert is_goal_likely_stale(ctx_with_progress, history_length=8, checkpoint=0) is False

    ctx_with_blocker = dict(ctx)
    ctx_with_blocker["blockers"] = ["hit blocker"]
    assert is_goal_likely_stale(ctx_with_blocker, history_length=8, checkpoint=0) is False


def test_loop_keeps_staleness_heuristic_out_of_task_state_correction(monkeypatch):
    """Stale-goal detection remains diagnostic and does not ask the model to repair state."""
    captured_messages = []

    def fake_completion(**kwargs):
        captured_messages.append(kwargs["messages"])
        return {"choices": [{"message": {"role": "assistant", "content": "ack"}}]}

    import agent_backend.app.agent.loop as loop_mod
    monkeypatch.setattr(loop_mod, "completion", fake_completion)

    # 6 turns history with stale context
    history = [
        {"role": "user", "content": f"msg {i}"} for i in range(6)
    ]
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
