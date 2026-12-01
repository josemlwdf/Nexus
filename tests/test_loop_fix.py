"""Tests for Fix 1 (conversational short-circuit), Fix 2 (awaiting_user_input),
Fix 3 (zero-delta state-hash circuit breaker), and the new goals.py helpers."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from typing import Any

import pytest

import agent_backend.app.agent.goals as goals_module
import agent_backend.app.agent.loop as loop_module
from agent_backend.app.agent.goals import (
    _count_turn_tool_calls,
    _extract_latest_assistant_response,
    apply_evaluation,
    compute_evaluator_state_hash,
)
from agent_backend.app.database import create_job, get_job, init_db
from agent_backend.app.worker import JobWorkerManager
from agent_backend.app.agent.mcp_client import MCPClientManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_manager(tmp_path):
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    mcp = MCPClientManager()
    mcp.load({})
    return db_path, JobWorkerManager(
        db_path=db_path,
        mcp_client=mcp,
        worker_count=1,
        agent_prompts={"main_agent": "Agent prompt.", "subagent": "Child prompt."},
    )


def _fake_litellm(json_response: dict):
    """Return a monkeypatched litellm module that returns a fixed JSON response."""
    return SimpleNamespace(
        completion=lambda **_kwargs: {
            "choices": [{"message": {"content": json.dumps(json_response)}}],
            "usage": {},
        }
    )


# ---------------------------------------------------------------------------
# _extract_latest_assistant_response
# ---------------------------------------------------------------------------

def test_extract_latest_assistant_response_string_content() -> None:
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello there!"},
    ]
    assert _extract_latest_assistant_response(history) == "Hello there!"


def test_extract_latest_assistant_response_list_content() -> None:
    history = [
        {"role": "user", "content": "explain"},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Sure, here is the explanation."}],
        },
    ]
    assert _extract_latest_assistant_response(history) == "Sure, here is the explanation."


def test_extract_latest_assistant_response_truncates_at_max_chars() -> None:
    long_text = "A" * 5000
    history = [{"role": "assistant", "content": long_text}]
    result = _extract_latest_assistant_response(history, max_chars=4000)
    assert result is not None
    assert len(result) == 4000


def test_extract_latest_assistant_response_skips_empty() -> None:
    history = [
        {"role": "assistant", "content": "   "},
        {"role": "assistant", "content": "Real response."},
    ]
    # Should return the last non-empty one — but since we iterate in reverse, we
    # check the first (most recent) non-empty entry we encounter.
    result = _extract_latest_assistant_response(history)
    assert result == "Real response."


def test_extract_latest_assistant_response_returns_none_when_no_assistant() -> None:
    history = [{"role": "user", "content": "hi"}]
    assert _extract_latest_assistant_response(history) is None


# ---------------------------------------------------------------------------
# _count_turn_tool_calls
# ---------------------------------------------------------------------------

def test_count_turn_tool_calls_zero_on_pure_text_turn() -> None:
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    assert _count_turn_tool_calls(history) == 0


def test_count_turn_tool_calls_counts_tool_messages() -> None:
    history = [
        {"role": "user", "content": "do something"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "tc1", "function": {"name": "read_file", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "tc1", "content": "file contents"},
    ]
    # counts tool result messages only (1), not assistant tool_calls, to avoid double-counting
    assert _count_turn_tool_calls(history) == 1


def test_count_turn_tool_calls_stops_at_latest_user_message() -> None:
    # Two turns; only the latest should be counted.
    history = [
        {"role": "user", "content": "first turn"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "old", "function": {"name": "run", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "old", "content": "old result"},
        {"role": "user", "content": "second turn"},
        {"role": "assistant", "content": "done without tools"},
    ]
    assert _count_turn_tool_calls(history) == 0


# ---------------------------------------------------------------------------
# compute_evaluator_state_hash
# ---------------------------------------------------------------------------

def test_compute_evaluator_state_hash_stable_on_identical_state() -> None:
    contract = {
        "criteria": [{"id": "c1", "description": "do thing"}],
        "pending_work": [],
        "blockers": [],
    }
    h1 = compute_evaluator_state_hash(contract=contract, task_context=None, history=[])
    h2 = compute_evaluator_state_hash(contract=contract, task_context=None, history=[])
    assert h1 == h2


def test_compute_evaluator_state_hash_changes_with_criteria() -> None:
    base_contract = {"criteria": [{"id": "c1", "description": "do thing"}], "pending_work": [], "blockers": []}
    changed_contract = {"criteria": [{"id": "c1", "description": "different thing"}], "pending_work": [], "blockers": []}
    h1 = compute_evaluator_state_hash(contract=base_contract, task_context=None, history=[])
    h2 = compute_evaluator_state_hash(contract=changed_contract, task_context=None, history=[])
    assert h1 != h2


def test_compute_evaluator_state_hash_changes_with_task_context() -> None:
    contract = {"criteria": [], "pending_work": [], "blockers": []}
    h1 = compute_evaluator_state_hash(contract=contract, task_context=None, history=[])
    h2 = compute_evaluator_state_hash(
        contract=contract,
        task_context={"plan": "implement X", "acceptance_criteria": [], "pending_work": [], "blockers": [], "verification": []},
        history=[],
    )
    assert h1 != h2


# ---------------------------------------------------------------------------
# evaluate_goal — awaiting_user_input propagation
# ---------------------------------------------------------------------------

def test_evaluate_goal_propagates_awaiting_user_input(monkeypatch) -> None:
    """When evaluator LLM returns awaiting_user_input=true, evaluate_goal returns it."""
    monkeypatch.setitem(
        sys.modules,
        "litellm",
        _fake_litellm({
            "criteria": [{"id": "c1", "passed": False, "evidence": ""}],
            "additional_criteria": [],
            "pending_work": [],
            "blockers": [],
            "awaiting_user_input": True,
        }),
    )
    result = goals_module.evaluate_goal(
        model="test",
        provider="openai",
        contract={
            "objective": "Delete all files?",
            "criteria": [{"id": "c1", "description": "user confirmed deletion"}],
        },
        history=[
            {"role": "user", "content": "delete everything"},
            {"role": "assistant", "content": "Are you sure you want to delete ALL files? This cannot be undone."},
        ],
        turn_tool_call_count=0,
    )
    assert result["awaiting_user_input"] is True
    assert result["complete"] is False


def test_evaluate_goal_awaiting_user_input_false_when_complete(monkeypatch) -> None:
    """awaiting_user_input is False when the task is marked complete."""
    monkeypatch.setitem(
        sys.modules,
        "litellm",
        _fake_litellm({
            "criteria": [{"id": "c1", "passed": True, "evidence": "assistant explained it clearly"}],
            "additional_criteria": [],
            "pending_work": [],
            "blockers": [],
            "awaiting_user_input": False,
        }),
    )
    result = goals_module.evaluate_goal(
        model="test",
        provider="openai",
        contract={
            "objective": "hi",
            "criteria": [{"id": "c1", "description": "greeted user"}],
        },
        history=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Hello! How can I help you?"},
        ],
        turn_tool_call_count=0,
    )
    assert result["awaiting_user_input"] is False
    assert result["complete"] is True


def test_evaluate_goal_has_awaiting_user_input_key_on_fast_paths(monkeypatch) -> None:
    """Fast-path returns always include awaiting_user_input=False."""
    # Fast path 1: structured git evidence passes all criteria
    contract = {
        "objective": "commit all",
        "criteria": [{"id": "c1", "description": "commit all local changes"}],
    }
    history: list = [
        {
            "role": "assistant",
            "tool_calls": [{"id": "tc1", "function": {"name": "invoke_tool", "arguments": json.dumps({"tool_name": "git_manage", "tool_input": {"action": "commit"}})}}],
        },
        {
            "role": "tool",
            "tool_call_id": "tc1",
            "content": json.dumps({"success": True, "commit": "abc123", "staged_count": 0, "unstaged_count": 0, "untracked_count": 0}),
        },
    ]
    result = goals_module.evaluate_goal(
        model="test",
        provider="openai",
        contract=contract,
        history=history,
    )
    assert "awaiting_user_input" in result


# ---------------------------------------------------------------------------
# Worker Fix 1: Conversational short-circuit
# ---------------------------------------------------------------------------

def test_conversational_hi_short_circuits_without_evaluator(tmp_path, monkeypatch) -> None:
    """Sending 'hi' completes in 1 agent LLM call and 0 evaluator calls."""
    evaluate_goal_calls: list = []

    def fake_evaluate_goal(**kwargs):
        evaluate_goal_calls.append(kwargs)
        return {"criteria": [], "pending_work": [], "blockers": [], "complete": True, "awaiting_user_input": False}

    monkeypatch.setattr(goals_module, "evaluate_goal", fake_evaluate_goal)

    db_path, manager = _make_manager(tmp_path)
    manager.llm_providers = [{"id": "test-model", "provider": "openai", "model": "gpt-test"}]
    manager.selected_model = "test-model"
    job = create_job(db_path, prompt="hi")

    def fake_loop(*, history, **_kwargs):
        return {
            "status": "completed",
            "history": history + [{"role": "assistant", "content": "Hello! How can I help you?"}],
            "output": "Hello! How can I help you?",
            "selected_model": "test-model",
        }

    monkeypatch.setattr(loop_module, "run_agent_loop", fake_loop)
    manager._run_job(job["id"])

    stored = get_job(db_path, job["id"])
    assert stored is not None
    assert stored["status"] == "completed"
    # Short-circuit: evaluate_goal should NOT have been called.
    assert len(evaluate_goal_calls) == 0


def test_pure_explain_turn_completes_without_evaluate_goal(tmp_path, monkeypatch) -> None:
    """Pure EXPLAIN turns (no tools, no plan/criteria) complete without calling evaluate_goal."""
    evaluate_goal_calls: list = []

    def fake_evaluate_goal(**kwargs):
        evaluate_goal_calls.append(kwargs)
        return {"criteria": [], "pending_work": [], "blockers": [], "complete": True, "awaiting_user_input": False}

    monkeypatch.setattr(goals_module, "evaluate_goal", fake_evaluate_goal)
    db_path, manager = _make_manager(tmp_path)
    manager.llm_providers = [{"id": "test-model", "provider": "openai", "model": "gpt-test"}]
    manager.selected_model = "test-model"
    job = create_job(db_path, prompt="explain how async generators work in Python")

    def fake_loop(*, history, **_kwargs):
        return {
            "status": "completed",
            "history": history + [{"role": "assistant", "content": "Async generators use `yield` inside `async def`..."}],
            "output": "Async generators use `yield` inside `async def`...",
            "selected_model": "test-model",
        }

    monkeypatch.setattr(loop_module, "run_agent_loop", fake_loop)
    manager._run_job(job["id"])

    stored = get_job(db_path, job["id"])
    assert stored is not None
    assert stored["status"] == "completed"
    assert len(evaluate_goal_calls) == 0


def test_actionable_prompt_without_tools_still_calls_evaluator(tmp_path, monkeypatch) -> None:
    """An actionable objective with 0 tool calls should still reach evaluate_goal (not short-circuit)."""
    evaluate_goal_calls: list = []

    def fake_evaluate_goal(**kwargs):
        evaluate_goal_calls.append(kwargs)
        # First call: incomplete; second call: complete (to end the loop).
        if len(evaluate_goal_calls) == 1:
            return {
                "criteria": [{"id": "c1", "description": "fix the test", "status": "pending", "evidence": None}],
                "pending_work": ["Fix auth.py"],
                "blockers": [],
                "complete": False,
                "awaiting_user_input": False,
            }
        return {
            "criteria": [{"id": "c1", "description": "fix the test", "status": "passed", "evidence": "done"}],
            "pending_work": [],
            "blockers": [],
            "complete": True,
            "awaiting_user_input": False,
        }

    monkeypatch.setattr(goals_module, "evaluate_goal", fake_evaluate_goal)
    db_path, manager = _make_manager(tmp_path)
    manager.llm_providers = [{"id": "test-model", "provider": "openai", "model": "gpt-test"}]
    manager.selected_model = "test-model"
    job = create_job(db_path, prompt="fix failing test in auth.py")

    call_count = [0]

    def fake_loop(*, history, **_kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            return {
                "status": "completed",
                "history": history + [{"role": "assistant", "content": "Response 1"}],
                "output": "Response 1",
                "selected_model": "test-model",
            }
        return {
            "status": "completed",
            "history": history + [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "tc-fix", "function": {"name": "read_file", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "tc-fix", "content": json.dumps({"success": True})},
                {"role": "assistant", "content": "Response 2"},
            ],
            "output": "Response 2",
            "selected_model": "test-model",
        }

    monkeypatch.setattr(loop_module, "run_agent_loop", fake_loop)
    manager._run_job(job["id"])

    stored = get_job(db_path, job["id"])
    assert stored is not None
    assert stored["status"] == "completed"
    # evaluate_goal should have been called at least once (actionable, not short-circuited).
    assert len(evaluate_goal_calls) >= 1


# ---------------------------------------------------------------------------
# Worker Fix 3: Zero-delta state-hash circuit breaker
# ---------------------------------------------------------------------------

def test_zero_delta_state_hash_circuit_breaker_caps_retries(tmp_path, monkeypatch) -> None:
    """With identical state across retries, evaluate_goal is called at most once."""
    evaluate_goal_calls: list = []

    def fake_evaluate_goal(**kwargs):
        evaluate_goal_calls.append(kwargs)
        # Always return incomplete — to exercise the stall path.
        return {
            "criteria": [{"id": "c1", "description": "do the thing", "status": "pending", "evidence": None}],
            "pending_work": ["Something still needed"],
            "blockers": [],
            "complete": False,
            "awaiting_user_input": False,
        }

    monkeypatch.setattr(goals_module, "evaluate_goal", fake_evaluate_goal)
    db_path, manager = _make_manager(tmp_path)
    manager.llm_providers = [{"id": "test-model", "provider": "openai", "model": "gpt-test"}]
    manager.selected_model = "test-model"
    job = create_job(db_path, prompt="fix failing test in auth.py")

    # Always return the SAME history (zero delta) — simulates a stalled agent.
    fixed_history = [
        {"role": "user", "content": "fix failing test in auth.py"},
        {"role": "assistant", "content": "I looked at the file."},
    ]

    def fake_loop(*, history, **_kwargs):
        return {
            "status": "completed",
            "history": fixed_history,
            "output": "I looked at the file.",
            "selected_model": "test-model",
        }

    monkeypatch.setattr(loop_module, "run_agent_loop", fake_loop)
    manager._run_job(job["id"])

    stored = get_job(db_path, job["id"])
    assert stored is not None
    # Job should be blocked (stall detected) or completed (zero-delta non-actionable).
    assert stored["status"] in {"blocked", "completed"}
    # The circuit breaker must cap evaluate_goal to at most 1 call.
    assert len(evaluate_goal_calls) <= 1


# ---------------------------------------------------------------------------
# Worker Fix 2: awaiting_user_input from evaluate_goal
# ---------------------------------------------------------------------------

def test_awaiting_user_input_from_evaluator_terminates_cleanly(tmp_path, monkeypatch) -> None:
    """When evaluate_goal returns awaiting_user_input=True, the job completes cleanly."""
    evaluate_goal_calls: list = []

    def fake_evaluate_goal(**kwargs):
        evaluate_goal_calls.append(kwargs)
        return {
            "criteria": [{"id": "c1", "description": "confirmed", "status": "pending", "evidence": None}],
            "pending_work": [],
            "blockers": [],
            "complete": False,
            "awaiting_user_input": True,
        }

    monkeypatch.setattr(goals_module, "evaluate_goal", fake_evaluate_goal)
    db_path, manager = _make_manager(tmp_path)
    manager.llm_providers = [{"id": "test-model", "provider": "openai", "model": "gpt-test"}]
    manager.selected_model = "test-model"
    job = create_job(db_path, prompt="delete all temp files")

    def fake_loop(*, history, **_kwargs):
        return {
            "status": "completed",
            "history": history + [{"role": "assistant", "content": "Are you sure you want to delete ALL temp files?"}],
            "output": "Are you sure you want to delete ALL temp files?",
            "selected_model": "test-model",
        }

    monkeypatch.setattr(loop_module, "run_agent_loop", fake_loop)
    manager._run_job(job["id"])

    stored = get_job(db_path, job["id"])
    assert stored is not None
    # Should complete cleanly (delivering the question) rather than looping.
    assert stored["status"] == "completed"
    # The contract should record the awaiting_user_input stop_reason.
    contract = stored.get("goal_contract") or {}
    assert contract.get("stop_reason") == "awaiting_user_input"
    # evaluate_goal must NOT have been called more than once (no unfinished-work nudge loop).
    assert len(evaluate_goal_calls) == 1
