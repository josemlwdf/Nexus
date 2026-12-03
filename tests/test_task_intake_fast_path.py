"""Intake fast paths: greetings, single-step git requests, merged task context,
delayed update_task_context and instruction-module selection."""

from __future__ import annotations

import json

import pytest

import agent_backend.app.agent.loop as loop
from agent_backend.app.agent import task_intake
from agent_backend.app.agent.execution_context import select_instruction_modules
from agent_backend.app.agent.loop import run_agent_loop
from agent_backend.app.agent.task_intake import (
    evaluate_turn,
    is_greeting,
    is_simple_task,
    should_compile,
)


def _boom(**_kwargs):
    raise AssertionError("compile_intake must not be called")


@pytest.mark.parametrize("text", ["hi", "Hi!", "hello, thanks.", "  Hey  ", "ok!!"])
def test_greeting_predicate_ignores_punctuation(text):
    assert is_greeting(text)


@pytest.mark.parametrize("text", ["hi there", "fix the bug", "", "commit all"])
def test_greeting_predicate_rejects_tasks(text):
    assert not is_greeting(text)


@pytest.mark.parametrize("text", ["hi", "Hi!", "hello, thanks."])
def test_greeting_bypasses_intake_compile(monkeypatch, text):
    monkeypatch.setattr(task_intake, "compile_intake", _boom)
    decision = evaluate_turn(text)
    assert decision.spec is None and not decision.compiled
    assert decision.requires_verification is False
    assert not should_compile(text)
    # Resumed (idle) conversations also stay conversational.
    assert evaluate_turn(text, idle=True).spec is None


def test_loop_and_intake_share_one_greeting_predicate():
    assert loop.is_greeting is task_intake.is_greeting


@pytest.mark.parametrize(
    "text",
    ["commit all", "Commit all changes", "git status", "commit all and push", "please commit everything"],
)
def test_simple_git_request_skips_compile(monkeypatch, text):
    monkeypatch.setattr(task_intake, "compile_intake", _boom)
    assert is_simple_task(text)
    for idle in (False, True):
        decision = evaluate_turn(text, idle=idle)
        assert decision.spec is not None and not decision.compiled
        assert decision.spec.goal == text
        assert decision.requires_verification is True


@pytest.mark.parametrize(
    "text",
    ["fix the commit logic", "commit the parser fix and refactor the tokenizer", "committee notes"],
)
def test_non_simple_requests_still_compile(text):
    assert not is_simple_task(text)


def test_initial_prompt_compile_skipped_for_simple_and_greeting(monkeypatch):
    from agent_backend.app import routes

    monkeypatch.setattr(task_intake, "compile_intake", _boom)
    for text in ("hi!", "commit all"):
        assert routes._compile_initial_prompt(text, mode="agent", providers=None) is None


# ---------------------------------------------------------------------------
# Merged task context
# ---------------------------------------------------------------------------


def test_dedupe_task_context_drops_only_identical_fields():
    spec = {"goal": "ship it", "constraints": ["no network"], "pending_work": ["a"]}
    context = {
        "goal": "ship it",
        "constraints": ["no network"],
        "pending_work": ["a", "b"],  # live progress diverged: must be kept
        "decisions": ["use git"],
    }
    result = loop._dedupe_task_context(context, spec, "something else")
    assert "goal" not in result and "constraints" not in result
    assert result["pending_work"] == ["a", "b"]
    assert result["decisions"] == ["use git"]


def test_dedupe_task_context_drops_goal_repeating_user_message():
    result = loop._dedupe_task_context({"goal": "commit all"}, None, "commit all")
    assert result == {}


def test_request_tail_does_not_duplicate_task_info(monkeypatch):
    goal = "migrate the billing module to the new ledger api"
    spec = {"goal": goal, "criteria": [], "constraints": ["keep tests green"], "pending_work": ["port invoices"]}
    captured: list[list[dict]] = []

    def completion(**kwargs):
        captured.append(kwargs["messages"])
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", completion)
    run_agent_loop(
        prompt=goal,
        history=[{"role": "user", "content": goal}],
        task_context={
            "goal": goal,
            "constraints": ["keep tests green"],
            "pending_work": ["port invoices"],
        },
        compiled_state=spec,
        tool_executor=lambda *_a: {"ok": True},
    )
    tail = "\n".join(
        m["content"]
        for m in captured[0]
        if isinstance(m.get("content"), str)
        and ("Compiled task specification" in m["content"] or "Structured task context" in m["content"])
    )
    assert "Compiled task specification" in tail
    assert tail.count("keep tests green") == 1
    assert tail.count("port invoices") == 1
    # The goal is carried verbatim by the user message; the tail block must not
    # repeat it, and the spec shares ONE tail message with the task context.
    assert tail.count(goal) == 0
    assert sum(isinstance(m.get("content"), str) and goal in m["content"] for m in captured[0]) == 1
    tail_messages = [
        m for m in captured[0]
        if isinstance(m.get("content"), str)
        and ("Compiled task specification" in m["content"] or "Structured task context" in m["content"])
    ]
    assert len(tail_messages) == 1


# ---------------------------------------------------------------------------
# Delayed update_task_context unlock
# ---------------------------------------------------------------------------


def _tc(call_id, name, args):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def test_update_task_context_deferred_until_task_tool_returns(monkeypatch):
    responses = iter(
        [
            {"choices": [{"message": {"tool_calls": [_tc("u1", "update_task_context", {"content": {"decisions": ["early"]}})]}}]},
            {"choices": [{"message": {"tool_calls": [_tc("w1", "mcp_example_do_work", {})]}}]},
            {"choices": [{"message": {"tool_calls": [_tc("u2", "update_task_context", {"content": {"decisions": ["later"]}})]}}]},
            {"choices": [{"message": {"content": "Finished."}}]},
        ]
    )
    tool_lists: list[list[str]] = []

    def completion(**kwargs):
        tool_lists.append([t["function"]["name"] for t in kwargs.get("tools", [])])
        return next(responses)

    updates: list[dict] = []
    monkeypatch.setattr(loop, "completion", completion)
    result = run_agent_loop(
        prompt="run do_work",
        history=[{"role": "user", "content": "run do_work"}],
        mcp_tool_schemas=[{"server": "example", "name": "do_work", "tool_id": "do_work"}],
        tool_executor=lambda *_a: {"ok": True},
        task_context={"goal": "run do_work"},
        context_updater=lambda ctx, _cp: updates.append(json.loads(json.dumps(ctx))),
    )
    assert result["status"] == "completed"
    # Deferred tool: never in tools[]; the runtime guard still governs its use.
    assert all("update_task_context" not in names for names in tool_lists)

    tool_msgs = {m["tool_call_id"]: json.loads(m["content"]) for m in result["history"] if m.get("role") == "tool"}
    assert tool_msgs["u1"]["status"] == "deferred"
    assert tool_msgs["u2"]["status"] == "updated"
    persisted = [d for ctx in updates for d in ctx.get("decisions", [])]
    assert "early" not in persisted and "later" in persisted


# ---------------------------------------------------------------------------
# Instruction modules
# ---------------------------------------------------------------------------

_PROMPT = "\n".join(
    [
        "ROLE",
        "You are an agent.",
        "",
        "SESSION WORKSPACE",
        "Write scratch artifacts under the session directory.",
        "",
        "CORE RULES",
        "Be careful.",
    ]
)


def test_session_workspace_dropped_for_single_step_git_request():
    simple = select_instruction_modules(_PROMPT, task_text="commit all", mode="agent")
    assert "SESSION WORKSPACE" not in simple
    assert "CORE RULES" in simple


def test_session_workspace_kept_for_multi_step_work():
    full = select_instruction_modules(
        _PROMPT, task_text="implement a billing parser and add tests", mode="agent"
    )
    assert "SESSION WORKSPACE" in full


def test_greeting_with_worker_seeded_goal_takes_fast_path(monkeypatch):
    """The worker seeds goal=prompt; a greeting must still skip tools and task state."""
    captured: list[dict] = []

    def completion(**kwargs):
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "Hello!"}}]}

    monkeypatch.setattr(loop, "completion", completion)
    run_agent_loop(
        prompt="hi",
        history=[{"role": "user", "content": "hi"}],
        task_context={"goal": "hi"},
        compiled_state={"goal": "hi", "criteria": ["hi"]},
        context_updater=lambda *_a: None,
    )
    request = captured[0]
    assert not request.get("tools")
    blob = "\n".join(str(m.get("content")) for m in request["messages"])
    assert "Compiled task specification" not in blob
    assert "Structured task context" not in blob
    assert "AVAILABLE ON DEMAND" not in blob
