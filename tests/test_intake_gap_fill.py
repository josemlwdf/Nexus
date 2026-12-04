"""Intake gap-fill: richer compiled spec, intent-rewritten goal, single spec
injection, and a true zero-intake greeting path."""

from __future__ import annotations

import json
import time

import agent_backend.app.agent.goals as goals
import agent_backend.app.agent.loop as loop
import agent_backend.app.agent.task_intake as task_intake
from agent_backend.app.agent.loop import run_agent_loop
from agent_backend.app.agent.task_intake import (
    IntakeError,
    TaskSpec,
    apply_spec_extras,
    compile_intake,
    contract_from_state,
    merge_spec,
    normalize_compiled_state,
    normalize_spec,
)
from agent_backend.app.agent.tools.task_context import (
    apply_task_context_patch,
    validate_task_context_arguments,
)
from agent_backend.app.database import create_job, get_job, init_db

_PROVIDERS = [{"model": "gpt-4o-mini", "provider": "openai"}]
_LONG_PROMPT = (
    "please look at the billing module and migrate every invoice code path over to "
    "the new ledger api without breaking the existing report exports"
)


def _response(payload: dict) -> dict:
    """Completion carrying the specification as a ``set_task_context`` tool call."""
    return {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "function": {
                                "name": task_intake.INTAKE_TOOL_NAME,
                                "arguments": json.dumps(payload),
                            }
                        }
                    ]
                }
            }
        ]
    }


# ---------------------------------------------------------------------------
# New spec fields
# ---------------------------------------------------------------------------


def _raw(**overrides) -> dict:
    raw = {
        "intent": "new_task",
        "goal": "Move invoicing onto the ledger API",
        "expected_outcome": "All invoice flows use the ledger API and exports still match",
        "context": ["billing module", "report exports must not change"],
        "unresolved_questions": ["Which ledger API version?"],
        "acceptance_criteria": [{"id": "ac_1", "description": "Invoices use ledger API"}],
    }
    raw.update(overrides)
    return raw


def test_normalize_spec_carries_new_fields():
    spec = normalize_spec(_raw())
    assert spec.expected_outcome.startswith("All invoice flows")
    assert spec.context == ["billing module", "report exports must not change"]
    assert spec.unresolved_questions == ["Which ledger API version?"]
    state = spec.to_state(1)
    assert state["expected_outcome"] == spec.expected_outcome
    assert state["context"] == spec.context
    assert state["unresolved_questions"] == spec.unresolved_questions


def test_new_fields_survive_merge_normalize_and_contract():
    state = merge_spec({}, normalize_spec(_raw()), version=1)
    state = normalize_compiled_state(state)
    assert state["expected_outcome"] and state["context"] and state["unresolved_questions"]
    assert contract_from_state(state)["expected_outcome"] == state["expected_outcome"]

    # A modification unions context, replaces open questions, keeps the outcome.
    modify = normalize_spec(
        _raw(
            intent="modify_task",
            expected_outcome="",
            context=["also cover refunds"],
            unresolved_questions=[],
        )
    )
    merged = merge_spec(state, modify, version=2)
    assert merged["context"] == ["billing module", "report exports must not change", "also cover refunds"]
    assert merged["unresolved_questions"] == []
    assert merged["expected_outcome"] == state["expected_outcome"]

    # Continuations never touch the specification.
    kept = merge_spec(merged, TaskSpec(intent="continue_task", goal=""), version=3)
    assert kept["context"] == merged["context"]


def test_apply_spec_extras_is_sparse():
    context: dict = {"goal": "g", "context": ["stale"], "expected_outcome": "old"}
    apply_spec_extras(context, {"expected_outcome": "new", "context": [], "unresolved_questions": ["q"]})
    assert context == {"goal": "g", "expected_outcome": "new", "unresolved_questions": ["q"]}


def test_agent_can_update_context_but_not_expected_outcome():
    patch = validate_task_context_arguments(
        {"content": {"context": "found legacy adapter", "unresolved_questions": [], "expected_outcome": "x"}}
    )["content"]
    updated = apply_task_context_patch(
        {"goal": "g", "context": ["a"], "unresolved_questions": ["q"], "expected_outcome": "keep"},
        patch,
        specification_owned=True,
    )
    assert updated["context"] == ["found legacy adapter"]
    assert "unresolved_questions" not in updated  # answered questions are removed
    assert updated["expected_outcome"] == "keep"  # compiler-owned


def test_compiler_prompt_requests_new_fields_and_rewritten_goal():
    prompt = task_intake._COMPILER_SYSTEM_PROMPT
    for key in ("expected_outcome", "context", "unresolved_questions"):
        assert key in prompt
    assert "never copy the user's message verbatim" in prompt


# ---------------------------------------------------------------------------
# Goal is rewritten from intent
# ---------------------------------------------------------------------------


def test_intake_request_exposes_exactly_one_forced_tool():
    calls: list[dict] = []

    def completion_fn(**kwargs):
        calls.append(kwargs)
        return _response(_raw(goal="Migrate invoicing to the ledger API"))

    compile_intake(message=_LONG_PROMPT, providers=_PROVIDERS, completion_fn=completion_fn)
    request = calls[0]
    assert [tool["function"]["name"] for tool in request["tools"]] == ["set_task_context"]
    assert request["tool_choice"] == {
        "type": "function",
        "function": {"name": "set_task_context"},
    }
    assert "response_format" not in request


def test_intake_payload_includes_live_task_context():
    calls: list[dict] = []

    def completion_fn(**kwargs):
        calls.append(kwargs)
        return _response(_raw(goal="Migrate invoicing to the ledger API"))

    compile_intake(
        message="also cover refunds",
        current_state={"goal": "Move invoicing onto the ledger API"},
        task_context={"goal": "Move invoicing", "decisions": ["use v2"], "context": []},
        providers=_PROVIDERS,
        completion_fn=completion_fn,
    )
    payload = json.loads(calls[0]["messages"][1]["content"])
    assert payload["latest_user_message"] == "also cover refunds"
    assert payload["task_context"] == {"goal": "Move invoicing", "decisions": ["use v2"]}
    assert payload["current_state"]["goal"] == "Move invoicing onto the ledger API"


def test_forced_tool_choice_rejection_retries_with_required():
    calls: list[dict] = []

    class BadRequestError(Exception):
        pass

    def completion_fn(**kwargs):
        calls.append(dict(kwargs))
        if len(calls) == 1:
            raise BadRequestError("tool_choice with a named function is not supported")
        return _response(_raw(goal="Migrate invoicing to the ledger API"))

    spec = compile_intake(message=_LONG_PROMPT, providers=_PROVIDERS, completion_fn=completion_fn)
    assert spec.goal == "Migrate invoicing to the ledger API"
    assert calls[1]["tool_choice"] == "required"


def test_response_without_tool_call_is_an_intake_error():
    def completion_fn(**_kwargs):
        return {"choices": [{"message": {"content": "sure, I will do that"}}]}

    try:
        compile_intake(message=_LONG_PROMPT, providers=_PROVIDERS, completion_fn=completion_fn)
    except IntakeError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected IntakeError")


def test_verbatim_goal_triggers_one_corrective_retry():
    calls: list[dict] = []

    def completion_fn(**kwargs):
        calls.append(kwargs)
        goal = _LONG_PROMPT if len(calls) == 1 else "Migrate invoicing to the ledger API"
        return _response(_raw(goal=goal))

    spec = compile_intake(message=_LONG_PROMPT, providers=_PROVIDERS, completion_fn=completion_fn)
    assert spec.goal == "Migrate invoicing to the ledger API"
    assert len(calls) == 2
    retry_user = json.loads(calls[1]["messages"][1]["content"])
    assert "verbatim" in retry_user["correction"]


def test_rewritten_or_short_goal_needs_no_retry():
    calls: list[dict] = []

    def completion_fn(**kwargs):
        calls.append(kwargs)
        return _response(_raw(goal="Migrate invoicing to the ledger API"))

    compile_intake(message=_LONG_PROMPT, providers=_PROVIDERS, completion_fn=completion_fn)
    assert len(calls) == 1

    calls.clear()

    def short_completion(**kwargs):
        calls.append(kwargs)
        return _response(_raw(goal="fix the typo"))

    compile_intake(message="fix the typo", providers=_PROVIDERS, completion_fn=short_completion)
    assert len(calls) == 1


def test_persistent_verbatim_goal_is_accepted_after_one_retry():
    def completion_fn(**_kwargs):
        return _response(_raw(goal=_LONG_PROMPT))

    spec = compile_intake(message=_LONG_PROMPT, providers=_PROVIDERS, completion_fn=completion_fn)
    assert spec.goal == _LONG_PROMPT


def test_compiler_failure_falls_back_to_deterministic_spec():
    def completion_fn(**_kwargs):
        raise RuntimeError("provider down")

    try:
        compile_intake(message=_LONG_PROMPT, providers=_PROVIDERS, completion_fn=completion_fn)
    except IntakeError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected IntakeError")
    decision = task_intake.evaluate_turn(
        _LONG_PROMPT, providers=_PROVIDERS, completion_fn=completion_fn
    )
    assert decision.spec is not None and decision.spec.goal == _LONG_PROMPT


def test_create_job_keeps_raw_prompt_as_source(tmp_path):
    db = str(tmp_path / "jobs.db")
    init_db(db)
    state = merge_spec({}, normalize_spec(_raw()), version=1)
    job = create_job(db, prompt=_LONG_PROMPT, compiled_state=state)
    fetched = get_job(db, job["id"])
    assert fetched["active_task"]["source_prompt"] == _LONG_PROMPT
    assert fetched["active_task"]["objective"] == "Move invoicing onto the ledger API"
    assert fetched["active_task"]["compiled_state"]["expected_outcome"]


# ---------------------------------------------------------------------------
# No per-turn spec / raw prompt duplication
# ---------------------------------------------------------------------------


def _capture(monkeypatch, content: str = "done") -> list[list[dict]]:
    captured: list[list[dict]] = []

    def completion(**kwargs):
        captured.append(kwargs["messages"])
        return {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(loop, "completion", completion)
    return captured


def test_spec_rides_once_in_system_prefix_and_new_fields_are_visible(monkeypatch):
    captured = _capture(monkeypatch)
    state = merge_spec({}, normalize_spec(_raw()), version=1)
    run_agent_loop(
        prompt=_LONG_PROMPT,
        history=[{"role": "user", "content": _LONG_PROMPT}],
        task_context={"goal": state["goal"]},
        compiled_state=state,
        tool_executor=lambda *_a: {"ok": True},
    )
    messages = captured[0]
    spec_messages = [
        (index, m)
        for index, m in enumerate(messages)
        if isinstance(m.get("content"), str) and "Compiled task specification" in m["content"]
    ]
    assert len(spec_messages) == 1
    index, spec_message = spec_messages[0]
    assert spec_message["role"] == "system"
    first_user = next(i for i, m in enumerate(messages) if m["role"] == "user")
    assert index < first_user  # static prefix, not a trailing synthetic turn
    for field in ("expected_outcome", "unresolved_questions", "report exports must not change"):
        assert field in spec_message["content"]
    # The raw prompt never reaches the model. The compiled goal rides once, in the
    # spec message; the user turn is a content-free placeholder.
    assert not any(
        isinstance(m.get("content"), str) and _LONG_PROMPT in m["content"] for m in messages
    )
    assert state["goal"] in spec_message["content"]
    assert sum(isinstance(m.get("content"), str) and state["goal"] in m["content"] for m in messages) == 1
    users = [m for m in messages if m["role"] == "user"]
    assert [m["content"] for m in users] == [loop._SYNTHETIC_USER_TURN]


def test_raw_prompt_is_replaced_by_content_free_synthetic_turn(monkeypatch):
    captured = _capture(monkeypatch)
    raw_prompt = "please commit every staged change"
    state = {
        "goal": "Commit all staged changes",
        "criteria": [{"id": "ac_1", "description": "Staged changes committed", "status": "pending", "evidence": None}],
    }
    run_agent_loop(
        prompt=raw_prompt,
        history=[{"role": "user", "content": raw_prompt}],
        task_context={"goal": "Commit all staged changes"},
        compiled_state=state,
        tool_executor=lambda *_a: {"ok": True},
    )
    assert raw_prompt not in "\n".join(str(m.get("content")) for m in captured[0])
    users = [m for m in captured[0] if m["role"] == "user"]
    assert [m["content"] for m in users] == [loop._SYNTHETIC_USER_TURN]
    # Nothing from the spec is repeated in the user turn.
    spec_text = next(
        m["content"] for m in captured[0] if "Compiled task specification" in str(m.get("content"))
    )
    assert "Commit all staged changes" in spec_text
    assert not any(token in users[0]["content"] for token in ("Commit", "staged", "task"))


def test_task_context_criteria_matching_the_spec_are_not_repeated(monkeypatch):
    captured = _capture(monkeypatch)
    state = {
        "goal": "commit all",
        "criteria": [{"id": "ac_1", "description": "commit all", "status": "pending", "evidence": None}],
    }
    run_agent_loop(
        prompt="commit all",
        history=[{"role": "user", "content": "commit all"}],
        task_context={"goal": "commit all", "acceptance_criteria": ["commit all"]},
        compiled_state=state,
        tool_executor=lambda *_a: {"ok": True},
    )
    blob = "\n".join(str(m.get("content")) for m in captured[0])
    assert "Structured task context" not in blob
    # Goal in the synthetic turn, criterion in the spec: one copy each.
    assert blob.count("commit all") == 2


def test_compiled_view_replaces_every_user_turn_and_keeps_images():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    messages = [
        {"role": "user", "content": "first raw wording"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "text", "text": "second raw wording"}, image]},
    ]
    view = loop._compiled_task_view(messages, {"goal": "Do the thing"})
    assert view[0]["content"].startswith("This user turn was compiled")
    assert view[2]["content"][0] == {"type": "text", "text": loop._SYNTHETIC_USER_TURN}
    assert view[2]["content"][1] == image
    # The durable list is untouched.
    assert messages[0]["content"] == "first raw wording"
    # Without a compiled specification the transcript is unchanged.
    assert loop._compiled_task_view(messages, {}) is messages


# ---------------------------------------------------------------------------
# Greeting: zero intake, exactly [system, user]
# ---------------------------------------------------------------------------


def test_greeting_request_is_exactly_system_and_user(monkeypatch):
    captured = _capture(monkeypatch, "Hello!")
    started = time.perf_counter()
    run_agent_loop(
        prompt="hi",
        history=[{"role": "user", "content": "hi"}],
        task_context={},
        compiled_state={},
        context_updater=lambda *_a: (_ for _ in ()).throw(
            AssertionError("greeting must not write task context")
        ),
        tool_executor=lambda *_a: {"ok": True},
    )
    elapsed = time.perf_counter() - started
    assert [m["role"] for m in captured[0]] == ["system", "user"]
    assert captured[0][1]["content"] == "hi"
    assert elapsed < 0.5  # no network, intake or evaluation before dispatch


def test_greeting_job_has_no_contract_spec_or_seeded_goal(tmp_path):
    db = str(tmp_path / "jobs.db")
    init_db(db)
    job = get_job(db, create_job(db, prompt="hi")["id"])
    assert job["goal_contract"] == {}
    assert job["active_task"]["compiled_state"] == {}
    assert job["task_context"]["goal"] == ""
    # A real task still gets its deterministic contract.
    task = get_job(db, create_job(db, prompt="fix the login bug")["id"])
    assert task["goal_contract"]["criteria"]
    assert task["active_task"]["compiled_state"]["goal"] == "fix the login bug"


def test_greeting_through_api_makes_zero_intake_and_evaluation_calls(
    app_client, monkeypatch, wait_for_status
):
    _app, client = app_client
    intake_calls: list[str] = []
    evaluator_calls: list[str] = []
    monkeypatch.setattr(
        task_intake, "compile_intake", lambda **kw: intake_calls.append(kw["message"])
    )
    monkeypatch.setattr(goals, "evaluate_goal", lambda **kw: evaluator_calls.append("x"))
    captured = _capture(monkeypatch, "Hello!")

    created = client.post("/jobs", json={"prompt": "hi"})
    assert created.status_code == 202
    job_id = created.get_json()["job_id"]
    assert wait_for_status(client, job_id, {"completed", "failed"})["status"] == "completed"

    # Resumed conversation: a second greeting is also free.
    response = client.post(f"/jobs/{job_id}/respond", json={"response": "hello"})
    assert response.status_code == 200
    assert wait_for_status(client, job_id, {"completed", "failed"})["status"] == "completed"

    assert intake_calls == [] and evaluator_calls == []
    assert [m["role"] for m in captured[0]] == ["system", "user"]
    assert all("Compiled task specification" not in json.dumps(request) for request in captured)
