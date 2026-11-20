from agent_backend.app.agent.goals import (
    apply_evaluation,
    _resolve_explicit_criteria,
    _extract_relevant_tool_results,
    _extract_issue_sections,
    _clean_task_context,
)
from agent_backend.app.database import (create_job, get_job, init_db, update_job_mode,
    update_task_context, start_task_episode, update_goal_contract_for_task,
    classify_and_maybe_start_task, update_session_context, finalize_job_or_continue)
import agent_backend.app.agent.goals as goals
import agent_backend.app.agent.loop as loop
import json
import sys
import threading
from types import SimpleNamespace
import pytest


@pytest.mark.parametrize("model_id", [None, "unknown"])
def test_configured_evaluation_entry_rejects_missing_or_unknown_model_id(model_id):
    with pytest.raises(ValueError, match="goal_evaluation_(missing|unknown)_completed_model_id"):
        goals.configured_evaluation_entry(
            [{"id": "known", "provider": "openai", "model": "gpt-test"}], model_id
        )


def test_agent_job_automatically_persists_goal_contract(tmp_path):
    path = str(tmp_path / "goals.db")
    init_db(path)
    job = create_job(path, "Fix the parser and verify it")
    contract = get_job(path, job["id"])["goal_contract"]
    assert contract["objective"] == "Fix the parser and verify it"
    assert contract["status"] == "active"
    assert contract["criteria"][0]["status"] == "pending"


def test_project_facts_carry_forward_to_a_new_goal_in_same_workspace(tmp_path):
    path = str(tmp_path / "goals.db")
    init_db(path)
    first = create_job(path, "first request", workspace_root=str(tmp_path))
    context = first["task_context"]
    context["project_facts"] = ["Uses SQLite"]
    update_task_context(path, first["id"], context, 1)
    second = create_job(path, "next request", workspace_root=str(tmp_path))
    assert second["session_context"]["project_facts"] == ["Uses SQLite"]


def test_task_episode_switch_archives_result_and_resets_task_context(tmp_path):
    path = str(tmp_path / "episodes.db")
    init_db(path)
    created = create_job(path, "first request", workspace_root=str(tmp_path))
    task_id = created["active_task"]["id"]
    context = created["task_context"]
    context["decisions"] = ["temporary decision"]
    update_task_context(path, created["id"], context, 7)
    start_task_episode(path, created["id"], "unrelated second request", history_start_index=1)
    switched = get_job(path, created["id"])
    assert switched["task_history"][0]["id"] == task_id
    assert switched["active_task"]["objective"] == "unrelated second request"
    assert switched["active_task"]["id"] != task_id
    assert switched["task_context"]["decisions"] == []
    assert switched["context_checkpoint"] == 0
    assert update_goal_contract_for_task(path, created["id"], task_id, {"status": "completed"}) is False
    assert get_job(path, created["id"])["goal_contract"]["status"] == "active"


def test_continuation_and_classifier_failure_preserve_active_episode(tmp_path):
    path = str(tmp_path / "continuation.db")
    init_db(path)
    created = create_job(path, "implement feature", workspace_root=str(tmp_path))
    context = created["task_context"]
    context["decisions"] = ["Keep the existing API"]
    update_task_context(path, created["id"], context, 4)
    original = get_job(path, created["id"])
    assert classify_and_maybe_start_task(path, created["id"], "also add a regression check",
                                         lambda _objective, _message: False) is False
    def failed_classifier(_objective, _message):
        raise RuntimeError("classification unavailable")
    assert classify_and_maybe_start_task(path, created["id"], "unclear request",
                                         failed_classifier) is False
    continued = get_job(path, created["id"])
    assert continued["active_task"]["id"] == original["active_task"]["id"]
    assert continued["goal_contract"]["criteria"] == original["goal_contract"]["criteria"]
    assert continued["task_context"]["decisions"] == ["Keep the existing API"]
    assert continued["context_checkpoint"] == 4


def test_concurrent_task_classifications_retry_against_winning_episode(tmp_path):
    path = str(tmp_path / "concurrent-episodes.db")
    init_db(path)
    created = create_job(path, "initial task", workspace_root=str(tmp_path))
    initial_id = created["active_task"]["id"]
    barrier = threading.Barrier(2)
    first_calls = set()
    first_calls_lock = threading.Lock()
    results = {}

    def classify(objective, _message):
        with first_calls_lock:
            first = objective == "initial task" and len(first_calls) < 2
            if first:
                first_calls.add(threading.get_ident())
        if first:
            barrier.wait(timeout=3)
        return True

    def respond(text):
        results[text] = classify_and_maybe_start_task(path, created["id"], text, classify)

    threads = [threading.Thread(target=respond, args=(text,)) for text in ("task one", "task two")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert all(not thread.is_alive() for thread in threads)
    assert results == {"task one": True, "task two": True}
    final = get_job(path, created["id"])
    assert final["active_task"]["objective"] in {"task one", "task two"}
    assert final["task_history"][0]["id"] == initial_id
    assert final["task_history"][1]["objective"] in {"task one", "task two"}
    assert final["task_history"][1]["id"] != initial_id


def test_new_episode_archives_result_and_inherits_session_context(tmp_path):
    path = str(tmp_path / "switch.db")
    init_db(path)
    created = create_job(path, "implement feature", workspace_root=str(tmp_path))
    update_session_context(path, created["id"], {"workspace": str(tmp_path), "project_facts": ["Uses SQLite"]})
    finalize_job_or_continue(path, created["id"], status="completed", history=created["history"],
                             output="Feature implemented", error=None)
    original = get_job(path, created["id"])
    assert classify_and_maybe_start_task(path, created["id"], "Now summarize the quarterly report",
                                         lambda _objective, _message: True, history_start_index=1)
    switched = get_job(path, created["id"])
    archived = switched["task_history"][0]
    assert archived["result"] == "Feature implemented"
    assert archived["status"] == "completed"
    assert archived["goal_contract"]["criteria"] == original["goal_contract"]["criteria"]
    assert switched["active_task"]["objective"] == "Now summarize the quarterly report"
    assert switched["goal_contract"]["criteria"] != original["goal_contract"]["criteria"]
    assert switched["task_context"]["decisions"] == []
    assert switched["context_checkpoint"] == 0
    assert switched["session_context"]["project_facts"] == ["Uses SQLite"]


def test_turn_arriving_during_evaluation_is_excluded_from_old_episode(app_client, wait_for_status, monkeypatch):
    _, client = app_client
    evaluation_entered = threading.Event()
    release_evaluation = threading.Event()
    evaluations = []
    monkeypatch.setattr(loop, "completion", lambda **_kwargs: {
        "choices": [{"message": {"content": "done"}}]
    })
    monkeypatch.setattr(goals, "classify_task_turn", lambda *, message, **_kwargs:
        "Mars" in message)

    def evaluate(**kwargs):
        evaluations.append(kwargs)
        if len(evaluations) == 1:
            evaluation_entered.set()
            assert release_evaluation.wait(5)
        criteria = [{**item, "status": "passed", "evidence": "Observed completion"}
                    for item in kwargs["contract"]["criteria"]]
        return {"criteria": criteria, "pending_work": [], "blockers": [], "complete": True}

    monkeypatch.setattr(goals, "evaluate_goal", evaluate)
    created = client.post("/jobs", json={"prompt": "Implement the parser"}).get_json()
    assert evaluation_entered.wait(5)
    response = client.post(f"/jobs/{created['job_id']}/respond", json={"response": "Now summarize Mars"})
    assert response.status_code == 200
    release_evaluation.set()
    final = wait_for_status(client, created["job_id"], {"completed", "failed"})
    assert final["status"] == "completed"
    assert len(evaluations) >= 2
    assert evaluations[0]["contract"]["objective"] == "Implement the parser"
    assert all("Mars" not in str(item) for item in evaluations[0]["history"])
    assert evaluations[1]["contract"]["objective"] == "Now summarize Mars"
    assert any("Mars" in str(item) for item in evaluations[1]["history"])
    assert final["task_history"][0]["result"] == "done"


def test_evaluation_does_not_pass_without_evidence():
    result = apply_evaluation([{"id": "one", "description": "Do it"}], {
        "criteria": [{"id": "one", "passed": True, "evidence": "  "}],
        "pending_work": [], "blockers": [],
    })
    assert not result["complete"]
    assert result["criteria"][0]["status"] == "pending"


def test_evaluation_passes_with_recorded_evidence_for_every_criterion():
    result = apply_evaluation([{"id": "one"}, {"id": "two"}], {
        "criteria": [
            {"id": "one", "passed": True, "evidence": "Changed parser.py"},
            {"id": "two", "passed": True, "evidence": "pytest passed"},
        ], "pending_work": [], "blockers": [],
    })
    assert result["complete"]
    assert [item["status"] for item in result["criteria"]] == ["passed", "passed"]


def test_pending_work_and_steering_requirements_keep_goal_open():
    result = apply_evaluation([{"id": "one", "description": "Initial task"}], {
        "criteria": [{"id": "one", "passed": True, "evidence": "Initial task evidence"}],
        "additional_criteria": [{"description": "Also update the docs"}],
        "pending_work": [], "blockers": [],
    })
    assert not result["complete"]
    assert result["criteria"][1] == {
        "id": "steering_1", "description": "Also update the docs",
        "status": "pending", "evidence": None,
    }

    with_pending_work = apply_evaluation([{"id": "one"}], {
        "criteria": [{"id": "one", "passed": True, "evidence": "verified"}],
        "pending_work": ["Run the requested checks"], "blockers": [],
    })
    assert not with_pending_work["complete"]


def test_model_evaluator_records_request_usage_and_uses_configured_endpoint(monkeypatch):
    calls = []
    recorded = []
    usages = []

    def completion(**kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": json.dumps({
            "criteria": [{"id": "one", "passed": True, "evidence": "test output"}],
            "pending_work": [], "blockers": [],
        })}}], "usage": {"prompt_tokens": 40, "completion_tokens": 12}}

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    result = goals.evaluate_goal(
        model="custom-model", provider="openai",
        contract={"objective": "test", "criteria": [{"id": "one", "description": "verify"}]},
        history=[{"role": "assistant", "content": "test output"}],
        task_context={"verification": ["pytest passed"]},
        request_recorder=lambda request: recorded.append(request) or 73,
        usage_recorder=lambda *values: usages.append(values),
        api_key="secret", api_base="https://llm.example",
    )
    assert result["complete"]
    assert calls[0]["api_key"] == "secret"
    assert calls[0]["api_base"] == "https://llm.example"
    assert "api_key" not in recorded[0]
    payload = json.loads(recorded[0]["messages"][1]["content"])
    assert payload["task_context"]["verification"] == ["pytest passed"]
    assert usages == [(73, 40, 12)]


def test_evaluator_retries_response_format_rejection_once(monkeypatch):
    class BadRequestError(Exception):
        pass

    calls = []
    valid = {"choices": [{"message": {"content": json.dumps({
        "criteria": [{"id": "one", "passed": True, "evidence": "verified"}],
        "pending_work": [], "blockers": [],
    })}}]}

    def completion(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise BadRequestError("response_format json_object is not supported")
        return valid

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    result = goals.evaluate_goal(
        model="test-model", provider="openai",
        contract={"objective": "test", "criteria": [{"id": "one", "description": "verify"}]},
        history=[],
    )
    assert result["complete"]
    assert len(calls) == 2
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in calls[1]


def test_evaluator_does_not_retry_unrelated_bad_request(monkeypatch):
    class BadRequestError(Exception):
        pass

    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        raise BadRequestError("invalid prompt content")

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    with pytest.raises(BadRequestError):
        goals.evaluate_goal(
            model="test-model", provider="openai",
            contract={"objective": "test", "criteria": [{"id": "one", "description": "verify"}]},
            history=[],
        )
    assert len(calls) == 1


def test_evaluator_logs_sanitized_retry_failure(monkeypatch, caplog):
    import logging

    class BadRequestError(Exception):
        pass

    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise BadRequestError("response_format is not supported")
        raise RuntimeError("provider rejected request api_key=secret-token")

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    with caplog.at_level(logging.ERROR, logger="nexus.models"):
        with pytest.raises(RuntimeError):
            goals.evaluate_goal(
                model="test-model", provider="openai",
                contract={"objective": "test", "criteria": [{"id": "one", "description": "verify"}]},
                history=[], api_key="secret-token",
            )
    assert len(calls) == 2
    assert "RuntimeError" in caplog.text
    assert "provider rejected request" in caplog.text
    assert "secret-token" not in caplog.text


def test_worker_continues_after_incomplete_evidence_then_completes(app_client, wait_for_status, monkeypatch):
    _, client = app_client
    completions = []
    monkeypatch.setattr(loop, "completion", lambda **_kwargs: {
        "choices": [{"message": {"content": f"response {len(completions) + 1}"}}]
    })

    def evaluate(**kwargs):
        completions.append(kwargs["history"][-1]["content"])
        passed = len(completions) > 1
        return {"criteria": [{**item, "status": "passed" if passed else "pending",
                               "evidence": "second response verified" if passed else None}
                              for item in kwargs["contract"]["criteria"]],
                "pending_work": [] if passed else ["Verify the change"], "blockers": [], "complete": passed}

    monkeypatch.setattr(goals, "evaluate_goal", evaluate)
    created = client.post("/jobs", json={"prompt": "Make and verify a change"}).get_json()
    finished = wait_for_status(client, created["job_id"], {"completed", "failed"})
    assert finished["status"] == "completed"
    assert finished["goal"]["criteria"][0]["evidence"] == "second response verified"
    assert len(completions) == 2


def test_new_request_after_completion_creates_a_fresh_goal(app_client, wait_for_status, monkeypatch):
    _, client = app_client
    monkeypatch.setattr(loop, "completion", lambda **_kwargs: {
        "choices": [{"message": {"content": "done"}}]
    })
    first = client.post("/jobs", json={"prompt": "First objective"}).get_json()
    first_done = wait_for_status(client, first["job_id"], {"completed", "failed"})
    assert first_done["status"] == "completed"

    second_response = client.post("/jobs", json={"prompt": "Second objective"})
    assert second_response.status_code == 202
    second = client.get(f"/jobs/{second_response.get_json()['job_id']}").get_json()
    assert second["id"] != first["job_id"]
    assert second["goal"]["objective"] == "Second objective"
    assert second["goal"]["status"] == "active"


def test_evaluator_blocker_uses_existing_question_response_flow(app_client, wait_for_status, monkeypatch):
    _, client = app_client
    calls = []
    monkeypatch.setattr(loop, "completion", lambda **_kwargs: {
        "choices": [{"message": {"content": "Need a decision"}}]
    })

    def evaluate(**kwargs):
        calls.append(True)
        if len(calls) == 1:
            return {"criteria": [{**item, "status": "pending", "evidence": None}
                                  for item in kwargs["contract"]["criteria"]],
                    "pending_work": [], "blockers": ["Which deployment target should I use?"], "complete": False}
        return {"criteria": [{**item, "status": "passed", "evidence": "Used the selected target"}
                              for item in kwargs["contract"]["criteria"]],
                "pending_work": [], "blockers": [], "complete": True}

    monkeypatch.setattr(goals, "evaluate_goal", evaluate)
    created = client.post("/jobs", json={"prompt": "Deploy this service"}).get_json()
    blocked = wait_for_status(client, created["job_id"], {"awaiting_input", "failed"})
    assert blocked["status"] == "awaiting_input"
    assert blocked["goal"]["status"] == "blocked"
    assert blocked["pending_question"]["question"] == "Which deployment target should I use?"

    resumed = client.post(f"/jobs/{created['job_id']}/respond", json={"response": "staging"})
    assert resumed.status_code == 200
    finished = wait_for_status(client, created["job_id"], {"completed", "failed"})
    assert finished["status"] == "completed"
    assert finished["goal"]["status"] == "completed"
    assert len(calls) == 2


def test_agent_mode_subagent_runs_its_own_evidence_gate(tmp_path, monkeypatch):
    import os
    from agent_backend.app.agent.subagent_runtime import run_subagent_process
    from agent_backend.app.database import create_subagent_job

    path = str(tmp_path / "subagents.db")
    init_db(path)
    parent = create_job(path, "delegate work", workspace_root=str(tmp_path))
    child = create_subagent_job(path, parent_job_id=parent["id"], goal="Inspect and verify files",
                                selected_categories=[], working_path=str(tmp_path), thinking_level="low")
    assert child["goal_contract"]["criteria"]
    loop_calls = []
    eval_calls = []

    def run_loop(**kwargs):
        loop_calls.append(True)
        return {"status": "completed", "history": kwargs["history"] + [
            {"role": "assistant", "content": f"child pass {len(loop_calls)}"}],
            "output": f"child pass {len(loop_calls)}", "error": None,
            "selected_model": "configured-test"}

    def evaluate(**kwargs):
        eval_calls.append(True)
        passed = len(eval_calls) == 2
        return {"criteria": [{**item, "status": "passed" if passed else "pending",
                               "evidence": "verified file list" if passed else None}
                              for item in kwargs["contract"]["criteria"]],
                "pending_work": [] if passed else ["verify files"], "blockers": [], "complete": passed}

    class Pipe:
        def __init__(self): self.sent = []
        def send(self, value): self.sent.append(value)
        def close(self): pass

    monkeypatch.setattr(loop, "run_agent_loop", run_loop)
    monkeypatch.setattr(goals, "evaluate_goal", evaluate)
    old_cwd = os.getcwd()
    pipe = Pipe()
    try:
        run_subagent_process(pipe, db_path=path, child_job_id=child["id"], working_path=str(tmp_path),
                             selected_categories=[], mcp_tools=[], mcp_tool_schemas=[], model="test-model",
                             provider="openai", llm_providers=[{"id": "configured-test", "provider": "openai", "model": "test-model"} ],
                             context_budget_tokens=1000)
    finally:
        os.chdir(old_cwd)
    stored = get_job(path, child["id"])
    assert len(loop_calls) == 2
    assert stored["status"] == "completed"
    assert stored["goal_contract"]["status"] == "completed"


def test_multiagent_children_keep_goal_gate_disabled(tmp_path):
    from agent_backend.app.database import create_subagent_job
    path = str(tmp_path / "multiagent.db")
    init_db(path)
    parent = create_job(path, "coordinate", mode="multiagent")
    child = create_subagent_job(path, parent_job_id=parent["id"], goal="inspect", selected_categories=[],
                                working_path=str(tmp_path), thinking_level="low")
    assert child["goal_contract"] == {}


def test_mode_switch_only_creates_contract_when_agent_mode_is_selected(tmp_path):
    path = str(tmp_path / "mode.db")
    init_db(path)
    job = create_job(path, "Implement after approval", mode="plan")
    assert get_job(path, job["id"])["goal_contract"] == {}
    update_job_mode(path, job["id"], "agent")
    contract = get_job(path, job["id"])["goal_contract"]
    assert contract["objective"] == "Implement after approval"
    assert contract["status"] == "active"


def test_plan_and_standalone_multiagent_jobs_do_not_use_goal_gate(app_client, monkeypatch, wait_for_status):
    _, client = app_client
    monkeypatch.setattr(loop, "completion", lambda **_kwargs: {
        "choices": [{"message": {"content": "mode response"}}]
    })
    monkeypatch.setattr(goals, "evaluate_goal", lambda **_kwargs: (_ for _ in ()).throw(
        AssertionError("non-agent mode invoked goal evaluator")
    ))
    for mode in ("plan", "multiagent"):
        created = client.post("/jobs", json={"prompt": f"{mode} request", "mode": mode})
        job_id = created.get_json()["job_id"]
        result = wait_for_status(client, job_id, {"completed", "failed"})
        assert result["status"] == "completed"
        assert result["goal"] == {}


# ---------------------------------------------------------------------------
# New tests for the optimised completion evaluator (plan-implementation)
# ---------------------------------------------------------------------------


def test_evaluator_receives_explicit_acceptance_criteria_from_task_context():
    """Explicit criteria in task_context['acceptance_criteria'] supersede generic default criteria."""
    contract = {
        "objective": "Deploy the service",
        "criteria": [{"id": "criterion_1", "description": "Satisfy the user's request", "status": "pending", "evidence": None}],
    }
    task_context = {
        "acceptance_criteria": ["Service is running on port 8080", "Health check returns 200"],
    }
    criteria = _resolve_explicit_criteria(contract, task_context)
    descriptions = [c["description"] for c in criteria]
    assert "Service is running on port 8080" in descriptions
    assert "Health check returns 200" in descriptions
    # The generic placeholder must NOT appear
    generic = [d for d in descriptions if "satisfy the user" in d.lower()]
    assert not generic, f"Generic placeholder leaked into criteria: {generic}"


def test_evaluator_receives_canonical_execution_records_and_no_transcript():
    """Tool data is canonicalized once; secondary sections contain references."""
    invoke_tool_call = {
        "id": "call_abc",
        "function": {
            "name": "invoke_tool",
            "arguments": json.dumps({
                "tool_name": "terminal_exec",
                "tool_input": {"command": "pytest tests/"},
            }),
        },
    }
    history = [
        {"role": "user", "content": "Run the tests"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [invoke_tool_call],
        },
        {
            "role": "tool",
            "tool_call_id": "call_abc",
            "content": "5 passed, 0 failed",
        },
    ]
    recorded_requests = []

    def fake_completion(**kwargs):
        recorded_requests.append(kwargs)
        return {"choices": [{"message": {"content": json.dumps({
            "criteria": [{"id": "criterion_1", "passed": True, "evidence": "5 passed, 0 failed"}],
            "pending_work": [], "blockers": [],
        })}}], "usage": {}}

    import sys
    from types import SimpleNamespace

    old_litellm = sys.modules.get("litellm")
    sys.modules["litellm"] = SimpleNamespace(completion=fake_completion)
    try:
        goals.evaluate_goal(
            model="test-model", provider="openai",
            contract={"objective": "Run tests", "criteria": [{"id": "criterion_1", "description": "Tests pass"}]},
            history=history,
            task_context=None,
        )
    finally:
        if old_litellm is None:
            del sys.modules["litellm"]
        else:
            sys.modules["litellm"] = old_litellm

    assert recorded_requests, "completion was never called"
    payload = json.loads(recorded_requests[0]["messages"][1]["content"])
    # Must NOT contain transcript
    assert "transcript" not in payload, "payload must not include transcript"
    # Must contain references to canonical execution records, not copied results.
    assert "relevant_tool_results" in payload
    tool_results = payload["execution_evidence"]
    assert len(tool_results) == 1
    assert payload["relevant_tool_results"] == [{"tool_call_id": "call_abc"}]
    # The invoke_tool wrapper is unwrapped to the actual tool name
    result_tools = [r["tool"] for r in tool_results]
    assert "terminal_exec" in result_tools, f"Expected terminal_exec, got: {result_tools}"
    # The command argument is surfaced
    terminal_result = next(r for r in tool_results if r["tool"] == "terminal_exec")
    assert "command" in terminal_result.get("arguments", {}), "command arg not surfaced"
    # The result is represented exactly once.
    assert terminal_result.get("result") == "5 passed, 0 failed"
    assert "output" not in terminal_result
    assert "result" not in payload["relevant_tool_results"][0]


def test_evaluator_receives_separate_issue_sections():
    """Task-context blockers stay current while historical tool errors are resolved."""
    contract = {
        "objective": "Deploy",
        "criteria": [],
        "pending_work": ["Restart the server"],
        "blockers": ["Missing environment variable DATABASE_URL"],
    }
    task_context = {
        "pending_work": ["Apply database migration"],
        "blockers": [],
    }
    tool_results = [
        {"tool": "terminal_exec", "args": {"command": "make deploy"}, "output": "Error: connection refused"},
        {"tool": "terminal_exec", "args": {"command": "make deploy"}, "output": "Deployment succeeded"},
    ]
    sections = _extract_issue_sections(contract, task_context, tool_results)
    assert any("Restart the server" in i["issue"] for i in sections["pending_work"])
    assert any("DATABASE_URL" in i["issue"] for i in sections["active_blockers"])
    assert any("Apply database migration" in i["issue"] for i in sections["pending_work"])
    assert sections["resolved_issues"][0]["supporting_evidence"]["tool"] == "terminal_exec"
    assert "Deployment succeeded" in sections["resolved_issues"][0]["supporting_evidence"]["result"]
    # An unrecovered error remains a current blocker.
    unrecovered = _extract_issue_sections(contract, task_context, tool_results[:1])
    assert not unrecovered["resolved_issues"]
    assert any("connection refused" in i["issue"] for i in unrecovered["active_blockers"])
    ambiguous = _extract_issue_sections(contract, task_context, [
        tool_results[0], {"tool": "terminal_exec", "output": "Command output collected"},
    ])
    assert not ambiguous["resolved_issues"]


@pytest.mark.parametrize("code", ["tool_timeout", "invalid_argument"])
def test_unrecovered_structured_tool_errors_are_active_blockers(code):
    sections = _extract_issue_sections({}, None, [{
        "tool": "browser", "output": json.dumps({"error": "tool failed", "error_code": code}),
    }])
    assert any(code in item["issue"] for item in sections["active_blockers"])


def test_structured_tool_error_moves_to_resolved_with_same_tool_recovery():
    sections = _extract_issue_sections({}, None, [
        {"tool": "browser", "output": json.dumps({"isError": True, "error_code": "tool_timeout"})},
        {"tool": "browser", "output": "Request succeeded"},
    ])
    assert not sections["active_blockers"]
    assert "tool_timeout" in sections["resolved_issues"][0]["issue"]
    evidence = sections["resolved_issues"][0]["supporting_evidence"]
    assert evidence["tool"] == "browser"
    assert evidence["result"] == "Request succeeded"


def test_git_successes_are_execution_evidence_and_not_issues():
    results = [
        {"tool": "git_manage", "args": {"action": "status"}, "output": json.dumps({"exit_code": 0, "staged": 1, "unstaged": 2, "untracked": 3})},
        {"tool": "git_manage", "args": {"action": "add"}, "output": json.dumps({"exit_code": 0, "message": "staged"})},
        {"tool": "git_manage", "args": {"action": "commit"}, "output": json.dumps({"exit_code": 0, "commit": "abc123"})},
    ]
    evidence = goals._extract_execution_evidence(results)
    sections = _extract_issue_sections({}, None, results)
    facts = goals._extract_git_facts(results)
    assert [item["tool"] for item in evidence] == ["git_manage"] * 3
    assert not sections["active_blockers"]
    assert not sections["resolved_issues"]
    assert {item["fact"] for item in facts} == {"commit_succeeded"}
    assert all("result" in item and "tool" in item for item in facts)


def test_failed_stage_then_successful_retry_is_resolved_issue():
    sections = _extract_issue_sections({}, None, [
        {"tool": "git_manage", "args": {"action": "add"}, "output": json.dumps({"isError": True, "error": "bad path"})},
        {"tool": "git_manage", "args": {"action": "add"}, "output": json.dumps({"exit_code": 0, "message": "staged"})},
    ])
    assert not sections["active_blockers"]
    assert len(sections["resolved_issues"]) == 1
    assert sections["resolved_issues"][0]["supporting_evidence"]["tool"] == "git_manage"


def test_failure_recovery_matches_tool_and_action_without_target_scope():
    results = [
        {"tool": "git_manage", "args": {"action": "add", "file_paths": ["a.py"]}, "output": json.dumps({"isError": True, "error": "stage failed"})},
        {"tool": "git_manage", "args": {"action": "add", "paths": ["b.py"]}, "output": json.dumps({"isError": True, "error": "stage failed"})},
        {"tool": "git_manage", "args": {"action": "add", "paths": ["b.py"]}, "output": json.dumps({"exit_code": 0})},
    ]
    sections = _extract_issue_sections({}, None, results)
    assert len(sections["resolved_issues"]) == 2
    assert "stage failed" in sections["resolved_issues"][0]["issue"]
    assert not sections["active_blockers"]


def test_call_status_drives_recovery_and_ignores_path_argument_shape():
    results = [
        {"tool": "git_manage", "args": {"action": "add", "file_paths": ["a.py"]},
         "output": "bad path", "call_status": "ERROR"},
        {"tool": "git_manage", "args": {"action": "status", "paths": ["a.py"]},
         "output": "unrelated successful status", "call_status": "SUCCESS"},
        {"tool": "git_manage", "args": {"action": "add", "paths": ["different.py"]},
         "output": "first successful retry", "call_status": "SUCCESS"},
        {"tool": "git_manage", "args": {"action": "add", "path": "a.py"},
         "output": "later successful retry", "call_status": "SUCCESS"},
    ]
    sections = _extract_issue_sections({}, None, results)
    assert len(sections["resolved_issues"]) == 1
    assert sections["resolved_issues"][0]["supporting_evidence"]["result"] == "first successful retry"


def test_explicit_error_status_resolves_after_later_success():
    sections = _extract_issue_sections({}, None, [
        {"tool": "browser", "args": {"action": "fetch", "url": "a"},
         "output": "looks fine", "call_status": "ERROR"},
        {"tool": "browser", "args": {"action": "search"},
         "output": "Search succeeded", "call_status": "SUCCESS"},
    ])
    assert len(sections["active_blockers"]) == 1
    assert not sections["resolved_issues"]


def test_relevant_tool_results_include_call_status_by_id():
    history = [
        {"role": "assistant", "tool_calls": [{"id": "err", "function": {
            "name": "invoke_tool", "arguments": json.dumps({"tool_name": "git_manage", "tool_input": {"action": "add", "file_paths": ["a"]}})}}]},
        {"role": "system", "system_type": "tool_usage", "events": [
            {"tool_call_id": "err", "name": "invoke_tool", "arguments": {}, "status": "ERROR"}]},
        {"role": "tool", "tool_call_id": "err", "content": "permission denied"},
        {"role": "assistant", "tool_calls": [{"id": "ok", "function": {
            "name": "invoke_tool", "arguments": json.dumps({"tool_name": "git_manage", "tool_input": {"action": "add", "paths": ["b"]}})}}]},
        {"role": "system", "system_type": "tool_usage", "events": [
            {"tool_call_id": "ok", "name": "invoke_tool", "arguments": {}, "status": "SUCCESS"}]},
        {"role": "tool", "tool_call_id": "ok", "content": "staged"},
    ]
    extracted = goals._extract_relevant_tool_results(history)
    assert [item["call_status"] for item in extracted] == ["ERROR", "SUCCESS"]
    sections = _extract_issue_sections({}, None, extracted)
    assert sections["resolved_issues"][0]["supporting_evidence"]["result"] == "staged"


def test_extracted_error_event_with_different_action_remains_active():
    history = [
        {"role": "assistant", "tool_calls": [{"id": "err-fetch", "function": {
            "name": "invoke_tool", "arguments": json.dumps({"tool_name": "browser", "arguments": {"action": "fetch"}})}}]},
        {"role": "tool", "tool_call_id": "err-fetch", "content": "transient failure"},
        {"role": "system", "system_type": "tool_usage", "events": [
            {"tool_call_id": "err-fetch", "name": "invoke_tool", "status": "ERROR"}]},
        {"role": "assistant", "tool_calls": [{"id": "ok-search", "function": {
            "name": "invoke_tool", "arguments": json.dumps({"tool_name": "browser", "arguments": {"action": "search"}})}}]},
        {"role": "tool", "tool_call_id": "ok-search", "content": "Search succeeded"},
        {"role": "system", "system_type": "tool_usage", "events": [
            {"tool_call_id": "ok-search", "name": "invoke_tool", "status": "SUCCESS"}]},
    ]
    extracted = goals._extract_relevant_tool_results(history)
    sections = _extract_issue_sections({}, None, extracted)
    assert len(sections["active_blockers"]) == 1
    assert not sections["resolved_issues"]


def test_empty_persisted_event_arguments_fall_back_to_assistant_arguments():
    history = [
        {"role": "assistant", "tool_calls": [{"id": "failed", "function": {
            "name": "invoke_tool", "arguments": json.dumps({
                "tool_name": "git_manage", "tool_input": {"action": "add", "file_paths": ["a.py"]}
            })}}]},
        {"role": "system", "system_type": "tool_usage", "events": [
            {"tool_call_id": "failed", "name": "invoke_tool", "arguments": {}, "status": "ERROR"}]},
        {"role": "tool", "tool_call_id": "failed", "content": "stage failed"},
        {"role": "assistant", "tool_calls": [{"id": "recovered", "function": {
            "name": "invoke_tool", "arguments": json.dumps({
                "tool_name": "git_manage", "tool_input": {"action": "add", "paths": ["b.py"]}
            })}}]},
        {"role": "system", "system_type": "tool_usage", "events": [
            {"tool_call_id": "recovered", "name": "invoke_tool", "arguments": {"action": "add"}, "status": "SUCCESS"}]},
        {"role": "tool", "tool_call_id": "recovered", "content": "staged"},
    ]
    extracted = goals._extract_relevant_tool_results(history)
    assert extracted[0]["args"]["file_paths"] == ["a.py"]
    assert extracted[1]["args"]["paths"] == ["b.py"]
    assert not _extract_issue_sections({}, None, extracted)["active_blockers"]


def test_unknown_tool_category_recovers_only_after_discovery_and_runtime_success():
    sections = _extract_issue_sections({}, None, [
        {"tool": "git_management", "output": json.dumps({"error_code": "unknown_tool"})},
        {"tool": "get_capabilities", "call_status": "SUCCESS", "output": json.dumps({
            "content": [{"type": "text", "text": json.dumps({"categories": {
                "git_management": {"always_enabled": {}, "runtime": {"git_manage": {}}}
            }})}]
        })},
        {"tool": "git_manage", "call_status": "SUCCESS", "output": json.dumps({"exit_code": 0})},
    ])
    assert not sections["active_blockers"]
    assert len(sections["resolved_issues"]) == 1


@pytest.mark.parametrize("results", [
    [{"tool": "git_management", "output": json.dumps({"error_code": "unknown_tool"})}],
    [
        {"tool": "git_management", "output": json.dumps({"error_code": "unknown_tool"})},
        {"tool": "get_capabilities", "call_status": "SUCCESS", "output": json.dumps({"tools": {"web": {"runtime": {"browser": {}}}}})},
        {"tool": "git_manage", "call_status": "SUCCESS", "output": json.dumps({"exit_code": 0})},
    ],
    [
        {"tool": "git_management", "output": json.dumps({"error_code": "unknown_tool"})},
        {"tool": "get_capabilities", "call_status": "SUCCESS", "output": json.dumps({"tools": {"git_management": {"runtime": {"git_manage": {}}}}})},
        {"tool": "git_manage", "call_status": "ERROR", "output": json.dumps({"error_code": "tool_timeout"})},
    ],
])
def test_unknown_tool_category_negative_recovery_cases_remain_active(results):
    sections = _extract_issue_sections({}, None, results)
    assert any("git_management" in item["issue"] for item in sections["active_blockers"])
    assert not sections["resolved_issues"]


def test_evaluator_payload_moves_recovered_error_to_resolved_issues(monkeypatch):
    captured = []
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=lambda **kwargs: (
        captured.append(kwargs) or {"choices": [{"message": {"content": json.dumps({
            "criteria": [{"id": "c", "passed": False, "evidence": ""}],
            "pending_work": [], "blockers": [],
        })}}], "usage": {}})))
    history = [
        {"role": "assistant", "tool_calls": [{"id": "bad", "function": {"name": "invoke_tool", "arguments": json.dumps({"tool_name": "git_manage", "tool_input": {"action": "add", "file_paths": ["a"]}})}}]},
        {"role": "tool", "tool_call_id": "bad", "content": json.dumps({"error_code": "tool_timeout"})},
        {"role": "assistant", "tool_calls": [{"id": "good", "function": {"name": "invoke_tool", "arguments": json.dumps({"tool_name": "git_manage", "tool_input": {"action": "add", "paths": ["b"]}})}}]},
        {"role": "tool", "tool_call_id": "good", "content": json.dumps({"exit_code": 0})},
    ]
    goals.evaluate_goal(model="test", provider="openai", contract={"objective": "stage", "criteria": [{"id": "c", "description": "Stage files"}]}, history=history)
    payload = json.loads(captured[0]["messages"][1]["content"])
    assert not payload["active_blockers"]
    assert "tool_timeout" in payload["resolved_issues"][0]["issue"]
    assert payload["relevant_tool_results"] == [
        {"tool_call_id": "bad"}, {"tool_call_id": "good"}
    ]
    assert payload["resolved_issues"][0]["supporting_evidence"] == {
        "failed_call": {"tool_call_id": "bad"},
        "recovery_call": {"tool_call_id": "good"},
    }


def test_commit_criterion_matching_uses_canonical_positive_phrases():
    assert goals._matches_commit_all_criterion("Stage and commit your work")
    assert goals._matches_commit_all_criterion("Commit all local changes")
    assert not goals._matches_commit_all_criterion("Do not commit all local changes")
    assert not goals._matches_commit_all_criterion("Commit my changes")


def test_successful_commit_and_clean_counts_pass_without_model_request(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=lambda **_kwargs: pytest.fail("model called")))
    history = []
    for call_id, action, output in [
        ("commit", "commit", {"exit_code": 0, "commit": "abc123"}),
        ("status", "status", {"exit_code": 0, "staged": 0, "unstaged": 0, "untracked": 0}),
    ]:
        history.extend([
            {"role": "assistant", "tool_calls": [{"id": call_id, "function": {
                "name": "invoke_tool", "arguments": json.dumps({"tool_name": "git_manage", "tool_input": {"action": action}})}}]},
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps(output)},
        ])
    result = goals.evaluate_goal(model="test", provider="openai",
        contract={"objective": "Commit all local changes", "criteria":[{"id":"commit_all", "description":"Commit all local changes"}]},
        history=history)
    assert result["complete"] is True
    assert result["criteria"][0]["status"] == "passed"
    assert "abc123" in result["criteria"][0]["evidence"]


def test_semantic_criterion_and_pending_work_still_use_model_and_keep_goal_open(monkeypatch):
    captured = []
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=lambda **kwargs: (
        captured.append(kwargs) or {"choices": [{"message": {"content": json.dumps({
            "criteria": [{"id": "c", "passed": False, "evidence": ""}],
            "pending_work": ["Run the requested checks"], "blockers": [],
        })}}], "usage": {}})))
    history = []
    for call_id, action, output in [
        ("commit", "commit", {"exit_code": 0, "commit": "abc123"}),
        ("status", "status", {"exit_code": 0, "staged": 0, "unstaged": 0, "untracked": 0}),
    ]:
        history.extend([
            {"role": "assistant", "tool_calls": [{"id": call_id, "function": {
                "name": "invoke_tool", "arguments": json.dumps({"tool_name": "git_manage", "tool_input": {"action": action}})}}]},
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps(output)},
        ])
    result = goals.evaluate_goal(model="test", provider="openai",
        contract={"objective": "Commit all local changes and verify the behavior",
                  "criteria": [{"id": "c", "description": "Verify the behavior works correctly"}],
                  "pending_work": ["Run the requested checks"]}, history=history)
    assert captured
    assert result["complete"] is False
    assert result["criteria"][0]["status"] == "pending"
    assert "Run the requested checks" in result["pending_work"]


def test_successful_file_edit_stales_prior_clean_git_counts(monkeypatch):
    captured = []
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=lambda **kwargs: (
        captured.append(kwargs) or {"choices": [{"message": {"content": json.dumps({
            "criteria": [{"id": "c", "passed": False, "evidence": ""}],
            "pending_work": [], "blockers": [],
        })}}], "usage": {}})))
    history = []
    calls = [
        ("commit", "git_manage", {"action": "commit"}, {"exit_code": 0, "commit": "abc123"}),
        ("status", "git_manage", {"action": "status"}, {"exit_code": 0, "staged": 0, "unstaged": 0, "untracked": 0}),
        ("edit", "write_file", {"path": "new.py"}, {"success": True}),
    ]
    for call_id, tool, args, output in calls:
        history.extend([
            {"role": "assistant", "tool_calls": [{"id": call_id, "function": {
                "name": "invoke_tool", "arguments": json.dumps({"tool_name": tool, "tool_input": args})}}]},
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps(output)},
        ])
    result = goals.evaluate_goal(model="test", provider="openai",
        contract={"objective": "Commit all local changes", "criteria": [{"id": "c", "description": "Commit all local changes"}]},
        history=history)
    assert captured
    assert result["criteria"][0]["status"] == "pending"
    payload = json.loads(captured[0]["messages"][1]["content"])
    assert not any(item["fact"] == "staged_count" for item in payload["structured_git_facts"])
    stale_status = next(item for item in payload["execution_evidence"] if item["tool"] == "git_manage" and "staged" in item["result"])
    assert stale_status["stale_git_facts"] == ["staged_count", "unstaged_count", "untracked_count"]


@pytest.mark.parametrize("outputs", [
    [{"exit_code": 0, "commit": "abc123"}],
    [{"exit_code": 0, "staged": 0, "unstaged": 0, "untracked": 0}],
])
def test_missing_commit_or_clean_counts_does_not_pass_deterministically(monkeypatch, outputs):
    captured = []
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=lambda **kwargs: (
        captured.append(kwargs) or {"choices": [{"message": {"content": json.dumps({
            "criteria": [{"id": "c", "passed": False, "evidence": ""}],
            "pending_work": [], "blockers": [],
        })}}], "usage": {}})))
    history = []
    for index, output in enumerate(outputs):
        action = "commit" if "commit" in output else "status"
        cid = str(index)
        history.extend([
            {"role": "assistant", "tool_calls": [{"id": cid, "function": {"name": "invoke_tool", "arguments": json.dumps({"tool_name": "git_manage", "tool_input": {"action": action}})}}]},
            {"role": "tool", "tool_call_id": cid, "content": json.dumps(output)},
        ])
    result = goals.evaluate_goal(model="test", provider="openai",
        contract={"objective": "Commit all local changes", "criteria":[{"id":"c", "description":"Commit all local changes"}]}, history=history)
    assert captured
    assert result["criteria"][0]["status"] == "pending"


def test_nested_mcp_error_flag_is_active_blocker():
    sections = _extract_issue_sections({}, None, [{
        "tool": "git_manage",
        "output": json.dumps({"isError": True, "content": [{"type": "text", "text": "invalid request"}]}),
    }])
    assert any("MCP tool error" in item["issue"] for item in sections["active_blockers"])


def test_evaluator_objective_uses_latest_user_message_in_scoped_history(monkeypatch):
    captured = []
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=lambda **kwargs: (
        captured.append(kwargs) or {"choices": [{"message": {"content": json.dumps({
            "criteria": [{"id": "c", "passed": True, "evidence": "done"}],
            "pending_work": [], "blockers": [],
        })}}], "usage": {}})))
    full_history = [
        {"role":"user", "content":"old request"},
        {"role":"assistant", "tool_calls":[{"id":"old", "function":{"name":"browser", "arguments":"{}"}}]},
        {"role":"tool", "tool_call_id":"old", "content":json.dumps({"error_code":"tool_timeout"})},
        {"role":"user", "content":"latest active request"},
    ]
    active_task_history = full_history[3:]  # worker's active_task.history_start_index slice
    goals.evaluate_goal(model="test", provider="openai",
        contract={"objective": "Contract objective", "criteria":[{"id":"c", "description":"Done"}]},
        history=active_task_history)
    payload = json.loads(captured[0]["messages"][1]["content"])
    assert payload["objective"] == "latest active request"
    assert not payload["active_blockers"]
    assert all(result["tool"] != "browser" for result in payload["relevant_tool_results"])


def test_evaluator_objective_falls_back_to_contract_when_history_has_no_user(monkeypatch):
    captured = []
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=lambda **kwargs: (
        captured.append(kwargs) or {"choices": [{"message": {"content": json.dumps({
            "criteria": [], "pending_work": [], "blockers": [],
        })}}], "usage": {}})))
    goals.evaluate_goal(model="test", provider="openai", contract={"objective":"Contract objective", "criteria":[]}, history=[])
    assert json.loads(captured[0]["messages"][1]["content"])["objective"] == "Contract objective"


def test_evaluator_system_prompt_omits_transcript_evidence_requirement(monkeypatch):
    """System prompt relies on task context and tool results; must not mention 'transcript'."""
    captured = []

    def fake_completion(**kwargs):
        captured.append(kwargs)
        return {"choices": [{"message": {"content": json.dumps({
            "criteria": [{"id": "criterion_1", "passed": True, "evidence": "verified"}],
            "pending_work": [], "blockers": [],
        })}}], "usage": {}}

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=fake_completion))
    goals.evaluate_goal(
        model="test-model", provider="openai",
        contract={"objective": "Do work", "criteria": [{"id": "criterion_1", "description": "Task done"}]},
        history=[],
        task_context={"verification": [{"passed": True, "evidence": "checked"}]},
    )
    assert captured, "completion was never called"
    system_prompt = captured[0]["messages"][0]["content"]
    assert "transcript" not in system_prompt.lower(), (
        f"System prompt must not reference 'transcript', got: {system_prompt!r}"
    )
    # Must reference canonical task context and tool results
    assert "task context" in system_prompt.lower() or "tool results" in system_prompt.lower()


def test_evaluator_request_has_four_sections_and_preserves_evidence_sources(monkeypatch):
    captured = []

    def fake_completion(**kwargs):
        captured.append(kwargs)
        return {"choices": [{"message": {"content": json.dumps({
            "criteria": [], "pending_work": [], "blockers": [],
        })}}], "usage": {}}

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=fake_completion))
    goals.evaluate_goal(
        model="test-model", provider="openai",
        contract={"objective": "Commit", "criteria": [], "blockers": ["Check CI"],
                  "pending_work": ["Push the commit"]},
        history=[
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {
                "name": "git_commit", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "Commit created"},
        ],
        task_context={"verification": ["commit created"], "verification_gaps": ["CI not checked"]},
    )
    payload = json.loads(captured[0]["messages"][1]["content"])
    for section in ("resolved_issues", "active_blockers", "pending_work", "verification_evidence"):
        assert section in payload
    assert "unresolved_issues" not in payload
    assert any(item["issue"] == "Check CI" for item in payload["active_blockers"])
    assert any(item["issue"] == "Push the commit" for item in payload["pending_work"])
    assert payload["verification_evidence"][0]["claim"] == "commit created"
    assert payload["verification_evidence"][0]["source"] == "task_context.verification"
    assert payload["verification_evidence"][0]["supporting_tool_provenance"] == [{"tool_call_id": "c1"}]
    assert payload["verification_gaps"] == [{"gap": "CI not checked", "source": "task_context"}]
    tool = next(item for item in payload["execution_evidence"] if item["tool"] == "git_commit")
    assert tool["result"] == "Commit created"
    assert "git status" not in tool["result"].lower()
    assert payload["relevant_tool_results"] == [{"tool_call_id": "c1"}]
    system_prompt = captured[0]["messages"][0]["content"].lower()
    assert "resolve its tool_call_id against execution_evidence" in system_prompt
    assert "never represent a commit operation as a git status check" in system_prompt


def test_category_lookup_rejections_excluded_from_active_blockers():
    tool_results = [
        {
            "tool": "git_management",
            "output": json.dumps({
                "error": "'git_management' is a capability category, not a runtime tool; inspect get_capabilities output for the actual tool name",
                "error_code": "capability_category_not_a_tool",
            }),
        },
    ]
    task_context = {
        "blockers": [
            "mcp_handy_coder_invoke_tool: 'git_management' is a capability category, not a runtime tool; inspect get_capabilities output for the actual tool name",
        ],
    }
    sections = _extract_issue_sections({}, task_context, tool_results)
    assert not sections["active_blockers"]

