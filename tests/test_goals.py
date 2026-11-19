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
            "output": f"child pass {len(loop_calls)}", "error": None}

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
                             provider="openai", llm_providers=[{"provider": "openai", "model": "test-model"} ],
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


def test_evaluator_receives_relevant_tool_results_and_no_transcript():
    """Payload contains relevant_tool_results, not a transcript; invoke_tool is unwrapped."""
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
    # Must contain relevant_tool_results
    assert "relevant_tool_results" in payload
    tool_results = payload["relevant_tool_results"]
    assert len(tool_results) >= 1
    # The invoke_tool wrapper is unwrapped to the actual tool name
    result_tools = [r["tool"] for r in tool_results]
    assert "terminal_exec" in result_tools, f"Expected terminal_exec, got: {result_tools}"
    # The command argument is surfaced
    terminal_result = next(r for r in tool_results if r["tool"] == "terminal_exec")
    assert "command" in terminal_result.get("args", {}), "command arg not surfaced"
    # Output is included
    assert terminal_result.get("output") == "5 passed, 0 failed"


def test_evaluator_receives_separate_issue_sections():
    """Current blockers/work stay distinct; historical errors need a demonstrated recovery."""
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
    # An error without later recovery evidence is not promoted to a current blocker.
    unrecovered = _extract_issue_sections(contract, task_context, tool_results[:1])
    assert not unrecovered["resolved_issues"]
    assert not any("connection refused" in i["issue"] for i in unrecovered["active_blockers"])
    ambiguous = _extract_issue_sections(contract, task_context, [
        tool_results[0], {"tool": "terminal_exec", "output": "Command output collected"},
    ])
    assert not ambiguous["resolved_issues"]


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
        task_context={"verification": ["commit created"]},
    )
    payload = json.loads(captured[0]["messages"][1]["content"])
    for section in ("resolved_issues", "active_blockers", "pending_work", "verification_evidence"):
        assert section in payload
    assert "unresolved_issues" not in payload
    assert any(item["issue"] == "Check CI" for item in payload["active_blockers"])
    assert any(item["issue"] == "Push the commit" for item in payload["pending_work"])
    assert payload["verification_evidence"] == [{"claim": "commit created", "source": "task_context.verification"}]
    tool = next(item for item in payload["relevant_tool_results"] if item["tool"] == "git_commit")
    assert tool["output"] == "Commit created"
    assert "git status" not in tool["output"].lower()
    system_prompt = captured[0]["messages"][0]["content"].lower()
    assert "originating tool and result" in system_prompt
    assert "never represent a commit operation as a git status check" in system_prompt
