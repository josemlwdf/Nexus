from agent_backend.app.agent.goals import (
    apply_evaluation,
    _resolve_explicit_criteria,
    _extract_relevant_tool_results,
    _extract_unresolved_issues,
    _clean_task_context,
)
from agent_backend.app.database import create_job, get_job, init_db, update_job_mode, update_task_context
import agent_backend.app.agent.goals as goals
import agent_backend.app.agent.loop as loop
import json
import sys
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
    assert second["task_context"]["project_facts"] == ["Uses SQLite"]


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


def test_evaluator_receives_unresolved_issues():
    """Blockers and pending work from task_context and failed tools appear in unresolved_issues."""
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
    ]
    issues = _extract_unresolved_issues(contract, task_context, tool_results)
    assert any("Restart the server" in i for i in issues)
    assert any("DATABASE_URL" in i for i in issues)
    assert any("Apply database migration" in i for i in issues)
    assert any("terminal_exec" in i and "error" in i.lower() for i in issues)
    # No duplicates
    assert len(issues) == len(set(i.casefold() for i in issues))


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
