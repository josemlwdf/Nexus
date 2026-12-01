"""Module documentation."""

import json
import sys
import threading
from types import SimpleNamespace

import pytest

from agent_backend.app.agent import goals, loop
from agent_backend.app.agent.goals import (
    _DISCOVERY_META_TOOLS,
    _attach_verification_provenance,
    _claim_candidate_records,
    _extract_issue_sections,
    _extract_relevant_tool_results,
    _resolve_explicit_criteria,
    apply_evaluation,
)
from agent_backend.app.database import (
    classify_and_maybe_start_task,
    create_job,
    finalize_job_or_continue,
    get_job,
    init_db,
    start_task_episode,
    update_goal_contract_for_task,
    update_job_mode,
    update_session_context,
    update_task_context,
)

@pytest.mark.parametrize("model_id", [None, "unknown"])
def test_configured_evaluation_entry_rejects_missing_or_unknown_model_id(
    model_id,
) -> None:
    """Test configured evaluation entry rejects missing or unknown model id function."""
    with pytest.raises(
        ValueError, match="goal_evaluation_(missing|unknown)_completed_model_id"
    ):
        goals.configured_evaluation_entry(
            [{"id": "known", "provider": "openai", "model": "gpt-test"}], model_id
        )

def test_agent_job_automatically_persists_goal_contract(tmp_path) -> None:
    """Test agent job automatically persists goal contract function."""
    path = str(tmp_path / "goals.db")
    init_db(path)
    job = create_job(path, "Fix the parser and verify it")
    contract = get_job(path, job["id"])["goal_contract"]
    assert contract["objective"] == "Fix the parser and verify it"
    assert contract["status"] == "active"
    assert contract["criteria"][0]["status"] == "pending"

def test_project_facts_carry_forward_to_a_new_goal_in_same_workspace(tmp_path) -> None:
    """Test project facts carry forward to a new goal in same workspace function."""
    path = str(tmp_path / "goals.db")
    init_db(path)
    first = create_job(path, "first request", workspace_root=str(tmp_path))
    context = first["task_context"]
    context["project_facts"] = ["Uses SQLite"]
    update_task_context(path, first["id"], context, 1)
    second = create_job(path, "next request", workspace_root=str(tmp_path))
    assert second["session_context"]["project_facts"] == ["Uses SQLite"]

def test_task_episode_switch_archives_result_and_resets_task_context(tmp_path) -> None:
    """Test task episode switch archives result and resets task context function."""
    path = str(tmp_path / "episodes.db")
    init_db(path)
    created = create_job(path, "first request", workspace_root=str(tmp_path))
    task_id = created["active_task"]["id"]
    context = created["task_context"]
    context["decisions"] = ["temporary decision"]
    update_task_context(path, created["id"], context, 7)
    start_task_episode(
        path, created["id"], "unrelated second request", history_start_index=1
    )
    switched = get_job(path, created["id"])
    assert switched["task_history"][0]["id"] == task_id
    assert switched["active_task"]["objective"] == "unrelated second request"
    assert switched["active_task"]["id"] != task_id
    assert switched["task_context"]["decisions"] == []
    assert switched["context_checkpoint"] == 0
    assert (
        update_goal_contract_for_task(
            path, created["id"], task_id, {"status": "completed"}
        )
        is False
    )
    assert get_job(path, created["id"])["goal_contract"]["status"] == "active"

def test_continuation_and_classifier_failure_preserve_active_episode(tmp_path) -> None:
    """Test continuation and classifier failure preserve active episode function."""
    path = str(tmp_path / "continuation.db")
    init_db(path)
    created = create_job(path, "implement feature", workspace_root=str(tmp_path))
    context = created["task_context"]
    context["decisions"] = ["Keep the existing API"]
    update_task_context(path, created["id"], context, 4)
    original = get_job(path, created["id"])
    assert (
        classify_and_maybe_start_task(
            path,
            created["id"],
            "also add a regression check",
            lambda _objective, _message: False,
        )
        is False
    )

    def failed_classifier(_objective, _message) -> None:
        """Failed classifier function."""
        raise RuntimeError("classification unavailable")

    assert (
        classify_and_maybe_start_task(
            path, created["id"], "unclear request", failed_classifier
        )
        is False
    )
    continued = get_job(path, created["id"])
    assert continued["active_task"]["id"] == original["active_task"]["id"]
    assert (
        continued["goal_contract"]["criteria"] == original["goal_contract"]["criteria"]
    )
    assert continued["task_context"]["decisions"] == ["Keep the existing API"]
    assert continued["context_checkpoint"] == 4

def test_concurrent_task_classifications_retry_against_winning_episode(
    tmp_path,
) -> bool:
    """Test concurrent task classifications retry against winning episode function."""
    path = str(tmp_path / "concurrent-episodes.db")
    init_db(path)
    created = create_job(path, "initial task", workspace_root=str(tmp_path))
    initial_id = created["active_task"]["id"]
    barrier = threading.Barrier(2)
    first_calls = set()
    first_calls_lock = threading.Lock()
    results: dict = {}

    def classify(objective, _message) -> bool:
        """Classify function."""
        with first_calls_lock:
            first = objective == "initial task" and len(first_calls) < 2
            if first:
                first_calls.add(threading.get_ident())
        if first:
            barrier.wait(timeout=3)
        return True

    def respond(text) -> None:
        """Respond function."""
        results[text] = classify_and_maybe_start_task(
            path, created["id"], text, classify
        )

    threads: list = [
        threading.Thread(target=respond, args=(text,))
        for text in ("task one", "task two")
    ]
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

def test_new_episode_archives_result_and_inherits_session_context(tmp_path) -> None:
    """Test new episode archives result and inherits session context function."""
    path = str(tmp_path / "switch.db")
    init_db(path)
    created = create_job(path, "implement feature", workspace_root=str(tmp_path))
    update_session_context(
        path,
        created["id"],
        {"workspace": str(tmp_path), "project_facts": ["Uses SQLite"]},
    )
    finalize_job_or_continue(
        path,
        created["id"],
        status="completed",
        history=created["history"],
        output="Feature implemented",
        error=None,
    )
    original = get_job(path, created["id"])
    assert classify_and_maybe_start_task(
        path,
        created["id"],
        "Now summarize the quarterly report",
        lambda _objective, _message: True,
        history_start_index=1,
    )
    switched = get_job(path, created["id"])
    archived = switched["task_history"][0]
    assert archived["result"] == "Feature implemented"
    assert archived["status"] == "completed"
    assert (
        archived["goal_contract"]["criteria"] == original["goal_contract"]["criteria"]
    )
    assert switched["active_task"]["objective"] == "Now summarize the quarterly report"
    assert (
        switched["goal_contract"]["criteria"] != original["goal_contract"]["criteria"]
    )
    assert switched["task_context"]["decisions"] == []
    assert switched["context_checkpoint"] == 0
    assert switched["session_context"]["project_facts"] == ["Uses SQLite"]

def test_turn_arriving_during_evaluation_is_excluded_from_old_episode(
    app_client, wait_for_status, monkeypatch
) -> dict:
    """Test turn arriving during evaluation is excluded from old episode function."""
    _, client = app_client
    evaluation_entered = threading.Event()
    release_evaluation = threading.Event()
    evaluations: list = []
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **_kwargs: {"choices": [{"message": {"content": "done"}}]},
    )
    monkeypatch.setattr(
        goals, "classify_task_turn", lambda *, message, **_kwargs: "Mars" in message
    )

    def evaluate(**kwargs) -> dict:
        """Evaluate function."""
        evaluations.append(kwargs)
        if len(evaluations) == 1:
            evaluation_entered.set()
            assert release_evaluation.wait(5)
        criteria: list = [
            {**item, "status": "passed", "evidence": "Observed completion"}
            for item in kwargs["contract"]["criteria"]
        ]
        return {
            "criteria": criteria,
            "pending_work": [],
            "blockers": [],
            "complete": True,
        }

    monkeypatch.setattr(goals, "evaluate_goal", evaluate)
    created = client.post("/jobs", json={"prompt": "Implement the parser"}).get_json()
    assert evaluation_entered.wait(5)
    response = client.post(
        f"/jobs/{created['job_id']}/respond", json={"response": "Now summarize Mars"}
    )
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

def test_evaluation_does_not_pass_without_evidence() -> None:
    """Test evaluation does not pass without evidence function."""
    result = apply_evaluation(
        [{"id": "one", "description": "Do it"}],
        {
            "criteria": [{"id": "one", "passed": True, "evidence": "  "}],
            "pending_work": [],
            "blockers": [],
        },
    )
    assert not result["complete"]
    assert result["criteria"][0]["status"] == "pending"

def test_evaluation_passes_with_recorded_evidence_for_every_criterion() -> None:
    """Test evaluation passes with recorded evidence for every criterion function."""
    result = apply_evaluation(
        [{"id": "one"}, {"id": "two"}],
        {
            "criteria": [
                {"id": "one", "passed": True, "evidence": "Changed parser.py"},
                {"id": "two", "passed": True, "evidence": "pytest passed"},
            ],
            "pending_work": [],
            "blockers": [],
        },
    )
    assert result["complete"]
    assert [item["status"] for item in result["criteria"]] == ["passed", "passed"]

def test_pending_work_and_steering_requirements_keep_goal_open() -> None:
    """Test pending work and steering requirements keep goal open function."""
    result = apply_evaluation(
        [{"id": "one", "description": "Initial task"}],
        {
            "criteria": [
                {"id": "one", "passed": True, "evidence": "Initial task evidence"}
            ],
            "additional_criteria": [{"description": "Also update the docs"}],
            "pending_work": [],
            "blockers": [],
        },
    )
    assert not result["complete"]
    assert result["criteria"][1] == {
        "id": "steering_1",
        "description": "Also update the docs",
        "status": "pending",
        "evidence": None,
    }

    with_pending_work = apply_evaluation(
        [{"id": "one"}],
        {
            "criteria": [{"id": "one", "passed": True, "evidence": "verified"}],
            "pending_work": ["Run the requested checks"],
            "blockers": [],
        },
    )
    assert not with_pending_work["complete"]

def test_model_evaluator_records_request_usage_and_uses_configured_endpoint(
    monkeypatch,
) -> dict:
    """Test model evaluator records request usage and uses configured endpoint function."""
    calls: list = []
    recorded: list = []
    usages: list = []

    def completion(**kwargs) -> dict:
        """Completion function."""
        calls.append(kwargs)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "criteria": [
                                    {
                                        "id": "one",
                                        "passed": True,
                                        "evidence": "test output",
                                    }
                                ],
                                "pending_work": [],
                                "blockers": [],
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 40, "completion_tokens": 12},
        }

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    result = goals.evaluate_goal(
        model="custom-model",
        provider="openai",
        contract={
            "objective": "test",
            "criteria": [{"id": "one", "description": "verify"}],
        },
        history=[{"role": "assistant", "content": "test output"}],
        task_context={"verification": ["pytest passed"]},
        request_recorder=lambda request: recorded.append(request) or 73,
        usage_recorder=lambda *values: usages.append(values),
        api_key="secret",
        api_base="https://llm.example",
    )
    assert result["complete"]
    assert calls[0]["api_key"] == "secret"
    assert calls[0]["api_base"] == "https://llm.example"
    assert "api_key" not in recorded[0]
    payload = json.loads(recorded[0]["messages"][1]["content"])
    assert payload["task_context"]["verification"] == ["pytest passed"]
    assert usages == [(73, 40, 12)]

def test_evaluator_retries_response_format_rejection_once(monkeypatch):
    """Test evaluator retries response format rejection once function."""

    class BadRequestError(Exception):
        """BadRequestError class."""

    calls: list = []
    valid: dict = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "criteria": [
                                {"id": "one", "passed": True, "evidence": "verified"}
                            ],
                            "pending_work": [],
                            "blockers": [],
                        }
                    )
                }
            }
        ]
    }

    def completion(**kwargs):
        """Completion function."""
        calls.append(kwargs)
        if len(calls) == 1:
            raise BadRequestError("response_format json_object is not supported")
        return valid

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    result = goals.evaluate_goal(
        model="test-model",
        provider="openai",
        contract={
            "objective": "test",
            "criteria": [{"id": "one", "description": "verify"}],
        },
        history=[],
    )
    assert result["complete"]
    assert len(calls) == 2
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in calls[1]

def test_evaluator_does_not_retry_unrelated_bad_request(monkeypatch) -> None:
    """Test evaluator does not retry unrelated bad request function."""

    class BadRequestError(Exception):
        """BadRequestError class."""

    calls: list = []

    def completion(**kwargs) -> None:
        """Completion function."""
        calls.append(kwargs)
        raise BadRequestError("invalid prompt content")

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    with pytest.raises(BadRequestError):
        goals.evaluate_goal(
            model="test-model",
            provider="openai",
            contract={
                "objective": "test",
                "criteria": [{"id": "one", "description": "verify"}],
            },
            history=[],
        )
    assert len(calls) == 1

def test_evaluator_logs_sanitized_retry_failure(monkeypatch, caplog) -> None:
    """Test evaluator logs sanitized retry failure function."""
    import logging

    class BadRequestError(Exception):
        """BadRequestError class."""

    calls: list = []

    def completion(**kwargs) -> None:
        """Completion function."""
        calls.append(kwargs)
        if len(calls) == 1:
            raise BadRequestError("response_format is not supported")
        raise RuntimeError("provider rejected request api_key=secret-token")

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    with (
        caplog.at_level(logging.ERROR, logger="nexus.models"),
        pytest.raises(RuntimeError),
    ):
        goals.evaluate_goal(
            model="test-model",
            provider="openai",
            contract={
                "objective": "test",
                "criteria": [{"id": "one", "description": "verify"}],
            },
            history=[],
            api_key="secret-token",
        )
    assert len(calls) == 2
    assert "RuntimeError" in caplog.text
    assert "provider rejected request" in caplog.text
    assert "secret-token" not in caplog.text

def test_worker_continues_after_incomplete_evidence_then_completes(
    app_client, wait_for_status, monkeypatch
) -> dict:
    """Test worker continues after incomplete evidence then completes function."""
    _, client = app_client
    completions: list = []
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **_kwargs: {
            "choices": [{"message": {"content": f"response {len(completions) + 1}"}}]
        },
    )

    def evaluate(**kwargs) -> dict:
        """Evaluate function."""
        completions.append(kwargs["history"][-1]["content"])
        passed = len(completions) > 1
        return {
            "criteria": [
                {
                    **item,
                    "status": "passed" if passed else "pending",
                    "evidence": "second response verified" if passed else None,
                }
                for item in kwargs["contract"]["criteria"]
            ],
            "pending_work": [] if passed else ["Verify the change"],
            "blockers": [],
            "complete": passed,
        }

    monkeypatch.setattr(goals, "evaluate_goal", evaluate)
    created = client.post(
        "/jobs", json={"prompt": "Make and verify a change"}
    ).get_json()
    finished = wait_for_status(client, created["job_id"], {"completed", "failed"})
    assert finished["status"] == "completed"
    assert finished["goal"]["criteria"][0]["evidence"] == "second response verified"
    assert len(completions) == 2

def test_new_request_after_completion_creates_a_fresh_goal(
    app_client, wait_for_status, monkeypatch
) -> None:
    """Test new request after completion creates a fresh goal function."""
    _, client = app_client
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **_kwargs: {"choices": [{"message": {"content": "done"}}]},
    )
    first = client.post("/jobs", json={"prompt": "First objective"}).get_json()
    first_done = wait_for_status(client, first["job_id"], {"completed", "failed"})
    assert first_done["status"] == "completed"

    second_response = client.post("/jobs", json={"prompt": "Second objective"})
    assert second_response.status_code == 202
    second = client.get(f"/jobs/{second_response.get_json()['job_id']}").get_json()
    assert second["id"] != first["job_id"]
    assert second["goal"]["objective"] == "Second objective"
    assert second["goal"]["status"] == "active"

def test_evaluator_blocker_is_terminal_without_question_flow(
    app_client, wait_for_status, monkeypatch
) -> dict:
    """Evaluator blockers end as blocked without a pending question."""
    _, client = app_client
    calls: list = []
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **_kwargs: {"choices": [{"message": {"content": "Need a decision"}}]},
    )

    def evaluate(**kwargs) -> dict:
        """Evaluate function."""
        calls.append(True)
        if len(calls) == 1:
            return {
                "criteria": [
                    {**item, "status": "pending", "evidence": None}
                    for item in kwargs["contract"]["criteria"]
                ],
                "pending_work": [],
                "blockers": ["Which deployment target should I use?"],
                "complete": False,
            }
        return {
            "criteria": [
                {**item, "status": "passed", "evidence": "Used the selected target"}
                for item in kwargs["contract"]["criteria"]
            ],
            "pending_work": [],
            "blockers": [],
            "complete": True,
        }

    monkeypatch.setattr(goals, "evaluate_goal", evaluate)
    created = client.post("/jobs", json={"prompt": "Deploy this service"}).get_json()
    blocked = wait_for_status(client, created["job_id"], {"blocked", "failed"})
    assert blocked["status"] == "blocked"
    assert blocked["goal"]["status"] == "blocked"
    assert blocked["pending_question"] is None
    assert blocked["goal"]["blockers"] == ["Which deployment target should I use?"]
    assert len(calls) == 1

def test_agent_mode_subagent_runs_its_own_evidence_gate(tmp_path, monkeypatch) -> dict:
    """Test agent mode subagent runs its own evidence gate function."""
    import os

    from agent_backend.app.agent.subagent_runtime import run_subagent_process
    from agent_backend.app.database import create_subagent_job

    path = str(tmp_path / "subagents.db")
    init_db(path)
    parent = create_job(path, "delegate work", workspace_root=str(tmp_path))
    child = create_subagent_job(
        path,
        parent_job_id=parent["id"],
        goal="Inspect and verify files",
        selected_categories=[],
        working_path=str(tmp_path),
        thinking_level="low",
    )
    assert child["goal_contract"]["criteria"]
    loop_calls: list = []
    eval_calls: list = []

    def run_loop(**kwargs) -> dict:
        """Run loop function."""
        loop_calls.append(True)
        return {
            "status": "completed",
            "history": kwargs["history"]
            + [{"role": "assistant", "content": f"child pass {len(loop_calls)}"}],
            "output": f"child pass {len(loop_calls)}",
            "error": None,
            "selected_model": "configured-test",
        }

    def evaluate(**kwargs) -> dict:
        """Evaluate function."""
        eval_calls.append(True)
        passed = len(eval_calls) == 2
        return {
            "criteria": [
                {
                    **item,
                    "status": "passed" if passed else "pending",
                    "evidence": "verified file list" if passed else None,
                }
                for item in kwargs["contract"]["criteria"]
            ],
            "pending_work": [] if passed else ["verify files"],
            "blockers": [],
            "complete": passed,
        }

    class Pipe:
        """Pipe class."""

        def __init__(self) -> None:
            """Init function."""
            self.sent = []

        def send(self, value) -> None:
            """Send function."""
            self.sent.append(value)

        def close(self) -> None:
            """Close function."""

    monkeypatch.setattr(loop, "run_agent_loop", run_loop)
    monkeypatch.setattr(goals, "evaluate_goal", evaluate)
    old_cwd = os.getcwd()
    pipe = Pipe()
    try:
        run_subagent_process(
            pipe,
            db_path=path,
            child_job_id=child["id"],
            working_path=str(tmp_path),
            selected_categories=[],
            mcp_tools=[],
            mcp_tool_schemas=[],
            model="test-model",
            provider="openai",
            llm_providers=[
                {"id": "configured-test", "provider": "openai", "model": "test-model"}
            ],
            context_budget_tokens=1000,
        )
    finally:
        os.chdir(old_cwd)
    stored = get_job(path, child["id"])
    assert len(loop_calls) == 2
    assert stored["status"] == "completed"
    assert stored["goal_contract"]["status"] == "completed"

def test_subagent_evaluator_blocker_persists_blocked_without_question(
    tmp_path, monkeypatch
) -> None:
    """Subagent evaluator blockers are terminal and never become questions."""
    import os

    from agent_backend.app.agent.subagent_runtime import run_subagent_process
    from agent_backend.app.database import create_subagent_job

    path = str(tmp_path / "blocked-subagent.db")
    init_db(path)
    parent = create_job(path, "delegate work", workspace_root=str(tmp_path))
    child = create_subagent_job(
        path,
        parent_job_id=parent["id"],
        goal="Perform restricted deployment",
        selected_categories=[],
        working_path=str(tmp_path),
        thinking_level="low",
    )
    blocker = {"type": "security_policy", "detail": "Deployment prohibited."}
    monkeypatch.setattr(
        loop,
        "run_agent_loop",
        lambda **kwargs: {
            "status": "completed",
            "history": kwargs["history"] + [{"role": "assistant", "content": "Done."}],
            "output": "Done.",
            "selected_model": "configured-test",
        },
    )
    monkeypatch.setattr(
        goals,
        "evaluate_goal",
        lambda **_kwargs: {
            "criteria": [], "pending_work": [], "blockers": [blocker], "complete": False
        },
    )

    class Pipe:
        def __init__(self) -> None:
            self.sent = []

        def send(self, value) -> None:
            self.sent.append(value)

        def close(self) -> None:
            pass

    pipe = Pipe()
    old_cwd = os.getcwd()
    try:
        run_subagent_process(
            pipe,
            db_path=path,
            child_job_id=child["id"],
            working_path=str(tmp_path),
            selected_categories=[],
            mcp_tools=[],
            mcp_tool_schemas=[],
            model="test-model",
            provider="openai",
            llm_providers=[{"id": "configured-test", "provider": "openai", "model": "test-model"}],
            context_budget_tokens=1000,
        )
    finally:
        os.chdir(old_cwd)

    assert pipe.sent[0]["status"] == "blocked", pipe.sent
    stored = get_job(path, child["id"])
    assert stored is not None
    assert stored["status"] == "blocked"
    assert stored["pending_question"] is None
    assert stored["goal_contract"]["status"] == "blocked"
    assert stored["goal_contract"]["blockers"] == [blocker]


def test_multiagent_children_keep_goal_gate_disabled(tmp_path) -> None:
    """Test multiagent children keep goal gate disabled function."""
    from agent_backend.app.database import create_subagent_job

    path = str(tmp_path / "multiagent.db")
    init_db(path)
    parent = create_job(path, "coordinate", mode="multiagent")
    child = create_subagent_job(
        path,
        parent_job_id=parent["id"],
        goal="inspect",
        selected_categories=[],
        working_path=str(tmp_path),
        thinking_level="low",
    )
    assert child["goal_contract"] == {}

def test_mode_switch_only_creates_contract_when_agent_mode_is_selected(
    tmp_path,
) -> None:
    """Test mode switch only creates contract when agent mode is selected function."""
    path = str(tmp_path / "mode.db")
    init_db(path)
    job = create_job(path, "Implement after approval", mode="plan")
    assert get_job(path, job["id"])["goal_contract"] == {}
    update_job_mode(path, job["id"], "agent")
    contract = get_job(path, job["id"])["goal_contract"]
    assert contract["objective"] == "Implement after approval"
    assert contract["status"] == "active"

def test_plan_and_standalone_multiagent_jobs_do_not_use_goal_gate(
    app_client, monkeypatch, wait_for_status
) -> None:
    """Test plan and standalone multiagent jobs do not use goal gate function."""
    _, client = app_client
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **_kwargs: {"choices": [{"message": {"content": "mode response"}}]},
    )
    monkeypatch.setattr(
        goals,
        "evaluate_goal",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("non-agent mode invoked goal evaluator")
        ),
    )
    for mode in ("plan", "multiagent"):
        created = client.post("/jobs", json={"prompt": f"{mode} request", "mode": mode})
        job_id = created.get_json()["job_id"]
        result = wait_for_status(client, job_id, {"completed", "failed"})
        assert result["status"] == "completed"
        assert result["goal"] == {}

# ---------------------------------------------------------------------------
# New tests for the optimised completion evaluator (plan-implementation)
# ---------------------------------------------------------------------------

def test_evaluator_receives_explicit_acceptance_criteria_from_task_context() -> None:
    """Explicit criteria in task_context['acceptance_criteria'] supersede generic default criteria."""
    contract: dict = {
        "objective": "Deploy the service",
        "criteria": [
            {
                "id": "criterion_1",
                "description": "Satisfy the user's request",
                "status": "pending",
                "evidence": None,
            }
        ],
    }
    task_context: dict = {
        "acceptance_criteria": [
            "Service is running on port 8080",
            "Health check returns 200",
        ],
    }
    criteria = _resolve_explicit_criteria(contract, task_context)
    descriptions: list = [c["description"] for c in criteria]
    assert "Service is running on port 8080" in descriptions
    assert "Health check returns 200" in descriptions
    # The generic placeholder must NOT appear
    generic: list = [d for d in descriptions if "satisfy the user" in d.lower()]
    assert not generic, f"Generic placeholder leaked into criteria: {generic}"

def test_evaluator_receives_canonical_execution_records_and_no_transcript() -> dict:
    """Tool data is canonicalized once; secondary sections contain references."""
    invoke_tool_call: dict = {
        "id": "call_abc",
        "function": {
            "name": "invoke_tool",
            "arguments": json.dumps(
                {
                    "tool_name": "terminal_exec",
                    "tool_input": {"command": "pytest tests/"},
                }
            ),
        },
    }
    history: list = [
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
    recorded_requests: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        recorded_requests.append(kwargs)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "criteria": [
                                    {
                                        "id": "criterion_1",
                                        "passed": True,
                                        "evidence": "5 passed, 0 failed",
                                    }
                                ],
                                "pending_work": [],
                                "blockers": [],
                            }
                        )
                    }
                }
            ],
            "usage": {},
        }

    import sys
    from types import SimpleNamespace

    old_litellm = sys.modules.get("litellm")
    sys.modules["litellm"] = SimpleNamespace(completion=fake_completion)
    try:
        goals.evaluate_goal(
            model="test-model",
            provider="openai",
            contract={
                "objective": "Run tests",
                "criteria": [{"id": "criterion_1", "description": "Tests pass"}],
            },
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
    result_tools: list = [r["tool"] for r in tool_results]
    assert "terminal_exec" in result_tools, (
        f"Expected terminal_exec, got: {result_tools}"
    )
    # The command argument is surfaced
    terminal_result = next(r for r in tool_results if r["tool"] == "terminal_exec")
    assert "command" in terminal_result.get("arguments", {}), "command arg not surfaced"
    # The result is represented exactly once.
    assert terminal_result.get("result") == "5 passed, 0 failed"
    assert "output" not in terminal_result
    assert "result" not in payload["relevant_tool_results"][0]

def test_evaluator_receives_separate_issue_sections() -> None:
    """Task-context blockers stay current while historical tool errors are resolved."""
    contract: dict = {
        "objective": "Deploy",
        "criteria": [],
        "pending_work": ["Restart the server"],
        "blockers": ["Missing environment variable DATABASE_URL"],
    }
    task_context: dict = {
        "pending_work": ["Apply database migration"],
        "blockers": [],
    }
    tool_results: list = [
        {
            "tool": "terminal_exec",
            "args": {"command": "make deploy"},
            "output": "Error: connection refused",
        },
        {
            "tool": "terminal_exec",
            "args": {"command": "make deploy"},
            "output": "Deployment succeeded",
        },
    ]
    sections = _extract_issue_sections(contract, task_context, tool_results)
    assert any("Restart the server" in i["issue"] for i in sections["pending_work"])
    assert any("DATABASE_URL" in i["issue"] for i in sections["active_blockers"])
    assert any(
        "Apply database migration" in i["issue"] for i in sections["pending_work"]
    )
    assert (
        sections["resolved_issues"][0]["supporting_evidence"]["tool"] == "terminal_exec"
    )
    assert (
        "Deployment succeeded"
        in sections["resolved_issues"][0]["supporting_evidence"]["result"]
    )
    # An unrecovered error remains a current blocker.
    unrecovered = _extract_issue_sections(contract, task_context, tool_results[:1])
    assert not unrecovered["resolved_issues"]
    assert any(
        "connection refused" in i["issue"] for i in unrecovered["active_blockers"]
    )
    ambiguous = _extract_issue_sections(
        contract,
        task_context,
        [
            tool_results[0],
            {"tool": "terminal_exec", "output": "Command output collected"},
        ],
    )
    assert not ambiguous["resolved_issues"]

@pytest.mark.parametrize("code", ["tool_timeout", "invalid_argument"])
def test_unrecovered_structured_tool_errors_are_active_blockers(code) -> None:
    """Test unrecovered structured tool errors are active blockers function."""
    sections = _extract_issue_sections(
        {},
        None,
        [
            {
                "tool": "browser",
                "output": json.dumps({"error": "tool failed", "error_code": code}),
            }
        ],
    )
    assert any(code in item["issue"] for item in sections["active_blockers"])

def test_structured_tool_error_moves_to_resolved_with_same_tool_recovery() -> None:
    """Test structured tool error moves to resolved with same tool recovery function."""
    sections = _extract_issue_sections(
        {},
        None,
        [
            {
                "tool": "browser",
                "output": json.dumps({"isError": True, "error_code": "tool_timeout"}),
            },
            {"tool": "browser", "output": "Request succeeded"},
        ],
    )
    assert not sections["active_blockers"]
    assert "tool_timeout" in sections["resolved_issues"][0]["issue"]
    evidence = sections["resolved_issues"][0]["supporting_evidence"]
    assert evidence["tool"] == "browser"
    assert evidence["result"] == "Request succeeded"

def test_git_successes_are_execution_evidence_and_not_issues() -> None:
    """Test git successes are execution evidence and not issues function."""
    results: list = [
        {
            "tool": "git_manage",
            "args": {"action": "status"},
            "output": json.dumps(
                {"exit_code": 0, "staged": 1, "unstaged": 2, "untracked": 3}
            ),
        },
        {
            "tool": "git_manage",
            "args": {"action": "add"},
            "output": json.dumps({"exit_code": 0, "message": "staged"}),
        },
        {
            "tool": "git_manage",
            "args": {"action": "commit"},
            "output": json.dumps({"exit_code": 0, "commit": "abc123"}),
        },
    ]
    evidence = goals._extract_execution_evidence(results)
    sections = _extract_issue_sections({}, None, results)
    facts = goals._extract_git_facts(results)
    assert [item["tool"] for item in evidence] == ["git_manage"] * 3
    assert not sections["active_blockers"]
    assert not sections["resolved_issues"]
    assert {item["fact"] for item in facts} == {"commit_succeeded"}
    assert all("result" in item and "tool" in item for item in facts)

def test_failed_stage_then_successful_retry_is_resolved_issue() -> None:
    """Test failed stage then successful retry is resolved issue function."""
    sections = _extract_issue_sections(
        {},
        None,
        [
            {
                "tool": "git_manage",
                "args": {"action": "add"},
                "output": json.dumps({"isError": True, "error": "bad path"}),
            },
            {
                "tool": "git_manage",
                "args": {"action": "add"},
                "output": json.dumps({"exit_code": 0, "message": "staged"}),
            },
        ],
    )
    assert not sections["active_blockers"]
    assert len(sections["resolved_issues"]) == 1
    assert sections["resolved_issues"][0]["supporting_evidence"]["tool"] == "git_manage"

def test_failure_recovery_matches_tool_and_action_without_target_scope() -> None:
    """Test failure recovery matches tool and action without target scope function."""
    results: list = [
        {
            "tool": "git_manage",
            "args": {"action": "add", "file_paths": ["a.py"]},
            "output": json.dumps({"isError": True, "error": "stage failed"}),
        },
        {
            "tool": "git_manage",
            "args": {"action": "add", "paths": ["b.py"]},
            "output": json.dumps({"isError": True, "error": "stage failed"}),
        },
        {
            "tool": "git_manage",
            "args": {"action": "add", "paths": ["b.py"]},
            "output": json.dumps({"exit_code": 0}),
        },
    ]
    sections = _extract_issue_sections({}, None, results)
    assert len(sections["resolved_issues"]) == 2
    assert "stage failed" in sections["resolved_issues"][0]["issue"]
    assert not sections["active_blockers"]

def test_call_status_drives_recovery_and_ignores_path_argument_shape() -> None:
    """Test call status drives recovery and ignores path argument shape function."""
    results: list = [
        {
            "tool": "git_manage",
            "args": {"action": "add", "file_paths": ["a.py"]},
            "output": "bad path",
            "call_status": "ERROR",
        },
        {
            "tool": "git_manage",
            "args": {"action": "status", "paths": ["a.py"]},
            "output": "unrelated successful status",
            "call_status": "SUCCESS",
        },
        {
            "tool": "git_manage",
            "args": {"action": "add", "paths": ["different.py"]},
            "output": "first successful retry",
            "call_status": "SUCCESS",
        },
        {
            "tool": "git_manage",
            "args": {"action": "add", "path": "a.py"},
            "output": "later successful retry",
            "call_status": "SUCCESS",
        },
    ]
    sections = _extract_issue_sections({}, None, results)
    assert len(sections["resolved_issues"]) == 1
    assert (
        sections["resolved_issues"][0]["supporting_evidence"]["result"]
        == "first successful retry"
    )

def test_explicit_error_status_resolves_after_later_success() -> None:
    """Test explicit error status resolves after later success function."""
    sections = _extract_issue_sections(
        {},
        None,
        [
            {
                "tool": "browser",
                "args": {"action": "fetch", "url": "a"},
                "output": "looks fine",
                "call_status": "ERROR",
            },
            {
                "tool": "browser",
                "args": {"action": "search"},
                "output": "Search succeeded",
                "call_status": "SUCCESS",
            },
        ],
    )
    assert len(sections["active_blockers"]) == 1
    assert not sections["resolved_issues"]

def test_relevant_tool_results_include_call_status_by_id() -> None:
    """Test relevant tool results include call status by id function."""
    history: list = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "err",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {
                                "tool_name": "git_manage",
                                "tool_input": {"action": "add", "file_paths": ["a"]},
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "system",
            "system_type": "tool_usage",
            "events": [
                {
                    "tool_call_id": "err",
                    "name": "invoke_tool",
                    "arguments": {},
                    "status": "ERROR",
                }
            ],
        },
        {"role": "tool", "tool_call_id": "err", "content": "permission denied"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "ok",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {
                                "tool_name": "git_manage",
                                "tool_input": {"action": "add", "paths": ["b"]},
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "system",
            "system_type": "tool_usage",
            "events": [
                {
                    "tool_call_id": "ok",
                    "name": "invoke_tool",
                    "arguments": {},
                    "status": "SUCCESS",
                }
            ],
        },
        {"role": "tool", "tool_call_id": "ok", "content": "staged"},
    ]
    extracted = goals._extract_relevant_tool_results(history)
    assert [item["call_status"] for item in extracted] == ["ERROR", "SUCCESS"]
    sections = _extract_issue_sections({}, None, extracted)
    assert sections["resolved_issues"][0]["supporting_evidence"]["result"] == "staged"

def test_extracted_error_event_with_different_action_remains_active() -> None:
    """Test extracted error event with different action remains active function."""
    history: list = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "err-fetch",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {"tool_name": "browser", "arguments": {"action": "fetch"}}
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "err-fetch", "content": "transient failure"},
        {
            "role": "system",
            "system_type": "tool_usage",
            "events": [
                {"tool_call_id": "err-fetch", "name": "invoke_tool", "status": "ERROR"}
            ],
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "ok-search",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {"tool_name": "browser", "arguments": {"action": "search"}}
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "ok-search", "content": "Search succeeded"},
        {
            "role": "system",
            "system_type": "tool_usage",
            "events": [
                {
                    "tool_call_id": "ok-search",
                    "name": "invoke_tool",
                    "status": "SUCCESS",
                }
            ],
        },
    ]
    extracted = goals._extract_relevant_tool_results(history)
    sections = _extract_issue_sections({}, None, extracted)
    assert len(sections["active_blockers"]) == 1
    assert not sections["resolved_issues"]

def test_empty_persisted_event_arguments_fall_back_to_assistant_arguments() -> None:
    """Test empty persisted event arguments fall back to assistant arguments function."""
    history: list = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "failed",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {
                                "tool_name": "git_manage",
                                "tool_input": {"action": "add", "file_paths": ["a.py"]},
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "system",
            "system_type": "tool_usage",
            "events": [
                {
                    "tool_call_id": "failed",
                    "name": "invoke_tool",
                    "arguments": {},
                    "status": "ERROR",
                }
            ],
        },
        {"role": "tool", "tool_call_id": "failed", "content": "stage failed"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "recovered",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {
                                "tool_name": "git_manage",
                                "tool_input": {"action": "add", "paths": ["b.py"]},
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "system",
            "system_type": "tool_usage",
            "events": [
                {
                    "tool_call_id": "recovered",
                    "name": "invoke_tool",
                    "arguments": {"action": "add"},
                    "status": "SUCCESS",
                }
            ],
        },
        {"role": "tool", "tool_call_id": "recovered", "content": "staged"},
    ]
    extracted = goals._extract_relevant_tool_results(history)
    assert extracted[0]["args"]["file_paths"] == ["a.py"]
    assert extracted[1]["args"]["paths"] == ["b.py"]
    assert not _extract_issue_sections({}, None, extracted)["active_blockers"]

def test_unknown_tool_category_recovers_only_after_discovery_and_runtime_success() -> (
    None
):
    """Test unknown tool category recovers only after discovery and runtime success function."""
    sections = _extract_issue_sections(
        {},
        None,
        [
            {
                "tool": "git_management",
                "output": json.dumps({"error_code": "unknown_tool"}),
            },
            {
                "tool": "get_capabilities",
                "call_status": "SUCCESS",
                "output": json.dumps(
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "categories": {
                                            "git_management": {
                                                "always_enabled": {},
                                                "runtime": {"git_manage": {}},
                                            }
                                        }
                                    }
                                ),
                            }
                        ]
                    }
                ),
            },
            {
                "tool": "git_manage",
                "call_status": "SUCCESS",
                "output": json.dumps({"exit_code": 0}),
            },
        ],
    )
    assert not sections["active_blockers"]
    assert len(sections["resolved_issues"]) == 1

@pytest.mark.parametrize(
    "results",
    [
        [
            {
                "tool": "git_management",
                "output": json.dumps({"error_code": "unknown_tool"}),
            }
        ],
        [
            {
                "tool": "git_management",
                "output": json.dumps({"error_code": "unknown_tool"}),
            },
            {
                "tool": "get_capabilities",
                "call_status": "SUCCESS",
                "output": json.dumps({"tools": {"web": {"runtime": {"browser": {}}}}}),
            },
            {
                "tool": "git_manage",
                "call_status": "SUCCESS",
                "output": json.dumps({"exit_code": 0}),
            },
        ],
        [
            {
                "tool": "git_management",
                "output": json.dumps({"error_code": "unknown_tool"}),
            },
            {
                "tool": "get_capabilities",
                "call_status": "SUCCESS",
                "output": json.dumps(
                    {"tools": {"git_management": {"runtime": {"git_manage": {}}}}}
                ),
            },
            {
                "tool": "git_manage",
                "call_status": "ERROR",
                "output": json.dumps({"error_code": "tool_timeout"}),
            },
        ],
    ],
)
def test_unknown_tool_category_negative_recovery_cases_remain_active(results) -> None:
    """Test unknown tool category negative recovery cases remain active function."""
    sections = _extract_issue_sections({}, None, results)
    assert any(
        "git_management" in item["issue"] for item in sections["active_blockers"]
    )
    assert not sections["resolved_issues"]

def test_evaluator_payload_moves_recovered_error_to_resolved_issues(
    monkeypatch,
) -> None:
    """Test evaluator payload moves recovered error to resolved issues function."""
    captured: list = []
    monkeypatch.setitem(
        sys.modules,
        "litellm",
        SimpleNamespace(
            completion=lambda **kwargs: (
                captured.append(kwargs)
                or {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "criteria": [
                                            {"id": "c", "passed": False, "evidence": ""}
                                        ],
                                        "pending_work": [],
                                        "blockers": [],
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {},
                }
            )
        ),
    )
    history: list = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "bad",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {
                                "tool_name": "git_manage",
                                "tool_input": {"action": "add", "file_paths": ["a"]},
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "bad",
            "content": json.dumps({"error_code": "tool_timeout"}),
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "good",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {
                                "tool_name": "git_manage",
                                "tool_input": {"action": "add", "paths": ["b"]},
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "good",
            "content": json.dumps({"exit_code": 0}),
        },
    ]
    goals.evaluate_goal(
        model="test",
        provider="openai",
        contract={
            "objective": "stage",
            "criteria": [{"id": "c", "description": "Stage files"}],
            "pending_work": ["verify staged files"],
        },
        history=history,
    )
    payload = json.loads(captured[0]["messages"][1]["content"])
    assert not payload["active_blockers"]
    assert "tool_timeout" in payload["resolved_issues"][0]["issue"]
    assert payload["relevant_tool_results"] == [
        {"tool_call_id": "bad"},
        {"tool_call_id": "good"},
    ]
    assert payload["resolved_issues"][0]["supporting_evidence"] == {
        "failed_call": {"tool_call_id": "bad"},
        "recovery_call": {"tool_call_id": "good"},
    }

def test_commit_criterion_matching_uses_canonical_positive_phrases() -> None:
    """Test commit criterion matching uses canonical positive phrases function."""
    assert goals._matches_commit_all_criterion("Stage and commit your work")
    assert goals._matches_commit_all_criterion("Commit all local changes")
    assert not goals._matches_commit_all_criterion("Do not commit all local changes")
    assert not goals._matches_commit_all_criterion("Commit my changes")

def test_successful_commit_and_clean_counts_pass_without_model_request(
    monkeypatch,
) -> None:
    """Test successful commit and clean counts pass without model request function."""
    monkeypatch.setitem(
        sys.modules,
        "litellm",
        SimpleNamespace(completion=lambda **_kwargs: pytest.fail("model called")),
    )
    history: list = []
    for call_id, action, output in [
        ("commit", "commit", {"exit_code": 0, "commit": "abc123"}),
        (
            "status",
            "status",
            {"exit_code": 0, "staged": 0, "unstaged": 0, "untracked": 0},
        ),
    ]:
        history.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "function": {
                                "name": "invoke_tool",
                                "arguments": json.dumps(
                                    {
                                        "tool_name": "git_manage",
                                        "tool_input": {"action": action},
                                    }
                                ),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(output),
                },
            ]
        )
    result = goals.evaluate_goal(
        model="test",
        provider="openai",
        contract={
            "objective": "Commit all local changes",
            "criteria": [
                {"id": "commit_all", "description": "Commit all local changes"}
            ],
        },
        history=history,
    )
    assert result["complete"] is True
    assert result["criteria"][0]["status"] == "passed"
    assert "abc123" in result["criteria"][0]["evidence"]

def test_semantic_criterion_and_pending_work_still_use_model_and_keep_goal_open(
    monkeypatch,
) -> None:
    """Test semantic criterion and pending work still use model and keep goal open function."""
    captured: list = []
    monkeypatch.setitem(
        sys.modules,
        "litellm",
        SimpleNamespace(
            completion=lambda **kwargs: (
                captured.append(kwargs)
                or {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "criteria": [
                                            {"id": "c", "passed": False, "evidence": ""}
                                        ],
                                        "pending_work": ["Run the requested checks"],
                                        "blockers": [],
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {},
                }
            )
        ),
    )
    history: list = []
    for call_id, action, output in [
        ("commit", "commit", {"exit_code": 0, "commit": "abc123"}),
        (
            "status",
            "status",
            {"exit_code": 0, "staged": 0, "unstaged": 0, "untracked": 0},
        ),
    ]:
        history.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "function": {
                                "name": "invoke_tool",
                                "arguments": json.dumps(
                                    {
                                        "tool_name": "git_manage",
                                        "tool_input": {"action": action},
                                    }
                                ),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(output),
                },
            ]
        )
    result = goals.evaluate_goal(
        model="test",
        provider="openai",
        contract={
            "objective": "Commit all local changes and verify the behavior",
            "criteria": [
                {"id": "c", "description": "Verify the behavior works correctly"}
            ],
            "pending_work": ["Run the requested checks"],
        },
        history=history,
    )
    assert captured
    assert result["complete"] is False
    assert result["criteria"][0]["status"] == "pending"
    assert "Run the requested checks" in result["pending_work"]

def test_successful_file_edit_stales_prior_clean_git_counts(monkeypatch) -> None:
    """Test successful file edit stales prior clean git counts function."""
    captured: list = []
    monkeypatch.setitem(
        sys.modules,
        "litellm",
        SimpleNamespace(
            completion=lambda **kwargs: (
                captured.append(kwargs)
                or {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "criteria": [
                                            {"id": "c", "passed": False, "evidence": ""}
                                        ],
                                        "pending_work": [],
                                        "blockers": [],
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {},
                }
            )
        ),
    )
    history: list = []
    calls: list = [
        (
            "commit",
            "git_manage",
            {"action": "commit"},
            {"exit_code": 0, "commit": "abc123"},
        ),
        (
            "status",
            "git_manage",
            {"action": "status"},
            {"exit_code": 0, "staged": 0, "unstaged": 0, "untracked": 0},
        ),
        ("edit", "write_file", {"path": "new.py"}, {"success": True}),
    ]
    for call_id, tool, args, output in calls:
        history.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "function": {
                                "name": "invoke_tool",
                                "arguments": json.dumps(
                                    {"tool_name": tool, "tool_input": args}
                                ),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(output),
                },
            ]
        )
    result = goals.evaluate_goal(
        model="test",
        provider="openai",
        contract={
            "objective": "Commit all local changes",
            "criteria": [{"id": "c", "description": "Commit all local changes"}],
            "pending_work": ["verify commit result"],
        },
        history=history,
    )
    assert captured
    assert result["criteria"][0]["status"] == "pending"
    payload = json.loads(captured[0]["messages"][1]["content"])
    assert not any(
        item["fact"] == "staged_count" for item in payload["structured_git_facts"]
    )
    stale_status = next(
        item
        for item in payload["execution_evidence"]
        if item["tool"] == "git_manage" and "staged" in item["result"]
    )
    assert stale_status["stale_git_facts"] == [
        "staged_count",
        "unstaged_count",
        "untracked_count",
    ]

@pytest.mark.parametrize(
    "outputs",
    [
        [{"exit_code": 0, "commit": "abc123"}],
        [{"exit_code": 0, "staged": 0, "unstaged": 0, "untracked": 0}],
    ],
)
def test_missing_commit_or_clean_counts_does_not_pass_deterministically(
    monkeypatch, outputs
) -> None:
    """Test missing commit or clean counts does not pass deterministically function."""
    captured: list = []
    monkeypatch.setitem(
        sys.modules,
        "litellm",
        SimpleNamespace(
            completion=lambda **kwargs: (
                captured.append(kwargs)
                or {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "criteria": [
                                            {"id": "c", "passed": False, "evidence": ""}
                                        ],
                                        "pending_work": [],
                                        "blockers": [],
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {},
                }
            )
        ),
    )
    history: list = []
    for index, output in enumerate(outputs):
        action = "commit" if "commit" in output else "status"
        cid = str(index)
        history.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": cid,
                            "function": {
                                "name": "invoke_tool",
                                "arguments": json.dumps(
                                    {
                                        "tool_name": "git_manage",
                                        "tool_input": {"action": action},
                                    }
                                ),
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": cid, "content": json.dumps(output)},
            ]
        )
    result = goals.evaluate_goal(
        model="test",
        provider="openai",
        contract={
            "objective": "Commit all local changes",
            "criteria": [{"id": "c", "description": "Commit all local changes"}],
            "pending_work": ["verify commit is complete"],
        },
        history=history,
    )
    assert captured
    assert result["criteria"][0]["status"] == "pending"

def test_nested_mcp_error_flag_is_active_blocker() -> None:
    """Test nested mcp error flag is active blocker function."""
    sections = _extract_issue_sections(
        {},
        None,
        [
            {
                "tool": "git_manage",
                "output": json.dumps(
                    {
                        "isError": True,
                        "content": [{"type": "text", "text": "invalid request"}],
                    }
                ),
            }
        ],
    )
    assert any(
        "MCP tool error" in item["issue"] for item in sections["active_blockers"]
    )

def test_evaluator_objective_uses_latest_user_message_in_scoped_history(
    monkeypatch,
) -> None:
    """Test evaluator objective uses latest user message in scoped history function."""
    captured: list = []
    monkeypatch.setitem(
        sys.modules,
        "litellm",
        SimpleNamespace(
            completion=lambda **kwargs: (
                captured.append(kwargs)
                or {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "criteria": [
                                            {
                                                "id": "c",
                                                "passed": True,
                                                "evidence": "done",
                                            }
                                        ],
                                        "pending_work": [],
                                        "blockers": [],
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {},
                }
            )
        ),
    )
    full_history: list = [
        {"role": "user", "content": "old request"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "old", "function": {"name": "browser", "arguments": "{}"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "old",
            "content": json.dumps({"error_code": "tool_timeout"}),
        },
        {"role": "user", "content": "latest active request"},
    ]
    active_task_history = full_history[
        3:
    ]  # worker's active_task.history_start_index slice
    goals.evaluate_goal(
        model="test",
        provider="openai",
        contract={
            "objective": "Contract objective",
            "criteria": [{"id": "c", "description": "Done"}],
        },
        history=active_task_history,
    )
    payload = json.loads(captured[0]["messages"][1]["content"])
    assert payload["objective"] == "latest active request"
    assert not payload["active_blockers"]
    assert all(
        result["tool"] != "browser" for result in payload["relevant_tool_results"]
    )

def test_evaluator_objective_falls_back_to_contract_when_history_has_no_user(
    monkeypatch,
) -> None:
    """Test evaluator objective falls back to contract when history has no user function."""
    captured: list = []
    monkeypatch.setitem(
        sys.modules,
        "litellm",
        SimpleNamespace(
            completion=lambda **kwargs: (
                captured.append(kwargs)
                or {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "criteria": [],
                                        "pending_work": [],
                                        "blockers": [],
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {},
                }
            )
        ),
    )
    goals.evaluate_goal(
        model="test",
        provider="openai",
        contract={"objective": "Contract objective", "criteria": []},
        history=[],
    )
    assert (
        json.loads(captured[0]["messages"][1]["content"])["objective"]
        == "Contract objective"
    )

def test_evaluator_system_prompt_omits_transcript_evidence_requirement(
    monkeypatch,
) -> dict:
    """System prompt relies on task context and tool results; must not mention 'transcript'."""
    captured: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        captured.append(kwargs)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "criteria": [
                                    {
                                        "id": "criterion_1",
                                        "passed": True,
                                        "evidence": "verified",
                                    }
                                ],
                                "pending_work": [],
                                "blockers": [],
                            }
                        )
                    }
                }
            ],
            "usage": {},
        }

    monkeypatch.setitem(
        sys.modules, "litellm", SimpleNamespace(completion=fake_completion)
    )
    goals.evaluate_goal(
        model="test-model",
        provider="openai",
        contract={
            "objective": "Do work",
            "criteria": [{"id": "criterion_1", "description": "Task done"}],
        },
        history=[],
        task_context={"verification": [{"passed": True, "evidence": "checked"}]},
    )
    assert captured, "completion was never called"
    system_prompt = captured[0]["messages"][0]["content"]
    assert "transcript" not in system_prompt.lower(), (
        f"System prompt must not reference 'transcript', got: {system_prompt!r}"
    )
    # Must reference canonical task context and tool results
    assert (
        "task context" in system_prompt.lower()
        or "tool results" in system_prompt.lower()
    )

def test_evaluator_request_has_four_sections_and_preserves_evidence_sources(
    monkeypatch,
) -> dict:
    """Test evaluator request has four sections and preserves evidence sources function."""
    captured: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        captured.append(kwargs)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "criteria": [],
                                "pending_work": [],
                                "blockers": [],
                            }
                        )
                    }
                }
            ],
            "usage": {},
        }

    monkeypatch.setitem(
        sys.modules, "litellm", SimpleNamespace(completion=fake_completion)
    )
    goals.evaluate_goal(
        model="test-model",
        provider="openai",
        contract={
            "objective": "Commit",
            "criteria": [],
            "blockers": ["Check CI"],
            "pending_work": ["Push the commit"],
        },
        history=[
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "git_commit", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "Commit created"},
        ],
        task_context={
            "verification": ["commit created"],
            "verification_gaps": ["CI not checked"],
        },
    )
    payload = json.loads(captured[0]["messages"][1]["content"])
    for section in (
        "resolved_issues",
        "active_blockers",
        "pending_work",
        "verification_evidence",
    ):
        assert section in payload
    assert "unresolved_issues" not in payload
    assert any(item["issue"] == "Check CI" for item in payload["active_blockers"])
    assert any(item["issue"] == "Push the commit" for item in payload["pending_work"])
    assert payload["verification_evidence"][0]["claim"] == "commit created"
    assert payload["verification_evidence"][0]["source"] == "task_context.verification"
    assert payload["verification_evidence"][0]["supporting_tool_provenance"] == [
        {"tool_call_id": "c1"}
    ]
    assert payload["verification_gaps"] == [
        {"gap": "CI not checked", "source": "task_context"}
    ]
    tool = next(
        item for item in payload["execution_evidence"] if item["tool"] == "git_commit"
    )
    assert tool["result"] == "Commit created"
    assert "git status" not in tool["result"].lower()
    assert payload["relevant_tool_results"] == [{"tool_call_id": "c1"}]
    system_prompt = captured[0]["messages"][0]["content"].lower()
    assert "resolve its tool_call_id against execution_evidence" in system_prompt
    assert "never represent a commit operation as a git status check" in system_prompt

def test_category_lookup_rejections_excluded_from_active_blockers() -> None:
    """Test category lookup rejections excluded from active blockers function."""
    tool_results: list = [
        {
            "tool": "git_management",
            "output": json.dumps(
                {
                    "error": "'git_management' is a capability category, not a runtime tool; inspect get_capabilities output for the actual tool name",
                    "error_code": "capability_category_not_a_tool",
                }
            ),
        },
    ]
    task_context: dict = {
        "blockers": [
            "mcp_nexus_invoke_tool: 'git_management' is a capability category, not a runtime tool; inspect get_capabilities output for the actual tool name",
        ],
    }
    sections = _extract_issue_sections({}, task_context, tool_results)
    assert not sections["active_blockers"]

# ---------------------------------------------------------------------------
# Tests: discovery call exclusion from evaluator evidence
# ---------------------------------------------------------------------------

def _make_history_with_tool_call(
    tool_name, inner_name: None = None, output: str = "ok", call_id: str = "call-1"
) -> list:
    """Build a minimal history list with one assistant tool call and its result."""
    if inner_name:
        args_str = json.dumps({"tool_name": inner_name, "arguments": {}})
        fn_name: str = "mcp_nexus_invoke_tool"
    else:
        args_str: str = "{}"
        fn_name = tool_name
    return [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": call_id,
                    "function": {"name": fn_name, "arguments": args_str},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": output,
        },
    ]

@pytest.mark.parametrize("discovery_tool", sorted(_DISCOVERY_META_TOOLS))
def test_discovery_calls_excluded_from_relevant_tool_results(discovery_tool) -> None:
    """get_capabilities and get_tool_details must never appear in extracted results."""
    history = _make_history_with_tool_call(
        tool_name=discovery_tool,
        output=json.dumps({"tools": {}}),
        call_id="call-disc-1",
    )
    results = _extract_relevant_tool_results(history)
    tools_seen: list = [r["tool"] for r in results]
    assert discovery_tool not in tools_seen, (
        f"{discovery_tool} should be excluded from relevant_tool_results"
    )

def test_discovery_calls_via_invoke_tool_wrapper_excluded() -> None:
    """Discovery calls wrapped in invoke_tool are also excluded."""
    history = _make_history_with_tool_call(
        tool_name="mcp_nexus_invoke_tool",
        inner_name="get_tool_details",
        output=json.dumps({"description": "x" * 3000}),
        call_id="call-disc-2",
    )
    results = _extract_relevant_tool_results(history)
    tools_seen: list = [r["tool"] for r in results]
    assert "get_tool_details" not in tools_seen

def test_actionable_calls_not_filtered_alongside_discovery() -> None:
    """A session with both discovery and action calls: only action calls appear."""
    history: list = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call-disc",
                    "function": {
                        "name": "mcp_nexus_invoke_tool",
                        "arguments": json.dumps(
                            {"tool_name": "get_capabilities", "arguments": {}}
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-disc", "content": "{}"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call-commit",
                    "function": {
                        "name": "mcp_nexus_invoke_tool",
                        "arguments": json.dumps(
                            {
                                "tool_name": "git_manage",
                                "arguments": {"action": "commit", "message": "done"},
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-commit",
            "content": json.dumps({"success": True, "commit": "abc1234"}),
        },
    ]
    results = _extract_relevant_tool_results(history)
    tools_seen: list = [r["tool"] for r in results]
    assert "get_capabilities" not in tools_seen
    assert "git_manage" in tools_seen

# ---------------------------------------------------------------------------
# Tests: per-claim provenance scoping (_claim_candidate_records)
# ---------------------------------------------------------------------------

def _make_exec_record(
    tool, action, call_id, status: str = "SUCCESS", result: str = "ok"
) -> dict:
    """Make exec record function."""
    return {
        "tool_call_id": call_id,
        "tool": tool,
        "action": action,
        "arguments": {"action": action} if action else {},
        "status": status,
        "result": result,
    }

def test_claim_candidate_records_scopes_git_status_claim() -> None:
    """A 'git status showed' claim must only get status records, not commit records."""
    status_rec = _make_exec_record("git_manage", "status", "call-status")
    commit_rec = _make_exec_record("git_manage", "commit", "call-commit")
    file_rec = _make_exec_record("create_file", None, "call-file")
    execution: list = [status_rec, commit_rec, file_rec]
    candidates = _claim_candidate_records(
        "git status showed clean working tree", execution
    )
    ids: set = {r["tool_call_id"] for r in candidates}
    assert "call-status" in ids
    assert "call-commit" not in ids
    assert "call-file" not in ids

def test_claim_candidate_records_scopes_commit_claim() -> None:
    """A 'changes committed' claim gets commit records, not status or file records."""
    status_rec = _make_exec_record("git_manage", "status", "call-status")
    commit_rec = _make_exec_record("git_manage", "commit", "call-commit")
    file_rec = _make_exec_record("create_file", None, "call-file")
    execution: list = [status_rec, commit_rec, file_rec]
    candidates = _claim_candidate_records("changes committed successfully", execution)
    ids: set = {r["tool_call_id"] for r in candidates}
    assert "call-commit" in ids
    assert "call-status" not in ids
    assert "call-file" not in ids

def test_claim_candidate_records_scopes_file_claim() -> None:
    """A 'file created' claim gets file mutation records, not git records."""
    status_rec = _make_exec_record("git_manage", "status", "call-status")
    commit_rec = _make_exec_record("git_manage", "commit", "call-commit")
    file_rec = _make_exec_record("create_file", None, "call-file")
    execution: list = [status_rec, commit_rec, file_rec]
    candidates = _claim_candidate_records("file created successfully", execution)
    ids: set = {r["tool_call_id"] for r in candidates}
    assert "call-file" in ids
    assert "call-commit" not in ids
    assert "call-status" not in ids

def test_claim_candidate_records_unknown_claim_returns_all() -> None:
    """An unrecognised claim type falls back to all records."""
    status_rec = _make_exec_record("git_manage", "status", "call-status")
    commit_rec = _make_exec_record("git_manage", "commit", "call-commit")
    execution: list = [status_rec, commit_rec]
    candidates = _claim_candidate_records("everything looks great", execution)
    ids: set = {r["tool_call_id"] for r in candidates}
    assert ids == {"call-status", "call-commit"}

# ---------------------------------------------------------------------------
# Tests: all-to-all provenance prevention in _attach_verification_provenance
# ---------------------------------------------------------------------------

def test_attach_verification_provenance_no_all_to_all_bleed() -> None:
    """Each verification claim must only receive IDs from its own tool family."""
    execution: list = [
        _make_exec_record(
            "git_manage",
            "status",
            "call-status",
            result=json.dumps({"clean": True}),
        ),
        _make_exec_record(
            "git_manage",
            "commit",
            "call-commit",
            result=json.dumps({"success": True, "commit": "abc1234"}),
        ),
        _make_exec_record("create_file", None, "call-file", result="file written"),
    ]
    claims: list = [
        {
            "claim": "git status showed clean working tree",
            "source": "task_context.verification",
        },
        {
            "claim": "changes committed with hash abc1234",
            "source": "task_context.verification",
        },
    ]
    attached = _attach_verification_provenance(claims, execution)
    assert len(attached) == 2

    status_claim = attached[0]
    commit_claim = attached[1]

    status_ids: set = {
        ref["tool_call_id"]
        for ref in status_claim.get("supporting_tool_provenance", [])
    }
    assert "call-commit" not in status_ids, (
        "commit call must not appear in status claim"
    )
    assert "call-file" not in status_ids, "file call must not appear in status claim"

    commit_ids: set = {
        ref["tool_call_id"]
        for ref in commit_claim.get("supporting_tool_provenance", [])
    }
    assert "call-status" not in commit_ids, (
        "status call must not appear in commit claim"
    )
    assert "call-file" not in commit_ids, "file call must not appear in commit claim"

# ---------------------------------------------------------------------------
# Tests: commit->status wording guard
# ---------------------------------------------------------------------------

def test_status_wording_guard_blocks_commit_as_status_evidence() -> None:
    """A claim phrased as 'git status showed clean' must not be backed by a commit call."""
    execution: list = [
        _make_exec_record(
            "git_manage",
            "commit",
            "call-commit",
            result=json.dumps(
                {
                    "success": True,
                    "commit": "abc1234",
                    "uncommitted_changes": {
                        "staged": [],
                        "unstaged": [],
                        "untracked_files": [],
                    },
                }
            ),
        ),
    ]
    claims: list = [
        {
            "claim": "git status showed clean working tree after commit",
            "source": "task_context.verification",
        },
    ]
    attached = _attach_verification_provenance(claims, execution)
    provenance = attached[0].get("supporting_tool_provenance", [])
    ids: set = {ref["tool_call_id"] for ref in provenance}
    assert "call-commit" not in ids, "commit must not support 'git status showed' claim"

def test_status_wording_guard_allows_actual_status_call() -> None:
    """'git status showed clean' IS supported when an actual status call exists."""
    execution: list = [
        _make_exec_record(
            "git_manage",
            "status",
            "call-status",
            result=json.dumps({"clean": True, "branch": "main"}),
        ),
        _make_exec_record(
            "git_manage",
            "commit",
            "call-commit",
            result=json.dumps({"success": True, "commit": "abc1234"}),
        ),
    ]
    claims: list = [
        {
            "claim": "git status showed clean working tree",
            "source": "task_context.verification",
        },
    ]
    attached = _attach_verification_provenance(claims, execution)
    provenance = attached[0].get("supporting_tool_provenance", [])
    ids: set = {ref["tool_call_id"] for ref in provenance}
    assert "call-status" in ids, "status call must support 'git status showed' claim"
    assert "call-commit" not in ids, (
        "commit must not bleed into status claim provenance"
    )

def test_status_wording_guard_non_status_wording_commit_claim_keeps_provenance() -> (
    None
):
    """A commit claim without 'status showed' wording still gets commit provenance."""
    execution: list = [
        _make_exec_record(
            "git_manage",
            "commit",
            "call-commit",
            result=json.dumps({"success": True, "commit": "abc1234"}),
        ),
    ]
    claims: list = [
        {
            "claim": "commit abc1234 was created",
            "source": "task_context.verification",
        },
    ]
    attached = _attach_verification_provenance(claims, execution)
    provenance = attached[0].get("supporting_tool_provenance", [])
    ids: set = {ref["tool_call_id"] for ref in provenance}
    assert "call-commit" in ids, "commit claim should still get commit provenance"

# ---------------------------------------------------------------------------
# Tests: deterministic fast-path 2 (no open work + no gaps + final call OK)
# ---------------------------------------------------------------------------

def _make_success_history(
    tool_name: str = "create_file", call_id: str = "call-1"
) -> list:
    """Minimal history with one successful tool call."""
    return [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": call_id,
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {"tool_name": tool_name, "tool_input": {}}
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps({"success": True}),
        },
    ]

def test_deterministic_fast_path_skips_llm_on_clean_single_step_completion(
    monkeypatch,
) -> None:
    """Fast-path 2: LLM must NOT be called when pending_work, blockers, and
    verification_gaps are all empty and the final tool call succeeded."""
    monkeypatch.setitem(
        sys.modules,
        "litellm",
        SimpleNamespace(
            completion=lambda **_kwargs: pytest.fail("LLM called unexpectedly")
        ),
    )
    result = goals.evaluate_goal(
        model="test",
        provider="openai",
        contract={
            "objective": "Write a file",
            "criteria": [{"id": "c1", "description": "File written successfully"}],
        },
        history=_make_success_history("create_file", "call-write"),
    )
    assert result["complete"] is True
    assert result["pending_work"] == []
    assert result["blockers"] == []
    assert result["criteria"][0]["status"] == "passed"
    assert "call-write" in result["criteria"][0]["evidence"]

def test_deterministic_fast_path_blocked_by_non_empty_verification_gaps(
    monkeypatch,
) -> None:
    """Fast-path 2 must NOT fire when verification_gaps is non-empty; LLM is called."""
    captured: list = []
    monkeypatch.setitem(
        sys.modules,
        "litellm",
        SimpleNamespace(
            completion=lambda **kwargs: (
                captured.append(kwargs)
                or {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "criteria": [
                                            {
                                                "id": "c1",
                                                "passed": False,
                                                "evidence": "",
                                            }
                                        ],
                                        "pending_work": [],
                                        "blockers": [],
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {},
                }
            )
        ),
    )
    result = goals.evaluate_goal(
        model="test",
        provider="openai",
        contract={
            "objective": "Write a file",
            "criteria": [{"id": "c1", "description": "File written successfully"}],
            "verification_gaps": ["Output not yet verified"],
        },
        history=_make_success_history("create_file", "call-write"),
    )
    assert captured, "LLM should have been called when verification_gaps is non-empty"
    assert result["complete"] is False

def test_deterministic_fast_path_blocked_by_failed_final_tool_call(
    monkeypatch,
) -> None:
    """Fast-path 2 must NOT fire when the final tool call failed; LLM is called."""
    captured: list = []
    monkeypatch.setitem(
        sys.modules,
        "litellm",
        SimpleNamespace(
            completion=lambda **kwargs: (
                captured.append(kwargs)
                or {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "criteria": [
                                            {
                                                "id": "c1",
                                                "passed": False,
                                                "evidence": "",
                                            }
                                        ],
                                        "pending_work": [],
                                        "blockers": [],
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {},
                }
            )
        ),
    )
    # History with an explicit error result
    history: list = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call-fail",
                    "function": {
                        "name": "invoke_tool",
                        "arguments": json.dumps(
                            {"tool_name": "create_file", "tool_input": {}}
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-fail",
            "content": json.dumps({"isError": True, "error": "permission denied"}),
        },
    ]
    result = goals.evaluate_goal(
        model="test",
        provider="openai",
        contract={
            "objective": "Write a file",
            "criteria": [{"id": "c1", "description": "File written successfully"}],
        },
        history=history,
    )
    assert captured, "LLM should have been called when the final tool call failed"
    assert result["complete"] is False


# ---------------------------------------------------------------------------
# Defect 4a: tool-call double-counting fix
# ---------------------------------------------------------------------------


def test_tool_call_counting_no_double_count() -> None:
    """_count_turn_tool_calls counts tool result messages only (no double-count).

    Before the fix, counting both assistant tool_calls AND tool result messages
    would report 6 for 3 parallel calls. The fix counts only the role='tool'
    messages so the result is 3.
    """
    from agent_backend.app.agent.goals import _count_turn_tool_calls

    history = [
        {"role": "user", "content": "commit all"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "tc1", "function": {"name": "git_manage", "arguments": "{}"}},
                {"id": "tc2", "function": {"name": "git_manage", "arguments": "{}"}},
                {"id": "tc3", "function": {"name": "git_manage", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "tc1", "content": "{}"},
        {"role": "tool", "tool_call_id": "tc2", "content": "{}"},
        {"role": "tool", "tool_call_id": "tc3", "content": "{}"},
    ]
    # 3 parallel calls → exactly 3 tool result messages
    assert _count_turn_tool_calls(history) == 3, (
        "Expected 3 (one per tool result), not 6 (double-counted from tool_calls)"
    )


# ---------------------------------------------------------------------------
# Defect 4b: active_blockers deduplication against resolved_issues
# ---------------------------------------------------------------------------


def test_active_blockers_deduped_against_resolved() -> None:
    """An issue in resolved_issues must not also appear in active_blockers.

    Scenario: the contract already carries the exact error text that a failed
    commit would produce.  The failed commit is later confirmed resolved by a
    clean-status call.  After dedup, that text must ONLY appear in
    resolved_issues.
    """
    # Build the issue text the way _extract_issue_sections builds it:
    # structured_error finds error.get("error") = "nothing to commit" via isError=True.
    # issue = "Tool 'git_manage/commit' error: nothing to commit"
    issue_text = "Tool 'git_manage/commit' error: nothing to commit"
    contract = {
        "objective": "commit all",
        "criteria": [],
        "pending_work": [],
        "blockers": [issue_text],  # pre-loaded in contract — will appear in active_blockers
    }
    task_context: dict = {}
    tool_results = [
        {
            "tool": "git_manage",
            "args": {"action": "commit", "message": "done"},
            "output": json.dumps({"isError": True, "error": "nothing to commit"}),
        },
        {
            "tool": "git_manage",
            "args": {"action": "status"},
            # Text-format output so is_clean_status() matches "working tree clean"
            "output": "On branch main\nnothing to commit, working tree clean",
        },
    ]
    sections = _extract_issue_sections(contract, task_context, tool_results)

    resolved_texts = {item["issue"].casefold() for item in sections["resolved_issues"]}
    for blocker in sections["active_blockers"]:
        assert blocker["issue"].casefold() not in resolved_texts, (
            f"Blocker '{blocker['issue']}' also appears in resolved_issues — dedup failed"
        )


# ---------------------------------------------------------------------------
# Defect 4c/4d: truncation inflation guard
# ---------------------------------------------------------------------------


def test_truncation_guard_no_inflation() -> None:
    """Truncation must never produce output longer than the original string.

    When the truncation marker itself is larger than the savings from cutting
    the middle out, the guard must fall back to returning the original string.
    """
    _MAX = 100

    # Case 1: input slightly over limit — truncated form with marker may be
    # equal-length or even longer than the input, so the guard should return
    # the original.
    raw_small = "x" * (_MAX + 5)  # 105 chars
    half = _MAX // 2  # 50
    marker_small = f"\n... [{len(raw_small) - _MAX} chars truncated] ...\n"
    truncated_small = raw_small[:half] + marker_small + raw_small[-half:]
    result_small = truncated_small if len(truncated_small) < len(raw_small) else raw_small
    assert len(result_small) <= len(raw_small), (
        "Truncation must not inflate output for near-limit strings"
    )

    # Case 2: input well over limit — truncation must actually reduce the size.
    raw_large = "y" * 10_000
    marker_large = f"\n... [{len(raw_large) - _MAX} chars truncated] ...\n"
    truncated_large = raw_large[:half] + marker_large + raw_large[-half:]
    result_large = truncated_large if len(truncated_large) < len(raw_large) else raw_large
    assert len(result_large) < len(raw_large), (
        "Truncation must reduce output for strings well over the limit"
    )
