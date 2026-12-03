"""Module documentation."""

from agent_backend.app.agent.mcp_client import MCPClientManager
import agent_backend.app.agent.loop as loop_module
import agent_backend.app.agent.goals as goals_module
from agent_backend.app.database import (
    create_job,
    get_job,
    init_db,
    submit_human_response,
    update_job,
)
from agent_backend.app.worker import JobWorkerManager


def _make_manager(tmp_path) -> tuple:
    """Make manager function."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)

    mcp = MCPClientManager()
    mcp.load({})

    return db_path, JobWorkerManager(
        db_path=db_path,
        mcp_client=mcp,
        worker_count=1,
        agent_prompts={"agent": "Agent prompt.", "plan": "Plan prompt."},
    )


def test_start_leaves_stored_queued_jobs_until_explicit_enqueue(tmp_path, monkeypatch) -> None:
    """A restart preserves queued jobs; a session enqueue still runs them."""
    from threading import Event

    db_path, manager = _make_manager(tmp_path)
    job = create_job(db_path, prompt="new prompt")
    ran = Event()

    def run_job(job_id: str) -> None:
        stored = get_job(db_path, job_id)
        assert stored is not None
        update_job(db_path, job_id, status="completed", history=stored["history"], output="ok")
        ran.set()

    monkeypatch.setattr(manager, "_run_job", run_job)
    manager.start()
    try:
        assert get_job(db_path, job["id"])["status"] == "queued"

        manager.enqueue(job["id"])
        assert ran.wait(timeout=2)
        assert get_job(db_path, job["id"])["status"] == "completed"
    finally:
        manager.stop()


def test_run_job_marks_completed_for_normal_prompt(tmp_path, monkeypatch) -> None:
    """Test run job marks completed for normal prompt function."""
    monkeypatch.setattr(
        loop_module,
        "completion",
        lambda **_kwargs: {"choices": [{"message": {"content": ""}}]},
    )
    monkeypatch.setattr(goals_module, "evaluate_goal", lambda **kwargs: {
        "criteria": [{**item, "status": "passed", "evidence": "mocked evidence"}
                     for item in kwargs["contract"].get("criteria", [])],
        "pending_work": [], "blockers": [], "complete": True,
    })
    db_path, manager = _make_manager(tmp_path)
    manager.llm_providers = [{"id": "configured-test", "provider": "openai", "model": "gpt-test"}]
    manager.selected_model = "configured-test"
    job = create_job(db_path, prompt="normal prompt")

    manager._run_job(job["id"])
    stored = get_job(db_path, job["id"])

    assert stored is not None
    assert stored["status"] == "completed"


def test_evaluator_blocker_is_terminal_without_pending_question(tmp_path, monkeypatch) -> None:
    """Evaluator blockers persist on a blocked job without pausing for input."""
    from agent_backend.app.agent import goals as goals_module
    from agent_backend.app.agent import loop as loop_module

    monkeypatch.setattr(
        loop_module,
        "completion",
        lambda **_kwargs: {
            "choices": [{"message": {"content": "Done. Anything else?"}}]
        },
    )
    blocker = {"type": "security_policy", "question": "Policy prevents this action."}
    monkeypatch.setattr(
        goals_module,
        "evaluate_goal",
        lambda **_kwargs: {
            "criteria": [], "pending_work": [], "blockers": [blocker], "complete": False
        },
    )
    db_path, manager = _make_manager(tmp_path)
    manager.llm_providers = [{"id": "configured-test", "provider": "openai", "model": "gpt-test"}]
    manager.selected_model = "configured-test"
    job = create_job(db_path, prompt="perform restricted task")

    manager._run_job(job["id"])
    stored = get_job(db_path, job["id"])

    assert stored is not None
    assert stored["status"] == "blocked"
    assert stored["pending_question"] is None
    assert stored["goal_contract"]["blockers"] == [blocker]
    assert stored["goal_contract"]["status"] == "blocked"

def test_evaluator_receives_refreshed_contract_after_recovered_steering(
    tmp_path, monkeypatch
) -> None:
    """A compiled steering spec consumed mid-turn reaches the goal evaluator."""
    from agent_backend.app.agent.task_intake import TaskSpec
    from agent_backend.app.database import update_compiled_turn, update_goal_contract

    db_path, manager = _make_manager(tmp_path)
    manager.llm_providers = [{"id": "configured-test", "provider": "openai", "model": "gpt-test"}]
    manager.selected_model = "configured-test"
    job = create_job(db_path, prompt="commit all")
    # Seed stale work left by the previous turn; the refreshed compile must
    # replace both fields before the evaluator reads the contract.
    contract = get_job(db_path, job["id"])["goal_contract"]
    contract["pending_work"] = [
        "stage the old changes",
        "commit the old changes",
        "write regression tests",
    ]
    contract["blockers"] = ["old staging blocker"]
    update_goal_contract(db_path, job["id"], contract)
    evaluator_contracts: list[dict] = []
    evaluator_histories: list[list[dict]] = []
    contracts_after_steering: list[dict] = []

    def evaluate(**kwargs):
        import copy

        evaluator_contracts.append(copy.deepcopy(kwargs["contract"]))
        evaluator_histories.append(kwargs["history"])
        return {
            "criteria": [
                {**item, "status": "passed", "evidence": "recovered execution"}
                for item in kwargs["contract"].get("criteria", [])
            ],
            "pending_work": [],
            "blockers": [],
            "complete": True,
        }

    monkeypatch.setattr(goals_module, "evaluate_goal", evaluate)

    def fake_run_agent_loop(*, history, steering_message_consumer, **kwargs):
        del kwargs
        objective = "Revise the feature workflow:\n- Add regression tests\n- Preserve backward compatibility"
        # Ingress queues the turn, then attaches the compiled specification
        # beside it (routes.py compiles before the message is consumed).
        submit_human_response(db_path, job["id"], objective)
        active = get_job(db_path, job["id"])["active_task"]
        update_compiled_turn(
            db_path,
            job["id"],
            TaskSpec(
                intent="modify_task",
                goal=objective,
                criteria=[
                    {"description": "Add regression tests"},
                    {"description": "Preserve backward compatibility"},
                ],
                pending_work=["write regression tests"],
            ),
            expected_task_id=active["id"],
            expected_version=int(active["compiled_state"]["version"]),
            running=True,
            message=objective,
            current_state=active["compiled_state"],
        )
        updated_history = history + steering_message_consumer(history)
        contracts_after_steering.append(get_job(db_path, job["id"])["goal_contract"])
        updated_history += [
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "stage-call",
                    "type": "function",
                    "function": {
                        "name": "git_manage",
                        "arguments": '{"action":"add","all":true}',
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "stage-call",
                "content": '{"action":"add","status":"SUCCESS","staged_files":["src/feature.py"]}',
            },
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "commit-call",
                    "type": "function",
                    "function": {
                        "name": "git_manage",
                        "arguments": '{"action":"commit","message":"complete feature workflow"}',
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "commit-call",
                "content": '{"action":"commit","status":"SUCCESS","commit":"abc123"}',
            },
        ]
        return {
            "status": "completed",
            "selected_model": "configured-test",
            "history": updated_history + [{"role": "assistant", "content": "done"}],
            "output": "done",
            "error": None,
        }

    monkeypatch.setattr(loop_module, "run_agent_loop", fake_run_agent_loop)
    manager._run_job(job["id"])

    assert len(evaluator_contracts) == 1
    # consume_steering_messages rebuilds the contract from the applied state, so
    # the previous turn's stale pending work and blockers are gone.
    assert contracts_after_steering[0]["pending_work"] == []
    assert contracts_after_steering[0]["blockers"] == []
    evaluated = evaluator_contracts[0]
    descriptions = [item["description"] for item in evaluated["criteria"]]
    assert "Fulfill objective: commit all" not in descriptions
    assert "Add regression tests" in descriptions
    assert "Preserve backward compatibility" in descriptions
    assert evaluated["pending_work"] == []
    assert evaluated["blockers"] == []
    evidence_history = evaluator_histories[0]
    tool_results = [item for item in evidence_history if item.get("role") == "tool"]
    assert [item["tool_call_id"] for item in tool_results] == ["stage-call", "commit-call"]
    assert '"status":"SUCCESS"' in tool_results[0]["content"]
    assert '"status":"SUCCESS"' in tool_results[1]["content"]


def test_run_job_failure_handles_default_model_without_id(tmp_path, monkeypatch) -> None:
    """A failed job should clean up responsive IDs when providers have no IDs."""
    db_path, manager = _make_manager(tmp_path)
    job = create_job(db_path, prompt="normal prompt")

    def fail_agent_loop(*, history, **_kwargs) -> dict:
        return {
            "status": "failed",
            "history": history,
            "output": None,
            "error": "provider failed",
        }

    monkeypatch.setattr(loop_module, "run_agent_loop", fail_agent_loop)

    manager._run_job(job["id"])
    stored = get_job(db_path, job["id"])

    assert stored is not None
    assert stored["status"] == "failed"


def test_run_job_does_not_pause_for_input_marker(tmp_path, monkeypatch) -> None:
    """Text markers do not pause a job; explicit ask_question calls do."""
    from agent_backend.app.agent import loop as loop_module
    from agent_backend.app.agent import goals as goals_module

    monkeypatch.setattr(
        loop_module,
        "completion",
        lambda **_kwargs: {"choices": [{"message": {"content": "Finished."}}]},
    )
    monkeypatch.setattr(goals_module, "evaluate_goal", lambda **_kwargs: {
        "criteria": [], "pending_work": [], "blockers": [], "complete": True,
    })
    db_path, manager = _make_manager(tmp_path)
    manager.llm_providers = [{"id": "configured-test", "provider": "openai", "model": "gpt-test"}]
    manager.selected_model = "configured-test"
    job = create_job(db_path, prompt="need_input please")

    manager._run_job(job["id"])
    stored = get_job(db_path, job["id"])

    assert stored is not None
    assert stored["status"] == "completed"


def test_run_job_passes_configured_provider_to_agent_loop(
    tmp_path, monkeypatch
) -> None:
    """It should forward the configured llm.provider to the LiteLLM call path."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)

    mcp = MCPClientManager()
    mcp.load({})
    manager = JobWorkerManager(
        db_path=db_path,
        mcp_client=mcp,
        worker_count=1,
        llm_model="gateway-model",
        llm_provider="openai",
    )
    job = create_job(db_path, prompt="normal prompt")

    observed: dict[str, object] = {}

    def _fake_run_agent_loop(
        *, prompt, history, model, provider, mcp_tools,
        llm_providers=None, mcp_tool_schemas=None, tool_executor=None,
        steering_message_consumer=None, scratchpad_updater=None,
        model_request_recorder=None, history_updater=None, progress_publisher=None, **kwargs,
    ) -> dict:  # noqa: ANN001
        """Fake agent loop function."""
        del prompt, history, llm_providers, mcp_tool_schemas
        del tool_executor, steering_message_consumer
        del model_request_recorder
        del history_updater, progress_publisher
        del kwargs
        observed["model"] = model
        observed["provider"] = provider
        observed["mcp_tools"] = mcp_tools
        return {
            "status": "completed",
            "history": [{"role": "assistant", "content": "ok"}],
            "output": "ok",
            "error": None,
        }

    monkeypatch.setattr(loop_module, "run_agent_loop", _fake_run_agent_loop)

    manager._run_job(job["id"])

    assert observed["model"] == "gateway-model"
    assert observed["provider"] == "openai"
    # NativeToolClient always provides native tools; at minimum get_capabilities
    assert isinstance(observed["mcp_tools"], list)
    assert "get_capabilities" in observed["mcp_tools"]


def test_run_job_for_resumed_conversation_sends_full_history_to_agent_loop(
    tmp_path, monkeypatch
) -> None:
    """It should pass all prior messages when continuing a conversation."""
    db_path, manager = _make_manager(tmp_path)
    job = create_job(db_path, prompt="first turn")

    seen_histories: list[list[dict[str, str]]] = []

    def _fake_run_agent_loop(
        *, prompt, history, model, provider, mcp_tools,
        llm_providers=None, mcp_tool_schemas=None, tool_executor=None,
        steering_message_consumer=None, scratchpad_updater=None,
        model_request_recorder=None, history_updater=None, progress_publisher=None, **kwargs,
    ) -> dict:  # noqa: ANN001
        """Capture incoming history and return an assistant reply."""
        del prompt, model, provider, mcp_tools, llm_providers
        del mcp_tool_schemas, tool_executor, steering_message_consumer

        del model_request_recorder
        del history_updater, progress_publisher
        del kwargs
        seen_histories.append(history)
        return {
            "status": "completed",
            "history": history + [{"role": "assistant", "content": "ok"}],
            "output": "ok",
            "error": None,
        }

    monkeypatch.setattr(loop_module, "run_agent_loop", _fake_run_agent_loop)

    manager._run_job(job["id"])
    submit_human_response(db_path, job["id"], "second turn")
    manager._run_job(job["id"])

    assert len(seen_histories) == 2
    assert seen_histories[0] == [{"role": "user", "content": "first turn"}]
    assert seen_histories[1] == [
        {"role": "user", "content": "first turn"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "second turn"},
    ]


def test_compiled_new_objective_reaches_next_model_request(tmp_path, monkeypatch) -> None:
    from agent_backend.app.agent.task_intake import TaskSpec, merge_spec
    from agent_backend.app.database import start_task_episode, update_task_context

    db_path, manager = _make_manager(tmp_path)
    job = create_job(db_path, prompt="first objective")
    requests = []

    def completion(**kwargs):
        requests.append(kwargs)
        return {"choices": [{"message": {"content": "finished"}}]}

    monkeypatch.setattr(loop_module, "completion", completion)
    monkeypatch.setattr(goals_module, "evaluate_goal", lambda **_kwargs: {
        "criteria": [], "pending_work": [], "blockers": [], "complete": True,
    })
    manager._run_job(job["id"])

    stored = get_job(db_path, job["id"])
    context = dict(stored["task_context"])
    context["decisions"] = ["old episode decision"]
    update_task_context(db_path, job["id"], context, 7)
    submit_human_response(db_path, job["id"], "second objective")
    assert start_task_episode(
        db_path,
        job["id"],
        "second objective",
        len(get_job(db_path, job["id"])["history"]),
        compiled_state=merge_spec(
            {},
            TaskSpec(
                intent="new_task",
                goal="second objective",
                criteria=[
                    {
                        "id": "ac_1",
                        "description": "second objective",
                        "status": "pending",
                        "evidence": None,
                    }
                ],
            ),
            version=1,
        ),
    )
    manager._run_job(job["id"])

    request_messages = requests[-1]["messages"]
    injected_context = "\n".join(
        message.get("content", "")
        for message in request_messages
        if message.get("role") in ("system", "user")
    )
    assert "second objective" in injected_context
    assert "old episode decision" not in injected_context
    switched = get_job(db_path, job["id"])
    assert switched["task_context"]["goal"] == "second objective"
    assert switched["task_context"]["decisions"] == []
    assert switched["context_checkpoint"] == 0


def test_run_job_restarts_cycle_when_message_arrives_during_final_completion(
    tmp_path, monkeypatch
) -> None:
    db_path, manager = _make_manager(tmp_path)
    manager.llm_providers = [{"id": "configured-test", "provider": "openai", "model": "gpt-test",
                              "api_key": "configured-key", "base_url": "https://llm.example/v1"}]
    manager.selected_model = "configured-test"
    evaluation_calls = []
    def evaluate(**kwargs):
        evaluation_calls.append(kwargs)
        return {
            "criteria": [{**item, "status": "passed", "evidence": "mocked evidence"}
                         for item in kwargs["contract"].get("criteria", [])],
            "pending_work": [], "blockers": [], "complete": True,
        }
    monkeypatch.setattr(goals_module, "evaluate_goal", evaluate)
    job = create_job(db_path, prompt="first turn")
    seen_histories = []

    def fake_run_agent_loop(*, prompt, history, steering_message_consumer, **kwargs):
        del prompt, kwargs, steering_message_consumer
        seen_histories.append(history.copy())
        if len(seen_histories) == 1:
            submit_human_response(db_path, job["id"], "steer during completion")
            return {
                "status": "completed",
                "selected_model": "configured-test",
                "history": history + [{"role": "assistant", "content": "first answer"}],
                "output": "first answer",
                "error": None,
            }
        # A turn with tool evidence is evaluated; a zero-tool turn with text
        # output is short-circuited as conversational and never reaches the
        # evaluator.
        return {
            "status": "completed",
            "selected_model": "configured-test",
            "history": history + [
                {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "commit-call",
                        "type": "function",
                        "function": {
                            "name": "git_manage",
                            "arguments": '{"action":"commit","message":"second answer"}',
                        },
                    }],
                },
                {
                    "role": "tool",
                    "tool_call_id": "commit-call",
                    "content": '{"action":"commit","status":"SUCCESS","commit":"abc123"}',
                },
                {"role": "assistant", "content": "second answer"},
            ],
            "output": "second answer",
            "error": None,
        }

    monkeypatch.setattr(loop_module, "run_agent_loop", fake_run_agent_loop)

    manager._run_job(job["id"])

    assert len(seen_histories) == 2
    assert seen_histories[1] == [
        {"role": "user", "content": "first turn"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "steer during completion"},
    ]
    stored = get_job(db_path, job["id"])
    assert stored is not None
    assert stored["status"] == "completed"
    assert stored["output"] == "second answer"
    assert evaluation_calls[0]["model"] == "gpt-test"
    assert evaluation_calls[0]["provider"] == "openai"
    assert evaluation_calls[0]["api_key"] == "configured-key"
    assert evaluation_calls[0]["api_base"] == "https://llm.example/v1"


def test_first_main_request_allowance_survives_worker_loop_reentry(
    tmp_path, monkeypatch
) -> None:
    db_path, manager = _make_manager(tmp_path)
    job = create_job(db_path, prompt="first turn")
    pending_values = []

    def fake_run_agent_loop(
        *, history, first_main_request_pending, model_request_recorder, **kwargs
    ):
        del kwargs
        pending_values.append(first_main_request_pending)
        if len(pending_values) == 1:
            # Simulate the model request recording performed by run_agent_loop.
            model_request_recorder({
                "model": "openai/test",
                "messages": [{"role": "user", "content": "first turn"}],
                "request_type": "main_agent",
            })
            submit_human_response(db_path, job["id"], "continue")
            return {
                "status": "completed",
                "history": history + [{"role": "assistant", "content": "first answer"}],
                "output": "first answer",
                "error": None,
            }
        return {
            "status": "completed",
            "history": history + [{"role": "assistant", "content": "second answer"}],
            "output": "second answer",
            "error": None,
        }

    monkeypatch.setattr(loop_module, "run_agent_loop", fake_run_agent_loop)
    manager._run_job(job["id"])

    assert pending_values == [True, False]


def test_agent_thinking_level_selection_survives_worker_loop_reentry(tmp_path, monkeypatch) -> None:
    db_path, manager = _make_manager(tmp_path)
    job = create_job(db_path, prompt="first turn", thinking_level="high", mode="agent")
    observed = []

    def fake_run_agent_loop(
        *, history, thinking_level, thinking_level_updater,
        first_main_request_pending, model_request_recorder, **kwargs,
    ):
        del kwargs
        observed.append((thinking_level, first_main_request_pending))
        if len(observed) == 1:
            # The creation value is ignored, then a tool selection is persisted.
            assert thinking_level is None
            thinking_level_updater("low")
            model_request_recorder({
                "model": "openai/test", "messages": [], "request_type": "main_agent",
            })
            submit_human_response(db_path, job["id"], "continue")
            return {
                "status": "completed",
                "history": history + [{"role": "assistant", "content": "first answer"}],
                "output": "first answer", "error": None,
            }
        return {
            "status": "completed",
            "history": history + [{"role": "assistant", "content": "second answer"}],
            "output": "second answer", "error": None,
        }

    monkeypatch.setattr(loop_module, "run_agent_loop", fake_run_agent_loop)
    manager._run_job(job["id"])
    assert observed == [(None, True), ("low", False)]


def test_run_job_uses_selected_entry_first_and_persists_successful_fallback(
    tmp_path, monkeypatch
) -> None:
    import json

    db_path = str(tmp_path / "jobs.db")
    config_path = tmp_path / "config.json"
    init_db(db_path)
    config_path.write_text(json.dumps({"llm": [
        {"id": "one", "provider": "openai", "model": "first"},
        {"id": "two", "provider": "anthropic", "model": "second"},
    ], "selected_model": "two"}), encoding="utf-8")
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "prompts.md").write_text(
        "## agent\nAgent prompt.\n\n## plan\nPlan prompt.\n",
        encoding="utf-8",
    )
    mcp = MCPClientManager()
    mcp.load({})
    manager = JobWorkerManager(
        db_path=db_path, mcp_client=mcp, worker_count=1,
        llm_providers=[
            {"id": "one", "provider": "openai", "model": "first"},
            {"id": "two", "provider": "anthropic", "model": "second"},
        ], selected_model="two", config_path=str(config_path),
    )
    job = create_job(db_path, prompt="normal prompt")
    observed = {}

    def run_loop(**kwargs):
        observed["ids"] = [entry["id"] for entry in kwargs["llm_providers"]]
        return {"status": "completed", "history": [], "output": "ok",
                "error": None, "selected_model": "one", "selected_model_fallback": True}

    monkeypatch.setattr(loop_module, "run_agent_loop", run_loop)
    manager._run_job(job["id"])
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    assert observed["ids"] == ["two", "one"]
    assert manager.selected_model == "one"
    assert saved["selected_model"] == "one"
    assert [entry["model"] for entry in saved["llm"]] == ["first", "second"]


def test_model_refreshed_on_each_outer_loop_iteration(tmp_path, monkeypatch) -> None:
    """Model change between outer loop iterations must be picked up on the next iteration.

    Regression test for the bug where the model snapshot was captured once
    before the ``while True`` loop, so stopping a job, changing the model,
    and resuming would still use the original model.
    """
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    mcp = MCPClientManager()
    mcp.load({})
    # Provide two providers so set_model_id can switch between them.
    manager = JobWorkerManager(
        db_path=db_path,
        mcp_client=mcp,
        worker_count=1,
        llm_model="nvidia/nemotron-ultra",
        llm_provider="openai",
        llm_providers=[
            {"id": "nemotron", "provider": "openai", "model": "nvidia/nemotron-ultra"},
            {"id": "codex", "provider": "openai", "model": "openai/codex-mini"},
        ],
        selected_model="nemotron",
    )
    job = create_job(db_path, prompt="do something")

    captured_models: list[str] = []
    call_count = 0

    def fake_run_agent_loop(*, history, model, **kwargs):
        nonlocal call_count
        del kwargs
        captured_models.append(model)
        call_count += 1
        if call_count == 1:
            # Simulate user changing model mid-job then sending a steer message
            # so the outer loop continues.
            manager.set_model_id("codex")
            submit_human_response(db_path, job["id"], "continue with new model")
            return {
                "status": "completed",
                "history": history + [{"role": "assistant", "content": "first"}],
                "output": "first",
                "error": None,
            }
        # Second iteration — should now use 'codex'.
        return {
            "status": "completed",
            "history": history + [{"role": "assistant", "content": "second"}],
            "output": "second",
            "error": None,
        }

    monkeypatch.setattr(loop_module, "run_agent_loop", fake_run_agent_loop)
    manager._run_job(job["id"])

    assert call_count == 2, "Expected two iterations of the outer loop"
    assert captured_models[0] == "nvidia/nemotron-ultra", "First iteration must use original model"
    assert captured_models[1] == "openai/codex-mini", "Second iteration must use the updated model"


def test_worker_shutdown_closes_conversation_mcp(tmp_path) -> None:
    _, manager = _make_manager(tmp_path)

    class Session:
        closed = False

        def close(self):
            self.closed = True

    session = Session()
    manager._conversation_mcp["conversation"] = session
    manager.stop()
    assert session.closed
    assert manager._conversation_mcp == {}


def test_consume_steering_preserves_task_context_for_followup(tmp_path, monkeypatch) -> None:
    """Consuming compiled steering overrides stale in-flight context writes."""
    from agent_backend.app.agent.task_intake import TaskSpec
    from agent_backend.app.database import (
        update_compiled_turn,
        update_session_context,
        update_task_context,
    )

    db_path, manager = _make_manager(tmp_path)
    job = create_job(db_path, prompt="initial goal")
    stored = get_job(db_path, job["id"])
    stale = dict(stored["task_context"])
    stale.update({"goal": "initial goal", "acceptance_criteria": ["old criterion"],
                  "decisions": ["keep this"], "project_facts": ["existing fact"]})
    update_task_context(db_path, job["id"], stale, 1)

    def fake_run_agent_loop(*, history, steering_message_consumer, task_context_provider, **_kwargs):
        steer = "commit the new changes"
        submit_human_response(db_path, job["id"], steer)
        active = get_job(db_path, job["id"])["active_task"]
        update_compiled_turn(
            db_path,
            job["id"],
            TaskSpec(
                intent="modify_task",
                goal=steer,
                criteria=[{"description": steer}],
                decisions=["keep this"],
                project_facts=["existing fact"],
            ),
            expected_task_id=active["id"],
            expected_version=int(active["compiled_state"]["version"]),
            running=True,
            message=steer,
            current_state=active["compiled_state"],
        )
        # Model an in-flight context write that restores the previous turn's fields.
        update_task_context(db_path, job["id"], stale, 2)
        update_session_context(db_path, job["id"], {"project_facts": ["session fact"]})
        consumed = steering_message_consumer(history)
        assert len(consumed) == 1
        stored = get_job(db_path, job["id"])
        assert stored["task_context"]["goal"] == steer
        assert stored["task_context"]["acceptance_criteria"] == [steer]
        assert stored["task_context"]["decisions"] == ["keep this"]
        # Session-scoped facts are untouched by steering.
        assert stored["session_context"]["project_facts"] == ["session fact"]
        model_context, _checkpoint = task_context_provider()
        assert model_context["goal"] == steer
        assert model_context["acceptance_criteria"] == [steer]
        return {"status": "completed", "history": history + consumed, "output": "done"}

    monkeypatch.setattr(loop_module, "run_agent_loop", fake_run_agent_loop)
    manager._run_job(job["id"])
    manager.stop()


def test_run_job_agent_mode_wires_loop_without_subagent_kwargs(
    tmp_path, monkeypatch
) -> None:
    """Agent mode runs the loop with a job-scoped subagent runtime and no
    process-spawning subagent kwargs (is_parent_agent, spawn_subagent_callback,
    subagent_process_target, ...)."""
    db_path, manager = _make_manager(tmp_path)
    manager.llm_providers = [
        {"id": "configured-test", "provider": "openai", "model": "gpt-test"}
    ]
    manager.selected_model = "configured-test"
    job = create_job(db_path, prompt="do the work", mode="agent")
    observed: dict = {}
    from agent_backend.app.tools.lib.utils.subagents import current_state

    def run_loop(**kwargs):
        observed.update(kwargs)
        # The worker enters a job-scoped subagent runtime around the loop.
        state = current_state()
        observed["subagent_state"] = state
        return {
            "status": "completed",
            "history": kwargs["history"] + [{"role": "assistant", "content": "done"}],
            "output": "done",
            "error": None,
        }

    monkeypatch.setattr(loop_module, "run_agent_loop", run_loop)
    monkeypatch.setattr(
        goals_module,
        "evaluate_goal",
        lambda **_kwargs: {
            "criteria": [],
            "pending_work": [],
            "blockers": [],
            "complete": True,
        },
    )

    manager._run_job(job["id"])

    stored = get_job(db_path, job["id"])
    assert stored is not None and stored["status"] == "completed"
    for removed in (
        "is_parent_agent",
        "allow_subagents",
        "spawn_subagent_callback",
        "defer_user_messages_pending",
        "wait_for_result_pending",
        "execution_registry_callback",
        "execution_registry_conversation_id",
        "coordinator_working_path",
    ):
        assert removed not in observed
    # The loop runs inside a job-scoped subagent runtime with a sampling fn.
    assert observed["mode"] == "agent"
    assert observed["subagent_state"].job_id == job["id"]
    assert observed["subagent_state"].sampling_fn is not None
