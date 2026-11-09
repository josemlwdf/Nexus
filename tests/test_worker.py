"""Module documentation."""

from agent_backend.app.agent.mcp_client import MCPClientManager
import agent_backend.app.agent.loop as loop_module
from agent_backend.app.database import (
    create_job,
    create_subagent_job,
    get_job,
    init_db,
    submit_human_response,
    update_job,
)
from agent_backend.app.worker import JobWorkerManager


def _slow_child_target(result_pipe, **kwargs) -> None:  # noqa: ANN001
    import time

    time.sleep(20)
    child = get_job(kwargs["db_path"], kwargs["child_job_id"])
    assert child is not None
    update_job(kwargs["db_path"], child["id"], status="completed", output="finished")
    result_pipe.send({"status": "completed", "output": "finished"})
    result_pipe.close()


def _make_manager(tmp_path) -> tuple:
    """Make manager function."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)

    mcp = MCPClientManager()
    mcp.load({})

    return db_path, JobWorkerManager(db_path=db_path, mcp_client=mcp, worker_count=1)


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


def test_start_reports_interrupted_children_and_resumes_parent(tmp_path, monkeypatch) -> None:
    from threading import Event

    db_path, manager = _make_manager(tmp_path)
    parent = create_job(db_path, prompt="coordinate")
    update_job(db_path, parent["id"], status="running")
    child = create_subagent_job(
        db_path,
        parent_job_id=parent["id"],
        goal="child task",
        selected_categories=["build_test"],
        working_path=str(tmp_path.resolve()),
        thinking_level="medium",
    )
    resumed = Event()

    def run_job(job_id: str) -> None:
        stored = get_job(db_path, job_id)
        child_state = get_job(db_path, child["id"])
        assert stored is not None and stored["status"] == "queued"
        assert child_state is not None and child_state["status"] == "failed"
        assert any("subagent_interrupted_by_backend_restart" in item.get("content", "") for item in stored["history"])
        resumed.set()

    monkeypatch.setattr(manager, "_run_job", run_job)
    manager.start()
    try:
        assert resumed.wait(timeout=2)
    finally:
        manager.stop()


def test_cancelling_parent_terminates_active_child_process(tmp_path, monkeypatch) -> None:
    from threading import Thread
    import time

    db_path, manager = _make_manager(tmp_path)
    manager.subagent_process_target = _slow_child_target
    parent = create_job(db_path, prompt="delegate and cancel")
    child_ids: list[str] = []

    def fake_loop(*, cancellation_checker, spawn_subagent_callback=None, history, **kwargs):  # noqa: ANN001
        del kwargs
        if cancellation_checker():
            return {"status": "cancelled", "history": history, "output": "Stopped by user."}
        if not child_ids:
            receipt = spawn_subagent_callback({
                "goal": "slow child task",
                "categories": [],
                "working_path": str(tmp_path.resolve()),
                "thinking_level": "none",
            })
            child_ids.append(receipt["child_job_id"])
        return {"status": "completed", "history": history, "output": "waiting"}

    monkeypatch.setattr(loop_module, "run_agent_loop", fake_loop)
    thread = Thread(target=manager._run_job, args=(parent["id"],), daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not manager._has_subagents(parent["id"]) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert manager._has_subagents(parent["id"])
    assert manager.cancel_job(parent["id"])
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert get_job(db_path, parent["id"])["status"] == "cancelled"
    assert get_job(db_path, child_ids[0])["status"] == "cancelled"


def test_run_job_marks_completed_for_normal_prompt(tmp_path, monkeypatch) -> None:
    """Test run job marks completed for normal prompt function."""
    monkeypatch.setattr(
        loop_module,
        "completion",
        lambda **_kwargs: {"choices": [{"message": {"content": ""}}]},
    )
    db_path, manager = _make_manager(tmp_path)
    job = create_job(db_path, prompt="normal prompt")

    manager._run_job(job["id"])
    stored = get_job(db_path, job["id"])

    assert stored is not None
    assert stored["status"] == "completed"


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


def test_run_job_marks_awaiting_input_when_marker_present(tmp_path) -> None:
    """Test run job marks awaiting input when marker present function."""
    db_path, manager = _make_manager(tmp_path)
    job = create_job(db_path, prompt="need_input please")

    manager._run_job(job["id"])
    stored = get_job(db_path, job["id"])

    assert stored is not None
    assert stored["status"] == "awaiting_input"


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
        steering_message_consumer=None, scratchpad="", scratchpad_updater=None,
        model_request_recorder=None, history_updater=None, progress_publisher=None, **kwargs,
    ) -> dict:  # noqa: ANN001
        """Fake agent loop function."""
        del prompt, history, llm_providers, mcp_tool_schemas
        del tool_executor, steering_message_consumer, scratchpad, scratchpad_updater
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

    assert observed == {
        "model": "gateway-model",
        "provider": "openai",
        "mcp_tools": [],
    }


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
        steering_message_consumer=None, scratchpad="", scratchpad_updater=None,
        model_request_recorder=None, history_updater=None, progress_publisher=None, **kwargs,
    ) -> dict:  # noqa: ANN001
        """Capture incoming history and return an assistant reply."""
        del prompt, model, provider, mcp_tools, llm_providers
        del mcp_tool_schemas, tool_executor, steering_message_consumer
        del scratchpad, scratchpad_updater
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


def test_scratchpad_persists_across_internal_worker_cycles(
    tmp_path, monkeypatch
) -> None:
    db_path, manager = _make_manager(tmp_path)
    job = create_job(db_path, prompt="first turn")
    seen_scratchpads = []

    def fake_run_agent_loop(*, prompt, history, scratchpad, scratchpad_updater, **kwargs):
        del prompt, kwargs
        seen_scratchpads.append(scratchpad)
        if len(seen_scratchpads) == 1:
            scratchpad_updater("Known fact: this task uses SQLite")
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

    assert seen_scratchpads == ["", "Known fact: this task uses SQLite"]
    stored = get_job(db_path, job["id"])
    assert stored is not None
    assert stored["scratchpad"] == "Known fact: this task uses SQLite"
    assert stored["status"] == "completed"


def test_run_job_restarts_cycle_when_message_arrives_during_final_completion(
    tmp_path, monkeypatch
) -> None:
    db_path, manager = _make_manager(tmp_path)
    job = create_job(db_path, prompt="first turn")
    seen_histories = []

    def fake_run_agent_loop(*, prompt, history, steering_message_consumer, **kwargs):
        del prompt, kwargs, steering_message_consumer
        seen_histories.append(history.copy())
        if len(seen_histories) == 1:
            submit_human_response(db_path, job["id"], "steer during completion")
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
