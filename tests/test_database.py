"""Module documentation."""

from agent_backend.app.database import (
    consume_steering_messages,
    create_job,
    finalize_job_or_continue,
    get_job,
    init_db,
    list_jobs_by_status,
    list_model_requests,
    record_model_request,
    submit_human_response,
    update_job,
    update_job_scratchpad,
)


def test_create_and_get_job_roundtrip(tmp_path) -> None:
    """Test create and get job roundtrip function."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)

    created = create_job(db_path, prompt="p1")
    fetched = get_job(db_path, created["id"])

    assert fetched is not None
    assert fetched["id"] == created["id"]
    assert fetched["status"] == "queued"
    assert fetched["history"][0]["content"] == "p1"
    assert fetched["context_checkpoint"] == 0
    assert fetched["task_context"]["facts"] == []


def test_submit_human_response_state_checks(tmp_path) -> None:
    """Test submit human response state checks function."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)

    created = create_job(db_path, prompt="p2")

    try:
        submit_human_response(db_path, created["id"], "details")
        raise AssertionError("Expected ValueError when job is still in progress")
    except ValueError as exc:
        assert str(exc) == "job_not_resumable"

    update_job(
        db_path,
        created["id"],
        status="awaiting_input",
        history=[{"role": "user", "content": "p2"}],
    )
    updated = submit_human_response(db_path, created["id"], "details")

    assert updated is not None
    assert updated["status"] == "queued"
    assert updated["history"][-1] == {"role": "user", "content": "details"}


def test_submit_human_response_allows_resuming_completed_job(tmp_path) -> None:
    """It should append user input when the prior run has already completed."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)

    created = create_job(db_path, prompt="p3")
    update_job(
        db_path,
        created["id"],
        status="completed",
        history=[
            {"role": "user", "content": "p3"},
            {"role": "assistant", "content": "done"},
        ],
    )

    resumed = submit_human_response(db_path, created["id"], "follow-up")

    assert resumed is not None
    assert resumed["status"] == "queued"
    assert resumed["history"][-1] == {"role": "user", "content": "follow-up"}


def test_submit_question_answer_completes_tool_exchange(tmp_path) -> None:
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    created = create_job(db_path, prompt="pick")
    call_history = [{"role": "user", "content": "pick"}, {"role": "assistant", "tool_calls": [{"id": "call-1"}]}]
    update_job(db_path, created["id"], status="awaiting_input", history=call_history,
               pending_question={"question": "Pick?", "options": ["A"], "recommended": "A"},
               pending_tool_call_id="call-1")
    resumed = submit_human_response(db_path, created["id"], "A")
    assert resumed is not None
    assert resumed["pending_question"] is None
    assert resumed["history"][-2] == {"role": "tool", "tool_call_id": "call-1", "content": "A"}
    event_group = resumed["history"][-1]
    assert event_group["system_type"] == "tool_usage"
    assert event_group["events"] == [{
        "tool_call_id": "call-1",
        "name": "ask_question",
        "arguments": {},
        "status": "SUCCESS",
    }]


def test_running_job_queues_and_consumes_steering_messages_in_order(tmp_path) -> None:
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    created = create_job(db_path, prompt="start")
    initial_history = [{"role": "user", "content": "start"}]
    update_job(db_path, created["id"], status="running", history=initial_history)

    first = submit_human_response(db_path, created["id"], "first steering")
    second = submit_human_response(db_path, created["id"], "second steering")

    assert first is not None
    assert first["status"] == "running"
    assert first["steering_queued"] is True
    assert first["history"] == initial_history
    assert second is not None
    assert second["status"] == "running"

    added = consume_steering_messages(db_path, created["id"], initial_history)

    assert added == [
        {"role": "user", "content": "first steering"},
        {"role": "user", "content": "second steering"},
    ]
    stored = get_job(db_path, created["id"])
    assert stored is not None
    assert stored["history"] == initial_history + added
    assert consume_steering_messages(db_path, created["id"], stored["history"]) == []


def test_finalizing_running_job_continues_for_late_steering(tmp_path) -> None:
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    created = create_job(db_path, prompt="start")
    update_job(db_path, created["id"], status="running")
    submit_human_response(db_path, created["id"], "late steering")
    completed_history = [
        {"role": "user", "content": "start"},
        {"role": "assistant", "content": "first answer"},
    ]

    should_continue, continued_history = finalize_job_or_continue(
        db_path,
        created["id"],
        status="completed",
        history=completed_history,
        output="first answer",
        error=None,
    )

    assert should_continue is True
    assert continued_history == completed_history + [
        {"role": "user", "content": "late steering"}
    ]
    stored = get_job(db_path, created["id"])
    assert stored is not None
    assert stored["status"] == "running"
    assert stored["history"] == continued_history

    should_continue, _ = finalize_job_or_continue(
        db_path,
        created["id"],
        status="completed",
        history=continued_history + [{"role": "assistant", "content": "second answer"}],
        output="second answer",
        error=None,
    )
    assert should_continue is False
    assert get_job(db_path, created["id"])["status"] == "completed"


def test_finalizing_question_turn_uses_late_steering_as_tool_reply(tmp_path) -> None:
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    created = create_job(db_path, prompt="pick")
    update_job(db_path, created["id"], status="running")
    submit_human_response(db_path, created["id"], "A")
    question_history = [
        {"role": "user", "content": "pick"},
        {"role": "assistant", "tool_calls": [{"id": "call-1"}]},
    ]

    should_continue, continued_history = finalize_job_or_continue(
        db_path,
        created["id"],
        status="awaiting_input",
        history=question_history,
        output="Pick?",
        error=None,
        pending_question={"question": "Pick?"},
        pending_tool_call_id="call-1",
    )

    assert should_continue is True
    assert continued_history[-2] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": "A",
    }
    assert continued_history[-1]["events"][0]["tool_call_id"] == "call-1"


def test_init_db_migrates_existing_jobs_table(tmp_path) -> None:
    import sqlite3

    db_path = str(tmp_path / "legacy.db")
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, status TEXT NOT NULL, prompt TEXT NOT NULL, history TEXT, output TEXT, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
    init_db(db_path)
    created = create_job(db_path, "legacy")
    assert get_job(db_path, created["id"])["pending_question"] is None
    assert get_job(db_path, created["id"])["scratchpad"] == ""


def test_thinking_level_survives_creation_retrieval_and_resume(tmp_path) -> None:
    db_path = str(tmp_path / "thinking.db")
    init_db(db_path)
    created = create_job(db_path, "thinking task", thinking_level="high")
    assert get_job(db_path, created["id"])["thinking_level"] == "high"

    update_job(db_path, created["id"], status="awaiting_input")
    resumed = submit_human_response(db_path, created["id"], "continue")
    assert resumed["thinking_level"] == "high"
    assert get_job(db_path, created["id"])["thinking_level"] == "high"


def test_init_db_migrates_legacy_thinking_level_to_default(tmp_path) -> None:
    import sqlite3

    db_path = str(tmp_path / "legacy-thinking.db")
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, status TEXT NOT NULL, prompt TEXT NOT NULL, history TEXT, output TEXT, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
        conn.execute("INSERT INTO jobs VALUES ('legacy', 'completed', 'old', '[]', NULL, NULL, 'now', 'now')")
    init_db(db_path)
    assert get_job(db_path, "legacy")["thinking_level"] is None


def test_job_scratchpad_persists_and_can_be_cleared(tmp_path) -> None:
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    created = create_job(db_path, "task")

    update_job_scratchpad(db_path, created["id"], "Known facts: SQLite")
    assert get_job(db_path, created["id"])["scratchpad"] == "Known facts: SQLite"

    update_job_scratchpad(db_path, created["id"], "")
    assert get_job(db_path, created["id"])["scratchpad"] == ""

    try:
        update_job_scratchpad(db_path, "missing-job", "notes")
    except ValueError as exc:
        assert str(exc) == "job_not_found"
    else:
        raise AssertionError("Expected missing-job scratchpad update to fail")


def test_list_jobs_by_status(tmp_path) -> None:
    """Test list jobs by status function."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)

    a = create_job(db_path, prompt="a")
    b = create_job(db_path, prompt="b")

    update_job(db_path, b["id"], status="completed")

    queued_ids = list_jobs_by_status(db_path, status="queued")
    completed_ids = list_jobs_by_status(db_path, status="completed")

    assert a["id"] in queued_ids
    assert b["id"] in completed_ids


def test_model_requests_are_recorded_in_order_and_deleted_with_job(tmp_path) -> None:
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    job = create_job(db_path, "request snapshot test")
    first = {
        "model": "openai/first",
        "messages": [{"role": "user", "content": "first"}],
    }
    second = {
        "model": "openai/second",
        "messages": [{"role": "user", "content": "second"}],
    }

    record_model_request(db_path, job["id"], first["model"], first)
    record_model_request(db_path, job["id"], second["model"], second)

    assert list_model_requests(db_path, job["id"]) == [first, second]

    from agent_backend.app.database import delete_job

    assert delete_job(db_path, job["id"])
    assert list_model_requests(db_path, job["id"]) == []


def test_subagent_job_persists_execution_parameters_and_parent_relation(tmp_path) -> None:
    from agent_backend.app.database import create_subagent_job, list_subagent_jobs
    from pathlib import Path

    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    parent = create_job(db_path, "coordinate")
    child = create_subagent_job(
        db_path,
        parent_job_id=parent["id"],
        goal="inspect the project",
        selected_categories=["file_management", "terminal"],
        working_path=str(Path(tmp_path).resolve()),
        thinking_level="high",
    )

    fetched = get_job(db_path, child["id"])
    assert fetched["parent_job_id"] == parent["id"]
    assert fetched["selected_categories"] == ["file_management", "terminal"]
    assert fetched["working_path"] == str(Path(tmp_path).resolve())
    assert fetched["thinking_level"] == "high"
    assert fetched["history"] == [{"role": "user", "content": "inspect the project"}]
    assert [item["id"] for item in list_subagent_jobs(db_path, parent["id"])] == [child["id"]]


def test_subagent_creation_rejects_invalid_parameters(tmp_path) -> None:
    from agent_backend.app.database import create_subagent_job

    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    parent = create_job(db_path, "coordinate")
    base = dict(parent_job_id=parent["id"], goal="work", selected_categories=[],
                working_path=str(tmp_path.resolve()), thinking_level="low")
    for update, error in [
        ({"working_path": "relative/path"}, "working_path_must_be_absolute"),
        ({"thinking_level": "ultra"}, "invalid_thinking_level"),
        ({"selected_categories": ["ok", 4]}, "invalid_selected_categories"),
        ({"goal": "  "}, "subagent_goal_required"),
    ]:
        try:
            create_subagent_job(db_path, **{**base, **update})
        except ValueError as exc:
            assert str(exc) == error
        else:
            raise AssertionError(f"expected {error}")


def test_interrupted_subagents_are_failed_and_summaries_append_once(tmp_path) -> None:
    from agent_backend.app.database import (
        append_subagent_summary,
        create_subagent_job,
        mark_interrupted_subagents_failed,
    )

    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    parent = create_job(db_path, "coordinate")
    child = create_subagent_job(
        db_path, parent_job_id=parent["id"], goal="do work", selected_categories=[],
        working_path=str(tmp_path.resolve()), thinking_level="medium",
    )
    update_job(db_path, child["id"], status="running")
    interrupted = mark_interrupted_subagents_failed(db_path)
    assert interrupted == [{
        "id": child["id"], "parent_job_id": parent["id"], "status": "failed",
        "error": "subagent_interrupted_by_backend_restart",
    }]
    assert get_job(db_path, child["id"])["status"] == "failed"
    assert append_subagent_summary(db_path, parent["id"], child["id"], "interrupted")
    assert not append_subagent_summary(db_path, parent["id"], child["id"], "duplicate")
    stored_parent = get_job(db_path, parent["id"])
    assert stored_parent["status"] == "queued"
    assert stored_parent["history"][-1]["content"].endswith("interrupted")
