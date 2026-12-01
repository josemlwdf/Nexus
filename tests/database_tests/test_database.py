"""Module documentation."""

import json
import sqlite3

from agent_backend.app.database import (
    cancel_pending_question,
    classify_and_maybe_start_task,
    consume_steering_messages,
    create_job,
    finalize_job_or_continue,
    get_job,
    has_main_agent_model_request,
    init_db,
    list_jobs_by_status,
    list_model_requests,
    record_model_request,
    submit_human_response,
    update_job,
    update_task_context,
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
    assert fetched["task_context"]["project_facts"] == []
    assert "workspace" not in fetched["task_context"]
    assert fetched["session_context"]["workspace"] == "/"

def test_new_task_episode_sets_goal_and_followup_keeps_episode(tmp_path) -> None:
    """Test new task episode sets goal and followup keeps episode function."""
    db_path = str(tmp_path / "episodes.db")
    init_db(db_path)
    job = create_job(db_path, prompt="old objective")
    update_task_context(
        db_path,
        job["id"],
        {**job["task_context"], "goal": "old objective", "decisions": ["old"]},
        4,
    )
    assert not classify_and_maybe_start_task(
        db_path, job["id"], "continue old work", lambda *_: False
    )
    retained = get_job(db_path, job["id"])
    assert retained["task_context"]["decisions"] == ["old"]
    assert classify_and_maybe_start_task(
        db_path, job["id"], "new objective", lambda *_: True
    )
    fresh = get_job(db_path, job["id"])
    assert fresh["task_context"]["goal"] == "new objective"
    assert fresh["task_context"]["decisions"] == []
    assert fresh["context_checkpoint"] == 0

def test_init_db_migrates_existing_jobs_to_agent_mode(tmp_path) -> None:
    """Test init db migrates existing jobs to agent mode function."""
    db_path = str(tmp_path / "legacy.db")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE jobs (id TEXT PRIMARY KEY, status TEXT NOT NULL, prompt TEXT NOT NULL, history TEXT, output TEXT, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "legacy-id",
                "completed",
                "old",
                '[{"role":"user","content":"old"}]',
                "done",
                None,
                "2020-01-01",
                "2020-01-01",
            ),
        )
    init_db(db_path)
    migrated = get_job(db_path, "legacy-id")
    assert migrated is not None
    assert migrated["mode"] == "agent"
    assert migrated["goal_contract"]["objective"] == "old"
    assert migrated["active_task"]["goal_contract"] == migrated["goal_contract"]

def test_update_job_does_not_persist_internal_control_guidance(tmp_path) -> None:
    """Test update job does not persist internal control guidance function."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    job = create_job(db_path, prompt="keep this conversation")
    notice: str = (
        "Your assistant reply was deferred while a subagent is still running. "
        "Continue using tools if useful; reply after deferred subagents finish."
    )
    history: list = [
        {"role": "user", "content": "keep this message"},
        {"role": "system", "content": notice, "internal": True},
        {"role": "system", "content": "transient control", "internal_control": True},
        {"role": "assistant", "content": "keep this answer"},
    ]

    update_job(db_path, job["id"], status="running", history=history)

    stored = get_job(db_path, job["id"])
    assert stored is not None
    assert stored["history"] == [history[0], history[3]]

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
    """Test submit question answer completes tool exchange function."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    created = create_job(db_path, prompt="pick")
    call_history: list = [
        {"role": "user", "content": "pick"},
        {"role": "assistant", "tool_calls": [{"id": "call-1"}]},
    ]
    update_job(
        db_path,
        created["id"],
        status="awaiting_input",
        history=call_history,
        pending_question={"question": "Pick?", "options": ["A"], "recommended": "A"},
        pending_tool_call_id="call-1",
    )
    resumed = submit_human_response(db_path, created["id"], "A")
    assert resumed is not None
    assert resumed["pending_question"] is None
    assert resumed["history"][-2] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": "A",
    }
    event_group = resumed["history"][-1]
    assert event_group["system_type"] == "tool_usage"
    assert event_group["events"] == [
        {
            "tool_call_id": "call-1",
            "name": "ask_question",
            "arguments": {},
            "status": "SUCCESS",
        }
    ]

def test_cancel_pending_question_removes_only_pending_call(tmp_path) -> None:
    """Test cancel pending question removes only pending call function."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    created = create_job(db_path, prompt="pick")
    call_history: list = [
        {"role": "user", "content": "pick"},
        {"role": "assistant", "content": "Before question"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "ask_question", "arguments": "{}"},
                }
            ],
        },
    ]
    update_job(
        db_path,
        created["id"],
        status="awaiting_input",
        history=call_history,
        pending_question={"question": "Pick?", "options": ["A"]},
        pending_tool_call_id="call-1",
    )
    updated = cancel_pending_question(db_path, created["id"])
    assert updated is not None and updated["status"] == "queued"
    assert updated["history"] == call_history[:2] + [
        {
            "role": "system",
            "content": "The user cancelled the pending question without answering it. Continue without inferring or inventing an answer.",
        }
    ]
    assert updated["pending_question"] is None
    assert updated["pending_tool_call_id"] is None

def test_cancel_pending_question_requires_awaiting_input(tmp_path) -> None:
    """Test cancel pending question requires awaiting input function."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    created = create_job(db_path, prompt="pick")
    assert cancel_pending_question(db_path, "missing") is None
    import pytest

    with pytest.raises(ValueError, match="job_not_awaiting_input"):
        cancel_pending_question(db_path, created["id"])

def test_running_job_queues_and_consumes_steering_messages_in_order(tmp_path) -> None:
    """Test running job queues and consumes steering messages in order function."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    created = create_job(db_path, prompt="start")
    initial_history: list = [{"role": "user", "content": "start"}]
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
    """Test finalizing running job continues for late steering function."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    created = create_job(db_path, prompt="start")
    update_job(db_path, created["id"], status="running")
    submit_human_response(db_path, created["id"], "late steering")
    completed_history: list = [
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
    """Test finalizing question turn uses late steering as tool reply function."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    created = create_job(db_path, prompt="pick")
    update_job(db_path, created["id"], status="running")
    submit_human_response(db_path, created["id"], "A")
    question_history: list = [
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
    """Test init db migrates existing jobs table function."""
    import sqlite3

    db_path = str(tmp_path / "legacy.db")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE jobs (id TEXT PRIMARY KEY, status TEXT NOT NULL, prompt TEXT NOT NULL, history TEXT, output TEXT, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
    init_db(db_path)
    created = create_job(db_path, "legacy")
    assert get_job(db_path, created["id"])["pending_question"] is None
    assert "scratchpad" not in get_job(db_path, created["id"])
    assert get_job(db_path, created["id"])["parent_status"] == "active"
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1
        assert conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='execution_registry'"
        ).fetchone()
        assert conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='execution_registry_history'"
        ).fetchone()

def test_migration_folds_scratchpad_and_legacy_context_into_canonical_state(
    tmp_path,
) -> None:
    """Test migration folds scratchpad and legacy context into canonical state function."""
    db_path = str(tmp_path / "legacy-context.db")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE jobs (id TEXT PRIMARY KEY,status TEXT NOT NULL,prompt TEXT NOT NULL,history TEXT,output TEXT,error TEXT,scratchpad TEXT NOT NULL DEFAULT '',task_context TEXT NOT NULL DEFAULT '{}',created_at TEXT NOT NULL,updated_at TEXT NOT NULL)"
        )
        legacy: dict = {
            "goal": "build dashboard",
            "facts": ["Flask app"],
            "decisions": ["Use SQL"],
            "constraints": ["Retain current routes"],
            "acceptance_criteria": ["List dashboards"],
            "summaries": [{"facts": ["old directory listing"]}],
        }
        conn.execute(
            "INSERT INTO jobs(id,status,prompt,scratchpad,task_context,created_at,updated_at) VALUES('j','completed','p','SQLite is used',?,?,?)",
            (json.dumps(legacy), "now", "now"),
        )
    init_db(db_path)
    job = get_job(db_path, "j")
    assert job["task_context"]["goal"] == "build dashboard"
    assert job["task_context"]["project_facts"] == ["Flask app", "SQLite is used"]
    assert job["session_context"]["project_facts"] == ["Flask app", "SQLite is used"]
    assert job["active_task"]["objective"] == "build dashboard"
    assert job["active_task"]["task_context"]["decisions"] == ["Use SQL"]
    assert job["active_task"]["task_context"]["constraints"] == [
        "Retain current routes"
    ]
    assert job["goal_contract"]["criteria"][0]["description"] == "List dashboards"
    assert job["active_task"]["task_context"]["project_facts"] == []
    assert job["task_history"] == []
    assert "summaries" not in job["task_context"]
    assert "scratchpad" not in job
    with sqlite3.connect(db_path) as conn:
        assert "scratchpad" not in {
            row[1] for row in conn.execute("PRAGMA table_info(jobs)")
        }

def test_thinking_level_survives_creation_retrieval_and_resume(tmp_path) -> None:
    """Test thinking level survives creation retrieval and resume function."""
    db_path = str(tmp_path / "thinking.db")
    init_db(db_path)
    created = create_job(db_path, "thinking task", thinking_level="high")
    assert get_job(db_path, created["id"])["thinking_level"] == "high"
    update_job(db_path, created["id"], status="awaiting_input")
    resumed = submit_human_response(db_path, created["id"], "continue")
    assert resumed["thinking_level"] == "high"
    assert get_job(db_path, created["id"])["thinking_level"] == "high"

def test_agent_creation_level_is_preserved_but_tool_selection_is_persisted(
    tmp_path,
) -> None:
    """Test agent creation level is preserved but tool selection is persisted function."""
    from agent_backend.app.database import update_job

    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    created = create_job(db_path, "thinking task", thinking_level="high", mode="agent")
    assert created["thinking_level"] == "high"
    assert created["thinking_level_overridden"] is False
    update_job(
        db_path,
        created["id"],
        status="running",
        thinking_level="low",
        update_thinking_level=True,
    )
    fetched = get_job(db_path, created["id"])
    assert fetched["thinking_level"] == "low"
    assert fetched["thinking_level_overridden"] == 1
    update_job(
        db_path,
        created["id"],
        status="running",
        thinking_level=None,
        update_thinking_level=True,
    )
    resumed = get_job(db_path, created["id"])
    assert resumed["thinking_level"] is None
    assert resumed["thinking_level_overridden"] == 1

def test_init_db_migrates_legacy_thinking_level_to_default(tmp_path) -> None:
    """Test init db migrates legacy thinking level to default function."""
    import sqlite3

    db_path = str(tmp_path / "legacy-thinking.db")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE jobs (id TEXT PRIMARY KEY, status TEXT NOT NULL, prompt TEXT NOT NULL, history TEXT, output TEXT, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO jobs VALUES ('legacy', 'completed', 'old', '[]', NULL, NULL, 'now', 'now')"
        )
    init_db(db_path)
    assert get_job(db_path, "legacy")["thinking_level"] is None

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
    """Test model requests are recorded in order and deleted with job function."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    job = create_job(db_path, "request snapshot test")
    first: dict = {
        "model": "openai/first",
        "messages": [{"role": "user", "content": "first"}],
    }
    second: dict = {
        "model": "openai/second",
        "messages": [{"role": "user", "content": "second"}],
    }

    record_model_request(db_path, job["id"], first["model"], first)
    record_model_request(db_path, job["id"], second["model"], second)

    assert list_model_requests(db_path, job["id"]) == [first, second]

    from agent_backend.app.database import delete_job

    assert delete_job(db_path, job["id"])
    assert list_model_requests(db_path, job["id"]) == []

def test_context_compaction_does_not_consume_first_main_request(tmp_path) -> None:
    """Test context compaction does not consume first main request function."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    job = create_job(db_path, "request type test")

    record_model_request(
        db_path,
        job["id"],
        "openai/summary",
        {"model": "openai/summary", "response_format": {"type": "json_object"}},
        request_type="context_compaction",
    )
    assert not has_main_agent_model_request(db_path, job["id"])

    record_model_request(
        db_path,
        job["id"],
        "openai/main",
        {"model": "openai/main"},
        request_type="main_agent",
    )
    assert has_main_agent_model_request(db_path, job["id"])

def test_subagent_job_persists_execution_parameters_and_parent_relation(
    tmp_path,
) -> None:
    """Test subagent job persists execution parameters and parent relation function."""
    from pathlib import Path

    from agent_backend.app.database import create_subagent_job, list_subagent_jobs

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
    assert [item["id"] for item in list_subagent_jobs(db_path, parent["id"])] == [
        child["id"]
    ]

def test_subagent_creation_rejects_invalid_parameters(tmp_path) -> None:
    """Test subagent creation rejects invalid parameters function."""
    from agent_backend.app.database import create_subagent_job

    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    parent = create_job(db_path, "coordinate")
    base = dict(
        parent_job_id=parent["id"],
        goal="work",
        selected_categories=[],
        working_path=str(tmp_path.resolve()),
        thinking_level="low",
    )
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
    """Test interrupted subagents are failed and summaries append once function."""
    from agent_backend.app.database import (
        append_subagent_summary,
        create_subagent_job,
        mark_interrupted_subagents_failed,
    )

    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    parent = create_job(db_path, "coordinate")
    child = create_subagent_job(
        db_path,
        parent_job_id=parent["id"],
        goal="do work",
        selected_categories=[],
        working_path=str(tmp_path.resolve()),
        thinking_level="medium",
    )
    update_job(db_path, child["id"], status="running")
    interrupted = mark_interrupted_subagents_failed(db_path)
    assert interrupted == [
        {
            "id": child["id"],
            "parent_job_id": parent["id"],
            "status": "failed",
            "error": "subagent_interrupted_by_backend_restart",
        }
    ]
    assert get_job(db_path, child["id"])["status"] == "failed"
    assert append_subagent_summary(db_path, parent["id"], child["id"], "interrupted")
    assert not append_subagent_summary(db_path, parent["id"], child["id"], "duplicate")
    stored_parent = get_job(db_path, parent["id"])
    assert stored_parent["status"] == "queued"
    assert stored_parent["history"][-1]["content"].endswith("interrupted")
    assert stored_parent["history"][-1]["role"] == "assistant"
    assert stored_parent["history"][-1]["system_type"] == "subagent_result"
    assert stored_parent["task_context"]["subagents"]
    assert stored_parent["task_context"]["subagents"][0].startswith("id 1: interrupted")
    assert (
        "Subagent 1 returned a result"
        in stored_parent["task_context"]["completed_work"]
    )

def test_execution_registry_persists_reports_coordination_and_cascades(
    tmp_path,
) -> None:
    """Test execution registry persists reports coordination and cascades function."""
    from agent_backend.app.database import (
        db_connection,
        delete_job,
        manage_execution_registry,
    )

    db_path = str(tmp_path / "registry.db")
    init_db(db_path)
    conversation = create_job(db_path, "coordinate")
    first = manage_execution_registry(
        db_path,
        conversation["id"],
        "create",
        objective="Build API",
        resource_ids=["src/api"],
        status="running",
    )
    second = manage_execution_registry(
        db_path,
        conversation["id"],
        "create",
        objective="Review API",
        resource_ids=["src/api"],
        dependencies=["missing"],
    )
    assert first["history"]
    listing = manage_execution_registry(db_path, conversation["id"], "list")
    assert listing["coordination"]["overlapping_resources"] == {
        "src/api": [first["id"], second["id"]]
    }
    assert listing["coordination"]["unresolved_dependencies"] == [
        {"job_id": second["id"], "dependency": "missing"}
    ]
    manage_execution_registry(
        db_path,
        conversation["id"],
        "update",
        id=first["id"],
        status="completed",
        result="verified",
    )
    init_db(db_path)
    updated = manage_execution_registry(
        db_path, conversation["id"], "get", id=first["id"]
    )
    assert (
        updated["status"] == "completed"
        and updated["result"] == "verified"
        and len(updated["history"]) == 2
    )
    assert delete_job(db_path, conversation["id"])
    with db_connection(db_path) as conn:
        assert (
            conn.execute("SELECT COUNT(*) FROM execution_registry").fetchone()[0] == 0
        )
        assert (
            conn.execute("SELECT COUNT(*) FROM execution_registry_history").fetchone()[
                0
            ]
            == 0
        )

def test_execution_registry_verification_is_structured_and_validated(tmp_path) -> None:
    """Test execution registry verification is structured and validated function."""
    from agent_backend.app.database import (
        db_connection,
        manage_execution_registry,
        manage_execution_registry_for_agent,
    )

    db_path = str(tmp_path / "registry-verification.db")
    init_db(db_path)
    conversation = create_job(db_path, "coordinate")
    checks: dict = {
        "commit_exists": {
            "passed": True,
            "evidence": "git cat-file -e HEAD^{commit} succeeded",
        }
    }
    task = manage_execution_registry(
        db_path,
        conversation["id"],
        "create",
        objective="Commit changes",
        status="verifying",
        verification=checks,
    )
    assert task["verification"] == checks

    completed = manage_execution_registry(
        db_path,
        conversation["id"],
        "update",
        id=task["id"],
        status="completed",
        verification=checks,
    )
    assert completed["verification"] == checks

    invalid = manage_execution_registry_for_agent(
        db_path,
        conversation["id"],
        "update",
        id=1,
        status="failed",
        verification={"commit_exists": {"passed": "yes", "evidence": 3}},
    )
    assert invalid["error"] == "invalid_verification"
    assert invalid["details"]["issues"] == [
        {"path": "verification.commit_exists.passed", "expected": "boolean"},
        {"path": "verification.commit_exists.evidence", "expected": "string"},
    ]
    unchanged = manage_execution_registry(
        db_path, conversation["id"], "get", id=task["id"]
    )
    assert unchanged["status"] == "completed"
    assert unchanged["verification"] == checks

    missing = manage_execution_registry_for_agent(
        db_path,
        conversation["id"],
        "create",
        objective="Malformed check",
        verification={"test": {"passed": True}},
    )
    assert missing["error"] == "invalid_verification"
    assert missing["details"]["issues"] == [
        {"path": "verification.test.evidence", "expected": "string"}
    ]

    # Older rows may contain plain text; continue exposing those as stored.
    with db_connection(db_path) as conn:
        conn.execute(
            "UPDATE execution_registry SET verification=? WHERE id=?",
            ("legacy verification text", task["id"]),
        )
    legacy = manage_execution_registry(
        db_path, conversation["id"], "get", id=task["id"]
    )
    assert legacy["verification"] == "legacy verification text"

def test_execution_registry_rejects_invalid_action_fields_and_conversation(
    tmp_path,
) -> None:
    """Test execution registry rejects invalid action fields and conversation function."""
    from agent_backend.app.database import manage_execution_registry

    db_path = str(tmp_path / "registry-invalid.db")
    init_db(db_path)
    conversation = create_job(db_path, "coordinate")
    for action, kwargs, error in (
        ("bogus", {}, "invalid_action"),
        ("create", {"objective": "x", "unexpected": 1}, "invalid_fields"),
    ):
        try:
            manage_execution_registry(db_path, conversation["id"], action, **kwargs)
        except ValueError as exc:
            assert str(exc) == error
        else:
            raise AssertionError("invalid registry request accepted")
    try:
        manage_execution_registry(db_path, "unknown-conversation", "list")
    except ValueError as exc:
        assert str(exc) == "conversation_not_found"
    else:
        raise AssertionError("unknown conversation accepted")

def test_execution_registry_exposes_linked_worker_state(tmp_path) -> None:
    """Test execution registry exposes linked worker state function."""
    from agent_backend.app.database import (
        create_subagent_job,
        link_child_execution,
        manage_execution_registry,
    )

    db_path = str(tmp_path / "registry-worker.db")
    init_db(db_path)
    parent = create_job(db_path, "coordinate")
    child = create_subagent_job(
        db_path,
        parent_job_id=parent["id"],
        goal="work",
        selected_categories=[],
        working_path=str(tmp_path),
        thinking_level="low",
    )
    registry_id = link_child_execution(db_path, parent["id"], child["id"], "work")
    update_job(db_path, child["id"], status="completed", output="worker result")
    view = manage_execution_registry(db_path, parent["id"], "get", id=registry_id)
    assert view["status"] == "running"
    assert view["worker"] == {
        "status": "completed",
        "output": "worker result",
        "error": None,
    }

def test_execution_registry_status_hierarchy_attempt_and_metadata(tmp_path) -> None:
    """Test execution registry status hierarchy attempt and metadata function."""
    from agent_backend.app.database import manage_execution_registry

    db_path = str(tmp_path / "registry-meta.db")
    init_db(db_path)
    conversation = create_job(db_path, "coordinate")
    statuses: list = [
        "pending",
        "running",
        "verifying",
        "completed",
        "partially_completed",
        "blocked",
        "failed",
        "cancelled",
    ]
    rows: list = [
        manage_execution_registry(
            db_path,
            conversation["id"],
            "create",
            objective=s,
            status=s,
            owner="trusted-agent",
        )
        for s in statuses
    ]
    assert [r["status"] for r in rows] == statuses
    assert all(
        r["owner"] == "trusted-agent"
        and r["attempt"] == 1
        and "last_heartbeat_at" in r
        and "error" in r
        for r in rows
    )
    try:
        manage_execution_registry(
            db_path, conversation["id"], "create", objective="bad", status="surprise"
        )
    except ValueError as exc:
        assert str(exc) == "invalid_status"
    else:
        raise AssertionError("unknown status accepted")
    parent = rows[0]
    child = manage_execution_registry(
        db_path,
        conversation["id"],
        "create",
        objective="nested",
        parent_job_id=parent["id"],
        owner="subagent",
    )
    assert child["parent_job_id"] == parent["id"]
    failed = manage_execution_registry(
        db_path,
        conversation["id"],
        "update",
        id=child["id"],
        status="failed",
        error="retry me",
    )
    retried = manage_execution_registry(
        db_path, conversation["id"], "update", id=child["id"], status="running"
    )
    assert failed["attempt"] == 1 and retried["attempt"] == 2

def test_execution_registry_child_validation_worker_heartbeat_and_failure(
    tmp_path,
) -> None:
    """Test execution registry child validation worker heartbeat and failure function."""
    from agent_backend.app.database import (
        create_subagent_job,
        link_child_execution,
        manage_execution_registry,
    )

    db_path = str(tmp_path / "registry-child.db")
    init_db(db_path)
    parent = create_job(db_path, "coordinate")
    child = create_subagent_job(
        db_path,
        parent_job_id=parent["id"],
        goal="work",
        selected_categories=[],
        working_path=str(tmp_path),
        thinking_level="low",
    )
    record = link_child_execution(db_path, parent["id"], child["id"], "work")
    before = manage_execution_registry(db_path, parent["id"], "get", id=record)[
        "last_heartbeat_at"
    ]
    update_job(db_path, child["id"], status="running", output="progress")
    after = manage_execution_registry(db_path, parent["id"], "get", id=record)
    assert after["last_heartbeat_at"] >= before
    update_job(db_path, child["id"], status="failed", error="worker broke")
    after = manage_execution_registry(db_path, parent["id"], "get", id=record)
    assert after["error"] == "worker broke"
    try:
        manage_execution_registry(
            db_path,
            parent["id"],
            "create",
            objective="bad link",
            child_job_id="foreign",
        )
    except ValueError as exc:
        assert str(exc) == "invalid_child_job_id"
    else:
        raise AssertionError("foreign child accepted")

def test_execution_registry_migrates_legacy_rows(tmp_path) -> None:
    """Test execution registry migrates legacy rows function."""
    from agent_backend.app.database import db_connection

    db_path = str(tmp_path / "registry-migration.db")
    init_db(db_path)
    conversation = create_job(db_path, "legacy")
    with db_connection(db_path) as conn:
        conn.execute("DROP TABLE execution_registry_history")
        conn.execute("DROP TABLE execution_registry")
        conn.execute(
            "CREATE TABLE execution_registry (id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, objective TEXT NOT NULL, resource_ids TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL, dependencies TEXT NOT NULL DEFAULT '[]', verification TEXT, result TEXT, child_job_id TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        for i, status in enumerate(("planned", "active", "done", "odd")):
            conn.execute(
                "INSERT INTO execution_registry VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    str(i),
                    conversation["id"],
                    status,
                    "[]",
                    status,
                    "[]",
                    None,
                    None,
                    None,
                    "now",
                    "now",
                ),
            )
    init_db(db_path)
    from agent_backend.app.database import manage_execution_registry

    rows = manage_execution_registry(db_path, conversation["id"], "list")["jobs"]
    assert [r["status"] for r in rows] == ["pending", "running", "completed", "pending"]
    assert all(
        r["attempt"] == 1
        and r["owner"] == conversation["id"]
        and r["parent_job_id"] is None
        and r["last_heartbeat_at"] is None
        for r in rows
    )
    from agent_backend.app.database import manage_execution_registry_for_agent

    first_ids: list = [
        item["id"]
        for item in manage_execution_registry_for_agent(
            db_path, conversation["id"], "list"
        )["jobs"]
    ]
    assert first_ids == [1, 2, 3, 4]
    init_db(db_path)
    second_ids: list = [
        item["id"]
        for item in manage_execution_registry_for_agent(
            db_path, conversation["id"], "list"
        )["jobs"]
    ]
    assert second_ids == first_ids
    created = manage_execution_registry_for_agent(
        db_path, conversation["id"], "create", objective="new task"
    )
    assert created["id"] == 5
    other_conversation = create_job(db_path, "another conversation")
    first_other = manage_execution_registry_for_agent(
        db_path, other_conversation["id"], "create", objective="independent task"
    )
    assert first_other["id"] == 1

def test_agent_registry_short_ids_selectors_dependencies_and_compact_results(
    tmp_path,
) -> None:
    """Test agent registry short ids selectors dependencies and compact results function."""
    from agent_backend.app.database import (
        create_subagent_job,
        link_child_execution,
        manage_execution_registry,
        manage_execution_registry_for_agent,
    )

    db_path = str(tmp_path / "agent-registry.db")
    init_db(db_path)
    parent = create_job(db_path, "coordinate")
    first = manage_execution_registry_for_agent(
        db_path, parent["id"], "create", owner=parent["id"], objective="Build API"
    )
    second = manage_execution_registry_for_agent(
        db_path,
        parent["id"],
        "create",
        owner=parent["id"],
        objective="Review API",
        dependencies=["Build API"],
    )
    assert first["id"] == 1 and second["id"] == 2
    assert second["dependencies"] == [1]
    assert (
        "conversation_id" not in second
        and "owner" not in second
        and "history" not in second
    )

    ambiguous = manage_execution_registry_for_agent(
        db_path, parent["id"], "update", owner=parent["id"], status="completed"
    )
    assert ambiguous["error"] == "ambiguous_task"
    assert [candidate["id"] for candidate in ambiguous["candidates"]] == [1, 2]
    from agent_backend.app.database import db_connection

    with db_connection(db_path) as conn:
        internal_id = conn.execute(
            "SELECT id FROM execution_registry WHERE conversation_id=? AND agent_id=1",
            (parent["id"],),
        ).fetchone()["id"]
    internal_view = manage_execution_registry(
        db_path, parent["id"], "get", id=internal_id
    )
    assert internal_view["status"] == "pending" and "agent_id" not in internal_view

    updated = manage_execution_registry_for_agent(
        db_path, parent["id"], "update", task="Build API", status="completed"
    )
    assert updated["id"] == 1 and updated["status"] == "completed"
    by_number = manage_execution_registry_for_agent(
        db_path, parent["id"], "update", id=2, dependencies=[1]
    )
    assert by_number["id"] == 2 and by_number["dependencies"] == [1]
    by_name = manage_execution_registry_for_agent(
        db_path, parent["id"], "get", task="Review API"
    )
    assert by_name["id"] == 2
    listing = manage_execution_registry_for_agent(db_path, parent["id"], "list")
    assert [item["id"] for item in listing["jobs"]] == [1, 2]
    assert all(isinstance(item["id"], int) for item in listing["jobs"])
    assert str(parent["id"]) not in json.dumps(listing)

    child = create_subagent_job(
        db_path,
        parent_job_id=parent["id"],
        goal="Child task",
        selected_categories=[],
        working_path=str(tmp_path),
        thinking_level="low",
    )
    linked_id = link_child_execution(db_path, parent["id"], child["id"], "Child task")
    implicit = manage_execution_registry_for_agent(
        db_path, parent["id"], "get", owner=child["id"]
    )
    assert implicit["id"] == 3 and implicit["objective"] == "Child task"
    assert linked_id != str(implicit["id"])
    with db_connection(db_path) as conn:
        internal_ids: list = [
            row["id"]
            for row in conn.execute(
                "SELECT id FROM execution_registry WHERE conversation_id=?",
                (parent["id"],),
            )
        ]
    agent_results = json.dumps([first, second, updated, by_number, listing, implicit])
    assert all(internal_id not in agent_results for internal_id in internal_ids)
    assert child["id"] not in agent_results

    duplicate1 = manage_execution_registry_for_agent(
        db_path, parent["id"], "create", objective="Same name"
    )
    duplicate2 = manage_execution_registry_for_agent(
        db_path, parent["id"], "create", objective="Same name"
    )
    name_ambiguous = manage_execution_registry_for_agent(
        db_path, parent["id"], "get", task="Same name"
    )
    assert name_ambiguous["error"] == "ambiguous_task"
    assert [item["id"] for item in name_ambiguous["candidates"]] == [
        duplicate1["id"],
        duplicate2["id"],
    ]

def test_agent_registry_ambiguous_dependency_remains_unresolved(tmp_path) -> None:
    """Test agent registry ambiguous dependency remains unresolved function."""
    from agent_backend.app.database import manage_execution_registry_for_agent

    db_path = str(tmp_path / "ambiguous-dependency.db")
    init_db(db_path)
    conversation = create_job(db_path, "coordinate")
    manage_execution_registry_for_agent(
        db_path, conversation["id"], "create", objective="same"
    )
    manage_execution_registry_for_agent(
        db_path, conversation["id"], "create", objective="same"
    )
    dependent = manage_execution_registry_for_agent(
        db_path,
        conversation["id"],
        "create",
        objective="dependent",
        dependencies=["same"],
    )
    assert dependent["dependencies"] == ["same"]
    assert dependent["unresolved_dependencies"] == ["same"]

def test_id_free_update_infers_only_remaining_active_task(tmp_path) -> None:
    """Test id free update infers only remaining active task function."""
    from agent_backend.app.database import manage_execution_registry_for_agent

    db_path = str(tmp_path / "implicit-update.db")
    init_db(db_path)
    conversation = create_job(db_path, "coordinate")
    manage_execution_registry_for_agent(
        db_path,
        conversation["id"],
        "create",
        owner=conversation["id"],
        objective="Finished task",
        status="completed",
    )
    active = manage_execution_registry_for_agent(
        db_path,
        conversation["id"],
        "create",
        owner=conversation["id"],
        objective="Current task",
        status="running",
    )
    updated = manage_execution_registry_for_agent(
        db_path,
        conversation["id"],
        "update",
        owner=conversation["id"],
        result="done",
    )
    assert updated["id"] == active["id"] and updated["result"] == "done"

def test_execution_registry_lookup_and_update_by_child_job_id(tmp_path) -> None:
    """Test execution registry lookup and update by child job id function."""
    from agent_backend.app.database import (
        create_subagent_job,
        link_child_execution,
        manage_execution_registry,
    )

    db_path = str(tmp_path / "registry-lookup-child.db")
    init_db(db_path)
    parent = create_job(db_path, "parent conversation")
    child = create_subagent_job(
        db_path,
        parent_job_id=parent["id"],
        goal="execute child task",
        selected_categories=[],
        working_path=str(tmp_path),
        thinking_level="low",
    )
    captured_child_job_id = child["id"]

    # Link child to registry
    link_child_execution(
        db_path, parent["id"], captured_child_job_id, "execute child task"
    )

    # Subsequent queries to check status using child_job_id via id=child_job_id or child_job_id=child_job_id
    status_by_id = manage_execution_registry(
        db_path, parent["id"], "get", id=captured_child_job_id
    )
    assert status_by_id["child_job_id"] == captured_child_job_id
    assert status_by_id["status"] == "running"

    status_by_child_param = manage_execution_registry(
        db_path, parent["id"], "get", child_job_id=captured_child_job_id
    )
    assert status_by_child_param["id"] == status_by_id["id"]
    assert status_by_child_param["status"] == "running"

    # Updating via child_job_id
    updated = manage_execution_registry(
        db_path,
        parent["id"],
        "update",
        child_job_id=captured_child_job_id,
        status="completed",
        result="all done",
    )
    assert updated["status"] == "completed"
    assert updated["result"] == "all done"

def test_execution_registry_autobinds_orphaned_worker_in_active_session(
    tmp_path,
) -> None:
    """Test execution registry autobinds orphaned worker in active session function."""
    from agent_backend.app.database import (
        create_subagent_job,
        manage_execution_registry,
    )

    db_path = str(tmp_path / "registry-orphaned-worker.db")
    init_db(db_path)
    parent = create_job(db_path, "parent conversation")
    # Worker created without link_child_execution explicitly called
    child = create_subagent_job(
        db_path,
        parent_job_id=parent["id"],
        goal="orphaned child task",
        selected_categories=[],
        working_path=str(tmp_path),
        thinking_level="low",
    )
    orphaned_child_id = child["id"]

    # Querying status by child_job_id should auto-bind the record rather than raising registry_job_not_found
    view = manage_execution_registry(db_path, parent["id"], "get", id=orphaned_child_id)
    assert view["child_job_id"] == orphaned_child_id
    assert view["objective"] == "orphaned child task"
    assert view["status"] == "running"

def test_accepted_actionable_turn_seeds_contract_and_archives_passed_criteria(
    tmp_path,
) -> None:
    """Test accepted actionable turn seeds contract and archives passed criteria function."""
    db_path = str(tmp_path / "turn-criteria.db")
    init_db(db_path)
    job = create_job(db_path, "initial task")
    contract = job["goal_contract"]
    contract["criteria"] = [
        {
            "id": "done",
            "description": "Earlier request",
            "status": "passed",
            "evidence": "verified",
        },
        {
            "id": "open",
            "description": "Add a regression test",
            "status": "pending",
            "evidence": None,
        },
    ]
    from agent_backend.app.database import update_goal_contract

    update_goal_contract(db_path, job["id"], contract)
    update_job(db_path, job["id"], status="completed")

    submitted = submit_human_response(db_path, job["id"], "also add a regression test")
    assert [item["id"] for item in submitted["goal_contract"]["criteria"]] == [
        "open",
        submitted["goal_contract"]["criteria"][1]["id"],
    ]
    assert submitted["goal_contract"]["criteria"][1]["status"] == "pending"
    assert submitted["active_task"]["turn_history"][0]["criteria"][0]["id"] == "done"

def test_clarification_turn_resets_warning_state_without_seeding_criterion(
    tmp_path,
) -> None:
    """Test clarification turn resets warning state without seeding criterion function."""
    db_path = str(tmp_path / "clarification-turn.db")
    init_db(db_path)
    job = create_job(db_path, "initial task")
    update_job(db_path, job["id"], status="completed")

    submitted = submit_human_response(
        db_path, job["id"], "What does that mean?", requires_verification=False
    )
    assert submitted["goal_contract"]["criteria"] == job["goal_contract"]["criteria"]
    assert submitted["active_task"]["turn_state"]["stale_goal_warning_cleared"] is False

    changed_context: dict = {
        **submitted["task_context"],
        "goal": "A differently worded objective",
    }
    update_task_context(db_path, job["id"], changed_context, 0)
    assert (
        get_job(db_path, job["id"])["active_task"]["turn_state"][
            "stale_goal_warning_cleared"
        ]
        is True
    )

def test_context_patches_preserve_full_raw_input_in_execution_events(tmp_path) -> None:
    """Test context patches preserve full raw input in execution events function."""
    from agent_backend.app.database import load_execution_events, update_task_context

    db_path = str(tmp_path / "context-events.db")
    init_db(db_path)
    job = create_job(db_path, "Build feature")

    raw_patch: dict = {
        "goal": "Build feature with custom metadata",
        "custom_nested": {"config": [1, 2, 3], "enabled": True},
        "kwargs": "Raw free-form progress notes without strict schema",
        "files_changed": ["app/main.py", "app/utils.py"],
    }
    update_task_context(db_path, job["id"], raw_patch, 1)

    events = load_execution_events(db_path, job["id"])
    context_events: list = [e for e in events if e["event_type"] == "context_update"]
    assert len(context_events) == 1
    stored_payload = context_events[0]["payload"]
    assert stored_payload["context"]["custom_nested"] == {
        "config": [1, 2, 3],
        "enabled": True,
    }
    assert (
        stored_payload["context"]["kwargs"]
        == "Raw free-form progress notes without strict schema"
    )
    assert stored_payload["context"]["files_changed"] == ["app/main.py", "app/utils.py"]

def test_event_append_ordering_stable_under_repeated_progress_updates(tmp_path) -> None:
    """Test event append ordering stable under repeated progress updates function."""
    from agent_backend.app.database import load_execution_events

    db_path = str(tmp_path / "ordering.db")
    init_db(db_path)
    job = create_job(db_path, "Repeated progress job")

    current_history = list(job["history"])
    # Repeated progress updates without new history
    for _ in range(5):
        update_job(db_path, job["id"], status="running", history=current_history)

    events_before = load_execution_events(db_path, job["id"])
    seqs_before: list = [e["sequence"] for e in events_before]
    assert seqs_before == list(range(len(events_before)))

    # Now add new turns step by step
    current_history.append({"role": "assistant", "content": "working..."})
    for _ in range(3):
        update_job(db_path, job["id"], status="running", history=current_history)

    current_history.append(
        {"role": "tool", "tool_call_id": "c1", "content": "tool done"}
    )
    for _ in range(3):
        update_job(db_path, job["id"], status="running", history=current_history)

    events_after = load_execution_events(db_path, job["id"])
    seqs_after: list = [e["sequence"] for e in events_after]
    assert seqs_after == list(range(len(events_after)))
    # Stable ordering: earlier event ids and sequences are preserved without duplicates
    for i in range(len(events_before)):
        assert events_after[i]["id"] == events_before[i]["id"]
        assert events_after[i]["sequence"] == events_before[i]["sequence"]

def test_reconstructed_history_exactly_matches_legacy_history(tmp_path) -> None:
    """Test reconstructed history exactly matches legacy history function."""
    from agent_backend.app.database import (
        _history_without_internal_control,
        history_from_execution_events,
        load_execution_events,
    )

    db_path = str(tmp_path / "reconstructed-history.db")
    init_db(db_path)
    job = create_job(db_path, "Task for reconstruction")

    history: list = [
        {"role": "user", "content": "Task for reconstruction"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "test", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "result 1"},
        {"role": "assistant", "content": "All completed cleanly."},
    ]
    update_job(db_path, job["id"], status="completed", history=history)

    events = load_execution_events(db_path, job["id"])
    reconstructed = history_from_execution_events(events)
    expected = _history_without_internal_control(history)
    assert reconstructed == expected

def test_legacy_backfill_idempotent_and_tolerant_of_malformed_entries(tmp_path) -> None:
    """Test legacy backfill idempotent and tolerant of malformed entries function."""
    from agent_backend.app.database import (
        history_from_execution_events,
        load_execution_events,
    )

    db_path = str(tmp_path / "backfill.db")
    # Manually populate legacy jobs table without execution_events
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY, status TEXT, prompt TEXT, history TEXT, output TEXT, error TEXT,
                task_context TEXT, context_checkpoint INTEGER, thinking_level TEXT, mode TEXT,
                workspace_root TEXT, goal_contract TEXT, session_context TEXT, active_task TEXT,
                task_history TEXT, created_at TEXT, updated_at TEXT, total_tokens INTEGER,
                input_tokens INTEGER, output_tokens INTEGER
            )
        """)
        # 1. Valid legacy job
        valid_history = json.dumps(
            [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi there"},
            ]
        )
        conn.execute(
            "INSERT INTO jobs(id, status, prompt, history, created_at) VALUES ('j-valid', 'completed', 'hello', ?, '2026-01-01T00:00:00Z')",
            (valid_history,),
        )
        # 2. Malformed JSON legacy job
        conn.execute(
            "INSERT INTO jobs(id, status, prompt, history, created_at) VALUES ('j-malformed', 'failed', 'bad', '{invalid json', '2026-01-01T00:00:00Z')"
        )
        # 3. Empty history legacy job
        conn.execute(
            "INSERT INTO jobs(id, status, prompt, history, created_at) VALUES ('j-empty', 'queued', 'empty', '', '2026-01-01T00:00:00Z')"
        )

    # Run init_db (first time)
    init_db(db_path)

    events_valid_1 = load_execution_events(db_path, "j-valid")
    assert len(events_valid_1) == 2
    assert history_from_execution_events(events_valid_1) == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
    ]
    # Malformed did not crash init_db
    assert load_execution_events(db_path, "j-malformed") == []
    assert load_execution_events(db_path, "j-empty") == []

    # Run init_db second time (idempotency check)
    init_db(db_path)
    events_valid_2 = load_execution_events(db_path, "j-valid")
    assert [e["id"] for e in events_valid_2] == [e["id"] for e in events_valid_1]

def test_job_deletion_removes_execution_events(tmp_path) -> None:
    """Test job deletion removes execution events function."""
    from agent_backend.app.database import (
        delete_all_jobs,
        delete_job,
        load_execution_events,
    )

    db_path = str(tmp_path / "deletion.db")
    init_db(db_path)
    job1 = create_job(db_path, "Job 1 to delete")
    job2 = create_job(db_path, "Job 2 to delete")

    update_job(
        db_path,
        job1["id"],
        status="completed",
        history=[
            {"role": "user", "content": "Job 1 to delete"},
            {"role": "assistant", "content": "Done"},
        ],
    )
    update_job(
        db_path,
        job2["id"],
        status="completed",
        history=[
            {"role": "user", "content": "Job 2 to delete"},
            {"role": "assistant", "content": "Done"},
        ],
    )

    assert len(load_execution_events(db_path, job1["id"])) > 0
    assert len(load_execution_events(db_path, job2["id"])) > 0

    # Delete job 1
    delete_job(db_path, job1["id"])
    assert load_execution_events(db_path, job1["id"]) == []
    assert len(load_execution_events(db_path, job2["id"])) > 0

    # Delete all jobs
    delete_all_jobs(db_path)
    assert load_execution_events(db_path, job2["id"]) == []

def test_steering_subagent_tool_calls_and_status_changes_represented(tmp_path) -> None:
    """Test steering subagent tool calls and status changes represented function."""
    from agent_backend.app.database import (
        append_subagent_summary,
        create_subagent_job,
        load_execution_events,
    )

    db_path = str(tmp_path / "all-event-types.db")
    init_db(db_path)
    job = create_job(db_path, "Represented events job")
    job_id = job["id"]

    # 1. Status change event (queued -> running)
    update_job(db_path, job_id, status="running")

    # 2. Tool call and Tool result events
    tool_history: list = [
        {"role": "user", "content": "Represented events job"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c_rep",
                    "type": "function",
                    "function": {"name": "do_task", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c_rep", "content": "tool executed ok"},
    ]
    update_job(db_path, job_id, status="running", history=tool_history)

    # 3. Steering event
    submit_human_response(db_path, job_id, "Steer: Please adjust the direction")

    # 4. Subagent result event
    child = create_subagent_job(
        db_path,
        parent_job_id=job_id,
        goal="Subagent task",
        selected_categories=[],
        working_path=str(tmp_path),
        thinking_level="low",
    )
    append_subagent_summary(db_path, job_id, child["id"], "Subagent task finished")

    # 5. Final status change (running -> completed)
    update_job(db_path, job_id, status="completed", output="Finished")

    events = load_execution_events(db_path, job_id)
    event_types: set = {e["event_type"] for e in events}

    assert "user_message" in event_types
    assert "status_change" in event_types
    assert "tool_call" in event_types
    assert "tool_result" in event_types
    assert "steering" in event_types
    assert "subagent_result" in event_types

def test_submit_human_response_non_substantive_keeps_contract_and_context(
    tmp_path,
) -> None:
    """submit_human_response with requires_verification=False must not mutate goal/criteria."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    job = create_job(db_path, prompt="implement the payment module")
    # Mark the job completed so we can call submit_human_response.
    update_job(db_path, job["id"], status="completed")
    # Record original contract and context before the ack.
    original = get_job(db_path, job["id"])
    original_contract = original["goal_contract"]
    original_goal = original["task_context"]["goal"]
    original_objective = original["active_task"]["objective"]

    # Submit a purely social/ack turn – should NOT overwrite the objective.
    result = submit_human_response(
        db_path, job["id"], "continue", requires_verification=False
    )

    assert result is not None
    assert result["status"] == "queued"
    # The user message is still appended to history.
    assert result["history"][-1] == {"role": "user", "content": "continue"}
    # Goal contract criteria must be unchanged.
    assert result["goal_contract"]["criteria"] == original_contract["criteria"]
    # task_context.goal must not have been reset to "continue".
    assert result["task_context"]["goal"] == original_goal
    # The active task objective must remain the original prompt.
    assert result["active_task"]["objective"] == original_objective

def test_submit_human_response_substantive_does_mutate_contract(tmp_path) -> None:
    """submit_human_response with requires_verification=True (default) should update goal."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    job = create_job(db_path, prompt="first task")
    update_job(db_path, job["id"], status="completed")

    result = submit_human_response(
        db_path,
        job["id"],
        "now implement the payment module",
        requires_verification=True,
    )

    assert result is not None
    assert result["task_context"]["goal"] == "now implement the payment module"

def test_direct_steering_replaces_stale_fallback_and_obsolete_work(tmp_path) -> None:
    db_path = str(tmp_path / "direct-steering-contract.db")
    init_db(db_path)
    job = create_job(db_path, prompt="commit all")
    contract = job["goal_contract"]
    contract.update(
        pending_work=["stage the changes", "verify payment parser"],
        blockers=["old staging blocker"],
    )
    from agent_backend.app.database import update_goal_contract

    update_goal_contract(db_path, job["id"], contract)
    update_job(db_path, job["id"], status="completed")

    result = submit_human_response(
        db_path, job["id"], "implement the payment parser"
    )

    descriptions = [item["description"] for item in result["goal_contract"]["criteria"]]
    assert "Fulfill objective: commit all" not in descriptions
    assert "Fulfill objective: implement the payment parser" in descriptions
    assert result["goal_contract"]["pending_work"] == ["verify payment parser"]
    assert result["goal_contract"]["blockers"] == []
    assert result["active_task"]["turn_state"]["stale_goal_warning_cleared"] is True

def test_queued_steering_refreshes_contract_and_warning_state(tmp_path) -> None:
    db_path = str(tmp_path / "queued-steering-contract.db")
    init_db(db_path)
    job = create_job(db_path, prompt="commit all")
    contract = job["goal_contract"]
    contract.update(
        pending_work=["stage the changes"], blockers=["old blocker"]
    )
    from agent_backend.app.database import update_goal_contract

    update_goal_contract(db_path, job["id"], contract)
    update_job(db_path, job["id"], status="running")
    submit_human_response(db_path, job["id"], "implement the payment parser")
    consume_steering_messages(
        db_path, job["id"], [{"role": "user", "content": "commit all"}]
    )

    stored = get_job(db_path, job["id"])
    descriptions = [item["description"] for item in stored["goal_contract"]["criteria"]]
    assert "Fulfill objective: commit all" not in descriptions
    assert "Fulfill objective: implement the payment parser" in descriptions
    assert stored["goal_contract"]["pending_work"] == []
    assert stored["goal_contract"]["blockers"] == []
    assert stored["active_task"]["turn_state"]["stale_goal_warning_cleared"] is True

def test_steering_preserves_explicit_current_objective_work(tmp_path) -> None:
    db_path = str(tmp_path / "current-steering-work.db")
    init_db(db_path)
    job = create_job(db_path, prompt="implement payment parser with regression tests")
    contract = job["goal_contract"]
    contract["criteria"] = [
        {"id": "tests", "description": "Add regression tests", "status": "pending"}
    ]
    contract["pending_work"] = ["write regression tests"]
    from agent_backend.app.database import update_goal_contract

    update_goal_contract(db_path, job["id"], contract)
    update_job(db_path, job["id"], status="completed")
    result = submit_human_response(
        db_path, job["id"], "implement payment parser and add regression tests"
    )

    assert any(c["id"] == "tests" for c in result["goal_contract"]["criteria"])
    assert result["goal_contract"]["pending_work"] == ["write regression tests"]

def test_queued_steering_mixed_flags_updates_from_last_substantive(tmp_path) -> None:
    """consume_steering_messages must derive goal from the last requires_verification=1 message."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    job = create_job(db_path, prompt="implement the parser")
    update_job(db_path, job["id"], status="running")

    # Queue a substantive message first, then a non-substantive ack.
    submit_human_response(
        db_path, job["id"], "also add error handling", requires_verification=True
    )
    submit_human_response(db_path, job["id"], "continue", requires_verification=False)

    initial_history: list = [{"role": "user", "content": "implement the parser"}]
    added = consume_steering_messages(db_path, job["id"], initial_history)

    assert len(added) == 2
    stored = get_job(db_path, job["id"])
    # task_context.goal must come from the substantive message, not the trailing "continue".
    assert stored["task_context"]["goal"] == "also add error handling"
    # Steering stays within the current episode — objective is unchanged.
    assert stored["active_task"]["objective"] == "implement the parser"

def test_all_non_substantive_steering_keeps_current_objective(tmp_path) -> None:
    """consume_steering_messages with only ack messages must not change the active objective."""
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    job = create_job(db_path, prompt="build the reporting feature")
    update_job(db_path, job["id"], status="running")

    # Set a meaningful goal on the active task context.
    ctx = get_job(db_path, job["id"])["task_context"]
    ctx["goal"] = "build the reporting feature"
    from agent_backend.app.database import update_task_context

    update_task_context(db_path, job["id"], ctx, 1)

    # Queue only non-substantive messages.
    submit_human_response(db_path, job["id"], "ok", requires_verification=False)
    submit_human_response(
        db_path, job["id"], "sounds good", requires_verification=False
    )

    initial_history: list = [{"role": "user", "content": "build the reporting feature"}]
    added = consume_steering_messages(db_path, job["id"], initial_history)

    assert len(added) == 2
    stored = get_job(db_path, job["id"])
    # Goal must still reflect the original objective, not the acks.
    assert stored["task_context"]["goal"] == "build the reporting feature"

def test_classify_and_maybe_start_task_bool_classifier_backward_compat(
    tmp_path,
) -> None:
    """classify_and_maybe_start_task must work with a plain bool classifier (legacy tests)."""
    db_path = str(tmp_path / "compat.db")
    init_db(db_path)
    job = create_job(db_path, prompt="first task")

    # Bool classifier returning False keeps the episode.
    assert not classify_and_maybe_start_task(
        db_path, job["id"], "follow-up", lambda *_: False
    )
    # Bool classifier returning True switches the episode.
    assert classify_and_maybe_start_task(
        db_path, job["id"], "brand new task", lambda *_: True
    )
    switched = get_job(db_path, job["id"])
    assert switched["active_task"]["objective"] == "brand new task"

def test_classify_and_maybe_start_task_dict_classifier(tmp_path) -> None:
    """classify_and_maybe_start_task must work with a dict classifier (new format)."""
    db_path = str(tmp_path / "dict-clf.db")
    init_db(db_path)
    job = create_job(db_path, prompt="initial task")

    # Dict classifier – follow-up does not switch.
    assert not classify_and_maybe_start_task(
        db_path,
        job["id"],
        "minor tweak",
        lambda *_: {"new_task": False, "requires_verification": True},
    )
    # Dict classifier – new task switches.
    assert classify_and_maybe_start_task(
        db_path,
        job["id"],
        "completely different objective",
        lambda *_: {"new_task": True, "requires_verification": True},
    )
    switched = get_job(db_path, job["id"])
    assert switched["active_task"]["objective"] == "completely different objective"

def test_existing_jobs_responses_remain_compatible(tmp_path) -> None:
    """Test existing jobs responses remain compatible function."""
    from agent_backend.app.database import list_jobs

    db_path = str(tmp_path / "compat.db")
    init_db(db_path)
    job = create_job(db_path, "Compatibility test")

    expected_keys: set = {
        "id",
        "status",
        "parent_status",
        "outstanding_jobs",
        "prompt",
        "thinking_level",
        "mode",
        "workspace_root",
        "history",
        "output",
        "error",
        "pending_question",
        "session_context",
        "active_task",
        "task_history",
        "goal_contract",
        "task_context",
        "context_checkpoint",
        "created_at",
        "updated_at",
    }
    retrieved = get_job(db_path, job["id"])
    assert expected_keys.issubset(set(retrieved.keys()))

    jobs = list_jobs(db_path)
    assert len(jobs) == 1
    assert expected_keys.issubset(set(jobs[0].keys()))


# ---------------------------------------------------------------------------
# Regression tests for Defect 4 fixes
# ---------------------------------------------------------------------------

def test_tool_usage_events_are_incremental_not_cumulative(tmp_path) -> None:
    """Bug fix: each tool_usage execution event must carry only the new events.

    Before the fix, _sync_history_events_conn persisted the full cumulative
    tool_usage.events list on every sync pass, producing O(N^2) growth.  After
    the fix every new sync must emit only the events not yet in the stream.
    """
    from agent_backend.app.database import load_execution_events

    db_path = str(tmp_path / "tool-usage-incremental.db")
    init_db(db_path)
    job = create_job(db_path, "Incremental tool usage test")
    job_id = job["id"]

    def _make_tool_call(call_id: str, name: str = "read_files") -> dict:
        return {
            "role": "assistant",
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": "{}"},
            }],
        }

    def _make_tool_result(call_id: str) -> dict:
        return {"role": "tool", "tool_call_id": call_id, "content": "ok"}

    def _make_usage_event(events: list) -> dict:
        return {
            "role": "system",
            "system_type": "tool_usage",
            "tool_call_batch": "tool-turn",
            "events": events,
        }

    # Simulate what the agent loop does: a single tool_usage message whose
    # events list grows with each tool call in the same turn.
    turn1_event = {"tool_call_id": "c1", "name": "read_files", "arguments": {}, "status": "SUCCESS"}
    turn2_event = {"tool_call_id": "c2", "name": "read_files", "arguments": {}, "status": "SUCCESS"}
    turn3_event = {"tool_call_id": "c3", "name": "read_files", "arguments": {}, "status": "SUCCESS"}

    # Step 1: first tool call — usage message with 1 event.
    history = [
        {"role": "user", "content": "Incremental tool usage test"},
        _make_tool_call("c1"),
        _make_tool_result("c1"),
        _make_usage_event([turn1_event]),
    ]
    update_job(db_path, job_id, status="running", history=history)

    events_after_1 = [e for e in load_execution_events(db_path, job_id)
                      if e["event_type"] == "system_event"]
    assert len(events_after_1) == 1, "Expected exactly 1 tool_usage event after first call"
    persisted_1 = events_after_1[0]["payload"]["message"]
    assert len(persisted_1["events"]) == 1
    assert persisted_1["events"][0]["tool_call_id"] == "c1"

    # Step 2: second tool call — the in-memory list now has 2 events (cumulative).
    history = [
        {"role": "user", "content": "Incremental tool usage test"},
        _make_tool_call("c1"),
        _make_tool_result("c1"),
        _make_tool_call("c2"),
        _make_tool_result("c2"),
        _make_usage_event([turn1_event, turn2_event]),  # cumulative in memory
    ]
    update_job(db_path, job_id, status="running", history=history)

    system_events_after_2 = [e for e in load_execution_events(db_path, job_id)
                              if e["event_type"] == "system_event"]
    # Must still be exactly 2 rows — one per unique tool call, not 1+2=3.
    assert len(system_events_after_2) == 2, (
        f"Expected 2 tool_usage events (incremental), got {len(system_events_after_2)}"
    )
    # The second event must carry only the new call.
    second_payload = system_events_after_2[1]["payload"]["message"]
    assert len(second_payload["events"]) == 1
    assert second_payload["events"][0]["tool_call_id"] == "c2"

    # Step 3: third tool call — in-memory list now has 3 events.
    history = [
        {"role": "user", "content": "Incremental tool usage test"},
        _make_tool_call("c1"),
        _make_tool_result("c1"),
        _make_tool_call("c2"),
        _make_tool_result("c2"),
        _make_tool_call("c3"),
        _make_tool_result("c3"),
        _make_usage_event([turn1_event, turn2_event, turn3_event]),
    ]
    update_job(db_path, job_id, status="running", history=history)

    system_events_after_3 = [e for e in load_execution_events(db_path, job_id)
                              if e["event_type"] == "system_event"]
    assert len(system_events_after_3) == 3, (
        f"Expected 3 tool_usage events (incremental), got {len(system_events_after_3)}"
    )
    third_payload = system_events_after_3[2]["payload"]["message"]
    assert len(third_payload["events"]) == 1
    assert third_payload["events"][0]["tool_call_id"] == "c3"

def test_no_op_context_update_does_not_emit_duplicate_event(tmp_path) -> None:
    """Bug fix: update_task_context must not write an event when nothing changed.

    Before the fix, every call to context_updater in the agent loop emitted a
    context_update event even when both the context dict and checkpoint were
    identical to the stored values (checkpoint: 0, empty context on startup).
    After the fix a no-op call must not append any new event.
    """
    from agent_backend.app.database import load_execution_events

    db_path = str(tmp_path / "noop-context.db")
    init_db(db_path)
    job = create_job(db_path, "No-op context test")
    job_id = job["id"]

    base_ctx = job["task_context"]  # already stored in DB by create_job
    base_chk = job["context_checkpoint"]  # 0

    # Calling update_task_context with the identical values already in the DB
    # must be a no-op — no new event should be emitted.
    baseline_events = [e for e in load_execution_events(db_path, job_id)
                       if e["event_type"] == "context_update"]
    for _ in range(5):
        update_task_context(db_path, job_id, base_ctx, base_chk)
    noop_events = [e for e in load_execution_events(db_path, job_id)
                   if e["event_type"] == "context_update"]
    assert len(noop_events) == len(baseline_events), (
        f"No-op updates must not emit new events; "
        f"before={len(baseline_events)}, after={len(noop_events)}"
    )

    # A genuine change (different goal) must emit exactly one new event.
    changed_ctx = {**base_ctx, "goal": "Updated goal"}
    update_task_context(db_path, job_id, changed_ctx, base_chk)
    events_after_change = [e for e in load_execution_events(db_path, job_id)
                           if e["event_type"] == "context_update"]
    assert len(events_after_change) == len(baseline_events) + 1, (
        "Real context change must add exactly one more event"
    )

    # Repeating the same changed context again must still be a no-op.
    for _ in range(3):
        update_task_context(db_path, job_id, changed_ctx, base_chk)
    events_after_repeated = [e for e in load_execution_events(db_path, job_id)
                              if e["event_type"] == "context_update"]
    assert len(events_after_repeated) == len(baseline_events) + 1, (
        "Repeated identical context must not emit further events"
    )

    # A checkpoint change alone must also emit a new event.
    update_task_context(db_path, job_id, changed_ctx, base_chk + 1)
    events_after_chkpt = [e for e in load_execution_events(db_path, job_id)
                          if e["event_type"] == "context_update"]
    assert len(events_after_chkpt) == len(baseline_events) + 2, (
        "Checkpoint change must emit one more event"
    )

def test_record_model_request_handles_non_serialisable_messages(tmp_path) -> None:
    """Bug fix: record_model_request must not silently drop a row on bad input.

    Before the fix, json.dumps(request) would raise TypeError for Pydantic or
    other non-serialisable objects inside messages[], which the loop caught and
    dropped — leaving a gap in the model-input export.  After the fix the row
    is always inserted (with coerced data), so the export sequence is complete.
    """
    db_path = str(tmp_path / "record-request.db")
    init_db(db_path)
    job = create_job(db_path, "Request recording test")
    job_id = job["id"]

    # Normal plain-dict request — must be recorded as-is.
    plain_request = {
        "model": "openai/gpt-test",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [],
    }
    row_id = record_model_request(db_path, job_id, "openai/gpt-test", plain_request,
                                   input_tokens=10, request_type="main_agent")
    assert row_id is not None

    # Request with a non-serialisable object inside messages — must NOT raise
    # and must still produce a DB row.
    class _Unserializable:
        """Object that json.dumps cannot handle."""
        def __repr__(self): return "<Unserializable>"

    bad_request = {
        "model": "openai/gpt-test",
        "messages": [{"role": "user", "content": _Unserializable()}],
        "tools": [],
    }
    bad_row_id = record_model_request(db_path, job_id, "openai/gpt-test", bad_request,
                                       input_tokens=5, request_type="main_agent")
    assert bad_row_id is not None, "Row must be inserted even for non-serialisable payload"
    assert bad_row_id != row_id, "Two distinct rows must be created"

    # Both rows must appear in the export — no gap.
    rows = list_model_requests(db_path, job_id)
    assert len(rows) == 2, f"Expected 2 recorded requests, got {len(rows)}"


def test_db_connection_configurable_timeout(tmp_path) -> None:
    """Test db_connection accepts configurable timeout and defaults to 30.0 seconds."""
    from agent_backend.app.database import db_connection
    import inspect
    import pytest
    import time

    db_path = str(tmp_path / "timeout-test.db")

    # Check signature default timeout value
    sig = inspect.signature(db_connection)
    assert "timeout" in sig.parameters
    assert sig.parameters["timeout"].default == 30.0

    # Default timeout connection works
    with db_connection(db_path) as conn:
        conn.execute("CREATE TABLE test_tbl (id INTEGER PRIMARY KEY, val TEXT)")
        conn.execute("INSERT INTO test_tbl VALUES (1, 'hello')")

    # Custom timeout connection works
    with db_connection(db_path, timeout=10.0) as conn:
        row = conn.execute("SELECT val FROM test_tbl WHERE id=1").fetchone()
        assert row["val"] == "hello"

    # Verify timeout behavior when database is locked
    # Open exclusive transaction on raw connection
    raw_conn = sqlite3.connect(db_path, timeout=0.1, check_same_thread=False)
    raw_conn.execute("BEGIN EXCLUSIVE")
    raw_conn.execute("INSERT INTO test_tbl VALUES (2, 'locked')")

    try:
        start_time = time.time()
        with pytest.raises(sqlite3.OperationalError) as exc_info:
            with db_connection(db_path, timeout=0.2) as conn:
                conn.execute("INSERT INTO test_tbl VALUES (3, 'should_fail')")
        elapsed = time.time() - start_time
        assert "database is locked" in str(exc_info.value).lower()
        # Should have waited around 0.2s, definitely less than 2s
        assert elapsed < 2.0
    finally:
        raw_conn.rollback()
        raw_conn.close()


def test_retry_on_lock_decorator() -> None:
    """Test retry_on_lock decorator for exponential backoff, retry exhaustion, and non-lock errors."""
    from unittest.mock import MagicMock, call, patch
    from agent_backend.app.database import retry_on_lock
    import pytest

    # 1. Success on first attempt: no sleep, returns result
    mock_sleep = MagicMock()
    with patch("time.sleep", mock_sleep):
        @retry_on_lock(max_attempts=3, backoff_factor=0.1)
        def succeeds_immediately():
            return "ok"

        assert succeeds_immediately() == "ok"
        mock_sleep.assert_not_called()

    # 2. Transient lock failure: retries with exponential backoff (0.1, 0.2) then succeeds
    calls = 0
    mock_sleep = MagicMock()
    with patch("time.sleep", mock_sleep):
        @retry_on_lock(max_attempts=3, backoff_factor=0.1)
        def succeeds_on_third_attempt():
            nonlocal calls
            calls += 1
            if calls < 3:
                raise sqlite3.OperationalError("database is locked")
            return "recovered"

        assert succeeds_on_third_attempt() == "recovered"
        assert calls == 3
        assert mock_sleep.call_count == 2
        # Backoff: 0.1 * (2**0) = 0.1, 0.1 * (2**1) = 0.2
        mock_sleep.assert_any_call(0.1)
        mock_sleep.assert_any_call(0.2)

    # 3. Exhausting retries: raises OperationalError after 3 sleeps (0.1, 0.2, 0.4)
    exhaust_calls = 0
    mock_sleep = MagicMock()
    with patch("time.sleep", mock_sleep):
        @retry_on_lock(max_attempts=3, backoff_factor=0.1)
        def always_locked():
            nonlocal exhaust_calls
            exhaust_calls += 1
            raise sqlite3.OperationalError("database is locked")

        with pytest.raises(sqlite3.OperationalError) as exc_info:
            always_locked()
        assert "database is locked" in str(exc_info.value).lower()
        assert mock_sleep.call_count == 3
        mock_sleep.assert_has_calls([
            call(0.1),
            call(0.2),
            call(0.4),
        ])

    # 4. Non-lock OperationalError or other exceptions: no retries, raises immediately
    mock_sleep = MagicMock()
    with patch("time.sleep", mock_sleep):
        @retry_on_lock(max_attempts=3, backoff_factor=0.1)
        def syntax_error():
            raise sqlite3.OperationalError("syntax error near WHERE")

        with pytest.raises(sqlite3.OperationalError):
            syntax_error()
        mock_sleep.assert_not_called()

    # 5. Bare decorator @retry_on_lock works
    @retry_on_lock
    def bare_decorated():
        return 42

    assert bare_decorated() == 42


