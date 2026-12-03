"""Module documentation."""

import json
import sqlite3

from agent_backend.app.database import (
    apply_compiled_state,
    cancel_pending_question,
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
    from agent_backend.app.agent.task_intake import TaskSpec, merge_spec
    from agent_backend.app.database import start_task_episode

    db_path = str(tmp_path / "episodes.db")
    init_db(db_path)
    job = create_job(db_path, prompt="old objective")
    update_task_context(
        db_path,
        job["id"],
        {**job["task_context"], "goal": "old objective", "decisions": ["old"]},
        4,
    )
    retained = get_job(db_path, job["id"])
    assert retained["task_context"]["decisions"] == ["old"]
    assert start_task_episode(
        db_path,
        job["id"],
        "new objective",
        compiled_state=merge_spec(
            {},
            TaskSpec(
                intent="new_task",
                goal="new objective",
                criteria=[
                    {
                        "id": "ac_1",
                        "description": "new objective",
                        "status": "pending",
                        "evidence": None,
                    }
                ],
            ),
            version=1,
        ),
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
















def test_compiled_modification_preserves_passed_criteria_and_adds_new_ones(
    tmp_path,
) -> None:
    """A compiled modification never drops passed criteria or their evidence."""
    from agent_backend.app.agent.task_intake import TaskSpec
    from agent_backend.app.database import update_compiled_turn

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
    active = get_job(db_path, job["id"])["active_task"]

    outcome = update_compiled_turn(
        db_path,
        job["id"],
        TaskSpec(
            intent="modify_task",
            goal="also add a regression test",
            criteria=[
                {
                    "id": "ac_1",
                    "description": "also add a regression test",
                    "status": "pending",
                    "evidence": None,
                }
            ],
        ),
        expected_task_id=active["id"],
        expected_version=int(active["compiled_state"]["version"]),
        running=False,
        message="also add a regression test",
        current_state=active["compiled_state"],
    )
    assert outcome == "applied"
    stored = get_job(db_path, job["id"])
    by_id = {item["id"]: item for item in stored["goal_contract"]["criteria"]}
    assert by_id["done"]["status"] == "passed"
    assert by_id["done"]["evidence"] == "verified"
    assert by_id["open"]["status"] == "pending"
    assert any("regression test" in item["description"] for item in by_id.values())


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
    expected = history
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

def test_submit_human_response_does_not_mutate_specification(tmp_path) -> None:
    """Persisting a turn never rewrites the specification; intake owns that."""
    from agent_backend.app.agent.task_intake import TaskSpec
    from agent_backend.app.database import update_compiled_turn

    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    job = create_job(db_path, prompt="first task")
    update_job(db_path, job["id"], status="completed")
    original = get_job(db_path, job["id"])
    original_goal = original["active_task"]["compiled_state"]["goal"]

    result = submit_human_response(
        db_path,
        job["id"],
        "now implement the payment module",
        requires_verification=True,
    )
    assert result is not None
    assert result["active_task"]["compiled_state"]["goal"] == original_goal

    active = get_job(db_path, job["id"])["active_task"]
    assert (
        update_compiled_turn(
            db_path,
            job["id"],
            TaskSpec(intent="modify_task", goal="now implement the payment module"),
            expected_task_id=active["id"],
            expected_version=int(active["compiled_state"]["version"]),
            running=False,
            message="now implement the payment module",
            current_state=active["compiled_state"],
        )
        == "applied"
    )
    assert (
        get_job(db_path, job["id"])["task_context"]["goal"]
        == "now implement the payment module"
    )


def test_compiled_new_task_replaces_stale_fallback_and_obsolete_work(tmp_path) -> None:
    from agent_backend.app.agent.task_intake import TaskSpec, merge_spec
    from agent_backend.app.database import start_task_episode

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

    spec = TaskSpec(
        intent="new_task",
        goal="implement the payment parser",
        criteria=[
            {
                "id": "ac_1",
                "description": "implement the payment parser",
                "status": "pending",
                "evidence": None,
            }
        ],
        constraints=["preserve the public API"],
    )
    assert start_task_episode(
        db_path,
        job["id"],
        "implement the payment parser",
        compiled_state=merge_spec({}, spec, version=1),
    )
    result = get_job(db_path, job["id"])
    descriptions = [item["description"] for item in result["goal_contract"]["criteria"]]
    assert "Fulfill objective: commit all" not in descriptions
    assert descriptions == ["implement the payment parser"]
    assert result["goal_contract"]["pending_work"] == []
    assert result["goal_contract"]["blockers"] == []
    assert result["goal_contract"]["constraints"] == ["preserve the public API"]
    assert result["active_task"]["turn_state"]["stale_goal_warning_cleared"] is True


def test_queued_compiled_steering_applies_at_the_loop_boundary(tmp_path) -> None:
    from agent_backend.app.agent.task_intake import TaskSpec
    from agent_backend.app.database import update_compiled_turn

    db_path = str(tmp_path / "queued-steering-contract.db")
    init_db(db_path)
    job = create_job(db_path, prompt="commit all")
    update_job(db_path, job["id"], status="running")
    submit_human_response(db_path, job["id"], "implement the payment parser")
    active = get_job(db_path, job["id"])["active_task"]
    assert (
        update_compiled_turn(
            db_path,
            job["id"],
            TaskSpec(intent="modify_task", goal="implement the payment parser"),
            expected_task_id=active["id"],
            expected_version=int(active["compiled_state"]["version"]),
            running=True,
            message="implement the payment parser",
            current_state=active["compiled_state"],
        )
        == "attached"
    )
    consume_steering_messages(
        db_path, job["id"], [{"role": "user", "content": "commit all"}]
    )

    stored = get_job(db_path, job["id"])
    assert stored["task_context"]["goal"] == "implement the payment parser"
    assert stored["goal_contract"]["objective"] == "implement the payment parser"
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

def test_compiled_steering_applies_with_mixed_acknowledgements(tmp_path) -> None:
    """The compiled substantive turn applies even with a trailing ack."""
    from agent_backend.app.agent.task_intake import TaskSpec
    from agent_backend.app.database import update_compiled_turn

    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    job = create_job(db_path, prompt="implement the parser")
    update_job(db_path, job["id"], status="running")

    submit_human_response(
        db_path, job["id"], "also add error handling", requires_verification=True
    )
    submit_human_response(db_path, job["id"], "continue", requires_verification=False)
    active = get_job(db_path, job["id"])["active_task"]
    update_compiled_turn(
        db_path,
        job["id"],
        TaskSpec(intent="modify_task", goal="also add error handling"),
        expected_task_id=active["id"],
        expected_version=int(active["compiled_state"]["version"]),
        running=True,
        message="also add error handling",
        current_state=active["compiled_state"],
    )

    initial_history: list = [{"role": "user", "content": "implement the parser"}]
    added = consume_steering_messages(db_path, job["id"], initial_history)

    assert len(added) == 2
    stored = get_job(db_path, job["id"])
    assert stored["task_context"]["goal"] == "also add error handling"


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

def test_apply_compiled_state_rejects_stale_versions(tmp_path) -> None:
    """A compiler write from an outdated version never overwrites newer state."""
    from agent_backend.app.agent.task_intake import TaskSpec, merge_spec

    db_path = str(tmp_path / "compiled-cas.db")
    init_db(db_path)
    job = create_job(db_path, prompt="initial task")
    active = get_job(db_path, job["id"])["active_task"]
    version = int(active["compiled_state"]["version"])
    spec = TaskSpec(intent="modify_task", goal="updated objective")
    merged = merge_spec(active["compiled_state"], spec, version=version + 1)
    assert (
        apply_compiled_state(
            db_path,
            job["id"],
            expected_task_id=active["id"],
            expected_version=version,
            compiled_state=merged,
        )
        == "applied"
    )
    assert (
        apply_compiled_state(
            db_path,
            job["id"],
            expected_task_id=active["id"],
            expected_version=version,
            compiled_state={**merged, "version": version + 2},
        )
        == "stale"
    )
    assert (
        get_job(db_path, job["id"])["active_task"]["compiled_state"]["version"]
        == version + 1
    )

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


def test_finalize_job_or_continue_records_completion_status_event(tmp_path) -> None:
    """running -> completed must be durably recorded as a status_change event."""
    from agent_backend.app.database import load_execution_events

    db_path = str(tmp_path / "durable-completion.db")
    init_db(db_path)
    job = create_job(db_path, prompt="finish the task")
    update_job(db_path, job["id"], status="running")

    should_continue, _ = finalize_job_or_continue(
        db_path,
        job["id"],
        status="completed",
        history=job["history"] + [{"role": "assistant", "content": "done"}],
        output="done",
        error=None,
    )
    assert should_continue is False

    events = load_execution_events(db_path, job["id"])
    status_events = [e for e in events if e["event_type"] == "status_change"]
    completion = [
        e for e in status_events if e["payload"].get("new_status") == "completed"
    ]
    assert len(completion) == 1
    assert completion[0]["payload"]["old_status"] == "running"
    assert completion[0]["payload"]["new_status"] == "completed"
    assert completion[0]["payload"]["output"] == "done"
    assert completion[0]["payload"]["error"] is None
    # Existing behavior: history messages still get event-backed sync.
    assert {"role": "assistant", "content": "done"} in [
        e["payload"].get("message")
        for e in events
        if "message" in e["payload"]
    ]


def test_finalize_job_or_continue_records_failed_status_event(tmp_path) -> None:
    """running -> failed must be durably recorded with the error payload."""
    from agent_backend.app.database import load_execution_events

    db_path = str(tmp_path / "durable-failure.db")
    init_db(db_path)
    job = create_job(db_path, prompt="fail the task")
    update_job(db_path, job["id"], status="running")

    finalize_job_or_continue(
        db_path,
        job["id"],
        status="failed",
        history=job["history"],
        output=None,
        error="boom",
    )

    events = load_execution_events(db_path, job["id"])
    failed = [
        e
        for e in events
        if e["event_type"] == "status_change"
        and e["payload"].get("new_status") == "failed"
    ]
    assert len(failed) == 1
    assert failed[0]["payload"]["old_status"] == "running"
    assert failed[0]["payload"]["error"] == "boom"


def test_finalize_job_or_continue_does_not_duplicate_unchanged_status_event(
    tmp_path,
) -> None:
    """A no-op finalize (same status) must not append a redundant status_change."""
    from agent_backend.app.database import load_execution_events

    db_path = str(tmp_path / "durable-noop.db")
    init_db(db_path)
    job = create_job(db_path, prompt="stay failed")
    update_job(db_path, job["id"], status="failed", error="first")

    finalize_job_or_continue(
        db_path,
        job["id"],
        status="failed",
        history=job["history"],
        output=None,
        error="first",
    )

    events = load_execution_events(db_path, job["id"])
    failed = [
        e
        for e in events
        if e["event_type"] == "status_change"
        and e["payload"].get("new_status") == "failed"
    ]
    # Only the update_job(queued -> failed) transition is recorded.
    assert len(failed) == 1


def test_finalize_steering_continue_records_running_transition(tmp_path) -> None:
    """Resuming via late steering must not raise and keeps a consistent status."""
    from agent_backend.app.database import load_execution_events

    db_path = str(tmp_path / "steering-transition.db")
    init_db(db_path)
    job = create_job(db_path, prompt="start")
    update_job(db_path, job["id"], status="running")
    submit_human_response(db_path, job["id"], "also add error handling")

    should_continue, _ = finalize_job_or_continue(
        db_path,
        job["id"],
        status="completed",
        history=job["history"] + [{"role": "assistant", "content": "first answer"}],
        output="first answer",
        error=None,
    )
    assert should_continue is True

    stored = get_job(db_path, job["id"])
    assert stored["status"] == "running"
    events = load_execution_events(db_path, job["id"])
    # The finalize attempt computed a completion transition, but completion never
    # took effect: the job was resumed instead.  No event may claim it completed.
    assert not any(
        e["event_type"] == "status_change"
        and e["payload"].get("new_status") == "completed"
        for e in events
    )
    # The existing running transition from update_job is still recorded.
    assert any(
        e["event_type"] == "status_change"
        and e["payload"].get("new_status") == "running"
        for e in events
    )


def test_completed_job_new_task_episode_resets_goal_and_completed_work(
    tmp_path,
) -> None:
    """A compiled new task starts a fresh episode and archives prior work."""
    from agent_backend.app.agent.task_intake import TaskSpec, merge_spec
    from agent_backend.app.database import start_task_episode

    db_path = str(tmp_path / "goal-reset.db")
    init_db(db_path)
    job = create_job(db_path, prompt="implement the parser")
    stale_context: dict = {
        **get_job(db_path, job["id"])["task_context"],
        "goal": "implement the parser",
        "acceptance_criteria": ["parser handles commas"],
        "completed_work": ["wrote tokenizer", "wrote parser skeleton"],
        "pending_work": ["add tests"],
        "blockers": ["missing fixture"],
    }
    update_task_context(db_path, job["id"], stale_context, 1)
    update_job(db_path, job["id"], status="completed")

    spec = TaskSpec(
        intent="new_task",
        goal="now implement the payment module",
        criteria=[
            {
                "id": "ac_1",
                "description": "now implement the payment module",
                "status": "pending",
                "evidence": None,
            }
        ],
    )
    started = start_task_episode(
        db_path,
        job["id"],
        "now implement the payment module",
        compiled_state=merge_spec({}, spec, version=1),
    )
    assert started is not None
    resumed = get_job(db_path, job["id"])

    assert resumed["task_context"]["goal"] == "now implement the payment module"
    assert resumed["task_context"]["completed_work"] == []
    assert resumed["task_context"]["acceptance_criteria"] == [
        "now implement the payment module"
    ]
    assert resumed["task_context"]["pending_work"] == []
    assert resumed["task_context"]["blockers"] == []


def test_completed_job_acknowledgement_does_not_reset_goal(tmp_path) -> None:
    """An acknowledgement after completion must preserve goal and completed work."""
    db_path = str(tmp_path / "ack-no-reset.db")
    init_db(db_path)
    job = create_job(db_path, prompt="implement the parser")
    stale_context: dict = {
        **get_job(db_path, job["id"])["task_context"],
        "goal": "implement the parser",
        "acceptance_criteria": ["parser handles commas"],
        "completed_work": ["wrote tokenizer"],
    }
    update_task_context(db_path, job["id"], stale_context, 1)
    update_job(db_path, job["id"], status="completed")

    resumed = submit_human_response(
        db_path, job["id"], "continue", requires_verification=False
    )

    assert resumed is not None
    assert resumed["task_context"]["goal"] == "implement the parser"
    assert resumed["task_context"]["completed_work"] == ["wrote tokenizer"]
    assert resumed["active_task"]["objective"] == "implement the parser"


def test_running_job_short_followup_steering_preserves_objective(tmp_path) -> None:
    """Short "continue"/"push"/"make a summary" steering must not wipe a
    running job's in-progress objective, criteria or completed work."""
    db_path = str(tmp_path / "followup-guard.db")
    init_db(db_path)
    job = create_job(db_path, prompt="implement the payment module")
    update_job(db_path, job["id"], status="running")
    in_progress: dict = {
        **get_job(db_path, job["id"])["task_context"],
        "goal": "implement the payment module",
        "acceptance_criteria": ["parser handles commas", "tests pass"],
        "completed_work": ["wrote tokenizer"],
        "pending_work": ["wire dispatcher"],
    }
    update_task_context(db_path, job["id"], in_progress, 1)

    for followup in ("continue", "push", "make a summary"):
        submitted = submit_human_response(db_path, job["id"], followup)
        assert submitted is not None
        assert submitted["task_context"]["goal"] == "implement the payment module"
        assert submitted["task_context"]["completed_work"] == ["wrote tokenizer"]
        assert submitted["task_context"]["acceptance_criteria"] == [
            "parser handles commas",
            "tests pass",
        ]

    # All three are still queued as steering messages.
    stored = get_job(db_path, job["id"])
    consumed = consume_steering_messages(db_path, job["id"], stored["history"])
    assert [m["content"] for m in consumed] == ["continue", "push", "make a summary"]
    after = get_job(db_path, job["id"])
    assert after["task_context"]["goal"] == "implement the payment module"
    assert after["task_context"]["completed_work"] == ["wrote tokenizer"]


def test_running_job_compiled_steering_refreshes_goal(tmp_path) -> None:
    """A compiled steering specification still updates the running goal."""
    from agent_backend.app.agent.task_intake import TaskSpec
    from agent_backend.app.database import update_compiled_turn

    db_path = str(tmp_path / "substantive-steering.db")
    init_db(db_path)
    job = create_job(db_path, prompt="implement the parser")
    update_job(db_path, job["id"], status="running")
    in_progress: dict = {
        **get_job(db_path, job["id"])["task_context"],
        "goal": "implement the parser",
        "completed_work": ["wrote tokenizer"],
    }
    update_task_context(db_path, job["id"], in_progress, 1)

    submitted = submit_human_response(
        db_path, job["id"], "also implement a pluggable backend registry"
    )
    assert submitted is not None
    active = get_job(db_path, job["id"])["active_task"]
    update_compiled_turn(
        db_path,
        job["id"],
        TaskSpec(intent="modify_task", goal="also implement a pluggable backend registry"),
        expected_task_id=active["id"],
        expected_version=int(active["compiled_state"]["version"]),
        running=True,
        message="also implement a pluggable backend registry",
        current_state=active["compiled_state"],
    )
    consume_steering_messages(db_path, job["id"], job["history"])
    refreshed = get_job(db_path, job["id"])
    assert (
        refreshed["task_context"]["goal"]
        == "also implement a pluggable backend registry"
    )


def test_init_db_migrates_legacy_multiagent_schema(tmp_path) -> None:
    """init_db drops retired child-orchestration columns/tables and their child rows."""
    import sqlite3

    db_path = str(tmp_path / "legacy-multiagent.db")
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            "CREATE TABLE jobs (id TEXT PRIMARY KEY, status TEXT NOT NULL, "
            "prompt TEXT NOT NULL, history TEXT, output TEXT, error TEXT, "
            "task_context TEXT NOT NULL DEFAULT '{}', context_checkpoint INTEGER NOT NULL DEFAULT 0, "
            "created_at TEXT NOT NULL, updated_at TEXT NOT NULL, parent_job_id TEXT, "
            "parent_status TEXT NOT NULL DEFAULT 'active', selected_categories TEXT NOT NULL DEFAULT '[]', "
            "working_path TEXT, workspace_root TEXT NOT NULL DEFAULT '/', mode TEXT NOT NULL DEFAULT 'agent');"
            "CREATE TABLE execution_registry (id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL);"
            "CREATE TABLE execution_registry_history (id INTEGER PRIMARY KEY AUTOINCREMENT, registry_job_id TEXT NOT NULL, changes TEXT NOT NULL, created_at TEXT NOT NULL);"
            "CREATE TABLE execution_registry_sequences (conversation_id TEXT PRIMARY KEY, next_id INTEGER NOT NULL);"
            "INSERT INTO jobs(id,status,prompt,history,created_at,updated_at,parent_job_id) VALUES('p1','completed','root','[]','t','t',NULL);"
            "INSERT INTO jobs(id,status,prompt,history,created_at,updated_at,parent_job_id) VALUES('c1','completed','child','[]','t','t','p1');"
        )

    init_db(db_path)
    init_db(db_path)  # idempotent

    with sqlite3.connect(db_path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        rows = {row[0] for row in conn.execute("SELECT id FROM jobs")}
    assert not (columns & {"parent_job_id", "parent_status", "selected_categories", "working_path"})
    assert not (tables & {"execution_registry", "execution_registry_history", "execution_registry_sequences"})
    # Parent preserved; legacy child row removed.
    assert rows == {"p1"}
    from agent_backend.app.database import empty_task_context

    assert empty_task_context()["subagents"] == []
