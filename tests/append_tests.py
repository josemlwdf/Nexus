"""Append regression tests for the three database fixes to tests/test_database.py."""

NEW_TESTS = '''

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

    ctx = job["task_context"]
    chk = job["context_checkpoint"]  # 0

    # First call: sets the initial context — must emit one event.
    update_task_context(db_path, job_id, ctx, chk)
    events_after_first = [e for e in load_execution_events(db_path, job_id)
                          if e["event_type"] == "context_update"]
    assert len(events_after_first) == 1, "First real update must produce one event"

    # Subsequent no-op calls with the same context+checkpoint — must NOT add events.
    for _ in range(5):
        update_task_context(db_path, job_id, ctx, chk)

    events_after_noop = [e for e in load_execution_events(db_path, job_id)
                         if e["event_type"] == "context_update"]
    assert len(events_after_noop) == 1, (
        f"No-op updates must not emit new events; got {len(events_after_noop)}"
    )

    # A genuine change must still emit a new event.
    changed_ctx = {**ctx, "goal": "Updated goal"}
    update_task_context(db_path, job_id, changed_ctx, chk + 1)
    events_after_change = [e for e in load_execution_events(db_path, job_id)
                           if e["event_type"] == "context_update"]
    assert len(events_after_change) == 2, "Real change must add exactly one more event"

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
'''

path = 'tests/test_database.py'
with open(path, encoding='utf-8') as f:
    content = f.read()

content += NEW_TESTS

with open(path, 'w', encoding='utf-8') as f:
    f.write(content)

print('Tests appended to', path)
