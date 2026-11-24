"""Fix the no-op context_update test: use a changed context for the first real write."""

path = 'tests/test_database.py'
with open(path, encoding='utf-8') as f:
    src = f.read()

OLD = '''def test_no_op_context_update_does_not_emit_duplicate_event(tmp_path) -> None:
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
    assert len(events_after_change) == 2, "Real change must add exactly one more event"'''

NEW = '''def test_no_op_context_update_does_not_emit_duplicate_event(tmp_path) -> None:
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
    )'''

assert OLD in src, 'anchor not found'
src = src.replace(OLD, NEW, 1)
with open(path, 'w', encoding='utf-8') as f:
    f.write(src)
print('Test 2 updated')
