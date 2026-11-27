"""Apply three targeted fixes to agent_backend/app/database.py."""
import sys

path = 'agent_backend/app/database.py'
with open(path, encoding='utf-8') as f:
    src = f.read()

original = src

# ---------------------------------------------------------------------------
# Fix 1: add _tool_usage_new_events_only helper and patch _sync_history_events_conn
# ---------------------------------------------------------------------------
OLD_SYNC = 'def _sync_history_events_conn(\n    conn: sqlite3.Connection, job_id: str, history: list[Any], source: str = "runtime"\n) -> list[int]:\n    """Append only new history messages, preserving tool-call/result groups."""\n    existing_rows = conn.execute(\n        "SELECT event_type,payload FROM execution_events WHERE job_id=? ORDER BY sequence",\n        (job_id,),\n    ).fetchall()\n    existing = history_from_execution_events(\n        [\n            {"event_type": row["event_type"], "payload": json.loads(row["payload"])}\n            for row in existing_rows\n            if _json_object_or_none(row["payload"]) is not None\n        ]\n    )\n    common: int = 0\n    while (\n        common < len(existing)\n        and common < len(history)\n        and _event_histories_equivalent(existing[common], history[common])\n    ):\n        common += 1\n    # A non-prefix rewrite is not expected from the agent loop. Preserve the\n    # append-only stream and only add a suffix that is genuinely new.\n    if common < len(existing):\n        common = len(history) if existing == history else len(existing)\n    ids: list[int] = []\n    for index, message in enumerate(history[common:], common):\n        ids.append(\n            _append_execution_event_conn(\n                conn,\n                job_id,\n                _event_type_for_message(message),\n                {"message": message},\n                source,\n                event_key=f"history:{index}:{json.dumps(message, sort_keys=True, ensure_ascii=False)}",\n            )\n        )\n    return ids'

NEW_SYNC = 'def _tool_usage_new_events_only(\n    message: dict[str, Any], already_seen_ids: set[str]\n) -> dict[str, Any]:\n    """Return a copy of a tool_usage message with only events not yet persisted.\n\n    The in-memory tool_usage entry is cumulative (every new tool call appends\n    to the same list), so persisting it verbatim on each history sync produces\n    O(N^2) event-stream growth.  This helper strips out any event whose\n    ``tool_call_id`` already appears in the execution-events table so that each\n    sync only records the *new* batch.\n    """\n    new_events = [\n        ev\n        for ev in message.get("events", [])\n        if str(ev.get("tool_call_id") or "") not in already_seen_ids\n    ]\n    return {**message, "events": new_events}\n\n\ndef _sync_history_events_conn(\n    conn: sqlite3.Connection, job_id: str, history: list[Any], source: str = "runtime"\n) -> list[int]:\n    """Append only new history messages, preserving tool-call/result groups."""\n    existing_rows = conn.execute(\n        "SELECT event_type,payload FROM execution_events WHERE job_id=? ORDER BY sequence",\n        (job_id,),\n    ).fetchall()\n    existing = history_from_execution_events(\n        [\n            {"event_type": row["event_type"], "payload": json.loads(row["payload"])}\n            for row in existing_rows\n            if _json_object_or_none(row["payload"]) is not None\n        ]\n    )\n    common: int = 0\n    while (\n        common < len(existing)\n        and common < len(history)\n        and _event_histories_equivalent(existing[common], history[common])\n    ):\n        common += 1\n    # A non-prefix rewrite is not expected from the agent loop. Preserve the\n    # append-only stream and only add a suffix that is genuinely new.\n    if common < len(existing):\n        common = len(history) if existing == history else len(existing)\n\n    # Collect the tool_call_ids already persisted in tool_usage system events\n    # so we can emit only the incremental batch for each sync pass.\n    persisted_tool_call_ids: set[str] = set()\n    for row in existing_rows:\n        parsed = _json_object_or_none(row["payload"])\n        if not isinstance(parsed, dict):\n            continue\n        msg = parsed.get("message") or {}\n        if (\n            isinstance(msg, dict)\n            and msg.get("role") == "system"\n            and msg.get("system_type") == "tool_usage"\n        ):\n            for ev in msg.get("events", []):\n                cid = str(ev.get("tool_call_id") or "")\n                if cid:\n                    persisted_tool_call_ids.add(cid)\n\n    ids: list[int] = []\n    for index, message in enumerate(history[common:], common):\n        # For tool_usage system messages emit only the new events (the\n        # in-memory list is cumulative; persisting it in full every sync\n        # would produce O(N^2) growth in the event stream).\n        if (\n            isinstance(message, dict)\n            and message.get("role") == "system"\n            and message.get("system_type") == "tool_usage"\n        ):\n            incremental = _tool_usage_new_events_only(message, persisted_tool_call_ids)\n            if not incremental["events"]:\n                # Every event in this group was already persisted; skip.\n                continue\n            # Register the new IDs immediately so a second tool_usage entry\n            # in the same sync pass (same history slice) is also deduplicated.\n            for ev in incremental["events"]:\n                cid = str(ev.get("tool_call_id") or "")\n                if cid:\n                    persisted_tool_call_ids.add(cid)\n            payload_message = incremental\n        else:\n            payload_message = message\n        ids.append(\n            _append_execution_event_conn(\n                conn,\n                job_id,\n                _event_type_for_message(message),\n                {"message": payload_message},\n                source,\n                event_key=f"history:{index}:{json.dumps(message, sort_keys=True, ensure_ascii=False)}",\n            )\n        )\n    return ids'

if OLD_SYNC not in src:
    print('ERROR: Fix 1 anchor not found', file=sys.stderr)
    sys.exit(1)
src = src.replace(OLD_SYNC, NEW_SYNC, 1)
print('Fix 1 applied')

# ---------------------------------------------------------------------------
# Fix 2: suppress no-op context_update events in update_task_context
# ---------------------------------------------------------------------------
OLD_CTX = ('def update_task_context(\n'
 '    db_path: str,\n'
 '    job_id: str,\n'
 '    context: dict[str, Any],\n'
 '    checkpoint: int,\n'
 '    expected_task_id: str | None = None,\n'
 ') -> None:\n'
 '    """Update task context function."""\n'
 '    with _DB_LOCK, db_connection(db_path) as conn:\n'
 '        row = conn.execute(\n'
 '            "SELECT active_task FROM jobs WHERE id=?", (job_id,)\n'
 '        ).fetchone()\n'
 '        active = json.loads(row["active_task"] or "{}") if row else {}\n'
 '        if expected_task_id is not None and active.get("id") != expected_task_id:\n'
 '            return\n'
 '        episode_context = dict(context)\n'
 '        episode_context["project_facts"] = []\n'
 '        previous_context = active.get("task_context") or {}\n'
 '        if context.get("goal") != previous_context.get("goal"):\n'
 '            active["turn_state"] = {\n'
 '                **(active.get("turn_state") or {}),\n'
 '                "stale_goal_warning_cleared": True,\n'
 '            }\n'
 '        active["task_context"] = episode_context\n'
 '        conn.execute(\n'
 '            "UPDATE jobs SET task_context = ?, active_task=?, context_checkpoint = ?, updated_at = ? WHERE id = ?",\n'
 '            (\n'
 '                json.dumps(context),\n'
 '                json.dumps(active, ensure_ascii=False),\n'
 '                int(checkpoint),\n'
 '                _utc_now_iso(),\n'
 '                job_id,\n'
 '            ),\n'
 '        )\n'
 '        session_row = conn.execute(\n'
 '            "SELECT session_context FROM jobs WHERE id=?", (job_id,)\n'
 '        ).fetchone()\n'
 '        if session_row:\n'
 '            session = json.loads(session_row["session_context"] or "{}")\n'
 '            session["project_facts"] = list(context.get("project_facts") or [])\n'
 '            conn.execute(\n'
 '                "UPDATE jobs SET session_context=? WHERE id=?",\n'
 '                (json.dumps(session, ensure_ascii=False), job_id),\n'
 '            )\n'
 '        _append_execution_event_conn(\n'
 '            conn,\n'
 '            job_id,\n'
 '            "context_update",\n'
 '            {"context": context, "checkpoint": checkpoint},\n'
 '            source="runtime",\n'
 '        )')

NEW_CTX = ('def update_task_context(\n'
 '    db_path: str,\n'
 '    job_id: str,\n'
 '    context: dict[str, Any],\n'
 '    checkpoint: int,\n'
 '    expected_task_id: str | None = None,\n'
 ') -> None:\n'
 '    """Update task context function."""\n'
 '    with _DB_LOCK, db_connection(db_path) as conn:\n'
 '        row = conn.execute(\n'
 '            "SELECT active_task, task_context, context_checkpoint FROM jobs WHERE id=?", (job_id,)\n'
 '        ).fetchone()\n'
 '        active = json.loads(row["active_task"] or "{}") if row else {}\n'
 '        if expected_task_id is not None and active.get("id") != expected_task_id:\n'
 '            return\n'
 '        # Skip the DB write and event when nothing has actually changed.\n'
 '        # This eliminates the redundant no-op context_update events that\n'
 '        # were emitted on every loop turn even when context was unchanged.\n'
 '        previous_checkpoint = int(row["context_checkpoint"]) if row else -1\n'
 '        try:\n'
 '            previous_context_stored = json.loads(row["task_context"] or "{}") if row else {}\n'
 '        except (TypeError, ValueError):\n'
 '            previous_context_stored = {}\n'
 '        if checkpoint == previous_checkpoint and context == previous_context_stored:\n'
 '            return\n'
 '        episode_context = dict(context)\n'
 '        episode_context["project_facts"] = []\n'
 '        previous_context = active.get("task_context") or {}\n'
 '        if context.get("goal") != previous_context.get("goal"):\n'
 '            active["turn_state"] = {\n'
 '                **(active.get("turn_state") or {}),\n'
 '                "stale_goal_warning_cleared": True,\n'
 '            }\n'
 '        active["task_context"] = episode_context\n'
 '        conn.execute(\n'
 '            "UPDATE jobs SET task_context = ?, active_task=?, context_checkpoint = ?, updated_at = ? WHERE id = ?",\n'
 '            (\n'
 '                json.dumps(context),\n'
 '                json.dumps(active, ensure_ascii=False),\n'
 '                int(checkpoint),\n'
 '                _utc_now_iso(),\n'
 '                job_id,\n'
 '            ),\n'
 '        )\n'
 '        session_row = conn.execute(\n'
 '            "SELECT session_context FROM jobs WHERE id=?", (job_id,)\n'
 '        ).fetchone()\n'
 '        if session_row:\n'
 '            session = json.loads(session_row["session_context"] or "{}")\n'
 '            session["project_facts"] = list(context.get("project_facts") or [])\n'
 '            conn.execute(\n'
 '                "UPDATE jobs SET session_context=? WHERE id=?",\n'
 '                (json.dumps(session, ensure_ascii=False), job_id),\n'
 '            )\n'
 '        _append_execution_event_conn(\n'
 '            conn,\n'
 '            job_id,\n'
 '            "context_update",\n'
 '            {"context": context, "checkpoint": checkpoint},\n'
 '            source="runtime",\n'
 '        )')

if OLD_CTX not in src:
    print('ERROR: Fix 2 anchor not found', file=sys.stderr)
    sys.exit(1)
src = src.replace(OLD_CTX, NEW_CTX, 1)
print('Fix 2 applied')

# ---------------------------------------------------------------------------
# Fix 3: harden record_model_request serialisation
# ---------------------------------------------------------------------------
OLD_RECORD = ('def record_model_request(\n'
 '    db_path: str,\n'
 '    job_id: str,\n'
 '    model: str,\n'
 '    request: dict[str, Any],\n'
 '    input_tokens: int | None = None,\n'
 '    request_type: str | None = None,\n'
 ') -> int | None:\n'
 '    """Persist the exact non-credential request payload sent to the model."""\n'
 '    with _DB_LOCK, db_connection(db_path) as conn:\n'
 '        conn.execute(\n'
 '            """\n'
 '            INSERT INTO model_requests(job_id, model, request, request_type, input_tokens, total_tokens, created_at)\n'
 '            VALUES (?, ?, ?, ?, ?, ?, ?)\n'
 '            """,\n'
 '            (\n'
 '                job_id,\n'
 '                model,\n'
 '                json.dumps(request),\n'
 '                request_type,\n'
 '                input_tokens,\n'
 '                input_tokens,\n'
 '                _utc_now_iso(),\n'
 '            ),\n'
 '        )\n'
 '        return conn.execute("SELECT last_insert_rowid()").fetchone()[0]')

NEW_RECORD = ('def _coerce_json_safe(obj: Any) -> Any:\n'
 '    """Recursively coerce a value to be JSON-serialisable.\n\n'
 '    LiteLLM responses can contain non-serialisable objects (e.g. Pydantic\n'
 '    models, custom message types) inside ``messages``.  A straight\n'
 '    ``json.dumps`` on such values raises ``TypeError``, which the loop catches\n'
 '    and silently drops the entire row — leaving a gap in the model-input\n'
 '    export.  This helper converts to plain Python data first so the INSERT\n'
 '    never fails due to serialisation errors.\n'
 '    """\n'
 '    if obj is None or isinstance(obj, (bool, int, float, str)):\n'
 '        return obj\n'
 '    if isinstance(obj, dict):\n'
 '        return {k: _coerce_json_safe(v) for k, v in obj.items()}\n'
 '    if isinstance(obj, (list, tuple)):\n'
 '        return [_coerce_json_safe(v) for v in obj]\n'
 '    # Pydantic v2 / v1 models\n'
 '    if hasattr(obj, "model_dump"):\n'
 '        try:\n'
 '            return _coerce_json_safe(obj.model_dump(mode="json"))\n'
 '        except Exception:\n'
 '            pass\n'
 '    if hasattr(obj, "dict") and callable(obj.dict):\n'
 '        try:\n'
 '            return _coerce_json_safe(obj.dict())\n'
 '        except Exception:\n'
 '            pass\n'
 '    try:\n'
 '        return str(obj)\n'
 '    except Exception:\n'
 '        return None\n'
 '\n'
 '\n'
 'def record_model_request(\n'
 '    db_path: str,\n'
 '    job_id: str,\n'
 '    model: str,\n'
 '    request: dict[str, Any],\n'
 '    input_tokens: int | None = None,\n'
 '    request_type: str | None = None,\n'
 ') -> int | None:\n'
 '    """Persist the exact non-credential request payload sent to the model."""\n'
 '    # Coerce the payload to plain JSON-safe data before serialising so that\n'
 '    # non-serialisable SDK objects never cause a silent loss of the row in\n'
 '    # the caller\'s exception handler.\n'
 '    try:\n'
 '        request_json = json.dumps(_coerce_json_safe(request))\n'
 '    except Exception:\n'
 '        request_json = "{}"\n'
 '    with _DB_LOCK, db_connection(db_path) as conn:\n'
 '        conn.execute(\n'
 '            """\n'
 '            INSERT INTO model_requests(job_id, model, request, request_type, input_tokens, total_tokens, created_at)\n'
 '            VALUES (?, ?, ?, ?, ?, ?, ?)\n'
 '            """,\n'
 '            (\n'
 '                job_id,\n'
 '                model,\n'
 '                request_json,\n'
 '                request_type,\n'
 '                input_tokens,\n'
 '                input_tokens,\n'
 '                _utc_now_iso(),\n'
 '            ),\n'
 '        )\n'
 '        return conn.execute("SELECT last_insert_rowid()").fetchone()[0]')

if OLD_RECORD not in src:
    print('ERROR: Fix 3 anchor not found', file=sys.stderr)
    sys.exit(1)
src = src.replace(OLD_RECORD, NEW_RECORD, 1)
print('Fix 3 applied')

if src == original:
    print('ERROR: source unchanged after all fixes', file=sys.stderr)
    sys.exit(1)

with open(path, 'w', encoding='utf-8') as f:
    f.write(src)

print('All fixes written to', path)
