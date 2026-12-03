"""Module documentation."""

import functools
import json
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_DB_LOCK = threading.RLock()
logger = logging.getLogger(__name__)

# Database queue worker (initialized by init_database_queue)
_db_queue_worker: Any = None  # DatabaseQueueWorker | None, avoiding circular import

# Feature flag for database queue
USE_DATABASE_QUEUE = os.getenv("USE_DATABASE_QUEUE", "true").lower() in ("true", "1", "yes")

def retry_on_lock(
    max_attempts: int | Any = 3,
    backoff_factor: float = 0.1,
) -> Any:
    """Retry decorator with exponential backoff for SQLite database lock errors.

    Catches sqlite3.OperationalError with "database is locked" message and retries
    with exponential backoff: time.sleep(backoff_factor * (2 ** attempt)).
    Rethrows exception after max_attempts exhausted.
    """
    if callable(max_attempts):
        fn = max_attempts
        return _make_retry_wrapper(fn, 3, backoff_factor)

    effective_max = max_attempts if isinstance(max_attempts, int) else 3

    def decorator(fn: Any) -> Any:
        return _make_retry_wrapper(fn, effective_max, backoff_factor)

    return decorator


def _make_retry_wrapper(fn: Any, max_attempts: int, backoff_factor: float) -> Any:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        for attempt in range(max_attempts):
            try:
                return fn(*args, **kwargs)
            except sqlite3.OperationalError as exc:
                if "database is locked" in str(exc).lower():
                    delay = backoff_factor * (2 ** attempt)
                    logger.debug(
                        "Database locked, retry %d/%d after %s seconds",
                        attempt + 1,
                        max_attempts,
                        delay,
                    )
                    time.sleep(delay)
                else:
                    raise
        # Final attempt after retries exhausted
        return fn(*args, **kwargs)

    return wrapper


def init_database_queue(db_path: str) -> None:
    """Initialize the database queue worker for lock-free operations.
    
    This should be called once during application startup, after init_db().
    When enabled, all database operations will be serialized through a 
    dedicated worker thread, eliminating "database is locked" errors.
    
    Args:
        db_path: Path to the SQLite database file
    """
    global _db_queue_worker
    
    if not USE_DATABASE_QUEUE:
        logger.info("Database queue disabled via USE_DATABASE_QUEUE environment variable")
        return
        
    if _db_queue_worker is not None:
        logger.warning("Database queue worker already initialized")
        return
        
    from .database_queue import DatabaseQueueWorker
    
    _db_queue_worker = DatabaseQueueWorker(db_path, enable_wal=True)
    _db_queue_worker.start()
    logger.info("Database queue worker initialized and started")


def shutdown_database_queue() -> None:
    """Shutdown the database queue worker gracefully.
    
    This should be called during application shutdown to ensure all
    pending operations complete and resources are cleaned up.
    """
    global _db_queue_worker
    
    if _db_queue_worker is None:
        return
        
    logger.info("Shutting down database queue worker...")
    _db_queue_worker.stop()
    _db_queue_worker = None
    logger.info("Database queue worker shutdown complete")


def get_database_queue_metrics() -> dict[str, Any] | None:
    """Get current database queue metrics for monitoring.
    
    Returns:
        Dictionary with queue statistics, or None if queue is not enabled
    """
    if _db_queue_worker is None:
        return None
        
    return _db_queue_worker.get_metrics()


def _queue_operation(
    fn: Any,
    priority: int,
    timeout: float = 30.0,
    operation_name: str = "unknown"
) -> Any:
    """Execute a database operation through the queue if enabled.
    
    This helper wraps database operations to use the queue when available,
    or fall back to direct execution with the global lock.
    
    Args:
        fn: Callable that accepts a sqlite3.Connection and returns a result
        priority: Operation priority (PRIORITY_CRITICAL, PRIORITY_STANDARD, PRIORITY_BULK)
        timeout: Maximum execution time in seconds
        operation_name: Name for logging and metrics
        
    Returns:
        The result of the operation
        
    Raises:
        Any exception raised by the operation
    """
    if _db_queue_worker is not None and USE_DATABASE_QUEUE:
        # Use queue-based execution
        future = _db_queue_worker.submit_operation(
            fn,
            priority=priority,
            timeout=timeout,
            operation_name=operation_name
        )
        try:
            return future.result(timeout=timeout)
        except Exception as exc:
            # Re-raise the original exception from the worker
            raise exc
    else:
        # Fall back to direct execution with global lock
        # This maintains backward compatibility when queue is disabled
        with _DB_LOCK:
            # Open a temporary connection for this operation
            conn = sqlite3.connect(fn.__self__ if hasattr(fn, "__self__") else ":memory:", timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            try:
                result = fn(conn)
                conn.commit()
                return result
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

class RegistryValidationError(ValueError):
    """A registry input error with details that can be returned to an agent."""

    def __init__(self, code: str, details: dict[str, Any]) -> None:
        """Init function."""
        super().__init__(code)
        self.code = code
        self.details = details

    def as_tool_result(self) -> dict[str, Any]:
        """As tool result function."""
        return {"error": self.code, "details": self.details}

def _validate_registry_verification(value: Any) -> None:
    """Validate the structured verification format used by the registry tool."""
    if value is None:
        return
    issues: list[dict[str, str]] = []
    if not isinstance(value, dict):
        issues.append({"path": "verification", "expected": "object or null"})
    else:
        for check_name, check in value.items():
            prefix = f"verification.{check_name}"
            if not isinstance(check_name, str) or not check_name.strip():
                issues.append(
                    {"path": "verification", "expected": "non-empty check names"}
                )
                continue
            if not isinstance(check, dict):
                issues.append(
                    {
                        "path": prefix,
                        "expected": "object with passed:boolean and evidence:string",
                    }
                )
                continue
            for field, expected_type, expected_name in (
                ("passed", bool, "boolean"),
                ("evidence", str, "string"),
            ):
                if field not in check or type(check[field]) is not expected_type:
                    issues.append(
                        {"path": f"{prefix}.{field}", "expected": expected_name}
                    )
            for field in check.keys() - {"passed", "evidence"}:
                issues.append(
                    {"path": f"{prefix}.{field}", "expected": "no additional fields"}
                )
    if issues:
        raise RegistryValidationError(
            "invalid_verification",
            {
                "expected": {
                    "<check_name>": {"passed": "boolean", "evidence": "string"}
                },
                "issues": issues,
            },
        )

def _decode_registry_verification(value: Any) -> Any:
    """Expose structured values while preserving legacy text values."""
    if not isinstance(value, str):
        return value
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError):
        return value
    return decoded if isinstance(decoded, dict) else value

def _event_type_for_message(message: Any) -> str:
    """Event type for message function."""
    if isinstance(message, dict):
        role = message.get("role")
        if role == "user":
            return "user_message"
        if role == "assistant" and message.get("tool_calls"):
            return "tool_call"
        if role == "assistant":
            return "assistant_message"
        if role == "tool":
            return "tool_result"
    return "system_event"

def _append_execution_event_conn(
    conn: sqlite3.Connection,
    job_id: str,
    event_type: str,
    payload: Any,
    source: str,
    *,
    event_key: str | None = None,
) -> int:
    """Append an event while the caller owns the transaction."""
    value = payload if isinstance(payload, dict) else {"value": payload}
    if event_key:
        value: dict = {**value, "_event_key": event_key}
        for row in conn.execute(
            "SELECT id,payload FROM execution_events WHERE job_id=? ORDER BY sequence",
            (job_id,),
        ):
            try:
                existing = json.loads(row["payload"])
            except (TypeError, ValueError):
                continue
            if isinstance(existing, dict) and existing.get("_event_key") == event_key:
                return int(row["id"])
    next_sequence = conn.execute(
        "SELECT COALESCE(MAX(sequence), -1) + 1 FROM execution_events WHERE job_id=?",
        (job_id,),
    ).fetchone()[0]
    cursor = conn.execute(
        "INSERT INTO execution_events(job_id,sequence,event_type,payload,source,created_at) VALUES(?,?,?,?,?,?)",
        (
            job_id,
            int(next_sequence),
            event_type,
            json.dumps(value, ensure_ascii=False),
            source,
            _utc_now_iso(),
        ),
    )
    return int(cursor.lastrowid)

def append_execution_event(
    db_path: str,
    job_id: str,
    event_type: str,
    payload: Any,
    source: str = "runtime",
    *,
    event_key: str | None = None,
) -> int | None:
    """Append one ordered, optionally idempotent execution event."""
    with _DB_LOCK, db_connection(db_path) as conn:
        if not conn.execute("SELECT 1 FROM jobs WHERE id=?", (job_id,)).fetchone():
            return None
        return _append_execution_event_conn(
            conn, job_id, event_type, payload, source, event_key=event_key
        )

def load_execution_events(db_path: str, job_id: str) -> list[dict[str, Any]]:
    """Load a job's append-only event stream in sequence order."""
    with db_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id,job_id,sequence,event_type,payload,source,created_at "
            "FROM execution_events WHERE job_id=? ORDER BY sequence",
            (job_id,),
        ).fetchall()
    events: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            item["payload"] = json.loads(item["payload"])
        except (TypeError, ValueError):
            item["payload"] = {"raw": item["payload"]}
        events.append(item)
    return events

def history_from_execution_events(events: list[dict[str, Any]]) -> list[Any]:
    """Reconstruct the legacy message list from message-bearing events."""
    history: list[Any] = []
    for event in events:
        payload = event.get("payload") if isinstance(event, dict) else None
        if not isinstance(payload, dict) or "message" not in payload:
            continue
        history.append(payload["message"])
    return history

def _event_histories_equivalent(left: Any, right: Any) -> bool:
    """Event histories equivalent function."""
    if left == right:
        return True
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    if left.get("role") != right.get("role"):
        return False
    if left.get("role") == "tool":
        return left.get("tool_call_id") == right.get("tool_call_id")
    if left.get("role") == "assistant" and left.get("tool_calls"):
        return left.get("tool_calls") == right.get("tool_calls")
    return False

def _tool_usage_new_events_only(
    message: dict[str, Any], already_seen_ids: set[str]
) -> dict[str, Any]:
    """Return a copy of a tool_usage message with only events not yet persisted.

    The in-memory tool_usage entry is cumulative (every new tool call appends
    to the same list), so persisting it verbatim on each history sync produces
    O(N^2) event-stream growth.  This helper strips out any event whose
    ``tool_call_id`` already appears in the execution-events table so that each
    sync only records the *new* batch.
    """
    new_events = [
        ev
        for ev in message.get("events", [])
        if str(ev.get("tool_call_id") or "") not in already_seen_ids
    ]
    return {**message, "events": new_events}


def _stable_message_key(index: int, message: dict) -> str:
    """Build a compact, stable idempotency key for a history message."""
    import hashlib
    role = message.get("role", "")
    if role == "tool":
        tcid = str(message.get("tool_call_id") or "")
        return f"history:{index}:tool:{tcid}"
    if role == "assistant" and message.get("tool_calls"):
        ids = ",".join(
            str(c.get("id", "")) for c in (message.get("tool_calls") or [])
        )
        return f"history:{index}:assistant_calls:{ids}"
    content_raw = json.dumps(
        message.get("content", ""), sort_keys=True, ensure_ascii=False
    ).encode()
    content_hash = hashlib.sha256(content_raw).hexdigest()[:12]
    return f"history:{index}:{role}:{content_hash}"


def _sync_history_events_conn(
    conn: sqlite3.Connection, job_id: str, history: list[Any], source: str = "runtime"
) -> list[int]:
    """Append only new history messages, preserving tool-call/result groups."""
    existing_rows = conn.execute(
        "SELECT event_type,payload FROM execution_events WHERE job_id=? ORDER BY sequence",
        (job_id,),
    ).fetchall()
    existing = history_from_execution_events(
        [
            {"event_type": row["event_type"], "payload": json.loads(row["payload"])}
            for row in existing_rows
            if _json_object_or_none(row["payload"]) is not None
        ]
    )
    common: int = 0
    while (
        common < len(existing)
        and common < len(history)
        and _event_histories_equivalent(existing[common], history[common])
    ):
        common += 1
    # A non-prefix rewrite is not expected from the agent loop. Preserve the
    # append-only stream and only add a suffix that is genuinely new.
    if common < len(existing):
        common = len(history) if existing == history else len(existing)

    # Collect the tool_call_ids already persisted in tool_usage system events
    # so we can emit only the incremental batch for each sync pass.
    persisted_tool_call_ids: set[str] = set()
    for row in existing_rows:
        parsed = _json_object_or_none(row["payload"])
        if not isinstance(parsed, dict):
            continue
        msg = parsed.get("message") or {}
        if (
            isinstance(msg, dict)
            and msg.get("role") == "system"
            and msg.get("system_type") == "tool_usage"
        ):
            for ev in msg.get("events", []):
                cid = str(ev.get("tool_call_id") or "")
                if cid:
                    persisted_tool_call_ids.add(cid)

    ids: list[int] = []
    for index, message in enumerate(history[common:], common):
        # For tool_usage system messages emit only the new events (the
        # in-memory list is cumulative; persisting it in full every sync
        # would produce O(N^2) growth in the event stream).
        if (
            isinstance(message, dict)
            and message.get("role") == "system"
            and message.get("system_type") == "tool_usage"
        ):
            incremental = _tool_usage_new_events_only(message, persisted_tool_call_ids)
            if not incremental["events"]:
                # Every event in this group was already persisted; skip.
                continue
            # Register the new IDs immediately so a second tool_usage entry
            # in the same sync pass (same history slice) is also deduplicated.
            for ev in incremental["events"]:
                cid = str(ev.get("tool_call_id") or "")
                if cid:
                    persisted_tool_call_ids.add(cid)
            payload_message = incremental
        else:
            payload_message = message
        ids.append(
            _append_execution_event_conn(
                conn,
                job_id,
                _event_type_for_message(message),
                {"message": payload_message},
                source,
                event_key=_stable_message_key(index, message),
            )
        )
    return ids

def _json_object_or_none(raw: Any) -> Any:
    """Json object or none function."""
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None

@contextmanager
def db_connection(db_path: str, timeout: float = 30.0) -> Any:
    """Db connection function."""
    conn = sqlite3.connect(db_path, timeout=timeout, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

def _utc_now_iso() -> str:
    """Utc now iso function."""
    return datetime.now(UTC).isoformat()

def _job_status_conn(conn: sqlite3.Connection, job_id: str) -> str | None:
    """Return the stored job status while the caller owns the transaction."""
    row = conn.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
    return str(row["status"]) if row else None

def _blocks_cancelled_job(conn: sqlite3.Connection, job_id: str, status: str) -> bool:
    """Return True when a write would resurrect a job the user stopped.

    A run that is being torn down may still reach a write after ``/stop``.
    Those writes must not undo the user's cancellation; only another explicit
    ``cancelled`` write (or a resuming path that sets ``queued`` directly) may
    change the row at that point.
    """
    if status == "cancelled":
        return False
    return _job_status_conn(conn, job_id) == "cancelled"

def update_job_cancelled_direct(db_path: str, job_id: str) -> bool:
    """Mark a job cancelled with a short-lived connection, bypassing the queue.

    ``/stop`` must land in the database before the response returns even while
    the single-writer queue is busy with another operation, so this write uses
    its own connection with a bounded busy timeout. Returns False when the job
    does not exist.
    """
    with db_connection(db_path, timeout=5.0) as conn:
        conn.execute("BEGIN IMMEDIATE")
        old_status = _job_status_conn(conn, job_id)
        if old_status is None:
            conn.rollback()
            return False
        if old_status in {"completed", "failed"}:
            # Never rewind a finished turn: stopping is idempotent for it.
            conn.rollback()
            return True
        conn.execute(
            """
            UPDATE jobs
            SET status = 'cancelled',
                output = 'Stopped by user.',
                error = NULL,
                pending_question = NULL,
                pending_tool_call_id = NULL,
                updated_at = ?
            WHERE id = ?
            """,
            (_utc_now_iso(), job_id),
        )
        conn.execute("DELETE FROM steering_messages WHERE job_id = ?", (job_id,))
        if old_status != "cancelled":
            _append_execution_event_conn(
                conn,
                job_id,
                "status_change",
                {
                    "old_status": old_status,
                    "new_status": "cancelled",
                    "output": "Stopped by user.",
                    "error": None,
                },
                source="runtime",
            )
    return True

def _initial_goal_contract(prompt: str) -> dict[str, Any]:
    """Deterministic goal contract from explicit request bullets.

    This is the *fallback* contract used when the Task Intent Compiler did not
    produce a specification (new job before intake, legacy data, migrations).
    """
    from .agent.task_intake import criteria_from_prompt

    criteria_text: list = criteria_from_prompt(prompt)
    criteria: list = [
        {
            "id": f"criterion_{index}",
            "description": text,
            "status": "pending",
            "evidence": None,
        }
        for index, text in enumerate(criteria_text, 1)
    ]
    constraints: list = [
        text
        for text in criteria_text
        if re.search(
            r"\b(?:must not|do not|don't|without|unchanged|preserve|keep .* unchanged)\b",
            text,
            re.IGNORECASE,
        )
        and text != (prompt or "").strip()
    ]
    return {
        "objective": (prompt or "").strip(),
        "criteria": criteria,
        "constraints": constraints,
        "pending_work": [],
        "stop_reason": None,
        "status": "active",
    }

def _initial_compiled_state(
    objective: str, contract: dict[str, Any], task_context: dict[str, Any]
) -> dict[str, Any]:
    """Build the deterministic compiled snapshot used when intake is unavailable."""
    return {
        "version": 1,
        "intent": "new_task",
        "objective": str(objective or "").strip(),
        "goal": str(
            task_context.get("goal") or contract.get("objective") or objective or ""
        ).strip(),
        "criteria": [
            {
                "id": str(item.get("id") or f"ac_{index}"),
                "description": str(item.get("description") or ""),
                "status": str(item.get("status") or "pending"),
                "evidence": item.get("evidence"),
            }
            for index, item in enumerate(contract.get("criteria") or [], 1)
            if isinstance(item, dict) and item.get("description")
        ],
        "constraints": [str(x) for x in (contract.get("constraints") or [])],
        "decisions": [str(x) for x in (task_context.get("decisions") or [])],
        "project_facts": [str(x) for x in (task_context.get("project_facts") or [])],
        "completed_work": [str(x) for x in (task_context.get("completed_work") or [])],
        "pending_work": [str(x) for x in (task_context.get("pending_work") or [])],
        "blockers": [str(x) for x in (task_context.get("blockers") or [])],
        "verification": [str(x) for x in (task_context.get("verification") or [])],
    }

def init_db(db_path: str) -> None:
    """Init db function."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with db_connection(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                prompt TEXT NOT NULL,
                history TEXT,
                output TEXT,
                error TEXT,
                pending_question TEXT,
                pending_tool_call_id TEXT,
                task_context TEXT NOT NULL DEFAULT '{}',
                context_checkpoint INTEGER NOT NULL DEFAULT 0,
                thinking_level TEXT,
                thinking_level_overridden INTEGER NOT NULL DEFAULT 0,
                mode TEXT NOT NULL DEFAULT 'agent',
                workspace_root TEXT NOT NULL DEFAULT '/',
                goal_contract TEXT NOT NULL DEFAULT '{}',
                session_context TEXT NOT NULL DEFAULT '{}',
                active_task TEXT NOT NULL DEFAULT '{}',
                task_history TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """)
        columns: set = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
        if "pending_question" not in columns:
            conn.execute("ALTER TABLE jobs ADD COLUMN pending_question TEXT")
        if "pending_tool_call_id" not in columns:
            conn.execute("ALTER TABLE jobs ADD COLUMN pending_tool_call_id TEXT")
        if "task_context" not in columns:
            conn.execute(
                "ALTER TABLE jobs ADD COLUMN task_context TEXT NOT NULL DEFAULT '{}'"
            )
        if "context_checkpoint" not in columns:
            conn.execute(
                "ALTER TABLE jobs ADD COLUMN context_checkpoint INTEGER NOT NULL DEFAULT 0"
            )
        if "thinking_level" not in columns:
            conn.execute("ALTER TABLE jobs ADD COLUMN thinking_level TEXT")
        if "thinking_level_overridden" not in columns:
            conn.execute(
                "ALTER TABLE jobs ADD COLUMN thinking_level_overridden INTEGER NOT NULL DEFAULT 0"
            )
        if "mode" not in columns:
            conn.execute(
                "ALTER TABLE jobs ADD COLUMN mode TEXT NOT NULL DEFAULT 'agent'"
            )
        for name, declaration in (
            ("session_context", "TEXT NOT NULL DEFAULT '{}'"),
            ("active_task", "TEXT NOT NULL DEFAULT '{}'"),
            ("task_history", "TEXT NOT NULL DEFAULT '[]'"),
            ("workspace_root", "TEXT NOT NULL DEFAULT '/'"),
            ("goal_contract", "TEXT NOT NULL DEFAULT '{}'"),
        ):
            if name not in columns:
                conn.execute(f"ALTER TABLE jobs ADD COLUMN {name} {declaration}")
        conn.execute(
            "UPDATE jobs SET task_context = ? WHERE task_context IS NULL OR task_context = '' OR task_context = '{}'",
            (json.dumps(empty_task_context()),),
        )
        # One-time compatibility migration: fold old notes into canonical facts,
        # normalize legacy keys, then clear the obsolete column.
        from .agent.context import normalize_context

        has_legacy_scratchpad = "scratchpad" in columns
        query = (
            "SELECT id,task_context,scratchpad FROM jobs"
            if has_legacy_scratchpad
            else "SELECT id,task_context FROM jobs"
        )
        for row in conn.execute(query):
            try:
                raw = json.loads(row["task_context"] or "{}")
            except (TypeError, ValueError):
                raw: dict = {}
            ctx = normalize_context(raw)
            note = (row["scratchpad"] or "").strip() if has_legacy_scratchpad else ""
            if note and note not in ctx["project_facts"]:
                ctx["project_facts"].append(note)
            conn.execute(
                "UPDATE jobs SET task_context=? WHERE id=?",
                (json.dumps(ctx, ensure_ascii=False), row["id"]),
            )
        # Migrate each legacy job to a single active episode. Durable workspace
        # and project facts are session scoped; other notes remain task scoped.
        for row in conn.execute(
            "SELECT id,prompt,task_context,goal_contract,workspace_root,session_context,active_task FROM jobs"
        ):
            if row["active_task"] and row["active_task"] != "{}":
                continue
            try:
                ctx = json.loads(row["task_context"] or "{}")
                contract = json.loads(row["goal_contract"] or "{}")
                session = json.loads(row["session_context"] or "{}")
            except (TypeError, ValueError):
                ctx, contract, session = {}, {}, {}
            session = session if isinstance(session, dict) else {}
            session.update(
                {
                    "workspace": row["workspace_root"] or "/",
                    "project_facts": list(ctx.get("project_facts") or []),
                }
            )
            objective = str(
                contract.get("objective") or ctx.get("goal") or row["prompt"]
            )
            if not contract:
                contract = _initial_goal_contract(objective)
                if ctx.get("acceptance_criteria"):
                    contract["criteria"] = [
                        {
                            "id": f"criterion_{index}",
                            "description": str(item),
                            "status": "pending",
                            "evidence": None,
                        }
                        for index, item in enumerate(ctx["acceptance_criteria"], 1)
                    ]
            task_ctx = dict(ctx)
            task_ctx.pop("workspace", None)
            task_ctx["project_facts"] = []
            episode: dict = {
                "id": str(uuid.uuid4()),
                "objective": objective,
                "goal_contract": contract,
                "task_context": task_ctx,
                "compiled_state": _initial_compiled_state(
                    objective, contract, task_ctx
                ),
            }
            conn.execute(
                "UPDATE jobs SET session_context=?,active_task=?,goal_contract=?,task_history='[]' WHERE id=?",
                (
                    json.dumps(session, ensure_ascii=False),
                    json.dumps(episode, ensure_ascii=False),
                    json.dumps(contract, ensure_ascii=False),
                    row["id"],
                ),
            )
        if has_legacy_scratchpad:
            conn.execute("ALTER TABLE jobs DROP COLUMN scratchpad")
        # Remove the retired process-spawning multi-agent schema. Children (old
        # subagent child jobs) and the coordination registry are gone; existing
        # parent jobs and their unrelated history/data are preserved.
        if "parent_job_id" in columns:
            conn.execute("DELETE FROM jobs WHERE parent_job_id IS NOT NULL")
        conn.execute("DROP TABLE IF EXISTS execution_registry_history")
        conn.execute("DROP TABLE IF EXISTS execution_registry")
        conn.execute("DROP TABLE IF EXISTS execution_registry_sequences")
        for legacy_column in (
            "parent_job_id",
            "parent_status",
            "selected_categories",
            "working_path",
        ):
            if legacy_column in columns:
                conn.execute(f"ALTER TABLE jobs DROP COLUMN {legacy_column}")
        columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(jobs)")
        }
        conn.execute("""
            CREATE TABLE IF NOT EXISTS steering_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                content TEXT NOT NULL,
                requires_verification INTEGER NOT NULL DEFAULT 1,
                compiled_state TEXT,
                created_at TEXT NOT NULL
            )
            """)
        # Migration-safe: add requires_verification to existing databases.
        steering_columns: set = {
            row["name"] for row in conn.execute("PRAGMA table_info(steering_messages)")
        }
        if "requires_verification" not in steering_columns:
            conn.execute(
                "ALTER TABLE steering_messages ADD COLUMN requires_verification INTEGER NOT NULL DEFAULT 1"
            )
        if "compiled_state" not in steering_columns:
            conn.execute(
                "ALTER TABLE steering_messages ADD COLUMN compiled_state TEXT"
            )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_steering_messages_job_id "
            "ON steering_messages(job_id, id)"
        )
        conn.execute("""
            CREATE TABLE IF NOT EXISTS model_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                model TEXT NOT NULL,
                request TEXT NOT NULL,
                request_type TEXT,
                input_tokens INTEGER,
                output_tokens INTEGER,
                total_tokens INTEGER,
                input_estimated INTEGER NOT NULL DEFAULT 1,
                output_estimated INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            )
            """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_model_requests_job_id "
            "ON model_requests(job_id, id)"
        )
        request_columns: set = {
            row["name"] for row in conn.execute("PRAGMA table_info(model_requests)")
        }
        for name, declaration in (
            ("request_type", "TEXT"),
            ("input_tokens", "INTEGER"),
            ("output_tokens", "INTEGER"),
            ("total_tokens", "INTEGER"),
            ("input_estimated", "INTEGER NOT NULL DEFAULT 1"),
            ("output_estimated", "INTEGER NOT NULL DEFAULT 1"),
            # Provider-reported usage; NULL means the provider did not send it.
            ("prompt_tokens", "INTEGER"),
            ("completion_tokens", "INTEGER"),
            ("cached_tokens", "INTEGER"),
            ("reasoning_tokens", "INTEGER"),
            ("provider_total_tokens", "INTEGER"),
            ("status", "TEXT NOT NULL DEFAULT 'pending'"),
        ):
            if name not in request_columns:
                conn.execute(
                    f"ALTER TABLE model_requests ADD COLUMN {name} {declaration}"
                )
        conn.execute("""UPDATE model_requests SET total_tokens=
            COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0)
            WHERE total_tokens IS NULL AND (input_tokens IS NOT NULL OR output_tokens IS NOT NULL)""")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS execution_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                sequence INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                payload TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(job_id, sequence)
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_execution_events_job_sequence "
            "ON execution_events(job_id, sequence)"
        )
        # Idempotent best-effort legacy history backfill
        jobs_to_backfill = conn.execute(
            "SELECT id, history, created_at FROM jobs "
            "WHERE id NOT IN (SELECT DISTINCT job_id FROM execution_events)"
        ).fetchall()
        for b_row in jobs_to_backfill:
            b_job_id = b_row["id"]
            raw_history = b_row["history"]
            if not raw_history:
                continue
            try:
                messages = json.loads(raw_history)
                if isinstance(messages, list):
                    for seq, msg in enumerate(messages):
                        e_type = _event_type_for_message(msg)
                        conn.execute(
                            "INSERT OR IGNORE INTO execution_events(job_id, sequence, event_type, payload, source, created_at) "
                            "VALUES (?, ?, ?, ?, 'legacy_history', ?)",
                            (
                                b_job_id,
                                seq,
                                e_type,
                                json.dumps({"message": msg}, ensure_ascii=False),
                                b_row["created_at"] or _utc_now_iso(),
                            ),
                        )
            except Exception:
                continue

def create_job(
    db_path: str,
    prompt: str,
    thinking_level: str | None = None,
    workspace_root: str = "/",
    mode: str = "agent",
    *,
    compiled_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create job function.

    ``compiled_state`` is an already-compiled task specification from the Task
    Intent Compiler.  When omitted, the job starts with no compiled state and
    the deterministic goal contract derived from the prompt.
    """
    if compiled_state is not None:
        from .agent.task_intake import contract_from_state, normalize_compiled_state

        compiled_state = normalize_compiled_state(compiled_state)
    now = _utc_now_iso()
    job_id = str(uuid.uuid4())
    history: list = [{"role": "user", "content": prompt}]
    initial_thinking_level = thinking_level
    from .agent.task_intake import is_greeting

    # A conversational greeting has no task: it gets no goal contract and no
    # compiled specification, so nothing is injected, evaluated or persisted for it.
    conversational = compiled_state is None and mode == "agent" and is_greeting(prompt)
    if mode != "agent" or conversational:
        goal_contract = {}
    elif compiled_state is not None:
        goal_contract = contract_from_state(compiled_state)
    else:
        goal_contract = _initial_goal_contract(prompt)
    task_context = empty_task_context()

    with _DB_LOCK, db_connection(db_path) as conn:
        previous = conn.execute(
            "SELECT session_context FROM jobs WHERE workspace_root=? "
            "ORDER BY updated_at DESC LIMIT 1",
            (workspace_root,),
        ).fetchone()
        if previous:
            try:
                previous_context = json.loads(previous["session_context"] or "{}")
            except (TypeError, ValueError):
                previous_context: dict = {}
            if isinstance(previous_context, dict):
                session_context = dict(previous_context)
            else:
                session_context: dict = {
                    "workspace": workspace_root,
                    "project_facts": [],
                }
        else:
            session_context: dict = {"workspace": workspace_root, "project_facts": []}
        session_context.setdefault("workspace", workspace_root)
        session_context.setdefault("project_facts", [])
        active_task: dict = {
            "id": str(uuid.uuid4()),
            "objective": (
                str(compiled_state.get("objective") or "").strip()
                if compiled_state is not None
                else prompt.strip()
            )
            or prompt.strip(),
            "source_prompt": prompt,
            "goal_contract": goal_contract,
            "task_context": task_context,
            "turn_history": [],
            "turn_state": {"stale_goal_warning_cleared": False},
        }
        if compiled_state is not None:
            active_task["compiled_state"] = compiled_state
        elif conversational:
            active_task["compiled_state"] = {}
        else:
            active_task["compiled_state"] = _initial_compiled_state(
                prompt, goal_contract, task_context
            )
        conn.execute(
            """
            INSERT INTO jobs(id, status, prompt, history, output, error, task_context, context_checkpoint, thinking_level, mode, workspace_root, goal_contract, session_context, active_task, task_history, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, '[]', ?, ?)
            """,
            (
                job_id,
                "queued",
                prompt,
                json.dumps(history),
                None,
                None,
                json.dumps(task_context),
                initial_thinking_level,
                mode,
                workspace_root,
                json.dumps(goal_contract),
                json.dumps(session_context),
                json.dumps(active_task),
                now,
                now,
            ),
        )
        _append_execution_event_conn(
            conn,
            job_id,
            "user_message",
            {"message": history[0]},
            "runtime",
            event_key="history:0",
        )

    return {
        "id": job_id,
        "status": "queued",
        "prompt": prompt,
        "history": history,
        "compiled_state": active_task.get("compiled_state"),
        "output": None,
        "error": None,
        "pending_question": None,
        "pending_tool_call_id": None,
        "task_context": task_context,
        "session_context": session_context,
        "active_task": active_task,
        "task_history": [],
        "context_checkpoint": 0,
        "thinking_level": initial_thinking_level,
        "thinking_level_overridden": False,
        "mode": mode,
        "workspace_root": workspace_root,
        "goal_contract": goal_contract,
        "created_at": now,
        "updated_at": now,
    }

@retry_on_lock
def get_job(db_path: str, job_id: str) -> dict[str, Any] | None:
    """Get job function."""
    from .database_queue import PRIORITY_CRITICAL
    
    # Use queue if available and it manages the same database, otherwise fall
    # back to direct access.  When tests create jobs in a tmp_path database the
    # queue may be pointing at a different file; using it would look up the job
    # in the wrong database and return None.
    if (
        _db_queue_worker is not None
        and USE_DATABASE_QUEUE
        and str(getattr(_db_queue_worker, "db_path", None)) == str(db_path)
    ):
        def _get_job_operation(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            # Pre-fetch execution events to include in same transaction
            conn.execute(
                "SELECT id,job_id,sequence,event_type,payload,source,created_at "
                "FROM execution_events WHERE job_id=? ORDER BY sequence",
                (job_id,),
            ).fetchall()
            
            job = dict(row)
            job["history"] = json.loads(job["history"] or "[]")
            job["task_context"] = (
                json.loads(job.get("task_context") or "{}") or empty_task_context()
            )
            job["pending_question"] = (
                json.loads(job["pending_question"]) if job.get("pending_question") else None
            )
            job["goal_contract"] = json.loads(job.get("goal_contract") or "{}")
            job["session_context"] = json.loads(job.get("session_context") or "{}")
            job["active_task"] = json.loads(job.get("active_task") or "{}")
            job["task_history"] = json.loads(job.get("task_history") or "[]")
            return job
        
        future = _db_queue_worker.submit_operation(
            _get_job_operation,
            priority=PRIORITY_CRITICAL,
            timeout=5.0,
            operation_name=f"get_job({job_id[:8]})"
        )
        job = future.result(timeout=5.0)
        if job is None:
            return None
            
        # These need to be called outside the queue operation
        job.update(job_token_usage(db_path, job_id))
        return job
    else:
        # Original implementation with lock
        with _DB_LOCK, db_connection(db_path) as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            conn.execute(
                "SELECT id,job_id,sequence,event_type,payload,source,created_at "
                "FROM execution_events WHERE job_id=? ORDER BY sequence",
                (job_id,),
            ).fetchall()

        job = dict(row)
        job["history"] = json.loads(job["history"] or "[]")
        job["task_context"] = (
            json.loads(job.get("task_context") or "{}") or empty_task_context()
        )
        job["pending_question"] = (
            json.loads(job["pending_question"]) if job.get("pending_question") else None
        )
        job["goal_contract"] = json.loads(job.get("goal_contract") or "{}")
        job["session_context"] = json.loads(job.get("session_context") or "{}")
        job["active_task"] = json.loads(job.get("active_task") or "{}")
        job["task_history"] = json.loads(job.get("task_history") or "[]")
        job.update(job_token_usage(db_path, job_id))
        return job

def update_goal_contract(db_path: str, job_id: str, contract: dict[str, Any]) -> None:
    """Persist the active goal lifecycle state independently from audit history."""
    with _DB_LOCK, db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT active_task FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        if _blocks_cancelled_job(conn, job_id, "running"):
            return
        active = json.loads(row["active_task"] or "{}") if row else {}
        active["goal_contract"] = contract
        compiled = active.get("compiled_state")
        if isinstance(compiled, dict) and compiled:
            compiled = dict(compiled)
            compiled["criteria"] = [
                dict(item) for item in (contract.get("criteria") or [])
                if isinstance(item, dict)
            ]
            compiled["constraints"] = list(
                contract.get("constraints") or compiled.get("constraints") or []
            )
            active["compiled_state"] = compiled
        conn.execute(
            "UPDATE jobs SET goal_contract=?,active_task=?,updated_at=? WHERE id=?",
            (
                json.dumps(contract, ensure_ascii=False),
                json.dumps(active, ensure_ascii=False),
                _utc_now_iso(),
                job_id,
            ),
        )

def update_goal_contract_for_task(
    db_path: str, job_id: str, task_id: str, contract: dict[str, Any]
) -> bool:
    """Compare-and-set evaluator output for the episode it evaluated.

    The evaluator is the only writer allowed to transition a criterion to
    ``passed``, so its criteria are mirrored into the compiled specification.
    """
    from .agent.task_intake import normalize_compiled_state

    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT active_task FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        if not row:
            return False
        if _blocks_cancelled_job(conn, job_id, "running"):
            return False
        active = json.loads(row["active_task"] or "{}")
        if active.get("id") != task_id:
            return False
        active["goal_contract"] = contract
        if isinstance(active.get("compiled_state"), dict) and active["compiled_state"]:
            compiled = normalize_compiled_state(active["compiled_state"])
            compiled["criteria"] = [
                {
                    "id": str(item.get("id") or f"ac_{index}"),
                    "description": str(item.get("description") or ""),
                    "status": str(item.get("status") or "pending"),
                    "evidence": item.get("evidence"),
                }
                for index, item in enumerate(contract.get("criteria") or [], 1)
                if isinstance(item, dict)
            ]
            compiled["constraints"] = list(contract.get("constraints") or compiled.get("constraints") or [])
            compiled["pending_work"] = [
                str(item) for item in (contract.get("pending_work") or [])
            ]
            compiled["blockers"] = [
                str(item) for item in (contract.get("blockers") or [])
            ]
            active["compiled_state"] = compiled
        conn.execute(
            "UPDATE jobs SET goal_contract=?,active_task=?,updated_at=? WHERE id=?",
            (
                json.dumps(contract, ensure_ascii=False),
                json.dumps(active, ensure_ascii=False),
                _utc_now_iso(),
                job_id,
            ),
        )
        return True

def record_active_task_result(
    db_path: str, job_id: str, task_id: str, result: Any
) -> bool:
    """Record a completed run's result before potentially long evaluation begins."""
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT active_task FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        if not row:
            return False
        active = json.loads(row["active_task"] or "{}")
        if active.get("id") != task_id:
            return False
        active["result"] = result
        conn.execute(
            "UPDATE jobs SET active_task=? WHERE id=?",
            (json.dumps(active, ensure_ascii=False), job_id),
        )
        return True

def stale_goal_warning_cleared(db_path: str, job_id: str) -> bool:
    """Read the active turn's persisted stale-goal warning state."""
    with db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT active_task FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
    if not row:
        return False
    active = json.loads(row["active_task"] or "{}")
    return bool((active.get("turn_state") or {}).get("stale_goal_warning_cleared"))

def update_job_mode(db_path: str, job_id: str, mode: str) -> dict[str, Any] | None:
    """Persist a conversation mode selection."""
    with _DB_LOCK, db_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT prompt,goal_contract FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        if not existing:
            return None
        if mode != "agent":
            contract: dict = {}
            active = json.loads(
                conn.execute(
                    "SELECT active_task FROM jobs WHERE id=?", (job_id,)
                ).fetchone()["active_task"]
                or "{}"
            )
            active["goal_contract"] = contract
            conn.execute(
                "UPDATE jobs SET mode=?,goal_contract='{}',active_task=?,updated_at=? WHERE id=?",
                (mode, json.dumps(active), _utc_now_iso(), job_id),
            )
        else:
            active = json.loads(
                conn.execute(
                    "SELECT active_task FROM jobs WHERE id=?", (job_id,)
                ).fetchone()["active_task"]
                or "{}"
            )
            contract = json.loads(existing["goal_contract"] or "{}")
            if not contract:
                from .agent.task_intake import contract_from_state

                compiled = active.get("compiled_state")
                contract = (
                    contract_from_state(compiled)
                    if isinstance(compiled, dict) and compiled
                    else _initial_goal_contract(existing["prompt"])
                )
            active["goal_contract"] = contract
            conn.execute(
                "UPDATE jobs SET mode=?,goal_contract=?,active_task=?,updated_at=? WHERE id=?",
                (
                    mode,
                    json.dumps(contract, ensure_ascii=False),
                    json.dumps(active, ensure_ascii=False),
                    _utc_now_iso(),
                    job_id,
                ),
            )
    return get_job(db_path, job_id)

def delete_job(db_path: str, job_id: str) -> bool:
    """Delete one persisted job and return whether it existed."""
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute("DELETE FROM steering_messages WHERE job_id = ?", (job_id,))
        conn.execute("DELETE FROM model_requests WHERE job_id = ?", (job_id,))
        conn.execute("DELETE FROM execution_events WHERE job_id = ?", (job_id,))
        cursor = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
    return cursor.rowcount > 0

def delete_all_jobs(db_path: str) -> int:
    """Delete all persisted jobs and return the number removed."""
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute("DELETE FROM execution_events")
        conn.execute("DELETE FROM steering_messages")
        conn.execute("DELETE FROM model_requests")
        cursor = conn.execute("DELETE FROM jobs")
    return cursor.rowcount

def _coerce_json_safe(obj: Any) -> Any:
    """Recursively coerce a value to be JSON-serialisable.

    LiteLLM responses can contain non-serialisable objects (e.g. Pydantic
    models, custom message types) inside ``messages``.  A straight
    ``json.dumps`` on such values raises ``TypeError``, which the loop catches
    and silently drops the entire row — leaving a gap in the model-input
    export.  This helper converts to plain Python data first so the INSERT
    never fails due to serialisation errors.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {k: _coerce_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_coerce_json_safe(v) for v in obj]
    # Pydantic v2 / v1 models
    if hasattr(obj, "model_dump"):
        try:
            return _coerce_json_safe(obj.model_dump(mode="json"))
        except Exception:
            pass
    if hasattr(obj, "dict") and callable(obj.dict):
        try:
            return _coerce_json_safe(obj.dict())
        except Exception:
            pass
    try:
        return str(obj)
    except Exception:
        return None


def record_model_request(
    db_path: str,
    job_id: str,
    model: str,
    request: dict[str, Any],
    input_tokens: int | None = None,
    request_type: str | None = None,
) -> int | None:
    """Persist the exact non-credential request payload sent to the model."""
    # Coerce the payload to plain JSON-safe data before serialising so that
    # non-serialisable SDK objects never cause a silent loss of the row in
    # the caller's exception handler.
    try:
        request_json = json.dumps(_coerce_json_safe(request))
    except Exception:
        request_json = "{}"
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO model_requests(job_id, model, request, request_type, input_tokens, total_tokens, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                model,
                request_json,
                request_type,
                input_tokens,
                input_tokens,
                _utc_now_iso(),
            ),
        )
        return conn.execute("SELECT last_insert_rowid()").fetchone()[0]

def update_model_request_usage(
    db_path: str,
    request_id: int | None,
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    usage: dict[str, Any] | None = None,
) -> None:
    """Record the outcome of a model request.

    ``input_tokens``/``output_tokens`` are provider-measured values (None when
    the provider sent none).  ``usage`` may carry the extra measured counters
    (``cached_tokens``, ``reasoning_tokens``, ``total_tokens``), an
    ``estimated_output_tokens`` fallback that is stored as an estimate only, and
    ``status="cancelled"`` for a request abandoned before any usage arrived; a
    cancelled request never receives token values.
    """
    if request_id is None:
        return
    usage = usage or {}
    if usage.get("status") == "cancelled":
        with _DB_LOCK, db_connection(db_path) as conn:
            conn.execute(
                "UPDATE model_requests SET status='cancelled' WHERE id=?",
                (request_id,),
            )
        return
    estimate = usage.get("estimated_output_tokens")
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute(
            """UPDATE model_requests SET
            input_tokens=COALESCE(?, input_tokens),
            output_tokens=COALESCE(?, ?, output_tokens),
            total_tokens=COALESCE(?, input_tokens, 0) + COALESCE(?, ?, output_tokens, 0),
            input_estimated=CASE WHEN ? IS NULL THEN input_estimated ELSE 0 END,
            output_estimated=CASE WHEN ? IS NULL THEN output_estimated ELSE 0 END,
            prompt_tokens=?, completion_tokens=?, cached_tokens=?,
            reasoning_tokens=?, provider_total_tokens=?, status='completed'
            WHERE id=?""",
            (
                input_tokens,
                output_tokens,
                estimate,
                input_tokens,
                output_tokens,
                estimate,
                input_tokens,
                output_tokens,
                input_tokens,
                output_tokens,
                usage.get("cached_tokens"),
                usage.get("reasoning_tokens"),
                usage.get("total_tokens"),
                request_id,
            ),
        )

def job_token_usage(db_path: str, job_id: str) -> dict[str, Any]:
    """Job token usage function."""
    with db_connection(db_path) as conn:
        row = conn.execute(
            """SELECT COUNT(*) count, SUM(input_tokens) input, SUM(output_tokens) output,
            SUM(input_estimated) input_estimated, SUM(output_estimated) output_estimated
            FROM model_requests WHERE job_id=? AND (input_tokens IS NOT NULL OR output_tokens IS NOT NULL)""",
            (job_id,),
        ).fetchone()
        latest = conn.execute(
            "SELECT input_tokens,input_estimated FROM model_requests WHERE job_id=? AND input_tokens IS NOT NULL ORDER BY id DESC LIMIT 1",
            (job_id,),
        ).fetchone()
        split = conn.execute(
            """SELECT
            COUNT(CASE WHEN prompt_tokens IS NOT NULL OR completion_tokens IS NOT NULL
                       THEN 1 END) measured_requests,
            SUM(prompt_tokens) prompt, SUM(completion_tokens) completion,
            SUM(cached_tokens) cached, SUM(reasoning_tokens) reasoning,
            SUM(provider_total_tokens) provider_total,
            COUNT(CASE WHEN input_estimated=1 AND input_tokens IS NOT NULL
                       THEN 1 END) estimated_requests,
            SUM(CASE WHEN input_estimated=1 THEN input_tokens END) est_input,
            SUM(CASE WHEN output_estimated=1 THEN output_tokens END) est_output,
            COUNT(CASE WHEN status='cancelled' THEN 1 END) cancelled
            FROM model_requests WHERE job_id=?""",
            (job_id,),
        ).fetchone()
    count = row["count"] or 0
    return {
        "latest_request_tokens": latest["input_tokens"] if latest else None,
        "latest_request_estimated": bool(latest["input_estimated"]) if latest else None,
        "total_tokens": (row["input"] or 0) if count else None,
        "input_tokens": (row["input"] or 0) if count else None,
        "usage_estimated": bool(row["input_estimated"] or 0) if count else None,
        # Provider-reported counters and payload-size estimates, kept apart so
        # reports never mix a measurement with a guess.  NULL sums stay None.
        "token_usage": {
            "measured": {
                "requests": split["measured_requests"] or 0,
                "prompt_tokens": split["prompt"],
                "completion_tokens": split["completion"],
                "cached_tokens": split["cached"],
                "reasoning_tokens": split["reasoning"],
                "total_tokens": split["provider_total"],
            },
            "estimated": {
                "requests": split["estimated_requests"] or 0,
                "input_tokens": split["est_input"],
                "output_tokens": split["est_output"],
            },
            "cancelled_requests": split["cancelled"] or 0,
        },
    }

def list_model_requests(db_path: str, job_id: str) -> list[dict[str, Any]]:
    """Return recorded model request payloads in send order."""
    with db_connection(db_path) as conn:
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'model_requests'"
        ).fetchone()
        if not table:
            return []
        rows = conn.execute(
            "SELECT model, request FROM model_requests WHERE job_id = ? ORDER BY id",
            (job_id,),
        ).fetchall()
    return [{"model": row["model"], **json.loads(row["request"])} for row in rows]

def has_main_agent_model_request(db_path: str, job_id: str) -> bool:
    """Return whether a job has already issued a main-agent model request."""
    with db_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT request, request_type FROM model_requests WHERE job_id = ? ORDER BY id",
            (job_id,),
        ).fetchall()
    for row in rows:
        request = json.loads(row["request"] or "{}")
        request_type = row["request_type"]
        # Older context-compaction requests used a JSON response format.
        if request_type == "main_agent" or (
            request_type is None
            and request.get("response_format") != {"type": "json_object"}
        ):
            return True
    return False

def update_job(
    db_path: str,
    job_id: str,
    *,
    status: str,
    history: list[dict[str, Any]] | None = None,
    output: str | None = None,
    error: str | None = None,
    pending_question: dict[str, Any] | None = None,
    pending_tool_call_id: str | None = None,
    thinking_level: str | None = None,
    update_thinking_level: bool = False,
) -> None:
    """Update job function."""
    from .database_queue import PRIORITY_STANDARD

    now = _utc_now_iso()
    history_json = (
        json.dumps(history)
        if history is not None
        else None
    )
    question_json = (
        json.dumps(pending_question) if pending_question is not None else None
    )

    # Use queue if available and it manages the same database.
    if (
        _db_queue_worker is not None
        and USE_DATABASE_QUEUE
        and str(getattr(_db_queue_worker, "db_path", None)) == str(db_path)
    ):
        def _update_job_operation(conn: sqlite3.Connection) -> None:
            current_row = conn.execute(
                "SELECT status FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            old_status = current_row["status"] if current_row else None
            if _blocks_cancelled_job(conn, job_id, status):
                return
            conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    history = COALESCE(?, history),
                    output = COALESCE(?, output),
                    error = ?,
                    pending_question = ?,
                    pending_tool_call_id = ?,
                    thinking_level = CASE WHEN ? THEN ? ELSE thinking_level END,
                    thinking_level_overridden = CASE WHEN ? THEN 1 ELSE thinking_level_overridden END,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    history_json,
                    output,
                    error,
                    question_json,
                    pending_tool_call_id,
                    int(update_thinking_level),
                    thinking_level,
                    int(update_thinking_level),
                    now,
                    job_id,
                ),
            )
            if history is not None:
                _sync_history_events_conn(
                    conn,
                    job_id,
                    history,
                    source="runtime",
                )
            if old_status is not None and old_status != status:
                _append_execution_event_conn(
                    conn,
                    job_id,
                    "status_change",
                    {
                        "old_status": old_status,
                        "new_status": status,
                        "output": output,
                        "error": error,
                    },
                    source="runtime",
                )
        
        future = _db_queue_worker.submit_operation(
            _update_job_operation,
            priority=PRIORITY_STANDARD,
            timeout=30.0,
            operation_name=f"update_job({job_id[:8]},{status})"
        )
        future.result(timeout=30.0)
    else:
        # Original implementation with lock
        with _DB_LOCK, db_connection(db_path) as conn:
            current_row = conn.execute(
                "SELECT status FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            old_status = current_row["status"] if current_row else None
            if _blocks_cancelled_job(conn, job_id, status):
                return
            conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    history = COALESCE(?, history),
                    output = COALESCE(?, output),
                    error = ?,
                    pending_question = ?,
                    pending_tool_call_id = ?,
                    thinking_level = CASE WHEN ? THEN ? ELSE thinking_level END,
                    thinking_level_overridden = CASE WHEN ? THEN 1 ELSE thinking_level_overridden END,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    history_json,
                    output,
                    error,
                    question_json,
                    pending_tool_call_id,
                    int(update_thinking_level),
                    thinking_level,
                    int(update_thinking_level),
                    now,
                    job_id,
                ),
            )
            if history is not None:
                _sync_history_events_conn(
                    conn,
                    job_id,
                    history,
                    source="runtime",
                )
            if old_status is not None and old_status != status:
                _append_execution_event_conn(
                    conn,
                    job_id,
                    "status_change",
                    {
                        "old_status": old_status,
                        "new_status": status,
                        "output": output,
                        "error": error,
                    },
                    source="runtime",
                )

def empty_task_context() -> dict[str, Any]:
    """Empty task context function."""
    return {
        "goal": "",
        "acceptance_criteria": [],
        "constraints": [],
        "decisions": [],
        "project_facts": [],
        "files_changed": [],
        "interfaces": [],
        "completed_work": [],
        "verification": [],
        "pending_work": [],
        "blockers": [],
        "subagents": [],
    }

def _is_short_followup_steering(objective: str) -> bool:
    """Return True for flow-control follow-ups that must not reset a running goal.

    The intake skip rules and steering consumers share one definition so the
    compiler is never invoked for "continue"/"push"-style wrappers.
    """
    from .agent.task_intake import is_short_followup

    return is_short_followup(objective)

def update_task_context(
    db_path: str,
    job_id: str,
    context: dict[str, Any],
    checkpoint: int,
    expected_task_id: str | None = None,
) -> None:
    """Update task context function."""
    with _DB_LOCK, db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT active_task, task_context, context_checkpoint FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        active = json.loads(row["active_task"] or "{}") if row else {}
        if expected_task_id is not None and active.get("id") != expected_task_id:
            return
        if _blocks_cancelled_job(conn, job_id, "running"):
            return
        # Skip the DB write and event when nothing has actually changed.
        # This eliminates the redundant no-op context_update events that
        # were emitted on every loop turn even when context was unchanged.
        previous_checkpoint = int(row["context_checkpoint"]) if row else -1
        try:
            previous_context_stored = json.loads(row["task_context"] or "{}") if row else {}
        except (TypeError, ValueError):
            previous_context_stored = {}
        if checkpoint == previous_checkpoint and context == previous_context_stored:
            return
        episode_context = dict(context)
        episode_context["project_facts"] = []
        previous_context = active.get("task_context") or {}
        if context.get("goal") != previous_context.get("goal"):
            active["turn_state"] = {
                **(active.get("turn_state") or {}),
                "stale_goal_warning_cleared": True,
            }
        active["task_context"] = episode_context
        conn.execute(
            "UPDATE jobs SET task_context = ?, active_task=?, context_checkpoint = ?, updated_at = ? WHERE id = ?",
            (
                json.dumps(context),
                json.dumps(active, ensure_ascii=False),
                int(checkpoint),
                _utc_now_iso(),
                job_id,
            ),
        )
        session_row = conn.execute(
            "SELECT session_context FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        if session_row:
            session = json.loads(session_row["session_context"] or "{}")
            session["project_facts"] = list(context.get("project_facts") or [])
            conn.execute(
                "UPDATE jobs SET session_context=? WHERE id=?",
                (json.dumps(session, ensure_ascii=False), job_id),
            )
        _append_execution_event_conn(
            conn,
            job_id,
            "context_update",
            {"context": context, "checkpoint": checkpoint},
            source="runtime",
        )

def update_session_context(db_path: str, job_id: str, context: dict[str, Any]) -> None:
    """Persist durable session scoped facts."""
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute(
            "UPDATE jobs SET session_context=?,updated_at=? WHERE id=?",
            (json.dumps(context, ensure_ascii=False), _utc_now_iso(), job_id),
        )

def start_task_episode(
    db_path: str,
    job_id: str,
    objective: str,
    history_start_index: int | None = None,
    expected_task_id: str | None = None,
    *,
    compiled_state: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Archive the active episode and initialize a fresh task contract/context.

    The current episode is archived (with its result and status) before the
    fresh episode starts.  A new episode always clears the job's terminal
    output/error so the next run begins cleanly.
    """
    if compiled_state is not None:
        from .agent.task_intake import apply_spec_extras, contract_from_state, normalize_compiled_state

        compiled_state = normalize_compiled_state(compiled_state)
    now = _utc_now_iso()
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            return None
        history = json.loads(row["task_history"] or "[]")
        active = json.loads(row["active_task"] or "{}")
        if expected_task_id is not None and active.get("id") != expected_task_id:
            return None
        history.append(
            {
                **active,
                "result": active.get("result", row["output"]),
                "status": active.get("status", row["status"]),
                "archived_at": _utc_now_iso(),
            }
        )
        if compiled_state is not None:
            contract = contract_from_state(compiled_state)
            objective = str(compiled_state.get("objective") or objective)
        else:
            contract = _initial_goal_contract(objective)
        context = empty_task_context()
        context["goal"] = objective
        context["acceptance_criteria"] = [
            str(item.get("description") or "")
            for item in ((compiled_state or {}).get("criteria") or [])
            if isinstance(item, dict) and item.get("description")
        ]
        if compiled_state is not None:
            context["constraints"] = list(compiled_state.get("constraints") or [])
            context["decisions"] = list(compiled_state.get("decisions") or [])
            apply_spec_extras(context, compiled_state)
        active: dict = {
            "id": str(uuid.uuid4()),
            "objective": objective,
            "goal_contract": contract,
            "task_context": context,
            "turn_history": [],
            "turn_state": {
                "stale_goal_warning_cleared": compiled_state is not None
            },
            "history_start_index": history_start_index
            if history_start_index is not None
            else len(json.loads(row["history"] or "[]")),
        }
        if compiled_state is not None:
            active["compiled_state"] = compiled_state
        conn.execute(
            "UPDATE jobs SET prompt=?,task_history=?,active_task=?,goal_contract=?,task_context=?,context_checkpoint=0,output=NULL,error=NULL,updated_at=? WHERE id=?",
            (
                objective,
                json.dumps(history, ensure_ascii=False),
                json.dumps(active, ensure_ascii=False),
                json.dumps(contract, ensure_ascii=False),
                json.dumps(context, ensure_ascii=False),
                now,
                job_id,
            ),
        )
    return active

def apply_compiled_state(
    db_path: str,
    job_id: str,
    *,
    expected_task_id: str | None,
    expected_version: int | None = None,
    compiled_state: dict[str, Any],
    new_episode_objective: str | None = None,
    history_start_index: int | None = None,
) -> str:
    """Persist a compiled specification under optimistic concurrency control.

    Returns ``"applied"`` on success, ``"new_task"`` when a fresh episode was
    started, ``"stale"`` when the version/task changed underneath the compile,
    or ``"missing"`` when the job does not exist.  The compiler never gains a
    second chance to overwrite a newer specification.
    """
    from .agent.task_intake import apply_spec_extras, contract_from_state, normalize_compiled_state

    compiled_state = normalize_compiled_state(compiled_state)
    is_new_task = new_episode_objective is not None
    if is_new_task:
        result = start_task_episode(
            db_path,
            job_id,
            new_episode_objective,
            history_start_index,
            expected_task_id=expected_task_id,
            compiled_state=compiled_state,
        )
        if result is None:
            return "missing" if get_job(db_path, job_id) is None else "stale"
        return "new_task"
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT active_task,goal_contract,task_context FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        if not row:
            return "missing"
        active = json.loads(row["active_task"] or "{}")
        if expected_task_id is not None and active.get("id") != expected_task_id:
            return "stale"
        current = normalize_compiled_state(active.get("compiled_state") or {})
        if expected_version is not None and int(current.get("version") or 0) != int(expected_version):
            return "stale"
        if int(compiled_state.get("version") or 0) <= int(current.get("version") or 0):
            return "stale"
        contract = json.loads(row["goal_contract"] or "{}") or {}
        contract = contract_from_state(compiled_state, contract)
        previous_context = json.loads(row["task_context"] or "{}") or empty_task_context()
        context = dict(previous_context)
        context["goal"] = str(compiled_state.get("goal") or "")
        context["acceptance_criteria"] = [
            str(item.get("description") or "")
            for item in (compiled_state.get("criteria") or [])
            if isinstance(item, dict) and item.get("description")
        ]
        context["constraints"] = list(compiled_state.get("constraints") or [])
        apply_spec_extras(context, compiled_state)
        if compiled_state.get("decisions"):
            # Decisions are agent-owned once execution starts; the compiler only
            # carries the ones it was shown, so an empty spec must not erase them.
            context["decisions"] = list(compiled_state["decisions"])
        if compiled_state.get("intent") == "new_task":
            context["completed_work"] = []
            context["pending_work"] = []
            context["blockers"] = []
            context["verification"] = []
        active["compiled_state"] = compiled_state
        active["goal_contract"] = contract
        active["objective"] = str(compiled_state.get("objective") or active.get("objective") or "")
        active["turn_state"] = {
            **(active.get("turn_state") or {}),
            "stale_goal_warning_cleared": True,
        }
        episode_context = dict(context)
        episode_context["project_facts"] = []
        active["task_context"] = episode_context
        conn.execute(
            "UPDATE jobs SET task_context=?,active_task=?,goal_contract=?,updated_at=? WHERE id=?",
            (
                json.dumps(context, ensure_ascii=False),
                json.dumps(active, ensure_ascii=False),
                json.dumps(contract, ensure_ascii=False),
                _utc_now_iso(),
                job_id,
            ),
        )
        session_row = conn.execute(
            "SELECT session_context FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        if session_row and compiled_state.get("project_facts"):
            session = json.loads(session_row["session_context"] or "{}")
            session["project_facts"] = list(compiled_state.get("project_facts") or [])
            conn.execute(
                "UPDATE jobs SET session_context=? WHERE id=?",
                (json.dumps(session, ensure_ascii=False), job_id),
            )
        _append_execution_event_conn(
            conn,
            job_id,
            "context_update",
            {"context": context, "intent": compiled_state.get("intent"), "version": compiled_state.get("version")},
            source="task_intake",
        )
    return "applied"

def update_compiled_turn(
    db_path: str,
    job_id: str,
    spec: Any,
    *,
    expected_task_id: str | None,
    expected_version: int,
    running: bool,
    message: str,
    current_state: dict[str, Any] | None = None,
) -> str:
    """Persist one compiled turn.

    * Running: attach the merged snapshot to the queued steering message.
    * Idle: apply the merged snapshot to the active episode (version CAS).

    Returns ``"attached"``, ``"applied"``, ``"stale"`` or ``"missing"``.
    """
    from .agent.task_intake import merge_spec, normalize_compiled_state

    base_state = normalize_compiled_state(current_state or {})
    if running:
        # Repeated compiles within one task only keep evaluator verdicts; the
        # pending criteria are replaced by the newest specification so stale
        # pending items do not accumulate across recompiles.
        base_state = {
            **base_state,
            "criteria": [
                item
                for item in (base_state.get("criteria") or [])
                if item.get("status") == "passed"
            ],
        }
        merged = merge_spec(base_state, spec, version=int(expected_version) + 1)
        with _DB_LOCK, db_connection(db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT active_task FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            if not row:
                return "missing"
            active = json.loads(row["active_task"] or "{}")
            if expected_task_id is not None and active.get("id") != expected_task_id:
                return "stale"
            current = normalize_compiled_state(active.get("compiled_state") or {})
            if int(current.get("version") or 0) != int(expected_version):
                return "stale"
            pending = conn.execute(
                "SELECT id FROM steering_messages WHERE job_id=? AND content=? "
                "ORDER BY id DESC LIMIT 1",
                (job_id, message),
            ).fetchone()
            if not pending:
                return "stale"
            conn.execute(
                "UPDATE steering_messages SET compiled_state=? WHERE id=?",
                (json.dumps(merged, ensure_ascii=False), pending["id"]),
            )
        return "attached"

    job = get_job(db_path, job_id) or {}
    active = job.get("active_task") or {}
    if expected_task_id is not None and active.get("id") != expected_task_id:
        return "stale"
    current = normalize_compiled_state(current_state or {})
    # The persisted criteria are authoritative: a modification merges onto
    # whatever the evaluator and earlier compiles left there.
    persisted_criteria = (active.get("compiled_state") or {}).get("criteria")
    if not isinstance(persisted_criteria, list) or not persisted_criteria:
        persisted_criteria = json.loads(job.get("goal_contract") or "{}").get("criteria")
    if isinstance(persisted_criteria, list) and persisted_criteria:
        current["criteria"] = [
            {
                "id": str(item.get("id") or f"ac_{index}"),
                "description": str(item.get("description") or ""),
                "status": str(item.get("status") or "pending"),
                "evidence": item.get("evidence"),
            }
            for index, item in enumerate(persisted_criteria, 1)
            if isinstance(item, dict) and item.get("description")
        ]
    merged = merge_spec(current, spec, version=int(expected_version) + 1)
    return apply_compiled_state(
        db_path,
        job_id,
        expected_task_id=expected_task_id,
        expected_version=int(expected_version),
        compiled_state=merged,
    )


def apply_compiled_state_with_retry(
    db_path: str,
    job_id: str,
    *,
    expected_task_id: str | None,
    compiler: Any,
) -> str:
    """Compile a turn against the fresh state and apply under version CAS.

    ``compiler`` receives ``(job, current_compiled_state)`` and returns a
    :class:`~agent_backend.app.agent.task_intake.TaskSpec`.  A stale compare-and-
    set triggers exactly one recompile against the newer state; a second
    conflict is reported as ``"stale"`` and never overwrites the winner.
    """
    from .agent.task_intake import IntakeError, merge_spec

    outcome = "stale"
    for _attempt in range(2):
        job = get_job(db_path, job_id)
        if not job:
            return "missing"
        active = job.get("active_task") or {}
        current = active.get("compiled_state") or {}
        try:
            spec = compiler(job, current)
        except IntakeError:
            return "unavailable"
        merged = merge_spec(current, spec, version=int(current.get("version") or 0) + 1)
        outcome = apply_compiled_state(
            db_path,
            job_id,
            expected_task_id=active.get("id"),
            expected_version=int(current.get("version") or 0),
            compiled_state=merged,
        )
        if outcome != "stale":
            return outcome
        expected_task_id = active.get("id")
    return outcome

def update_goal_in_episode(db_path: str, job_id: str, new_goal: str) -> bool:
    """Update the goal field of the active episode without resetting context.

    Called when a steering message is classified as a follow-up (not a new task)
    but contains a new concrete objective.
    """
    with _DB_LOCK, db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT task_context, active_task FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        if not row:
            return False
        ctx = json.loads(row["task_context"] or "{}") or empty_task_context()
        active = json.loads(row["active_task"] or "{}")
        ctx["goal"] = new_goal
        # Clear pending_work so stale steps from previous sub-task don't persist.
        ctx["pending_work"] = []
        active["objective"] = new_goal
        active["turn_state"] = {
            **(active.get("turn_state") or {}),
            "stale_goal_warning_cleared": True,
        }
        active["task_context"] = {k: v for k, v in ctx.items() if k != "project_facts"}
        conn.execute(
            "UPDATE jobs SET task_context=?, active_task=?, updated_at=? WHERE id=?",
            (
                json.dumps(ctx, ensure_ascii=False),
                json.dumps(active, ensure_ascii=False),
                _utc_now_iso(),
                job_id,
            ),
        )
    return True

def append_history(
    db_path: str, job_id: str, role: str, content: str
) -> dict[str, Any] | None:
    """Append history function."""
    job = get_job(db_path, job_id)
    if not job:
        return None

    history = job["history"]
    history.append({"role": role, "content": content})
    update_job(
        db_path, job_id, status=job["status"], history=history, error=job.get("error")
    )

    return get_job(db_path, job_id)

def list_jobs_by_status(db_path: str, *, status: str) -> list[str]:
    """Return job IDs matching a given status."""
    with db_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id FROM jobs WHERE status = ? ORDER BY created_at ASC",
            (status,),
        ).fetchall()
    return [row["id"] for row in rows]

def list_jobs(db_path: str, *, limit: int = 50) -> list[dict[str, Any]]:
    """Return the most recent jobs (newest first) with parsed history."""
    safe_limit = max(1, min(int(limit), 500))
    with db_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()

    jobs: list[dict[str, Any]] = []
    for row in rows:
        job = dict(row)
        job["history"] = json.loads(job["history"] or "[]")
        job["task_context"] = (
            json.loads(job.get("task_context") or "{}") or empty_task_context()
        )
        job["pending_question"] = (
            json.loads(job["pending_question"]) if job.get("pending_question") else None
        )
        job["goal_contract"] = json.loads(job.get("goal_contract") or "{}")
        job["session_context"] = json.loads(job.get("session_context") or "{}")
        job["active_task"] = json.loads(job.get("active_task") or "{}")
        job["task_history"] = json.loads(job.get("task_history") or "[]")
        job.update(job_token_usage(db_path, job["id"]))
        jobs.append(job)
    return jobs

def submit_human_response(
    db_path: str,
    job_id: str,
    response_text: str,
    expected_task_id: str | None = None,
    requires_verification: bool = True,
) -> dict[str, Any] | None:
    """Queue steering while a job runs, or resume a stopped conversation.

    Persisting the turn itself never mutates the task specification.  When a
    running job later consumes the steering message, the Task Intent Compiler
    output stored beside the message is applied under a version check (see
    :func:`consume_steering_messages`).  For an idle job the queued turn is
    compiled by the worker before it starts (see :func:`apply_compiled_state`).
    ``requires_verification`` records whether the turn carries real
    requirements so social/acknowledgement turns never rewrite the objective.
    """
    steering_queued: bool = False
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            return None

        job = dict(row)
        if expected_task_id is not None:
            active = json.loads(job.get("active_task") or "{}")
            if active.get("id") != expected_task_id:
                raise ValueError("active_task_changed")
        if job["status"] == "queued":
            raise ValueError("job_not_resumable")
        history = json.loads(job["history"] or "[]")
        active = json.loads(job.get("active_task") or "{}")
        active["turn_state"] = {
            **(active.get("turn_state") or {}),
            "stale_goal_warning_cleared": False,
        }
        context = json.loads(job.get("task_context") or "{}")

        if job["status"] == "running":
            now = _utc_now_iso()
            conn.execute(
                "INSERT INTO steering_messages(job_id, content, requires_verification, created_at) "
                "VALUES (?, ?, ?, ?)",
                (job_id, response_text, int(requires_verification), now),
            )
            conn.execute(
                "UPDATE jobs SET updated_at = ? WHERE id = ?", (now, job_id)
            )
            _append_execution_event_conn(
                conn,
                job_id,
                "steering",
                {
                    "content": response_text,
                    "requires_verification": requires_verification,
                },
                source="steering",
            )
            steering_queued: bool = True
        else:
            if job.get("pending_tool_call_id"):
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": job["pending_tool_call_id"],
                        "content": response_text,
                    }
                )
                pending_id = str(job["pending_tool_call_id"])
                pending_call = next(
                    (
                        call
                        for message in reversed(history[:-1])
                        if message.get("role") == "assistant"
                        for call in message.get("tool_calls", [])
                        if str(call.get("id") or "") == pending_id
                    ),
                    {},
                )
                function = pending_call.get("function") or {}
                arguments = function.get("arguments") or {}
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except (TypeError, ValueError):
                        arguments: dict = {}
                history.append(
                    {
                        "role": "system",
                        "system_type": "tool_usage",
                        "tool_call_batch": pending_id,
                        "events": [
                            {
                                "tool_call_id": pending_id,
                                "name": str(function.get("name") or "ask_question"),
                                "arguments": arguments
                                if isinstance(arguments, dict)
                                else {},
                                "status": "SUCCESS",
                            }
                        ],
                    }
                )
            else:
                history.append({"role": "user", "content": response_text})
            conn.execute(
                """
                UPDATE jobs
                SET status = 'queued',
                    history = ?,
                    output = 'Resumed with user input.',
                    error = NULL,
                    pending_question = NULL,
                    pending_tool_call_id = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    json.dumps(history),
                    _utc_now_iso(),
                    job_id,
                ),
            )
            _sync_history_events_conn(conn, job_id, history, source="runtime")

    updated_job = get_job(db_path, job_id)
    if updated_job and steering_queued:
        updated_job["steering_queued"] = True
    return updated_job


def archive_superseded_criteria(
    db_path: str,
    job_id: str,
    previous_contract: dict[str, Any] | None,
    *,
    task_id: str | None = None,
) -> None:
    """Archive passed criteria before a compiled specification replaces them."""
    passed = [
        item
        for item in ((previous_contract or {}).get("criteria") or [])
        if isinstance(item, dict) and item.get("status") == "passed"
    ]
    if not passed:
        return
    with _DB_LOCK, db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT active_task FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        if not row:
            return
        active = json.loads(row["active_task"] or "{}")
        if task_id is not None and active.get("id") != task_id:
            return
        active.setdefault("turn_history", []).append(
            {"criteria": passed, "archived_at": _utc_now_iso()}
        )
        conn.execute(
            "UPDATE jobs SET active_task=? WHERE id=?",
            (json.dumps(active, ensure_ascii=False), job_id),
        )


def retry_failed_job(db_path: str, job_id: str) -> dict[str, Any] | None:
    """Transition a failed job back to queued status while preserving its history.

    Returns the updated job dict, or None if the job does not exist or is not
    currently in ``failed`` status.
    """
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            return None
        job = dict(row)
        if job["status"] != "failed":
            return None
        conn.execute(
            """
            UPDATE jobs
            SET status = 'queued',
                error = NULL,
                output = 'Retrying failed request.',
                pending_question = NULL,
                pending_tool_call_id = NULL,
                updated_at = ?
            WHERE id = ?
            """,
            (_utc_now_iso(), job_id),
        )
    return get_job(db_path, job_id)

def cancel_pending_question(db_path: str, job_id: str) -> dict[str, Any] | None:
    """Discard an unanswered question and queue the conversation."""
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            return None
        job = dict(row)
        if job["status"] != "awaiting_input" or not job.get("pending_question"):
            raise ValueError("job_not_awaiting_input")
        history = json.loads(job["history"] or "[]")
        pending_id = str(job.get("pending_tool_call_id") or "")
        if pending_id:
            cleaned: list[dict[str, Any]] = []
            removed: bool = False
            for message in history:
                if message.get("role") == "assistant" and isinstance(
                    message.get("tool_calls"), list
                ):
                    calls = message["tool_calls"]
                    remaining: list = [
                        call
                        for call in calls
                        if str(call.get("id") or "") != pending_id
                    ]
                    removed = removed or len(remaining) != len(calls)
                    if remaining:
                        updated = dict(message)
                        updated["tool_calls"] = remaining
                        cleaned.append(updated)
                    elif len(remaining) == len(calls):
                        cleaned.append(message)
                    continue
                cleaned.append(message)
            if not removed:
                raise ValueError("job_not_awaiting_input")
            history = cleaned
        history.append(
            {
                "role": "system",
                "content": "The user cancelled the pending question without answering it. Continue without inferring or inventing an answer.",
            }
        )
        conn.execute(
            """UPDATE jobs SET status = 'queued', history = ?, output = 'Question cancelled.',
               error = NULL, pending_question = NULL, pending_tool_call_id = NULL, updated_at = ?
               WHERE id = ?""",
            (json.dumps(history), _utc_now_iso(), job_id),
        )
        _sync_history_events_conn(conn, job_id, history, source="runtime")
    return get_job(db_path, job_id)

def consume_steering_messages(
    db_path: str, job_id: str, history: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Append queued steering to history and apply any compiled specifications.

    Compilation happens at ingress, never under this lock.  Each consumed
    message carries an optional compiled state; it is only applied when its
    version is strictly newer than the run's compiled version, so a late
    compile can never overwrite a newer specification.
    """
    from .agent.task_intake import apply_spec_extras, contract_from_state, normalize_compiled_state

    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        job = conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not job or job["status"] != "running":
            return []

        rows = conn.execute(
            "SELECT id, content, requires_verification, compiled_state FROM steering_messages "
            "WHERE job_id = ? ORDER BY id",
            (job_id,),
        ).fetchall()
        if not rows:
            return []

        messages: list = [{"role": "user", "content": row["content"]} for row in rows]
        active_row = conn.execute(
            "SELECT active_task,goal_contract,task_context FROM jobs WHERE id=?",
            (job_id,),
        ).fetchone()
        active = json.loads(active_row["active_task"] or "{}")
        current_state = normalize_compiled_state(active.get("compiled_state") or {})
        context = json.loads(active_row["task_context"] or "{}")
        contract = json.loads(active_row["goal_contract"] or "{}")

        # Apply the newest compiled steering payload that is strictly newer.
        applied: dict[str, Any] | None = None
        for row in rows:
            raw = row["compiled_state"]
            if not raw:
                continue
            try:
                candidate = normalize_compiled_state(json.loads(raw))
            except (TypeError, ValueError):
                continue
            if int(candidate.get("version") or 0) > int(current_state.get("version") or 0):
                applied = candidate
                current_state = candidate
        if applied is not None:
            contract = contract_from_state(applied, contract)
            context = dict(context)
            context["goal"] = str(applied.get("goal") or "")
            context["acceptance_criteria"] = [
                str(item.get("description") or "")
                for item in (applied.get("criteria") or [])
                if isinstance(item, dict) and item.get("description")
            ]
            context["constraints"] = list(applied.get("constraints") or [])
            context["decisions"] = list(applied.get("decisions") or [])
            apply_spec_extras(context, applied)
            if applied.get("intent") == "new_task":
                context["completed_work"] = []
                context["pending_work"] = []
                context["blockers"] = []
                context["verification"] = []
            active["compiled_state"] = applied
            active["goal_contract"] = contract
            active["objective"] = str(
                applied.get("objective") or active.get("objective") or ""
            )
            active["turn_state"] = {
                **(active.get("turn_state") or {}),
                "stale_goal_warning_cleared": True,
            }

        active["task_context"] = {
            key: value for key, value in context.items() if key != "project_facts"
        }
        updated_history = history + messages
        conn.execute(
            "UPDATE jobs SET history = ?, task_context = ?, active_task = ?, goal_contract = ?, updated_at = ? WHERE id = ?",
            (
                json.dumps(updated_history),
                json.dumps(context, ensure_ascii=False),
                json.dumps(active, ensure_ascii=False),
                json.dumps(contract, ensure_ascii=False),
                _utc_now_iso(),
                job_id,
            ),
        )
        _sync_history_events_conn(conn, job_id, updated_history, source="steering")
        conn.executemany(
            "DELETE FROM steering_messages WHERE id = ?",
            [(row["id"],) for row in rows],
        )
        return messages

def finalize_job_or_continue(
    db_path: str,
    job_id: str,
    *,
    status: str,
    history: list[dict[str, Any]],
    output: str | None,
    error: str | None,
    pending_question: dict[str, Any] | None = None,
    pending_tool_call_id: str | None = None,
    expected_task_id: str | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Persist a result, continuing if steering arrived during its last LLM call."""
    history = history
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        job = conn.execute(
            "SELECT id,status,active_task,task_context FROM jobs WHERE id = ?", (job_id,)
        ).fetchone()
        if not job:
            return False, history
        old_status = str(job["status"] or "")
        active_task = json.loads(job["active_task"] or "{}")
        if _blocks_cancelled_job(conn, job_id, status):
            latest = conn.execute(
                "SELECT history FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            return False, (
                json.loads(latest["history"] or "[]") if latest else history
            )
        if expected_task_id is not None and active_task.get("id") != expected_task_id:
            latest = conn.execute(
                "SELECT history FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            return True, (
                json.loads(latest["history"] or "[]") if latest else history
            )
        if status in {"completed", "awaiting_input", "failed", "blocked", "cancelled"}:
            active_task["result"] = output
            active_task["status"] = status

        if status == "cancelled":
            conn.execute("DELETE FROM steering_messages WHERE job_id = ?", (job_id,))
            rows: list = []
        else:
            rows = conn.execute(
                "SELECT id, content, requires_verification, compiled_state FROM steering_messages WHERE job_id = ? ORDER BY id",
                (job_id,),
            ).fetchall()
            new_episode_pending = any(
                isinstance(
                    json.loads(row["compiled_state"]) if row["compiled_state"] else None,
                    dict,
                )
                and json.loads(row["compiled_state"]).get("intent") == "new_task"
                for row in rows
            )
            if status == "completed" and rows:
                # A turn that starts a new episode arrived while the final
                # model call was in flight. The old episode was evaluated
                # against the old specification, so its completion must not be
                # recorded as the new episode's result.
                for row in rows:
                    if not row["compiled_state"]:
                        continue
                    try:
                        late_spec = json.loads(row["compiled_state"])
                    except (TypeError, ValueError):
                        continue
                    if isinstance(late_spec, dict) and late_spec.get("intent") == "new_task":
                        active_task.pop("result", None)
                        active_task.pop("status", None)
                        status = "running"
                        output = "Processing queued message."
                        break
        if rows:
            # Apply any compiled specification queued beside the late steering.
            from .agent.task_intake import apply_spec_extras, contract_from_state, normalize_compiled_state

            context = json.loads(job["task_context"] or "{}")
            new_contract = json.loads(
                conn.execute(
                    "SELECT goal_contract FROM jobs WHERE id=?", (job_id,)
                ).fetchone()["goal_contract"]
                or "{}"
            )
            current_state = normalize_compiled_state(
                active_task.get("compiled_state") or {}
            )
            applied: dict[str, Any] | None = None
            for row in rows:
                raw = row["compiled_state"] if "compiled_state" in row.keys() else None
                if not raw:
                    continue
                try:
                    candidate = normalize_compiled_state(json.loads(raw))
                except (TypeError, ValueError):
                    continue
                if int(candidate.get("version") or 0) > int(current_state.get("version") or 0):
                    applied = candidate
                    current_state = candidate
            if applied is not None:
                new_contract = contract_from_state(applied, new_contract)
                context["goal"] = str(applied.get("goal") or "")
                context["acceptance_criteria"] = [
                    str(item.get("description") or "")
                    for item in (applied.get("criteria") or [])
                    if isinstance(item, dict) and item.get("description")
                ]
                context["constraints"] = list(applied.get("constraints") or [])
                context["decisions"] = list(applied.get("decisions") or [])
                apply_spec_extras(context, applied)
                active_task["compiled_state"] = applied
                active_task["objective"] = str(
                    applied.get("objective") or active_task.get("objective") or ""
                )
                active_task["turn_state"] = {
                    **(active_task.get("turn_state") or {}),
                    "stale_goal_warning_cleared": True,
                }
            active_task["goal_contract"] = new_contract
            active_task["task_context"] = {
                key: value for key, value in context.items() if key != "project_facts"
            }
            if new_episode_pending:
                status = "running"
                output = "Processing queued message."
            continued_history = history.copy()
            for index, row in enumerate(rows):
                if index == 0 and status == "awaiting_input" and pending_tool_call_id:
                    continued_history.append(
                        {
                            "role": "tool",
                            "tool_call_id": pending_tool_call_id,
                            "content": row["content"],
                        }
                    )
                    pending_id = str(pending_tool_call_id)
                    pending_call = next(
                        (
                            call
                            for message in reversed(continued_history[:-1])
                            if message.get("role") == "assistant"
                            for call in message.get("tool_calls", [])
                            if str(call.get("id") or "") == pending_id
                        ),
                        {},
                    )
                    function = pending_call.get("function") or {}
                    arguments = function.get("arguments") or {}
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments)
                        except (TypeError, ValueError):
                            arguments: dict = {}
                    continued_history.append(
                        {
                            "role": "system",
                            "system_type": "tool_usage",
                            "tool_call_batch": pending_id,
                            "events": [
                                {
                                    "tool_call_id": pending_id,
                                    "name": str(function.get("name") or "ask_question"),
                                    "arguments": arguments
                                    if isinstance(arguments, dict)
                                    else {},
                                    "status": "SUCCESS",
                                }
                            ],
                        }
                    )
                else:
                    continued_history.append(
                        {"role": "user", "content": row["content"]}
                    )
            conn.execute(
                """
                UPDATE jobs
                SET status = 'running',
                    history = ?,
                    active_task = ?,
                    task_context = ?,
                    goal_contract = ?,
                    output = 'Processing queued message.',
                    error = NULL,
                    pending_question = NULL,
                    pending_tool_call_id = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    json.dumps(continued_history),
                    json.dumps(active_task, ensure_ascii=False),
                    json.dumps(context, ensure_ascii=False),
                    json.dumps(new_contract, ensure_ascii=False),
                    _utc_now_iso(),
                    job_id,
                ),
            )
            conn.executemany(
                "DELETE FROM steering_messages WHERE id = ?",
                [(row["id"],) for row in rows],
            )
            _sync_history_events_conn(
                conn,
                job_id,
                continued_history,
                source="steering",
            )
            if old_status != "running":
                _append_execution_event_conn(
                    conn,
                    job_id,
                    "status_change",
                    {
                        "old_status": old_status,
                        "new_status": "running",
                        "output": "Processing queued message.",
                        "error": None,
                    },
                    source="runtime",
                )
            return True, continued_history

        question_json = (
            json.dumps(pending_question) if pending_question is not None else None
        )
        conn.execute(
            """
            UPDATE jobs
            SET status = ?,
                history = ?,
                active_task = ?,
                output = ?,
                error = ?,
                pending_question = ?,
                pending_tool_call_id = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                status,
                json.dumps(history),
                json.dumps(active_task, ensure_ascii=False),
                output,
                error,
                question_json,
                pending_tool_call_id,
                _utc_now_iso(),
                job_id,
            ),
        )
        _sync_history_events_conn(
            conn, job_id, history, source="runtime"
        )
        if old_status != status:
            _append_execution_event_conn(
                conn,
                job_id,
                "status_change",
                {
                    "old_status": old_status,
                    "new_status": status,
                    "output": output,
                    "error": error,
                },
                source="runtime",
            )
        return False, history
