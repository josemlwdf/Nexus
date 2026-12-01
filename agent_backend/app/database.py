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

_BLOCKING_SUBAGENT_NOTICE = (
    "Your assistant reply was deferred while a subagent is still running. "
    "Continue using tools if useful; reply after deferred subagents finish."
)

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

def _history_without_internal_control(
    history: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Remove transient agent-control items before persisting conversation history."""
    return [
        item
        for item in history
        if not isinstance(item, dict)
        or not (
            item.get("internal_control") is True
            or (
                item.get("content") == _BLOCKING_SUBAGENT_NOTICE
                and (item.get("role") == "system" or item.get("internal") is True)
            )
        )
    ]

def _event_type_for_message(message: Any) -> str:
    """Event type for message function."""
    if isinstance(message, dict):
        if message.get("system_type") == "subagent_result":
            return "subagent_result"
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

def _initial_goal_contract(prompt: str) -> dict[str, Any]:
    """Infer an initial checklist from explicit request bullets when present."""
    bullets: list = []
    for line in prompt.splitlines():
        match = re.match(r"\s*(?:[-*•]|\d+[.)])\s+(.+?)\s*$", line)
        if match and match.group(1).strip():
            bullets.append(match.group(1).strip().strip("*_` "))
    criteria_text = bullets or [
        f"Fulfill objective: {prompt.strip()}"
        if prompt.strip()
        else "Satisfy the user's request"
    ]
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
        for text in bullets
        if re.search(
            r"\b(?:must not|do not|don't|without|unchanged|preserve|keep .* unchanged)\b",
            text,
            re.IGNORECASE,
        )
    ]
    return {
        "objective": prompt.strip(),
        "criteria": criteria,
        "constraints": constraints,
        "pending_work": [],
        "stop_reason": None,
        "status": "active",
    }

def _item_applies_to_objective(item: Any, objective: str) -> bool:
    """Return whether an earlier explicit item still describes the new objective."""
    if isinstance(item, dict):
        value = (
            item.get("description") or item.get("text") or item.get("item")
            or item.get("issue") or item.get("action")
        )
    else:
        value = item
    text = str(value or "").strip()
    if not text or text.casefold().startswith("fulfill objective:"):
        return False
    normalized_objective = re.sub(r"\s+", " ", objective.casefold()).strip()
    normalized_text = re.sub(r"\s+", " ", text.casefold()).strip()
    if normalized_text in normalized_objective:
        return True
    stop_words = {"the", "a", "an", "and", "or", "to", "for", "of", "in", "on", "with", "it", "this", "that", "still", "needed"}
    words = {
        word for word in re.findall(r"[a-z0-9]+", normalized_text)
        if len(word) > 2 and word not in stop_words
    }
    if not words:
        return False
    objective_words = set(re.findall(r"[a-z0-9]+", normalized_objective))
    return len(words & objective_words) / len(words) >= 0.5

def _contract_for_steered_objective(
    previous: dict[str, Any], objective: str
) -> dict[str, Any]:
    """Refresh objective criteria while retaining only applicable explicit work."""
    if str(previous.get("objective") or "").strip() == objective:
        return previous
    refreshed = _initial_goal_contract(objective)
    prior_criteria = previous.get("criteria") or []
    new_criteria = list(refreshed.get("criteria") or [])
    new_descriptions = {
        str(item.get("description") or "").casefold()
        for item in new_criteria if isinstance(item, dict)
    }
    retained: list = []
    for item in prior_criteria:
        if not isinstance(item, dict) or item.get("status") == "passed":
            continue
        description = str(item.get("description") or "")
        if (
            _item_applies_to_objective(item, objective)
            and description.casefold() not in new_descriptions
        ):
            retained.append(item)
    refreshed["criteria"] = retained + new_criteria
    refreshed["pending_work"] = [
        item for item in (previous.get("pending_work") or [])
        if _item_applies_to_objective(item, objective)
    ]
    # Blockers and stop state belong to the prior objective and must be re-earned.
    refreshed["blockers"] = []
    refreshed["status"] = "active"
    refreshed["stop_reason"] = None
    return refreshed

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
                parent_job_id TEXT,
                parent_status TEXT NOT NULL DEFAULT 'active',
                selected_categories TEXT NOT NULL DEFAULT '[]',
                working_path TEXT,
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
            ("parent_job_id", "TEXT"),
            ("parent_status", "TEXT NOT NULL DEFAULT 'active'"),
            ("selected_categories", "TEXT NOT NULL DEFAULT '[]'"),
            ("working_path", "TEXT"),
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
        conn.execute("""
            CREATE TABLE IF NOT EXISTS steering_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                content TEXT NOT NULL,
                requires_verification INTEGER NOT NULL DEFAULT 1,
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
        conn.execute("""CREATE TABLE IF NOT EXISTS execution_registry (
            id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, objective TEXT NOT NULL,
            resource_ids TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL,
            dependencies TEXT NOT NULL DEFAULT '[]', verification TEXT, result TEXT,
            child_job_id TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            parent_job_id TEXT, owner TEXT NOT NULL DEFAULT '', attempt INTEGER NOT NULL DEFAULT 1,
            last_heartbeat_at TEXT, error TEXT, agent_id INTEGER
        )""")
        registry_columns: set = {
            row["name"] for row in conn.execute("PRAGMA table_info(execution_registry)")
        }
        for name, declaration in (
            ("parent_job_id", "TEXT"),
            ("owner", "TEXT NOT NULL DEFAULT ''"),
            ("attempt", "INTEGER NOT NULL DEFAULT 1"),
            ("last_heartbeat_at", "TEXT"),
            ("error", "TEXT"),
            ("agent_id", "INTEGER"),
        ):
            if name not in registry_columns:
                conn.execute(
                    f"ALTER TABLE execution_registry ADD COLUMN {name} {declaration}"
                )
        conn.execute("""CREATE TABLE IF NOT EXISTS execution_registry_sequences (
            conversation_id TEXT PRIMARY KEY, next_id INTEGER NOT NULL
        )""")
        conversations = conn.execute(
            "SELECT DISTINCT conversation_id FROM execution_registry ORDER BY conversation_id"
        ).fetchall()
        for conversation_row in conversations:
            registry_conversation_id = conversation_row["conversation_id"]
            existing_max = conn.execute(
                "SELECT COALESCE(MAX(agent_id), 0) FROM execution_registry WHERE conversation_id=?",
                (registry_conversation_id,),
            ).fetchone()[0]
            missing = conn.execute(
                "SELECT id FROM execution_registry WHERE conversation_id=? AND agent_id IS NULL ORDER BY created_at,id",
                (registry_conversation_id,),
            ).fetchall()
            next_id = int(existing_max) + 1
            for registry_row in missing:
                conn.execute(
                    "UPDATE execution_registry SET agent_id=? WHERE id=?",
                    (next_id, registry_row["id"]),
                )
                next_id += 1
            next_id = max(next_id, int(existing_max) + 1)
            conn.execute(
                "INSERT INTO execution_registry_sequences(conversation_id,next_id) VALUES(?,?) "
                "ON CONFLICT(conversation_id) DO UPDATE SET next_id=MAX(next_id,excluded.next_id)",
                (registry_conversation_id, next_id),
            )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_execution_registry_agent_id ON execution_registry(conversation_id,agent_id)"
        )
        conn.execute(
            "UPDATE execution_registry SET status=CASE status WHEN 'planned' THEN 'pending' WHEN 'active' THEN 'running' WHEN 'done' THEN 'completed' WHEN 'pending' THEN 'pending' WHEN 'running' THEN 'running' WHEN 'verifying' THEN 'verifying' WHEN 'completed' THEN 'completed' WHEN 'partially_completed' THEN 'partially_completed' WHEN 'blocked' THEN 'blocked' WHEN 'failed' THEN 'failed' WHEN 'cancelled' THEN 'cancelled' ELSE 'pending' END"
        )
        conn.execute(
            "UPDATE execution_registry SET owner=conversation_id WHERE owner IS NULL OR owner='' "
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_execution_registry_conversation ON execution_registry(conversation_id, created_at)"
        )
        conn.execute("""CREATE TABLE IF NOT EXISTS execution_registry_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, registry_job_id TEXT NOT NULL,
            changes TEXT NOT NULL, created_at TEXT NOT NULL
        )""")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_execution_registry_history_job ON execution_registry_history(registry_job_id,id)"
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
) -> dict[str, Any]:
    """Create job function."""
    now = _utc_now_iso()
    job_id = str(uuid.uuid4())
    history: list = [{"role": "user", "content": prompt}]
    initial_thinking_level = thinking_level
    goal_contract = _initial_goal_contract(prompt) if mode == "agent" else {}
    task_context = empty_task_context()

    with _DB_LOCK, db_connection(db_path) as conn:
        previous = conn.execute(
            "SELECT session_context FROM jobs WHERE workspace_root=? AND parent_job_id IS NULL "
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
            "objective": prompt.strip(),
            "goal_contract": goal_contract,
            "task_context": task_context,
            "turn_history": [],
            "turn_state": {"stale_goal_warning_cleared": False},
        }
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
        "parent_job_id": None,
        "parent_status": "active",
        "outstanding_jobs": [],
        "selected_categories": [],
        "working_path": None,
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
            job["selected_categories"] = json.loads(job.get("selected_categories") or "[]")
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
        job["outstanding_jobs"] = list_child_job_snapshots(db_path, job_id)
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
        job["selected_categories"] = json.loads(job.get("selected_categories") or "[]")
        job["goal_contract"] = json.loads(job.get("goal_contract") or "{}")
        job["session_context"] = json.loads(job.get("session_context") or "{}")
        job["active_task"] = json.loads(job.get("active_task") or "{}")
        job["task_history"] = json.loads(job.get("task_history") or "[]")
        job["outstanding_jobs"] = list_child_job_snapshots(db_path, job_id)
        job.update(job_token_usage(db_path, job_id))
        return job

def update_goal_contract(db_path: str, job_id: str, contract: dict[str, Any]) -> None:
    """Persist the active goal lifecycle state independently from audit history."""
    with _DB_LOCK, db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT active_task FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        active = json.loads(row["active_task"] or "{}") if row else {}
        active["goal_contract"] = contract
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
    """Compare-and-set evaluator output for the episode it evaluated."""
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
        active["goal_contract"] = contract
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
            contract = json.loads(existing["goal_contract"] or "{}")
            if not contract:
                contract = _initial_goal_contract(existing["prompt"])
            active = json.loads(
                conn.execute(
                    "SELECT active_task FROM jobs WHERE id=?", (job_id,)
                ).fetchone()["active_task"]
                or "{}"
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

def create_subagent_job(
    db_path: str,
    *,
    parent_job_id: str,
    goal: str,
    selected_categories: list[str],
    working_path: str,
    thinking_level: str,
) -> dict[str, Any]:
    """Create a persisted child job with validated execution parameters."""
    import os

    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("subagent_goal_required")
    if not isinstance(selected_categories, list) or not all(
        isinstance(category, str) and category.strip()
        for category in selected_categories
    ):
        raise ValueError("invalid_selected_categories")
    if not isinstance(working_path, str) or not os.path.isabs(working_path):
        raise ValueError("working_path_must_be_absolute")
    if thinking_level not in {"none", "low", "medium", "high"}:
        raise ValueError("invalid_thinking_level")
    now = _utc_now_iso()
    child_id = str(uuid.uuid4())
    normalized_categories = sorted(
        {category.strip() for category in selected_categories}
    )
    history: list = [{"role": "user", "content": goal}]
    with _DB_LOCK, db_connection(db_path) as conn:
        parent = conn.execute(
            "SELECT mode FROM jobs WHERE id = ?", (parent_job_id,)
        ).fetchone()
        if not parent:
            raise ValueError("parent_job_not_found")
        goal_contract = (
            _initial_goal_contract(goal.strip()) if parent["mode"] == "agent" else {}
        )
        conn.execute(
            """INSERT INTO jobs(
                id,status,prompt,history,output,error,task_context,context_checkpoint,
                thinking_level,parent_job_id,parent_status,selected_categories,working_path,goal_contract,created_at,updated_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                child_id,
                "queued",
                goal.strip(),
                json.dumps(history),
                None,
                None,
                json.dumps(empty_task_context()),
                0,
                thinking_level,
                parent_job_id,
                "active",
                json.dumps(normalized_categories),
                working_path,
                json.dumps(goal_contract),
                now,
                now,
            ),
        )
    return {
        "id": child_id,
        "status": "queued",
        "prompt": goal.strip(),
        "history": history,
        "output": None,
        "error": None,
        "thinking_level": thinking_level,
        "parent_job_id": parent_job_id,
        "parent_status": "active",
        "outstanding_jobs": [],
        "selected_categories": normalized_categories,
        "working_path": working_path,
        "goal_contract": goal_contract,
        "created_at": now,
        "updated_at": now,
    }

def list_subagent_jobs(db_path: str, parent_job_id: str) -> list[dict[str, Any]]:
    """Return child jobs for a parent in creation order."""
    with db_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id FROM jobs WHERE parent_job_id = ? ORDER BY created_at,id",
            (parent_job_id,),
        ).fetchall()
    return [job for row in rows if (job := get_job(db_path, row["id"])) is not None]

def list_child_job_snapshots(db_path: str, parent_job_id: str) -> list[dict[str, Any]]:
    """Return a compact durable snapshot of every child task for a parent."""
    with db_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id,prompt,status FROM jobs WHERE parent_job_id=? ORDER BY created_at,id",
            (parent_job_id,),
        ).fetchall()
    return [
        {
            "job_id": row["id"],
            "objective": row["prompt"],
            "status": row["status"],
            "required_before_completion": True,
        }
        for row in rows
    ]

def set_parent_coordination_status(
    db_path: str, parent_job_id: str, status: str
) -> None:
    """Persist the coordinator's execution state independently of job lifecycle."""
    if status not in {"active", "waiting_for_children"}:
        raise ValueError("invalid_parent_status")
    with _DB_LOCK, db_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE jobs SET parent_status=?,updated_at=? WHERE id=? AND parent_job_id IS NULL",
            (status, _utc_now_iso(), parent_job_id),
        )
        if cursor.rowcount == 0:
            raise ValueError("parent_job_not_found")

def mark_interrupted_subagents_failed(db_path: str) -> list[dict[str, Any]]:
    """Mark children left running by a backend restart as failed and return them."""
    now = _utc_now_iso()
    with _DB_LOCK, db_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id,parent_job_id FROM jobs WHERE parent_job_id IS NOT NULL AND status IN ('queued','running')"
        ).fetchall()
        conn.execute(
            "UPDATE jobs SET status='failed',output=NULL,error='subagent_interrupted_by_backend_restart',updated_at=? "
            "WHERE parent_job_id IS NOT NULL AND status IN ('queued','running')",
            (now,),
        )
    return [
        {
            "id": row["id"],
            "parent_job_id": row["parent_job_id"],
            "status": "failed",
            "error": "subagent_interrupted_by_backend_restart",
        }
        for row in rows
    ]

def append_subagent_summary(
    db_path: str, parent_job_id: str, child_job_id: str, summary: str
) -> bool:
    """Store one child result as internal parent context, guarded against duplicates."""
    with _DB_LOCK, db_connection(db_path) as conn:
        child = conn.execute(
            "SELECT j.parent_job_id,j.status,j.error,j.output,j.prompt,j.goal_contract,"
            "(SELECT agent_id FROM execution_registry WHERE conversation_id=? AND child_job_id=j.id) AS agent_id "
            "FROM jobs j WHERE j.id=?",
            (parent_job_id, child_job_id),
        ).fetchone()
        parent = conn.execute(
            "SELECT status,history FROM jobs WHERE id=?", (parent_job_id,)
        ).fetchone()
        if not child or child["parent_job_id"] != parent_job_id or not parent:
            return False
        history = _history_without_internal_control(
            json.loads(parent["history"] or "[]")
        )
        if any(
            item.get("system_type") == "subagent_result"
            and item.get("child_job_id") == child_job_id
            for item in history
            if isinstance(item, dict)
        ):
            return False
        if child["agent_id"] is None:
            # Older or manually-created child jobs may not have been linked to
            # the execution registry yet. Allocate the same public integer ID
            # used by spawn receipts so result messages never expose job UUIDs.
            agent_id = _allocate_agent_registry_id(conn, parent_job_id)
            registry_id = str(uuid.uuid4())
            now = _utc_now_iso()
            conn.execute(
                "INSERT INTO execution_registry "
                "(id,conversation_id,objective,resource_ids,status,dependencies,child_job_id,"
                "created_at,updated_at,owner,attempt,agent_id) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    registry_id,
                    parent_job_id,
                    child["prompt"] or "Subagent task",
                    "[]",
                    child["status"] or "running",
                    "[]",
                    child_job_id,
                    now,
                    now,
                    parent_job_id,
                    1,
                    agent_id,
                ),
            )
        else:
            agent_id = int(child["agent_id"])
        detail = summary or child["output"] or child["error"] or "No summary returned."
        try:
            child_goal = json.loads(child["goal_contract"] or "{}")
        except (TypeError, ValueError):
            child_goal: dict = {}
        if isinstance(child_goal, dict) and child_goal.get("status") == "blocked":
            blockers = child_goal.get("blockers") or []
            detail = f"Child goal blocked. Blockers: {json.dumps(blockers, ensure_ascii=False)}\n{detail}"
        context_row = conn.execute(
            "SELECT task_context FROM jobs WHERE id=?", (parent_job_id,)
        ).fetchone()
        try:
            task_context = (
                json.loads(context_row["task_context"] or "{}")
                if context_row
                else empty_task_context()
            )
        except (TypeError, ValueError):
            task_context = empty_task_context()
        subagent_results = task_context.setdefault("subagents", [])
        concise_result = f"id {agent_id}: {str(detail).strip()[:500]}"
        subagent_results[:] = [
            x
            for x in subagent_results
            if not (isinstance(x, str) and x.startswith(f"id {agent_id}:"))
        ]
        subagent_results.append(concise_result)
        task_context["subagents"] = subagent_results[-50:]
        completed = task_context.setdefault("completed_work", [])
        completed.append(f"Subagent {agent_id} returned a result")
        history.append(
            {
                "role": "assistant",
                "system_type": "subagent_result",
                "child_job_id": child_job_id,
                "id": agent_id,
                "content": f"Subagent result (id: {agent_id}):\n{detail}",
            }
        )
        # Live workers keep ownership of running parents; restart recovery
        # explicitly requeues stale parents after collecting child failures.
        next_status = parent["status"]
        conn.execute(
            "UPDATE jobs SET history=?,task_context=?,status=?,updated_at=? WHERE id=?",
            (
                json.dumps(history),
                json.dumps(task_context, ensure_ascii=False),
                next_status,
                _utc_now_iso(),
                parent_job_id,
            ),
        )
        _sync_history_events_conn(conn, parent_job_id, history, source="subagent")
        return True

def delete_job(db_path: str, job_id: str) -> bool:
    """Delete one persisted job and return whether it existed."""
    with _DB_LOCK, db_connection(db_path) as conn:
        registry_ids: list = [
            r[0]
            for r in conn.execute(
                "SELECT id FROM execution_registry WHERE conversation_id=?", (job_id,)
            ).fetchall()
        ]
        if registry_ids:
            placeholders = ",".join("?" for _ in registry_ids)
            conn.execute(
                f"DELETE FROM execution_registry_history WHERE registry_job_id IN ({placeholders})",
                registry_ids,
            )
        conn.execute(
            "DELETE FROM execution_registry WHERE conversation_id = ?", (job_id,)
        )
        conn.execute(
            "DELETE FROM execution_registry_sequences WHERE conversation_id = ?",
            (job_id,),
        )
        conn.execute("DELETE FROM steering_messages WHERE job_id = ?", (job_id,))
        conn.execute("DELETE FROM model_requests WHERE job_id = ?", (job_id,))
        conn.execute("DELETE FROM execution_events WHERE job_id = ?", (job_id,))
        cursor = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
    return cursor.rowcount > 0

def delete_orphaned_subagent_jobs(db_path: str) -> list[str]:
    """Delete subagent jobs whose parent is missing, including their descendants."""
    deleted: list[str] = []
    while True:
        with db_connection(db_path) as conn:
            rows = conn.execute(
                """SELECT child.id FROM jobs AS child
                   LEFT JOIN jobs AS parent ON parent.id = child.parent_job_id
                   WHERE child.parent_job_id IS NOT NULL AND parent.id IS NULL
                   ORDER BY child.created_at, child.id"""
            ).fetchall()
        if not rows:
            return deleted
        batch_deleted: int = 0
        for row in rows:
            if delete_job(db_path, row["id"]):
                deleted.append(row["id"])
                batch_deleted += 1
        if not batch_deleted:
            return deleted

def manage_execution_registry(
    db_path: str,
    conversation_id: str,
    action: str,
    *,
    owner: str | None = None,
    **args: Any,
) -> dict[str, Any]:
    """Validate and execute one conversation-scoped registry operation."""
    allowed: set = {
        "action",
        "conversation_id",
        "id",
        "objective",
        "resource_ids",
        "status",
        "dependencies",
        "verification",
        "result",
        "parent_job_id",
        "child_job_id",
        "error",
    }
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        raise ValueError("invalid_conversation_id")
    if set(args) - (allowed - {"action", "conversation_id"}):
        raise ValueError("invalid_fields")
    if action not in {"list", "get", "create", "update"}:
        raise ValueError("invalid_action")
    if get_job(db_path, conversation_id) is None:
        raise ValueError("conversation_not_found")
    target_id = args.get("id") or args.get("child_job_id")
    if action in {"get", "update"} and (
        not isinstance(target_id, str) or not target_id.strip()
    ):
        raise ValueError("registry_id_required")
    if action == "create" and set(args) - {
        "objective",
        "resource_ids",
        "status",
        "dependencies",
        "verification",
        "result",
        "parent_job_id",
        "child_job_id",
        "error",
    }:
        raise ValueError("invalid_fields")
    if action == "update" and set(args) - {
        "id",
        "objective",
        "resource_ids",
        "status",
        "dependencies",
        "verification",
        "result",
        "parent_job_id",
        "child_job_id",
        "error",
    }:
        raise ValueError("invalid_fields")
    if action == "list" and args:
        raise ValueError("invalid_fields")
    if action == "get" and set(args) - {"id", "child_job_id"}:
        raise ValueError("invalid_fields")
    if action == "create":
        objective = args.get("objective")
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("invalid_objective")
        status = args.get("status", "pending")
        if status not in {
            "pending",
            "running",
            "verifying",
            "completed",
            "partially_completed",
            "blocked",
            "failed",
            "cancelled",
        }:
            raise ValueError("invalid_status")
        if "verification" in args:
            _validate_registry_verification(args["verification"])
        for key in ("verification", "result", "error"):
            if key in args and args[key] is not None and not isinstance(args[key], str):
                args[key] = json.dumps(args[key], ensure_ascii=False)
        rid = str(uuid.uuid4())
        now = _utc_now_iso()
        resources = args.get("resource_ids", [])
        deps = args.get("dependencies", [])
        if not isinstance(resources, list) or not all(
            isinstance(x, str) and x.strip() for x in resources
        ):
            raise ValueError("invalid_resource_ids")
        if not isinstance(deps, list) or not all(
            isinstance(x, str) and x.strip() for x in deps
        ):
            raise ValueError("invalid_dependencies")
        parent_id = args.get("parent_job_id")
        if parent_id is not None and not _registry_id_exists(
            db_path, conversation_id, parent_id
        ):
            raise ValueError("invalid_parent_job_id")
        child_id = args.get("child_job_id")
        if child_id is not None and not _job_in_conversation(
            db_path, conversation_id, child_id
        ):
            raise ValueError("invalid_child_job_id")
        with _DB_LOCK, db_connection(db_path) as conn:
            agent_id = _allocate_agent_registry_id(conn, conversation_id)
            conn.execute(
                "INSERT INTO execution_registry (id,conversation_id,objective,resource_ids,status,dependencies,verification,result,child_job_id,created_at,updated_at,parent_job_id,owner,attempt,last_heartbeat_at,error,agent_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    rid,
                    conversation_id,
                    objective.strip(),
                    json.dumps(resources),
                    status,
                    json.dumps(deps),
                    args.get("verification"),
                    args.get("result"),
                    child_id,
                    now,
                    now,
                    parent_id,
                    owner or conversation_id,
                    1,
                    None,
                    args.get("error"),
                    agent_id,
                ),
            )
            conn.execute(
                "INSERT INTO execution_registry_history(registry_job_id,changes,created_at) VALUES(?,?,?)",
                (rid, json.dumps(args), now),
            )
        action, args, target_id = "get", {"id": rid}, rid
    with db_connection(db_path) as conn:
        if action == "list":
            rows = conn.execute(
                "SELECT * FROM execution_registry WHERE conversation_id=? ORDER BY created_at,id",
                (conversation_id,),
            ).fetchall()
            return {
                "jobs": [_registry_view(conn, row) for row in rows],
                "coordination": _registry_coordination(rows),
            }
        row = conn.execute(
            "SELECT * FROM execution_registry WHERE conversation_id=? AND (id=? OR child_job_id=?)",
            (conversation_id, target_id, target_id),
        ).fetchone()
        if not row and _job_in_conversation(db_path, conversation_id, target_id):
            child_job = get_job(db_path, target_id)
            if child_job and child_job.get("parent_job_id"):
                link_child_execution(
                    db_path,
                    conversation_id,
                    target_id,
                    child_job.get("prompt") or "Delegated subagent task",
                    registry_id=target_id,
                )
                row = conn.execute(
                    "SELECT * FROM execution_registry WHERE conversation_id=? AND (id=? OR child_job_id=?)",
                    (conversation_id, target_id, target_id),
                ).fetchone()
    if not row:
        raise ValueError("registry_job_not_found")
    if action == "get":
        with db_connection(db_path) as conn:
            return _registry_view(conn, row)
    changes: dict = {
        k: v
        for k, v in args.items()
        if k not in {"id", "child_job_id"}
        or (k == "child_job_id" and "id" in args and args["id"] != v)
    }
    if not changes and set(args) <= {"id", "child_job_id"}:
        raise ValueError("no_updates")
    now = _utc_now_iso()
    for key in ("resource_ids", "dependencies"):
        if key in changes:
            if not isinstance(changes[key], list) or not all(
                isinstance(x, str) and x.strip() for x in changes[key]
            ):
                raise ValueError("invalid_" + key)
            changes[key] = json.dumps(changes[key])
    fields: set = {
        "objective",
        "resource_ids",
        "status",
        "dependencies",
        "verification",
        "result",
        "parent_job_id",
        "child_job_id",
        "error",
    }
    if set(changes) - fields:
        raise ValueError("invalid_fields")
    if "objective" in changes and (
        not isinstance(changes["objective"], str) or not changes["objective"].strip()
    ):
        raise ValueError("invalid_objective")
    if "status" in changes and changes["status"] not in {
        "pending",
        "running",
        "verifying",
        "completed",
        "partially_completed",
        "blocked",
        "failed",
        "cancelled",
    }:
        raise ValueError("invalid_status")
    if "verification" in changes:
        _validate_registry_verification(changes["verification"])
    for key in ("verification", "result", "error"):
        if (
            key in changes
            and changes[key] is not None
            and not isinstance(changes[key], str)
        ):
            changes[key] = json.dumps(changes[key], ensure_ascii=False)
    if (
        "parent_job_id" in changes
        and changes["parent_job_id"] is not None
        and not _registry_id_exists(db_path, conversation_id, changes["parent_job_id"])
    ):
        raise ValueError("invalid_parent_job_id")
    if (
        "child_job_id" in changes
        and changes["child_job_id"] is not None
        and not _job_in_conversation(db_path, conversation_id, changes["child_job_id"])
    ):
        raise ValueError("invalid_child_job_id")
    with _DB_LOCK, db_connection(db_path) as conn:
        current = conn.execute(
            "SELECT id,status,attempt FROM execution_registry WHERE conversation_id=? AND (id=? OR child_job_id=?)",
            (conversation_id, target_id, target_id),
        ).fetchone()
        if not current and _job_in_conversation(db_path, conversation_id, target_id):
            child_job = get_job(db_path, target_id)
            if child_job and child_job.get("parent_job_id"):
                link_child_execution(
                    db_path,
                    conversation_id,
                    target_id,
                    child_job.get("prompt") or "Delegated subagent task",
                    registry_id=target_id,
                )
                current = conn.execute(
                    "SELECT id,status,attempt FROM execution_registry WHERE conversation_id=? AND (id=? OR child_job_id=?)",
                    (conversation_id, target_id, target_id),
                ).fetchone()
        if not current:
            raise ValueError("registry_job_not_found")
        record_id = current["id"]
        if (
            "status" in changes
            and changes["status"] == "running"
            and current["status"]
            in {"failed", "blocked", "cancelled", "partially_completed"}
        ):
            conn.execute(
                "UPDATE execution_registry SET attempt=attempt+1 WHERE id=?",
                (record_id,),
            )
        if changes:
            conn.execute(
                "UPDATE execution_registry SET "
                + ",".join(f"{k}=?" for k in changes)
                + ",updated_at=? WHERE id=?",
                (*changes.values(), now, record_id),
            )
            conn.execute(
                "INSERT INTO execution_registry_history(registry_job_id,changes,created_at) VALUES(?,?,?)",
                (record_id, json.dumps(args), now),
            )
        row = conn.execute(
            "SELECT * FROM execution_registry WHERE id=?", (record_id,)
        ).fetchone()
        return _registry_view(conn, row)

def _allocate_agent_registry_id(conn: sqlite3.Connection, conversation_id: str) -> int:
    """Allocate a stable, conversation-local integer ID for an agent-visible task."""
    sequence = conn.execute(
        "SELECT next_id FROM execution_registry_sequences WHERE conversation_id=?",
        (conversation_id,),
    ).fetchone()
    if sequence:
        agent_id = int(sequence["next_id"])
        conn.execute(
            "UPDATE execution_registry_sequences SET next_id=? WHERE conversation_id=?",
            (agent_id + 1, conversation_id),
        )
    else:
        maximum = conn.execute(
            "SELECT COALESCE(MAX(agent_id),0) FROM execution_registry WHERE conversation_id=?",
            (conversation_id,),
        ).fetchone()[0]
        agent_id = int(maximum) + 1
        conn.execute(
            "INSERT INTO execution_registry_sequences(conversation_id,next_id) VALUES(?,?)",
            (conversation_id, agent_id + 1),
        )
    return agent_id

def manage_execution_registry_for_agent(
    db_path: str,
    conversation_id: str,
    action: str,
    *,
    owner: str | None = None,
    **args: Any,
) -> dict[str, Any]:
    """Translate short agent selectors and hide internal registry identifiers."""
    short_id = args.pop("id", None)
    task_selector = args.pop("task", None)
    args.pop("conversation_id", None)
    args.pop("parent_job_id", None)
    args.pop("child_job_id", None)

    if action in {"get", "update"}:
        target = _resolve_agent_registry_target(
            db_path, conversation_id, action, owner, short_id, task_selector
        )
        if isinstance(target, dict):
            return target
        args["id"] = target
    elif short_id is not None or task_selector is not None:
        return {"error": "selectors_not_allowed_for_action", "action": action}

    if action in {"create", "update"}:
        dependencies = args.get("dependencies")
        if dependencies is not None:
            if not isinstance(dependencies, list):
                return {"error": "invalid_dependencies"}
            resolved: list = []
            for dependency in dependencies:
                dep_id = _resolve_agent_dependency(db_path, conversation_id, dependency)
                resolved.append(dep_id if dep_id is not None else str(dependency))
            args["dependencies"] = resolved
        if owner and owner != conversation_id:
            with db_connection(db_path) as conn:
                parent = conn.execute(
                    "SELECT id FROM execution_registry WHERE conversation_id=? AND child_job_id=?",
                    (conversation_id, owner),
                ).fetchone()
            if parent:
                args["parent_job_id"] = parent["id"]

    try:
        result = manage_execution_registry(
            db_path, conversation_id, action, owner=owner, **args
        )
    except RegistryValidationError as exc:
        return exc.as_tool_result()
    if action == "list":
        with db_connection(db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM execution_registry WHERE conversation_id=? ORDER BY agent_id",
                (conversation_id,),
            ).fetchall()
            return {"jobs": [_agent_registry_view(conn, row) for row in rows]}
    return _agent_registry_view_by_internal_id(db_path, result["id"])

def _resolve_agent_registry_target(
    db_path: str,
    conversation_id: str,
    action: str,
    owner: str | None,
    short_id: Any,
    task_selector: Any,
) -> str | dict[str, Any]:
    """Resolve agent registry target function."""
    with db_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM execution_registry WHERE conversation_id=? ORDER BY agent_id",
            (conversation_id,),
        ).fetchall()
        if short_id is not None:
            if isinstance(short_id, bool) or not isinstance(short_id, int):
                return {"error": "invalid_task_id"}
            row = conn.execute(
                "SELECT id FROM execution_registry WHERE conversation_id=? AND agent_id=?",
                (conversation_id, short_id),
            ).fetchone()
            return row["id"] if row else {"error": "task_not_found", "id": short_id}
        if task_selector is not None:
            if not isinstance(task_selector, str) or not task_selector.strip():
                return {"error": "invalid_task_selector"}
            key = task_selector.strip().casefold()
            matches: list = [
                row for row in rows if row["objective"].strip().casefold() == key
            ]
        else:
            matches: list = []
            if owner:
                linked: list = [row for row in rows if row["child_job_id"] == owner]
                if len(linked) == 1:
                    return linked[0]["id"]
                matches = (
                    linked if linked else [row for row in rows if row["owner"] == owner]
                )
                if action == "update" and not linked:
                    active_statuses: set = {
                        "pending",
                        "running",
                        "verifying",
                        "partially_completed",
                        "blocked",
                        "failed",
                    }
                    matches: list = [
                        row for row in matches if row["status"] in active_statuses
                    ]
            if not matches:
                return {"error": "task_not_found", "candidates": []}
        if not matches:
            return {"error": "task_not_found", "candidates": []}
        if len(matches) > 1:
            return {
                "error": "ambiguous_task",
                "candidates": [
                    {"id": row["agent_id"], "objective": row["objective"]}
                    for row in matches
                ],
            }
        return matches[0]["id"]

def _resolve_agent_dependency(
    db_path: str, conversation_id: str, dependency: Any
) -> str | None:
    """Resolve agent dependency function."""
    with db_connection(db_path) as conn:
        if isinstance(dependency, int) and not isinstance(dependency, bool):
            row = conn.execute(
                "SELECT id FROM execution_registry WHERE conversation_id=? AND agent_id=?",
                (conversation_id, dependency),
            ).fetchone()
            return row["id"] if row else None
        if not isinstance(dependency, str):
            return None
        text = dependency.strip()
        if text.isdigit():
            row = conn.execute(
                "SELECT id FROM execution_registry WHERE conversation_id=? AND agent_id=?",
                (conversation_id, int(text)),
            ).fetchone()
            if row:
                return row["id"]
        rows = conn.execute(
            "SELECT id FROM execution_registry WHERE conversation_id=? AND lower(trim(objective))=lower(?)",
            (conversation_id, text),
        ).fetchall()
        return rows[0]["id"] if len(rows) == 1 else None

def _agent_registry_view_by_internal_id(
    db_path: str, internal_id: str
) -> dict[str, Any]:
    """Agent registry view by internal id function."""
    with db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM execution_registry WHERE id=?", (internal_id,)
        ).fetchone()
        return _agent_registry_view(conn, row) if row else {"error": "task_not_found"}

def _agent_registry_view(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    """Agent registry view function."""
    full = _registry_view(conn, row)
    ids: dict = {
        item["id"]: item["agent_id"]
        for item in conn.execute(
            "SELECT id,agent_id FROM execution_registry WHERE conversation_id=?",
            (row["conversation_id"],),
        ).fetchall()
    }
    dependencies: list = []
    unresolved: list = []
    for dependency in full["dependencies"]:
        public_id = ids.get(dependency)
        dependencies.append(public_id if public_id is not None else dependency)
        if public_id is None:
            unresolved.append(dependency)
    result: dict = {
        "id": row["agent_id"],
        "objective": row["objective"],
        "status": row["status"],
    }
    for key in ("resource_ids", "verification", "result", "error", "attempt"):
        value = full.get(key)
        if value not in (None, [], ""):
            result[key] = value
    if dependencies:
        result["dependencies"] = dependencies
    if unresolved:
        result["unresolved_dependencies"] = unresolved
    if full.get("worker"):
        result["worker"] = full["worker"]
    return result

def registry_agent_id(
    db_path: str, conversation_id: str, registry_id: str
) -> int | None:
    """Return an agent-facing task number for an internal registry UUID."""
    with db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT agent_id FROM execution_registry WHERE conversation_id=? AND id=?",
            (conversation_id, registry_id),
        ).fetchone()
        return int(row["agent_id"]) if row and row["agent_id"] is not None else None

def link_child_execution(
    db_path: str,
    conversation_id: str,
    child_job_id: str,
    objective: str,
    registry_id: str | None = None,
) -> str:
    """Create or bind the registry record for an automatically spawned worker."""
    now = _utc_now_iso()
    with _DB_LOCK, db_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM execution_registry WHERE conversation_id=? AND (id=? OR child_job_id=?)",
            (conversation_id, child_job_id, child_job_id),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE execution_registry SET child_job_id=?, status='running', updated_at=?, last_heartbeat_at=COALESCE(last_heartbeat_at, ?) WHERE id=?",
                (child_job_id, now, now, existing["id"]),
            )
            return existing["id"]
        candidate = conn.execute(
            "SELECT id FROM execution_registry WHERE conversation_id=? AND objective=? AND (child_job_id IS NULL OR child_job_id='') ORDER BY created_at DESC LIMIT 1",
            (conversation_id, objective),
        ).fetchone()
        if candidate:
            conn.execute(
                "UPDATE execution_registry SET child_job_id=?, status='running', updated_at=?, last_heartbeat_at=COALESCE(last_heartbeat_at, ?) WHERE id=?",
                (child_job_id, now, now, candidate["id"]),
            )
            conn.execute(
                "INSERT INTO execution_registry_history(registry_job_id,changes,created_at) VALUES(?,?,?)",
                (
                    candidate["id"],
                    json.dumps({"status": "running", "child_job_id": child_job_id}),
                    now,
                ),
            )
            return candidate["id"]
        rid = registry_id or child_job_id
        agent_id = _allocate_agent_registry_id(conn, conversation_id)
        conn.execute(
            "INSERT INTO execution_registry (id,conversation_id,objective,resource_ids,status,dependencies,verification,result,child_job_id,created_at,updated_at,parent_job_id,owner,attempt,last_heartbeat_at,error,agent_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                rid,
                conversation_id,
                objective,
                "[]",
                "running",
                "[]",
                None,
                None,
                child_job_id,
                now,
                now,
                None,
                conversation_id,
                1,
                now,
                None,
                agent_id,
            ),
        )
        conn.execute(
            "INSERT INTO execution_registry_history(registry_job_id,changes,created_at) VALUES(?,?,?)",
            (rid, json.dumps({"status": "running", "child_job_id": child_job_id}), now),
        )
    return rid

def _registry_view(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    """Registry view function."""
    item = dict(row)
    item.pop("agent_id", None)
    item["resource_ids"] = json.loads(item["resource_ids"])
    item["dependencies"] = json.loads(item["dependencies"])
    item["verification"] = _decode_registry_verification(item.get("verification"))
    item["history"] = [
        dict(h)
        for h in conn.execute(
            "SELECT changes,created_at FROM execution_registry_history WHERE registry_job_id=? ORDER BY id",
            (item["id"],),
        )
    ]
    item["unresolved_dependencies"] = [
        d
        for d in item["dependencies"]
        if not conn.execute(
            "SELECT 1 FROM execution_registry WHERE (id=? OR child_job_id=?) AND conversation_id=?",
            (d, d, item["conversation_id"]),
        ).fetchone()
    ]
    child = (
        conn.execute(
            "SELECT status,output,error FROM jobs WHERE id=?", (item["child_job_id"],)
        ).fetchone()
        if item["child_job_id"]
        else None
    )
    item["worker"] = dict(child) if child else None
    if child:
        if child["error"]:
            item["error"] = child["error"]
        elif child["status"] not in {"queued", "running", "completed"}:
            item["error"] = child["output"] or child["status"]
    return item

def _registry_id_exists(db_path: str, conversation_id: str, registry_id: Any) -> bool:
    """Registry id exists function."""
    with db_connection(db_path) as conn:
        return bool(
            conn.execute(
                "SELECT 1 FROM execution_registry WHERE (id=? OR child_job_id=?) AND conversation_id=?",
                (registry_id, registry_id, conversation_id),
            ).fetchone()
        )

def _job_in_conversation(db_path: str, conversation_id: str, job_id: Any) -> bool:
    """Job in conversation function."""
    with db_connection(db_path) as conn:
        return bool(
            conn.execute(
                "WITH RECURSIVE descendants(id) AS (SELECT id FROM jobs WHERE id=? UNION ALL SELECT jobs.id FROM jobs JOIN descendants ON jobs.parent_job_id=descendants.id) SELECT 1 FROM descendants WHERE id=?",
                (conversation_id, job_id),
            ).fetchone()
        )

def _registry_coordination(rows: list[sqlite3.Row]) -> dict[str, Any]:
    """Registry coordination function."""
    owners: dict[str, list[str]] = {}
    ids: set = {r["id"] for r in rows}
    unresolved: list = []
    for r in rows:
        for resource in json.loads(r["resource_ids"]):
            owners.setdefault(resource, []).append(r["id"])
        for dep in json.loads(r["dependencies"]):
            if dep not in ids:
                unresolved.append({"job_id": r["id"], "dependency": dep})
    return {
        "overlapping_resources": {k: v for k, v in owners.items() if len(v) > 1},
        "unresolved_dependencies": unresolved,
    }

def delete_all_jobs(db_path: str) -> int:
    """Delete all persisted jobs and return the number removed."""
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute("DELETE FROM execution_registry_history")
        conn.execute("DELETE FROM execution_registry")
        conn.execute("DELETE FROM execution_registry_sequences")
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
) -> None:
    """Update model request usage function."""
    if request_id is None:
        return
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute(
            """UPDATE model_requests SET
            input_tokens=COALESCE(?, input_tokens), output_tokens=COALESCE(?, output_tokens),
            total_tokens=COALESCE(?, input_tokens, 0) + COALESCE(?, output_tokens, 0),
            input_estimated=CASE WHEN ? IS NULL THEN input_estimated ELSE 0 END,
            output_estimated=CASE WHEN ? IS NULL THEN output_estimated ELSE 0 END WHERE id=?""",
            (
                input_tokens,
                output_tokens,
                input_tokens,
                output_tokens,
                input_tokens,
                output_tokens,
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
    count = row["count"] or 0
    return {
        "latest_request_tokens": latest["input_tokens"] if latest else None,
        "latest_request_estimated": bool(latest["input_estimated"]) if latest else None,
        "total_tokens": (row["input"] or 0) if count else None,
        "input_tokens": (row["input"] or 0) if count else None,
        "usage_estimated": bool(row["input_estimated"] or 0) if count else None,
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
    from .database_queue import PRIORITY_STANDARD, PRIORITY_STOP
    
    now = _utc_now_iso()
    history_json = (
        json.dumps(_history_without_internal_control(history))
        if history is not None
        else None
    )
    question_json = (
        json.dumps(pending_question) if pending_question is not None else None
    )

    # Use highest priority for cancel/stop operations to ensure immediate response
    priority = PRIORITY_STOP if status == "cancelled" else PRIORITY_STANDARD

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
            conn.execute(
                "UPDATE execution_registry SET last_heartbeat_at=?, updated_at=?, error=CASE WHEN ?='failed' THEN COALESCE(?, error) ELSE error END WHERE child_job_id=? OR id=?",
                (now, now, status, error, job_id, job_id),
            )
            if history is not None:
                _sync_history_events_conn(
                    conn,
                    job_id,
                    _history_without_internal_control(history),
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
            priority=priority,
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
            conn.execute(
                "UPDATE execution_registry SET last_heartbeat_at=?, updated_at=?, error=CASE WHEN ?='failed' THEN COALESCE(?, error) ELSE error END WHERE child_job_id=? OR id=?",
                (now, now, status, error, job_id, job_id),
            )
            if history is not None:
                _sync_history_events_conn(
                    conn,
                    job_id,
                    _history_without_internal_control(history),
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

def _criteria_from_prompt(prompt: str) -> list[str]:
    """Build the current turn's criteria from plain text or Markdown bullets."""
    import re

    text = str(prompt or "").strip()
    bullet_items: list = []
    for line in text.splitlines():
        match = re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)(.+?)\s*$", line)
        if match:
            bullet_items.append(match.group(1).strip())
    return bullet_items or ([text] if text else [])

def _task_context_for_prompt(context: dict[str, Any], prompt: str) -> dict[str, Any]:
    """Start prompt-scoped progress fields from the newly received user turn."""
    goal = str(prompt or "").strip()
    refreshed = dict(context or empty_task_context())
    refreshed["goal"] = goal
    refreshed["acceptance_criteria"] = _criteria_from_prompt(goal)
    refreshed["completed_work"] = []
    return refreshed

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
) -> dict[str, Any] | None:
    """Archive the active episode and initialize a fresh task contract/context."""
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
        contract = _initial_goal_contract(objective)
        context = empty_task_context()
        context["goal"] = objective
        context["acceptance_criteria"] = []   # defensive reset: prior episode may have populated this
        active: dict = {
            "id": str(uuid.uuid4()),
            "objective": objective,
            "goal_contract": contract,
            "task_context": context,
            "turn_history": [],
            "turn_state": {"stale_goal_warning_cleared": False},
            "history_start_index": history_start_index
            if history_start_index is not None
            else len(json.loads(row["history"] or "[]")),
        }
        conn.execute(
            "UPDATE jobs SET prompt=?,task_history=?,active_task=?,goal_contract=?,task_context=?,context_checkpoint=0,output=NULL,error=NULL WHERE id=?",
            (
                objective,
                json.dumps(history, ensure_ascii=False),
                json.dumps(active, ensure_ascii=False),
                json.dumps(contract, ensure_ascii=False),
                json.dumps(context, ensure_ascii=False),
                job_id,
            ),
        )
    return active

def classify_and_maybe_start_task(
    db_path: str,
    job_id: str,
    message: str,
    classifier: Any,
    history_start_index: int | None = None,
) -> bool:
    """Classify a turn and switch episodes only on a clear positive result."""
    while True:
        job = get_job(db_path, job_id)
        if not job:
            return False
        active = job.get("active_task") or {}
        task_id = active.get("id")
        try:
            _clf_result = classifier(
                str(active.get("objective") or job.get("prompt") or ""), message
            )
            # Classifier may return a dict {"new_task": bool, "requires_verification": bool}
            # or a plain bool for backwards compatibility with monkeypatched tests.
            if isinstance(_clf_result, dict):
                is_new_task = _clf_result.get("new_task") is True
            else:
                is_new_task = _clf_result is True
        except Exception:
            return False
        latest = get_job(db_path, job_id)
        if not latest:
            return False
        if (latest.get("active_task") or {}).get("id") != task_id:
            # Another response switched tasks while this classifier was running.
            # Reclassify this response against the now active episode.
            continue
        if not is_new_task:
            return False
        if (
            start_task_episode(
                db_path, job_id, message, history_start_index, expected_task_id=task_id
            )
            is not None
        ):
            return True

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
            "SELECT id FROM jobs WHERE status = ? AND parent_job_id IS NULL ORDER BY created_at ASC",
            (status,),
        ).fetchall()
    return [row["id"] for row in rows]

def list_jobs(db_path: str, *, limit: int = 50) -> list[dict[str, Any]]:
    """Return the most recent jobs (newest first) with parsed history."""
    safe_limit = max(1, min(int(limit), 500))
    with db_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM jobs WHERE parent_job_id IS NULL ORDER BY created_at DESC LIMIT ?",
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
        job["selected_categories"] = json.loads(job.get("selected_categories") or "[]")
        job["goal_contract"] = json.loads(job.get("goal_contract") or "{}")
        job["session_context"] = json.loads(job.get("session_context") or "{}")
        job["active_task"] = json.loads(job.get("active_task") or "{}")
        job["task_history"] = json.loads(job.get("task_history") or "[]")
        job["outstanding_jobs"] = list_child_job_snapshots(db_path, job["id"])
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

    ``requires_verification`` controls whether this turn is allowed to mutate
    the active goal contract and task context goal/acceptance_criteria.  Pass
    False for social/acknowledgement turns ("hi", "continue", "good work") that
    carry no substantive requirements so they cannot silently overwrite the
    active objective.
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
        history = _history_without_internal_control(json.loads(job["history"] or "[]"))
        active = json.loads(job.get("active_task") or "{}")
        contract = json.loads(job.get("goal_contract") or "{}")
        active["turn_state"] = {"stale_goal_warning_cleared": False}

        # Only refresh goal/context/criteria for turns that carry real requirements.
        # Non-substantive turns (acks, flow-control) still get appended to history
        # but must not silently overwrite the active objective.
        if requires_verification:
            previous_goal = str(
                (json.loads(job.get("task_context") or "{}")).get("goal") or ""
            ).strip()
            objective = str(response_text or "").strip()
            context = _task_context_for_prompt(
                json.loads(job.get("task_context") or "{}"), objective
            )
            if objective != previous_goal:
                context["pending_work"] = []
                context["blockers"] = []
                active["turn_state"]["stale_goal_warning_cleared"] = True
            passed = [
                item for item in (contract.get("criteria") or [])
                if isinstance(item, dict) and item.get("status") == "passed"
            ]
            if passed:
                active.setdefault("turn_history", []).append(
                    {"criteria": passed, "archived_at": _utc_now_iso()}
                )
            contract = _contract_for_steered_objective(contract, objective)
            active["objective"] = objective
            active["task_context"] = {
                key: value for key, value in context.items() if key != "project_facts"
            }
            active["goal_contract"] = contract
        else:
            # Non-substantive turn: preserve existing context unchanged.
            context = json.loads(job.get("task_context") or "{}")

        if job["status"] == "running":
            now = _utc_now_iso()
            conn.execute(
                "INSERT INTO steering_messages(job_id, content, requires_verification, created_at) "
                "VALUES (?, ?, ?, ?)",
                (job_id, response_text, int(requires_verification), now),
            )
            conn.execute("UPDATE jobs SET updated_at = ? WHERE id = ?", (now, job_id))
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
            conn.execute(
                "UPDATE jobs SET task_context=?,active_task=?,goal_contract=? WHERE id=?",
                (
                    json.dumps(context, ensure_ascii=False),
                    json.dumps(active, ensure_ascii=False),
                    json.dumps(contract, ensure_ascii=False),
                    job_id,
                ),
            )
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
                    json.dumps(_history_without_internal_control(history)),
                    _utc_now_iso(),
                    job_id,
                ),
            )
            _sync_history_events_conn(conn, job_id, history, source="runtime")

    updated_job = get_job(db_path, job_id)
    if updated_job and steering_queued:
        updated_job["steering_queued"] = True
    return updated_job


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
        history = _history_without_internal_control(json.loads(job["history"] or "[]"))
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
    """Append pending steering messages to history and return the appended items."""
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        job = conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not job or job["status"] != "running":
            return []

        rows = conn.execute(
            "SELECT id, content, requires_verification FROM steering_messages WHERE job_id = ? ORDER BY id",
            (job_id,),
        ).fetchall()
        if not rows:
            return []

        messages: list = [{"role": "user", "content": row["content"]} for row in rows]

        # Find the last substantive message (requires_verification=1) to use as
        # the new objective/context.  If none exist, keep the current state.
        substantive_rows: list = [
            row for row in rows if row["requires_verification"] != 0
        ]
        active_row = conn.execute(
            "SELECT active_task,goal_contract,task_context FROM jobs WHERE id=?",
            (job_id,),
        ).fetchone()
        active = json.loads(active_row["active_task"] or "{}")
        previous_context = json.loads(active_row["task_context"] or "{}")
        previous_goal = str(previous_context.get("goal") or "").strip()

        if substantive_rows:
            # Refresh task context and contract from the last substantive steering turn.
            # Steering is within the current task episode: criteria/pending_work/blockers
            # are refreshed, but the formal task objective is preserved unchanged.
            last_substantive = substantive_rows[-1]["content"]
            objective = str(last_substantive or "").strip()
            context = _task_context_for_prompt(previous_context, objective)
            previous_contract = json.loads(active_row["goal_contract"] or "{}")
            contract = _contract_for_steered_objective(previous_contract, objective)
            # Restore the original objective — steering does not change the task.
            contract["objective"] = previous_contract.get("objective", objective)
            passed = [
                item for item in (previous_contract.get("criteria") or [])
                if isinstance(item, dict) and item.get("status") == "passed"
            ]
            if passed:
                active.setdefault("turn_history", []).append(
                    {"criteria": passed, "archived_at": _utc_now_iso()}
                )
            if objective != previous_goal:
                context["pending_work"] = []
                context["blockers"] = []
                active["turn_state"] = {
                    **(active.get("turn_state") or {}),
                    "stale_goal_warning_cleared": True,
                }
            active["goal_contract"] = contract
            active["task_context"] = {
                key: value for key, value in context.items() if key != "project_facts"
            }
        else:
            # All queued messages are non-substantive – keep current objective unchanged.
            context = previous_context
            contract = json.loads(
                conn.execute(
                    "SELECT goal_contract FROM jobs WHERE id=?", (job_id,)
                ).fetchone()["goal_contract"]
                or "{}"
            )

        updated_history = _history_without_internal_control(history) + messages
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
    history = _history_without_internal_control(history)
    with _DB_LOCK, db_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        job = conn.execute(
            "SELECT id,active_task,task_context FROM jobs WHERE id = ?", (job_id,)
        ).fetchone()
        if not job:
            return False, history
        active_task = json.loads(job["active_task"] or "{}")
        if expected_task_id is not None and active_task.get("id") != expected_task_id:
            latest = conn.execute(
                "SELECT history FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            return True, _history_without_internal_control(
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
                "SELECT id, content, requires_verification FROM steering_messages WHERE job_id = ? ORDER BY id",
                (job_id,),
            ).fetchall()
        if rows:
            # Only update goal/context from the last substantive steering message.
            substantive_steering: list = [
                r for r in rows if r["requires_verification"] != 0
            ]
            previous_contract = json.loads(
                conn.execute(
                    "SELECT goal_contract FROM jobs WHERE id=?", (job_id,)
                ).fetchone()["goal_contract"]
                or "{}"
            )
            if substantive_steering:
                context = json.loads(job["task_context"] or "{}")
                context = _task_context_for_prompt(
                    context, substantive_steering[-1]["content"]
                )
                new_objective_text = str(substantive_steering[-1]["content"] or "").strip()
                new_contract = _contract_for_steered_objective(previous_contract, new_objective_text)
                # Restore the original objective — steering is within the current
                # task episode and must not change the formally tracked task objective.
                new_contract["objective"] = previous_contract.get("objective", new_objective_text)
                passed = [
                    item for item in (previous_contract.get("criteria") or [])
                    if isinstance(item, dict) and item.get("status") == "passed"
                ]
                if passed:
                    active_task.setdefault("turn_history", []).append(
                        {"criteria": passed, "archived_at": _utc_now_iso()}
                    )
                active_task["goal_contract"] = new_contract
            else:
                context = json.loads(job["task_context"] or "{}")
                new_contract = previous_contract
            active_task["task_context"] = {
                key: value for key, value in context.items() if key != "project_facts"
            }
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
                    json.dumps(_history_without_internal_control(continued_history)),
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
                _history_without_internal_control(continued_history),
                source="steering",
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
                json.dumps(_history_without_internal_control(history)),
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
            conn, job_id, _history_without_internal_control(history), source="runtime"
        )
        return False, history
