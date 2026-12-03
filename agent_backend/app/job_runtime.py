"""Job-scoped runtime registry for cancellation and process reaping.

Every backend job owns one cancel event. Code that spawns a child process or
launches a long-running helper registers it here so a ``/stop`` request can
terminate the whole activity tree immediately instead of waiting for the agent
loop to reach its next cooperative checkpoint.
"""

from __future__ import annotations

import contextvars
import logging
import os
import signal
import subprocess
import threading
from typing import Any, Callable

LOG = logging.getLogger("nexus.backend")

_JOB_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "nexus_job_id", default=None
)
# Set in a spawned tool-worker process, where one job owns the whole process and
# contextvars are not transported across the spawn boundary.
_PROCESS_JOB_ID: str | None = None

_LOCK = threading.RLock()
_PROCESSES: dict[str, set[Any]] = {}
_HANDLERS: dict[str, list[Callable[[], None]]] = {}
_CANCEL_EVENTS: dict[str, threading.Event] = {}
# Daemon threads spawned by a job do not inherit contextvars, so every thread
# that can spawn processes is bound here explicitly by thread identity.
_THREAD_JOBS: dict[int, str] = {}


def set_job(job_id: str | None) -> contextvars.Token:
    """Bind the current job id to the calling context and thread."""
    if job_id is not None:
        bind_thread(job_id)
    return _JOB_ID.set(job_id)


def reset_job(token: contextvars.Token) -> None:
    """Restore the previously bound job id and clear the thread binding."""
    _JOB_ID.reset(token)
    unbind_thread()


def bind_thread(job_id: str) -> None:
    """Bind a job to the calling thread so work it spawns is reapable."""
    with _LOCK:
        _THREAD_JOBS[threading.get_ident()] = job_id


def unbind_thread() -> None:
    """Clear the calling thread's job binding."""
    with _LOCK:
        _THREAD_JOBS.pop(threading.get_ident(), None)


def set_process_job(job_id: str | None) -> None:
    """Bind the job id for an entire spawned process (worker entrypoint only)."""
    global _PROCESS_JOB_ID
    _PROCESS_JOB_ID = job_id


def current_job() -> str | None:
    """Return the job id bound to this execution context, thread or process."""
    if _PROCESS_JOB_ID is not None:
        return _PROCESS_JOB_ID
    bound = _JOB_ID.get()
    if bound is not None:
        return bound
    with _LOCK:
        return _THREAD_JOBS.get(threading.get_ident())


def register_job(job_id: str, cancel_event: threading.Event) -> None:
    """Attach a job's cancel event to the registry."""
    with _LOCK:
        _CANCEL_EVENTS[job_id] = cancel_event


def unregister_job(job_id: str) -> None:
    """Drop all registry state for a finished job."""
    with _LOCK:
        _CANCEL_EVENTS.pop(job_id, None)
        _PROCESSES.pop(job_id, None)
        _HANDLERS.pop(job_id, None)


def cancel_event(job_id: str | None = None) -> threading.Event | None:
    """Return the cancel event for a job (defaults to the current job)."""
    target = job_id if job_id is not None else current_job()
    if target is None:
        return None
    with _LOCK:
        return _CANCEL_EVENTS.get(target)


def is_cancelled(job_id: str | None = None) -> bool:
    """Return True when the job has been stopped."""
    event = cancel_event(job_id)
    return event is not None and event.is_set()


def register_cancel_handler(job_id: str, handler: Callable[[], None]) -> None:
    """Run ``handler`` when the job is stopped (e.g. cancel subagents)."""
    with _LOCK:
        _HANDLERS.setdefault(job_id, []).append(handler)


def unregister_cancel_handler(job_id: str, handler: Callable[[], None]) -> None:
    """Remove a previously registered cancel handler."""
    with _LOCK:
        handlers = _HANDLERS.get(job_id)
        if not handlers:
            return
        if handler in handlers:
            handlers.remove(handler)
        if not handlers:
            _HANDLERS.pop(job_id, None)


def register_process(job_id: str, proc: Any) -> None:
    """Track a child process owned by the job."""
    with _LOCK:
        _PROCESSES.setdefault(job_id, set()).add(proc)


def unregister_process(job_id: str, proc: Any) -> None:
    """Stop tracking a child process that has finished."""
    with _LOCK:
        procs = _PROCESSES.get(job_id)
        if not procs:
            return
        procs.discard(proc)
        if not procs:
            _PROCESSES.pop(job_id, None)


def _kill_process_tree(proc: Any) -> None:
    """Forcefully terminate a process and its descendants."""
    pid = getattr(proc, "pid", None)
    if pid is None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            proc.kill()
        except (OSError, ProcessLookupError):
            pass
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (ProcessLookupError, OSError):
        try:
            proc.kill()
        except (OSError, ProcessLookupError):
            pass


def kill_job(job_id: str) -> None:
    """Stop every activity registered for the job and reap its processes.

    The caller is the HTTP cancel request, so every step is bounded: processes
    are killed (not politely signalled) and handlers run under a short timeout.
    """
    with _LOCK:
        event = _CANCEL_EVENTS.get(job_id)
        procs = list(_PROCESSES.pop(job_id, ()))
        handlers = list(_HANDLERS.get(job_id, ()))
    if event is not None:
        event.set()
    for proc in procs:
        _kill_process_tree(proc)
    for proc in procs:
        try:
            proc.wait(timeout=2)
        except Exception:
            LOG.debug("process for job %s did not exit promptly", job_id)
    for handler in handlers:
        thread = threading.Thread(
            target=_run_handler,
            args=(job_id, handler),
            daemon=True,
            name=f"job-cancel-{job_id[:8]}",
        )
        thread.start()
        thread.join(timeout=2)


def _run_handler(job_id: str, handler: Callable[[], None]) -> None:
    """Invoke one cancel handler without letting it break cancellation."""
    try:
        handler()
    except Exception:
        LOG.exception("cancel handler failed for job %s", job_id)
