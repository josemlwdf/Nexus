"""Module documentation."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

VerificationPolicy = Literal["report", "strict"]


TaskState = Literal["queued", "running", "delegated", "done", "failed", "cancelled"]


class TaskNotActive(ValueError):
    """Raised when an operation targets a task that is no longer active."""

    def __init__(self, task_id: str, state: str) -> None:
        """Init function."""
        self.task_id = task_id
        self.state = state
        super().__init__(f"Task {task_id} is not active (state={state})")


@dataclass
class Task:
    """Task class."""

    task_id: str
    role: str
    backend: str
    model: dict[str, str] | None
    task: str
    deliverable: str | None
    context: str | None
    state: TaskState
    created_at: float
    updated_at: float
    final: str | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    turns_used: int = 0
    tokens_used: int = 0
    expires_at: float = 0.0
    verify_workspace_claims: bool = False
    verification_policy: VerificationPolicy = "report"
    verification: dict[str, Any] | None = None
    inbox: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SubagentLimits:
    """SubagentLimits class."""

    concurrent_tasks: int = 3
    tasks_per_session: int = 20
    task_ttl_seconds: int = 1200
    result_page_chars: int = 4_000


class SubagentManager:
    """SubagentManager class."""

    def __init__(self, limits: SubagentLimits | None = None) -> None:
        """Init function."""
        self.limits = limits or SubagentLimits()
        self._lock = threading.RLock()
        self._tasks: dict[str, Task] = {}
        self._seq = 0

    def _next_id(self) -> str:
        """Next id function."""
        self._seq += 1
        return f"t_{self._seq}"

    def _sweep_locked(self) -> None:
        """Sweep locked function."""
        now = time.time()
        stale_ids: list = [
            task_id
            for task_id, task in self._tasks.items()
            if task.expires_at
            and now > task.expires_at
            and task.state in {"queued", "running", "delegated"}
        ]
        for task_id in stale_ids:
            task = self._tasks[task_id]
            task.state = "failed"
            task.error = "task expired"
            task.updated_at = now

    def create_task(
        self,
        role: str,
        task_text: str,
        backend: str,
        context: str | None,
        deliverable: str | None,
        model: dict[str, str] | None = None,
        verify_workspace_claims: bool = False,
        verification_policy: VerificationPolicy = "report",
    ) -> Task:
        """Create task function."""
        with self._lock:
            self._sweep_locked()
            if len(self._tasks) >= self.limits.tasks_per_session:
                raise ValueError("subagent task limit reached for this session")
            running_count = sum(
                1
                for t in self._tasks.values()
                if t.state in {"queued", "running", "delegated"}
            )
            if running_count >= self.limits.concurrent_tasks:
                raise ValueError("subagent concurrency cap reached")
            now = time.time()
            task_obj = Task(
                task_id=self._next_id(),
                role=role,
                backend=backend,
                model=model,
                task=task_text,
                verify_workspace_claims=verify_workspace_claims,
                verification_policy=verification_policy,
                deliverable=deliverable,
                context=context,
                state="queued",
                created_at=now,
                updated_at=now,
                expires_at=now + self.limits.task_ttl_seconds,
            )
            self._tasks[task_obj.task_id] = task_obj
            return task_obj

    def start_task(self, task_id: str) -> Task:
        """Start task function."""
        with self._lock:
            self._sweep_locked()
            task = self._tasks[task_id]
            if task.state in {"queued", "running"}:
                task.state = "running"
                task.updated_at = time.time()
            return task

    def update_progress(self, task_id: str, turns: int, tokens: int) -> None:
        """Update progress function."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.state not in {"queued", "running"}:
                return
            now = time.time()
            task.turns_used = turns
            task.tokens_used = tokens
            task.updated_at = now
            # Refresh the TTL so an actively progressing task is never swept.
            task.expires_at = now + self.limits.task_ttl_seconds

    def deliver_message(
        self,
        task_id: str,
        message: str,
        *,
        max_inbox: int = 50,
        max_message_chars: int = 20_000,
    ) -> Task:
        """Queue a parent message for delivery on the task's next loop turn."""
        with self._lock:
            self._sweep_locked()
            task = self._tasks.get(task_id)
            if task is None:
                raise ValueError(f"Unknown task_id: {task_id}")
            if task.state not in {"queued", "running"}:
                raise TaskNotActive(task_id, task.state)
            if len(task.inbox) >= max_inbox:
                raise ValueError("inbox_full")
            text = (message or "")[:max_message_chars]
            now = time.time()
            task.inbox.append({"message": text, "at": now})
            task.updated_at = now
            task.expires_at = now + self.limits.task_ttl_seconds
            return task

    def drain_inbox(self, task_id: str) -> list[dict[str, Any]]:
        """Pop and return every queued parent message for a task."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or not task.inbox:
                return []
            messages = list(task.inbox)
            task.inbox.clear()
            return messages

    def snapshot_tasks(self) -> list[Task]:
        """Return a snapshot list of all known tasks under the manager lock."""
        with self._lock:
            return list(self._tasks.values())

    def complete_task(
        self,
        task_id: str,
        final: str,
        *,
        trace: list[dict[str, Any]] | None = None,
        turns: int = 0,
        tokens: int = 0,
        verification: dict[str, Any] | None = None,
    ) -> Task:
        """Complete task function."""
        with self._lock:
            self._sweep_locked()
            task = self._tasks[task_id]
            if task.state in {"cancelled", "failed"}:
                return task
            task.final = final
            task.trace = list(trace or [])
            task.state = "done"
            task.turns_used = turns
            task.tokens_used = tokens
            task.verification = (
                dict(verification) if isinstance(verification, dict) else None
            )
            task.updated_at = time.time()
            return task

    def fail_task(
        self,
        task_id: str,
        message: str,
        *,
        verification: dict[str, Any] | None = None,
    ) -> Task:
        """Fail task function."""
        with self._lock:
            self._sweep_locked()
            task = self._tasks[task_id]
            task.state = "failed"
            task.error = message
            task.verification = (
                dict(verification)
                if isinstance(verification, dict)
                else task.verification
            )
            task.updated_at = time.time()
            return task

    def cancel_task(self, task_id: str, reason: str | None = None) -> Task:
        """Cancel task function."""
        with self._lock:
            self._sweep_locked()
            task = self._tasks[task_id]
            if task.state in {"done", "failed", "cancelled"}:
                return task
            task.state = "cancelled"
            if reason:
                task.error = f"Cancelled: {reason}"
            task.updated_at = time.time()
            return task

    def get_task(self, task_id: str) -> Task:
        """Get task function."""
        with self._lock:
            self._sweep_locked()
            if task_id not in self._tasks:
                raise ValueError(f"Unknown task_id: {task_id}")
            return self._tasks[task_id]

    def get_result_page(self, task_id: str, offset: int = 0) -> dict[str, Any]:
        """Get result page function."""
        with self._lock:
            self._sweep_locked()
            task = self.get_task(task_id)
            text = task.final or ""
            if offset < 0:
                raise ValueError("offset must be >= 0")
            if offset > len(text):
                raise ValueError(f"offset {offset} exceeds result length {len(text)}")
            page_size = min(self.limits.result_page_chars, 4_000)
            page = text[offset : offset + page_size]
            next_offset = offset + page_size
            if next_offset >= len(text):
                next_offset: None = None
            return {
                "task_id": task_id,
                "backend": task.backend,
                **({"model": dict(task.model)} if task.model else {}),
                "state": task.state,
                "final_offset": offset,
                "final": page,
                "final_total_length": len(text),
                "final_next_offset": next_offset,
                "trace": list(task.trace),
                **(
                    {"verification": dict(task.verification)}
                    if isinstance(task.verification, dict)
                    else {}
                ),
            }
