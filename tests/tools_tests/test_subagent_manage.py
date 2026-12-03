"""Integration tests for the native `subagent_manage` deferred tool.

`subagent_manage` is the in-process subagent entry point exposed in agent mode.
It delegates to ``agent_backend.app.tools.lib.utils.subagents`` and is sampled
from the host job's configured model via ``runtime_scope``.
"""

from __future__ import annotations

import pytest

from agent_backend.app.agent.native_tool_client import NativeToolClient
from agent_backend.app.agent.native_tool_registry import (
    NATIVE_TOOL_REGISTRY,
    SUBAGENT_MANAGE_TOOL_SCHEMA,
    SUBAGENT_MANAGE_TOOL_NAME,
)
from agent_backend.app.tools.lib.utils.subagents import runtime_scope
from agent_backend.app.tools.lib.workspace_context.subagent_manage.subagent_manage import (
    subagent_manage,
)


def _final_sampling(_system_prompt, _history, _max_tokens):
    return '{"final": "done"}'


def test_subagent_manage_is_registered_native_tool() -> None:
    """subagent_manage is registered on the native MCP server."""
    names = [schema["name"] for schema in NativeToolClient(".").tool_schemas()]
    assert SUBAGENT_MANAGE_TOOL_NAME in names


def test_registry_action_enum_matches_native_schema() -> None:
    """The registry entry advertises exactly the supported actions."""
    schema = NATIVE_TOOL_REGISTRY[SUBAGENT_MANAGE_TOOL_NAME]["schema"]
    assert schema is SUBAGENT_MANAGE_TOOL_SCHEMA
    actions = set(schema["properties"]["action"]["enum"])
    assert actions == {"run", "status", "result", "send_message", "cancel"}
    assert schema["required"] == ["action"]


def test_dispatcher_rejects_unknown_action() -> None:
    """An unknown action returns invalid_action and lists the supported ones."""
    result = subagent_manage(action="bogus")  # type: ignore[arg-type]
    assert result["error_code"] == "invalid_action"
    assert set(result["available_actions"]) == {
        "run",
        "status",
        "result",
        "send_message",
        "cancel",
    }


def test_run_returns_task_id_and_status_works() -> None:
    """run starts a task in the scoped runtime; status reports its state."""
    with runtime_scope(sampling_fn=_final_sampling):
        result = subagent_manage(action="run", role="generalist", task="x", wait=True)
        assert result["status"] in {"completed", "running"}
        task_id = result["task_id"]
        assert task_id
        status = subagent_manage(action="status", task_id=task_id)
        assert status["task_id"] == task_id
        assert status["state"] in {"done", "running"}


def test_send_message_to_running_task_is_delivered() -> None:
    """send_message to a queued/running task queues a message for its next turn."""
    import threading
    import time

    from agent_backend.app.tools.lib.utils.subagents import current_state

    release = threading.Event()

    def slow_sampling(_system_prompt, _history, _max_tokens):
        # Block until the test releases, so the task stays running.
        release.wait(timeout=5)
        return '{"final": "done"}'

    with runtime_scope(sampling_fn=slow_sampling):
        result = subagent_manage(action="run", role="generalist", task="x", wait=False)
        task_id = result["task_id"]
        time.sleep(0.1)
        delivered = subagent_manage(
            action="send_message", task_id=task_id, message="keep going"
        )
        assert delivered.get("status") == "delivered"
        assert delivered.get("state") in {"queued", "running"}
        release.set()
        # Drain whatever remains so the daemon thread can finish.
        current_state().cancel_all(reason="test_cleanup")


def test_send_message_to_terminal_task_returns_task_not_active() -> None:
    """send_message to a finished task reports task_not_active."""
    with runtime_scope(sampling_fn=_final_sampling):
        result = subagent_manage(action="run", role="generalist", task="x", wait=True)
        task_id = result["task_id"]
        # Force a terminal state deterministically.
        subagent_manage(action="cancel", task_id=task_id, confirm=True)
        outcome = subagent_manage(
            action="send_message", task_id=task_id, message="late"
        )
        assert outcome["error_code"] == "task_not_active"


def test_parent_end_cancels_running_subagent() -> None:
    """cancel_all (called when a parent job ends) stops outstanding subagents."""
    import threading
    import time

    from agent_backend.app.tools.lib.utils.subagents import current_state

    release = threading.Event()

    def slow(_system_prompt, _history, _max_tokens):
        release.wait(timeout=5)
        return '{"final": "late"}'

    with runtime_scope(sampling_fn=slow) as state:
        task_id = subagent_manage(
            action="run", role="generalist", task="x", wait=False
        )["task_id"]
        time.sleep(0.1)
        assert subagent_manage(action="status", task_id=task_id)["state"] == "running"
        state.cancel_all(reason="parent_job_ended")
        assert subagent_manage(action="status", task_id=task_id)["state"] == "cancelled"
        release.set()
        assert current_state() is state


def test_concurrent_jobs_cannot_touch_each_others_workspace(tmp_path) -> None:
    """Two jobs run workspace operations concurrently; each stays in its own root."""
    import threading

    from agent_backend.app.tools.lib.utils import support

    roots = {name: tmp_path / name for name in ("job_a", "job_b")}
    for root in roots.values():
        root.mkdir()
    barrier = threading.Barrier(2)
    outcomes: dict[str, dict] = {}

    def job(name: str, other: str) -> None:
        with support.root_scope(roots[name]):
            barrier.wait(timeout=5)
            (support.inside(f"{name}.txt")).write_text(name, encoding="utf-8")
            try:
                support.inside(str(roots[other] / f"{other}.txt"))
                escaped = True
            except ValueError:
                escaped = False
            outcomes[name] = {"escaped": escaped, "root": support.get_root()}

    threads = [
        threading.Thread(target=job, args=("job_a", "job_b")),
        threading.Thread(target=job, args=("job_b", "job_a")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert (roots["job_a"] / "job_a.txt").read_text() == "job_a"
    assert (roots["job_b"] / "job_b.txt").read_text() == "job_b"
    assert not (roots["job_a"] / "job_b.txt").exists()
    assert not (roots["job_b"] / "job_a.txt").exists()
    assert outcomes["job_a"]["escaped"] is False
    assert outcomes["job_b"]["escaped"] is False
