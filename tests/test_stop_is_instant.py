"""Tests that /stop halts a session immediately instead of cooperatively."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import threading
import time

import pytest

import agent_backend.app.agent.loop as loop_module
import agent_backend.app.database as database
from agent_backend.app import job_runtime
from agent_backend.app.database import (
    create_job,
    get_job,
    init_db,
    submit_human_response,
    update_job,
    update_job_cancelled_direct,
)
from agent_backend.app.database_queue import DatabaseQueueWorker
from agent_backend.app.tools.lib.utils.support import run_process


def _make_job(tmp_path) -> tuple[str, str]:
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    job = create_job(db_path, prompt="do something long")
    update_job(db_path, job["id"], status="running")
    return db_path, job["id"]


def test_update_job_cancelled_direct_writes_immediately(tmp_path) -> None:
    db_path, job_id = _make_job(tmp_path)
    assert update_job_cancelled_direct(db_path, job_id) is True
    job = get_job(db_path, job_id)
    assert job["status"] == "cancelled"
    assert job["output"] == "Stopped by user."


def test_update_job_cancelled_direct_unknown_job(tmp_path) -> None:
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    assert update_job_cancelled_direct(db_path, "missing") is False


def test_cancel_lands_while_queue_is_busy(tmp_path) -> None:
    """The direct write must not wait behind a slow queued operation."""
    db_path, job_id = _make_job(tmp_path)
    queue = DatabaseQueueWorker(db_path)
    queue.start()
    database._db_queue_worker = queue
    database.USE_DATABASE_QUEUE = True
    started = threading.Event()
    release = threading.Event()

    def slow_operation(conn):
        started.set()
        release.wait(5.0)

    future = queue.submit_operation(slow_operation, operation_name="slow")
    assert started.wait(5.0)
    try:
        begin = time.monotonic()
        assert update_job_cancelled_direct(db_path, job_id) is True
        assert time.monotonic() - begin < 2.0

        # A stale write from the torn-down run must not resurrect the job.
        update_job(db_path, job_id, status="running", output="still going")
        assert get_job(db_path, job_id)["status"] == "cancelled"
    finally:
        release.set()
        future.result(timeout=10.0)
        database.shutdown_database_queue()


def test_agent_loop_aborts_blocking_completion(monkeypatch) -> None:
    """A stop must return from run_agent_loop while the provider call is in flight."""
    invoked = threading.Event()

    def slow_completion(**_kwargs):
        invoked.set()
        time.sleep(10.0)
        return {"choices": [{"message": {"content": "late"}}]}

    monkeypatch.setattr(loop_module, "completion", slow_completion)
    stop = threading.Event()
    result_box: dict = {}

    def run() -> None:
        result_box["result"] = loop_module.run_agent_loop(
            prompt="do something long",
            history=[{"role": "user", "content": "do something long"}],
            mode="agent",
            agent_prompt="ROLE\nAgent",
            mcp_tool_schemas=[],
            tool_executor=lambda *_args: {},
            cancellation_checker=stop.is_set,
        )

    thread = threading.Thread(target=run, daemon=True)
    begin = time.monotonic()
    thread.start()
    assert invoked.wait(5.0)
    stop.set()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert time.monotonic() - begin < 3.0
    assert result_box["result"]["status"] == "cancelled"


def test_cancelled_model_request_is_marked_without_usage(monkeypatch) -> None:
    """A stop during the provider call marks the row cancelled; no usage is invented."""
    invoked = threading.Event()

    def slow_completion(**_kwargs):
        invoked.set()
        time.sleep(10.0)
        return {"choices": [{"message": {"content": "late"}}], "usage": {"prompt_tokens": 5}}

    monkeypatch.setattr(loop_module, "completion", slow_completion)
    stop = threading.Event()
    usage_calls: list[tuple] = []
    result_box: dict = {}

    def run() -> None:
        result_box["result"] = loop_module.run_agent_loop(
            prompt="do something long",
            history=[{"role": "user", "content": "do something long"}],
            mode="agent",
            agent_prompt="ROLE\nAgent",
            mcp_tool_schemas=[],
            tool_executor=lambda *_args: {},
            cancellation_checker=stop.is_set,
            model_request_recorder=lambda _request: 41,
            model_usage_recorder=lambda *values: usage_calls.append(values),
        )

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert invoked.wait(5.0)
    stop.set()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert result_box["result"]["status"] == "cancelled"
    assert usage_calls == [(41, None, None, {"status": "cancelled"})]

def test_stopped_session_accepts_a_new_turn(tmp_path) -> None:
    """Stopping must not leave the session unusable: the next turn re-queues it."""
    db_path, job_id = _make_job(tmp_path)
    assert update_job_cancelled_direct(db_path, job_id) is True
    assert get_job(db_path, job_id)["status"] == "cancelled"
    requeued = submit_human_response(db_path, job_id, "next task")
    assert requeued is not None
    assert requeued["status"] == "queued"


def test_kill_job_reaps_run_process(tmp_path) -> None:
    db_path, job_id = _make_job(tmp_path)
    job_runtime.register_job(job_id, threading.Event())
    token = job_runtime.set_job(job_id)
    result: dict = {}

    def run() -> None:
        # Daemon threads do not inherit contextvars, matching how tools run.
        job_runtime.bind_thread(job_id)
        try:
            result.update(run_process(["sleep", "60"], timeout_ms=60_000))
        finally:
            job_runtime.unbind_thread()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        # Give the child time to start, then stop the session.
        for _ in range(50):
            if job_runtime._PROCESSES.get(job_id):
                break
            time.sleep(0.05)
        begin = time.monotonic()
        job_runtime.kill_job(job_id)
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert time.monotonic() - begin < 3.0
        assert result.get("cancelled") is True
    finally:
        job_runtime.reset_job(token)
        job_runtime.unregister_job(job_id)


def test_worker_cancel_job_returns_cancelled_snapshot(tmp_path) -> None:
    from agent_backend.app.agent.mcp_client import MCPClientManager
    from agent_backend.app.worker import JobWorkerManager

    db_path, job_id = _make_job(tmp_path)
    mcp = MCPClientManager()
    mcp.load({})
    manager = JobWorkerManager(
        db_path=db_path,
        mcp_client=mcp,
        worker_count=1,
        agent_prompts={"main_agent": "Agent prompt.", "subagent": "Child prompt."},
    )
    assert manager.cancel_job(job_id) is True
    assert get_job(db_path, job_id)["status"] == "cancelled"
    assert manager.cancel_job("missing") is False
