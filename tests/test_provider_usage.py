"""Provider token telemetry: measured usage is persisted apart from estimates."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

from agent_backend.app.agent.usage import extract_usage
from agent_backend.app.database import (
    create_job,
    init_db,
    job_token_usage,
    record_model_request,
    update_model_request_usage,
)


def _row(db_path: str, request_id: int) -> sqlite3.Row:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(
            "SELECT * FROM model_requests WHERE id=?", (request_id,)
        ).fetchone()
    finally:
        conn.close()


def _setup(tmp_path) -> tuple[str, str]:
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    return db_path, create_job(db_path, prompt="usage")["id"]


# -- extract_usage ---------------------------------------------------------


def test_extract_usage_reads_all_counters_from_dict() -> None:
    usage = extract_usage(
        {
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "prompt_tokens_details": {"cached_tokens": 64},
                "completion_tokens_details": {"reasoning_tokens": 5},
            }
        }
    )
    assert usage == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "cached_tokens": 64,
        "reasoning_tokens": 5,
        "total_tokens": 120,
    }


def test_extract_usage_accepts_sdk_objects_and_input_output_aliases() -> None:
    class _Usage:
        def model_dump(self) -> dict:
            return {
                "input_tokens": 7,
                "output_tokens": 3,
                "input_tokens_details": {"cached_tokens": 2},
            }

    usage = extract_usage(SimpleNamespace(usage=_Usage()))
    assert usage["prompt_tokens"] == 7
    assert usage["completion_tokens"] == 3
    assert usage["cached_tokens"] == 2
    assert usage["total_tokens"] is None


def test_extract_usage_never_fabricates_missing_values() -> None:
    for response in ({}, {"usage": None}, {"usage": {}}, SimpleNamespace()):
        assert extract_usage(response) == {
            "prompt_tokens": None,
            "completion_tokens": None,
            "cached_tokens": None,
            "reasoning_tokens": None,
            "total_tokens": None,
        }


# -- persistence -----------------------------------------------------------


def test_usage_update_persists_provider_counters_including_cached(tmp_path) -> None:
    db_path, job_id = _setup(tmp_path)
    rid = record_model_request(db_path, job_id, "m", {}, input_tokens=90)
    update_model_request_usage(
        db_path,
        rid,
        input_tokens=100,
        output_tokens=20,
        usage={"cached_tokens": 64, "reasoning_tokens": 5, "total_tokens": 120},
    )
    row = _row(db_path, rid)
    assert (row["prompt_tokens"], row["completion_tokens"]) == (100, 20)
    assert row["cached_tokens"] == 64
    assert row["reasoning_tokens"] == 5
    assert row["provider_total_tokens"] == 120
    assert row["status"] == "completed"
    assert row["input_estimated"] == 0 and row["output_estimated"] == 0


def test_missing_provider_usage_stays_null_and_keeps_estimates(tmp_path) -> None:
    db_path, job_id = _setup(tmp_path)
    rid = record_model_request(db_path, job_id, "m", {}, input_tokens=90)
    update_model_request_usage(
        db_path,
        rid,
        input_tokens=None,
        output_tokens=None,
        usage={"estimated_output_tokens": 11},
    )
    row = _row(db_path, rid)
    assert row["prompt_tokens"] is None
    assert row["completion_tokens"] is None
    assert row["cached_tokens"] is None
    assert row["provider_total_tokens"] is None
    # The payload-size estimate is kept, but still flagged as an estimate.
    assert row["input_tokens"] == 90 and row["input_estimated"] == 1
    assert row["output_tokens"] == 11 and row["output_estimated"] == 1


def test_cancelled_request_is_recorded_without_usage(tmp_path) -> None:
    db_path, job_id = _setup(tmp_path)
    rid = record_model_request(db_path, job_id, "m", {}, input_tokens=90)
    update_model_request_usage(
        db_path, rid, input_tokens=None, output_tokens=None, usage={"status": "cancelled"}
    )
    row = _row(db_path, rid)
    assert row["status"] == "cancelled"
    assert row["output_tokens"] is None
    assert row["prompt_tokens"] is None and row["completion_tokens"] is None
    assert row["input_estimated"] == 1


def test_session_summary_separates_measured_from_estimated(tmp_path) -> None:
    db_path, job_id = _setup(tmp_path)
    measured = record_model_request(db_path, job_id, "m", {}, input_tokens=90)
    update_model_request_usage(
        db_path,
        measured,
        input_tokens=100,
        output_tokens=20,
        usage={"cached_tokens": 60, "total_tokens": 120},
    )
    guessed = record_model_request(db_path, job_id, "m", {}, input_tokens=40)
    update_model_request_usage(
        db_path,
        guessed,
        input_tokens=None,
        output_tokens=None,
        usage={"estimated_output_tokens": 9},
    )
    cancelled = record_model_request(db_path, job_id, "m", {}, input_tokens=30)
    update_model_request_usage(
        db_path,
        cancelled,
        input_tokens=None,
        output_tokens=None,
        usage={"status": "cancelled"},
    )

    summary = job_token_usage(db_path, job_id)["token_usage"]
    assert summary["measured"] == {
        "requests": 1,
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "cached_tokens": 60,
        "reasoning_tokens": None,
        "total_tokens": 120,
    }
    # Only the two requests whose input is still a payload estimate.
    assert summary["estimated"] == {
        "requests": 2,
        "input_tokens": 70,
        "output_tokens": 9,
    }
    assert summary["cancelled_requests"] == 1


def test_serialize_job_exposes_token_usage() -> None:
    from agent_backend.app.routes import _serialize_job

    summary = {"measured": {"requests": 0}, "estimated": {"requests": 0}}
    job = {
        "id": "j1",
        "status": "completed",
        "prompt": "hi",
        "history": [],
        "output": None,
        "error": None,
        "pending_question": None,
        "session_context": {},
        "active_task": {},
        "task_history": [],
        "goal_contract": {},
        "created_at": "2024-01-01",
        "updated_at": "2024-01-01",
        "parent_status": "active",
        "outstanding_jobs": [],
        "mode": "agent",
        "thinking_level": None,
        "working_path": "/",
        "workspace_root": "/",
        "token_usage": summary,
    }
    assert _serialize_job(job)["token_usage"] == summary
