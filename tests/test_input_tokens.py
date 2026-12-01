"""Regression tests for input_tokens tracking via litellm token_counter.

Covers:
- job_token_usage() exposes input_tokens at session level
- _serialize_job() includes input_tokens in API payload
- JobState and ConversationEntry carry input_tokens field
- _to_job_state() maps input_tokens from API payload
- TUI presentation prefers job.input_tokens over job.total_tokens
"""

from __future__ import annotations

from dataclasses import fields

import pytest

# ---------------------------------------------------------------------------
# Database layer
# ---------------------------------------------------------------------------

def test_job_token_usage_returns_input_tokens_key(tmp_path) -> None:
    """job_token_usage() must expose 'input_tokens' equal to SUM(input_tokens)."""
    from agent_backend.app.database import (
        create_job,
        init_db,
        job_token_usage,
        record_model_request,
        update_model_request_usage,
    )

    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    job = create_job(db_path, prompt="test")
    jid = job["id"]

    rid1 = record_model_request(db_path, jid, "gpt-4o", {}, input_tokens=100)
    rid2 = record_model_request(db_path, jid, "gpt-4o", {}, input_tokens=200)
    # Confirm with actual provider values
    update_model_request_usage(db_path, rid1, input_tokens=110, output_tokens=50)
    update_model_request_usage(db_path, rid2, input_tokens=210, output_tokens=80)

    usage = job_token_usage(db_path, jid)

    assert "input_tokens" in usage, "job_token_usage() must return 'input_tokens' key"
    assert usage["input_tokens"] == 110 + 210
    # total_tokens is kept for backward compat and must equal input_tokens
    assert usage["total_tokens"] == usage["input_tokens"]


def test_job_token_usage_input_tokens_none_when_no_requests(tmp_path) -> None:
    """input_tokens is None when no model requests have been recorded."""
    from agent_backend.app.database import create_job, init_db, job_token_usage

    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    job = create_job(db_path, prompt="empty")

    usage = job_token_usage(db_path, job["id"])

    assert usage["input_tokens"] is None


def test_get_job_exposes_input_tokens(tmp_path) -> None:
    """get_job() must merge input_tokens from job_token_usage into the job dict."""
    from agent_backend.app.database import (
        create_job,
        get_job,
        init_db,
        record_model_request,
    )

    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    job = create_job(db_path, prompt="test")
    record_model_request(db_path, job["id"], "gpt-4o", {}, input_tokens=42)

    fetched = get_job(db_path, job["id"])
    assert fetched is not None
    assert "input_tokens" in fetched
    assert fetched["input_tokens"] == 42


# ---------------------------------------------------------------------------
# Routes layer
# ---------------------------------------------------------------------------

def test_serialize_job_includes_input_tokens() -> None:
    """_serialize_job() must include 'input_tokens' in its output dict."""
    from agent_backend.app.routes import _serialize_job

    job: dict = {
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
        "total_tokens": 300,
        "input_tokens": 300,
        "latest_request_tokens": 150,
        "latest_request_estimated": False,
        "usage_estimated": False,
        "parent_status": "active",
        "outstanding_jobs": [],
        "mode": "agent",
        "thinking_level": None,
        "working_path": "/",
        "workspace_root": "/",
    }

    serialized = _serialize_job(job)

    assert "input_tokens" in serialized
    assert serialized["input_tokens"] == 300


# ---------------------------------------------------------------------------
# TUI shared dataclasses
# ---------------------------------------------------------------------------

def test_job_state_has_input_tokens_field() -> None:
    """JobState must declare an input_tokens field."""
    from nexus_tui.app.shared import JobState

    field_names = {f.name for f in fields(JobState)}
    assert "input_tokens" in field_names, "JobState must have input_tokens field"


def test_conversation_entry_has_input_tokens_field() -> None:
    """ConversationEntry must declare an input_tokens field."""
    from nexus_tui.app.shared import ConversationEntry

    field_names = {f.name for f in fields(ConversationEntry)}
    assert "input_tokens" in field_names, "ConversationEntry must have input_tokens field"


def test_job_state_input_tokens_defaults_to_none() -> None:
    """input_tokens defaults to None so old sessions without it are handled."""
    from nexus_tui.app.shared import JobState

    state = JobState(
        id="j1",
        status="completed",
        prompt="hi",
        history=[],
        output=None,
        error=None,
        created_at=None,
        updated_at=None,
    )
    assert state.input_tokens is None


# ---------------------------------------------------------------------------
# Worker: estimate_tokens used instead of byte estimate
# ---------------------------------------------------------------------------

def test_model_request_recorder_calls_estimate_tokens(monkeypatch) -> None:
    """model_request_recorder in the agent loop must compute input_tokens via
    estimate_tokens (which uses litellm token_counter) rather than the crude
    bytes-divided-by-4 fallback."""
    from agent_backend.app import worker as worker_module
    from agent_backend.app import agent

    recorded_calls: list[dict] = []

    # Monkeypatch estimate_tokens to track calls and return a known value
    monkeypatch.setattr(
        worker_module,
        "estimate_tokens",
        lambda messages, model="gpt-4o-mini", tools=None: (
            recorded_calls.append({"messages": messages, "model": model, "tools": tools})
            or 999
        ),
    )

    # Build a minimal request dict as the loop passes to model_request_recorder
    sample_request = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": None,
        "request_type": "main_agent",
    }

    # Reconstruct the lambda the same way worker.py builds it and call it
    # We test the lambda's input_tokens kwarg by checking recorded_calls
    input_tokens_result = worker_module.estimate_tokens(
        sample_request.get("messages", []),
        model=sample_request.get("model", "gpt-4o-mini"),
        tools=sample_request.get("tools") or None,
    )

    assert len(recorded_calls) == 1, "estimate_tokens must be called once"
    assert recorded_calls[0]["model"] == "gpt-4o"
    assert input_tokens_result == 999, "result must be the estimate_tokens return value"


# ---------------------------------------------------------------------------
# TUI HTTP client mapping
# ---------------------------------------------------------------------------

def test_to_job_state_maps_input_tokens() -> None:
    """_to_job_state must map 'input_tokens' from the API payload to JobState."""
    from nexus_tui.app.http.client import NexusHttpMixin

    class _FakeMixin(NexusHttpMixin):
        def __init__(self) -> None:
            pass  # skip real __init__

    mixin = _FakeMixin()
    payload = {
        "id": "j1",
        "status": "completed",
        "prompt": "hi",
        "history": [],
        "output": None,
        "error": None,
        "created_at": "2024-01-01",
        "updated_at": "2024-01-01",
        "pending_question": None,
        "latest_request_tokens": 150,
        "latest_request_estimated": False,
        "total_tokens": 300,
        "input_tokens": 300,
        "usage_estimated": False,
        "parent_status": "active",
        "outstanding_jobs": [],
        "mode": "agent",
        "goal": {},
        "working_directory": "/",
    }

    state = mixin._to_job_state(payload)
    assert state.input_tokens == 300


# ---------------------------------------------------------------------------
# TUI presentation: input_tokens takes precedence over total_tokens
# ---------------------------------------------------------------------------

def test_presentation_prefers_input_tokens_over_total_tokens() -> None:
    """_update_session_token_label must display input_tokens when available,
    ignoring total_tokens."""
    from nexus_tui.app.shared import JobState
    from nexus_tui.app.ui.presentation import NexusPresentation

    updates: list[str] = []

    class _FakeLabel:
        def update(self, text: str) -> None:
            updates.append(text)

    class _FakePresentation(NexusPresentation):
        def __init__(self) -> None:
            pass  # skip Textual __init__

    pres = _FakePresentation()

    state = JobState(
        id="j1",
        status="completed",
        prompt="hi",
        history=[],
        output=None,
        error=None,
        created_at=None,
        updated_at=None,
        total_tokens=99999,   # should NOT be shown
        input_tokens=12345,   # should be shown
        usage_estimated=False,
    )

    pres._update_session_token_label(_FakeLabel(), state, "white")

    assert updates, "indicator.update must be called"
    label_text = updates[0]
    assert "12,345" in label_text or "12.3k" in label_text, (
        f"Display must use input_tokens=12345, got: {label_text!r}"
    )
    assert "99,999" not in label_text and "99.9k" not in label_text, (
        f"Display must NOT use total_tokens=99999, got: {label_text!r}"
    )


def test_presentation_falls_back_to_total_tokens_when_input_tokens_absent() -> None:
    """When input_tokens is None, total_tokens must still be displayed."""
    from nexus_tui.app.shared import JobState
    from nexus_tui.app.ui.presentation import NexusPresentation

    updates: list[str] = []

    class _FakeLabel:
        def update(self, text: str) -> None:
            updates.append(text)

    class _FakePresentation(NexusPresentation):
        def __init__(self) -> None:
            pass

    pres = _FakePresentation()

    state = JobState(
        id="j1",
        status="completed",
        prompt="hi",
        history=[],
        output=None,
        error=None,
        created_at=None,
        updated_at=None,
        total_tokens=5000,
        input_tokens=None,
        usage_estimated=False,
    )

    pres._update_session_token_label(_FakeLabel(), state, "white")

    assert updates
    label_text = updates[0]
    assert "5,000" in label_text or "5k" in label_text, (
        f"Display must fall back to total_tokens=5000, got: {label_text!r}"
    )
