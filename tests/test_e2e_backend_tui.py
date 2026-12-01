"""End-to-end test: backend processes a job and TUI can retrieve the full session."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import agent_backend.app.agent.goals as goals_module
import agent_backend.app.agent.loop as loop_module
from agent_backend.app import create_app
from agent_backend.app.database import shutdown_database_queue


def _make_completion_stub(response_text: str):
    """Return a stub completion callable that emits one assistant text turn then stops."""
    call_count = {"n": 0}

    def _stub(**_kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {"choices": [{"message": {"content": response_text}}]}
        # Safety: subsequent calls return empty to prevent infinite loops.
        return {"choices": [{"message": {"content": ""}}]}

    return _stub


@pytest.fixture
def e2e_app(tmp_path, monkeypatch):
    """Full Flask app wired with a stub LLM that returns a deterministic response."""
    assistant_reply = "Hello! I can help you with that."

    monkeypatch.setattr(goals_module, "evaluate_goal", lambda **kwargs: {
        "criteria": [
            {**item, "status": "passed", "evidence": "stub"}
            for item in kwargs["contract"].get("criteria", [])
        ],
        "pending_work": [],
        "blockers": [],
        "complete": True,
    })
    monkeypatch.setattr(loop_module, "completion", _make_completion_stub(assistant_reply))

    db_path = tmp_path / "e2e.db"
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({
            "app": {"db_path": str(db_path), "worker_threads": 1},
            "llm": [{"id": "stub-model", "provider": "openai", "model": "gpt-4o-mini"}],
            "selected_model": "stub-model",
            "mcp": [],
            "extras": {},
        }),
        encoding="utf-8",
    )

    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir()
    source = Path(__file__).resolve().parents[1] / "prompts" / "prompts.md"
    (prompt_dir / "prompts.md").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setenv("NEXUS_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("AGENT_DB_PATH", str(db_path))
    monkeypatch.setenv("AGENT_WORKER_THREADS", "1")
    monkeypatch.setenv("NEXUS_DEFAULT_WORKSPACE_ROOT", str(tmp_path))

    app = create_app()
    app.config["TESTING"] = True

    with app.test_client() as client:
        yield app, client, assistant_reply

    app.extensions["agent_backend"]["worker_manager"].stop()
    shutdown_database_queue()


def _poll_until_terminal(client, job_id: str, timeout: float = 10.0) -> dict:
    """Poll GET /jobs/{job_id} until status is not queued/running."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/jobs/{job_id}")
        assert resp.status_code == 200
        payload = resp.get_json()
        if payload["status"] not in {"queued", "running"}:
            return payload
        time.sleep(0.05)
    raise TimeoutError(f"Job {job_id} did not reach a terminal state within {timeout}s")


# ---------------------------------------------------------------------------
# Backend health
# ---------------------------------------------------------------------------

def test_backend_health_ok(e2e_app):
    """Backend reports healthy on startup."""
    _app, client, _reply = e2e_app
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "ok"


# ---------------------------------------------------------------------------
# Full request → processing → response cycle
# ---------------------------------------------------------------------------

def test_simple_job_completes_with_assistant_response(e2e_app):
    """Backend accepts a prompt, processes it, stores the assistant reply in history."""
    _app, client, expected_reply = e2e_app

    # 1. Submit a simple prompt (what the TUI does via POST /jobs).
    created = client.post("/jobs", json={"prompt": "Say hello."})
    assert created.status_code == 202
    job_id = created.get_json()["job_id"]
    assert job_id

    # 2. Wait for the backend worker to finish processing.
    job = _poll_until_terminal(client, job_id)
    assert job["status"] == "completed", f"Unexpected status: {job['status']}, error: {job.get('error')}"

    # 3. Verify the full conversation history is stored.
    history = job["history"]
    assert history, "History must not be empty after completion"

    user_msgs = [m for m in history if m.get("role") == "user"]
    assert user_msgs, "History must contain the original user message"
    assert any("Say hello." in str(m.get("content", "")) for m in user_msgs)

    assistant_msgs = [m for m in history if m.get("role") == "assistant"]
    assert assistant_msgs, "History must contain at least one assistant message"
    combined = " ".join(str(m.get("content", "")) for m in assistant_msgs)
    assert expected_reply in combined, (
        f"Expected assistant reply not found in history.\n"
        f"Expected: {expected_reply!r}\n"
        f"Got: {combined!r}"
    )


# ---------------------------------------------------------------------------
# TUI perspective: list and retrieve the completed session
# ---------------------------------------------------------------------------

def test_tui_can_list_and_retrieve_full_session(e2e_app):
    """Simulate what the TUI does: list jobs then fetch the full session by ID."""
    _app, client, expected_reply = e2e_app

    # Submit and wait.
    job_id = client.post("/jobs", json={"prompt": "What is 2+2?"}).get_json()["job_id"]
    _poll_until_terminal(client, job_id)

    # TUI step 1: load persisted jobs (GET /jobs).
    jobs_resp = client.get("/jobs")
    assert jobs_resp.status_code == 200
    jobs = jobs_resp.get_json()["jobs"]
    assert any(j["id"] == job_id for j in jobs), "Job must appear in job listing"

    listed_job = next(j for j in jobs if j["id"] == job_id)
    assert listed_job["status"] == "completed"
    assert listed_job["prompt"] == "What is 2+2?"

    # TUI step 2: fetch the full session by ID (GET /jobs/{id}).
    session_resp = client.get(f"/jobs/{job_id}")
    assert session_resp.status_code == 200
    session = session_resp.get_json()

    # Verify the session contains the complete request and response.
    assert session["id"] == job_id
    assert session["prompt"] == "What is 2+2?"
    assert session["status"] == "completed"

    history = session["history"]
    assert history, "Full session history must be present"

    user_turn = next((m for m in history if m.get("role") == "user"), None)
    assert user_turn is not None, "User turn must be present in full session"

    assistant_turn = next((m for m in history if m.get("role") == "assistant"), None)
    assert assistant_turn is not None, "Assistant turn must be present in full session"
    assert expected_reply in str(assistant_turn.get("content", "")), (
        f"Expected reply {expected_reply!r} not found in assistant turn: {assistant_turn}"
    )


# ---------------------------------------------------------------------------
# Multiple jobs: TUI sees all sessions
# ---------------------------------------------------------------------------

def test_tui_sees_multiple_sessions(e2e_app):
    """Submit two jobs; TUI list endpoint returns both with correct prompts."""
    _app, client, _reply = e2e_app

    id1 = client.post("/jobs", json={"prompt": "First question."}).get_json()["job_id"]
    id2 = client.post("/jobs", json={"prompt": "Second question."}).get_json()["job_id"]

    _poll_until_terminal(client, id1)
    _poll_until_terminal(client, id2)

    jobs = client.get("/jobs").get_json()["jobs"]
    ids = {j["id"] for j in jobs}
    assert id1 in ids
    assert id2 in ids

    prompts = {j["id"]: j["prompt"] for j in jobs}
    assert prompts[id1] == "First question."
    assert prompts[id2] == "Second question."
