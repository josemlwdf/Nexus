"""Module documentation."""

import json
from pathlib import Path

import pytest

import agent_backend.app.agent.goals as goals_module
import agent_backend.app.agent.loop as loop_module
from agent_backend.app import create_app
from agent_backend.app.agent.mcp_client import MCPClientManager
from agent_backend.app.database import shutdown_database_queue

def _install_test_prompts(config_path: Path) -> None:
    """Install test prompts function."""
    directory = config_path.parent / "prompts"
    directory.mkdir(exist_ok=True)
    source = Path(__file__).resolve().parents[1] / "prompts" / "prompts.md"
    (directory / "prompts.md").write_text(
        source.read_text(encoding="utf-8"), encoding="utf-8"
    )

def test_health_endpoint_reports_status_and_configured_workers(app_client) -> None:
    """Test health endpoint reports status and configured workers function."""
    app, client = app_client

    response = client.get("/health")
    assert response.status_code == 200

    payload = response.get_json()
    assert payload["status"] == "ok"
    assert payload["workers"] == 1
    assert payload["mcp_servers"] == []
    assert payload["mcp_tools"] == []

def test_job_mode_defaults_validates_and_updates(app_client) -> None:
    """Test job mode defaults validates and updates function."""
    app, client = app_client
    del app
    created = client.post("/jobs", json={"prompt": "mode check"})
    assert created.status_code == 202
    created_payload = created.get_json()
    assert created_payload["mode"] == "agent"
    job_id = created_payload["job_id"]
    assert client.post("/jobs", json=[{"prompt": "bad"}]).status_code == 400
    assert client.get(f"/jobs/{job_id}").get_json()["mode"] == "agent"
    assert (
        client.post(f"/jobs/{job_id}/mode", json={"mode": "invalid"}).status_code == 400
    )
    assert client.post(f"/jobs/{job_id}/mode", json={"mode": []}).status_code == 400
    changed = client.post(f"/jobs/{job_id}/mode", json={"mode": "plan"})
    assert changed.status_code == 200
    assert changed.get_json()["mode"] == "plan"
    assert client.get(f"/jobs/{job_id}").get_json()["mode"] == "plan"
    listed = client.get("/jobs").get_json()["jobs"]
    assert next(item for item in listed if item["id"] == job_id)["mode"] == "plan"
    explicitly_plan = client.post(
        "/jobs", json={"prompt": "mode is optional", "mode": "plan"}
    )
    assert explicitly_plan.status_code == 202
    assert explicitly_plan.get_json()["mode"] == "plan"
    rejected_retired = client.post(
        "/jobs", json={"prompt": "retired mode", "mode": "multiagent"}
    )
    assert rejected_retired.status_code == 400

def test_cancel_question_endpoint_state_checks_and_queues(app_client, wait_for_status) -> None:
    """Test cancel question endpoint state checks and queues function."""
    app, client = app_client
    created = client.post("/jobs", json={"prompt": "pick"}).get_json()
    job_id = created["job_id"]
    # Wait for the job to reach a terminal state before forcing it to awaiting_input,
    # so the worker doesn't overwrite our update_job call with a later status update.
    wait_for_status(client, job_id, {"completed", "failed"}, timeout_seconds=5.0)
    db_path = app.extensions["agent_backend"]["db_path"]
    from agent_backend.app.database import update_job

    update_job(
        db_path,
        job_id,
        status="awaiting_input",
        history=[
            {"role": "user", "content": "pick"},
            {"role": "assistant", "tool_calls": [{"id": "q"}]},
        ],
        pending_question={"question": "Pick?", "options": ["A"]},
        pending_tool_call_id="q",
    )
    response = client.post(f"/jobs/{job_id}/cancel-question")
    assert response.status_code == 200
    assert response.get_json()["status"] == "queued"
    assert response.get_json()["history"][0] == {"role": "user", "content": "pick"}
    assert not any("tool_calls" in item for item in response.get_json()["history"])
    assert response.get_json()["pending_question"] is None
    assert (
        "cancelled the pending question without answering"
        in response.get_json()["history"][-1]["content"]
    )
    assert client.post("/jobs/missing/cancel-question").status_code == 404
    assert client.post(f"/jobs/{job_id}/cancel-question").status_code == 409

def test_cancel_evaluator_question_queues_without_inventing_answer(app_client, wait_for_status) -> None:
    """Test cancel evaluator question queues without inventing answer function."""
    app, client = app_client
    created = client.post("/jobs", json={"prompt": "pick"}).get_json()
    job_id = created["job_id"]
    wait_for_status(client, job_id, {"completed", "failed"}, timeout_seconds=5.0)
    db_path = app.extensions["agent_backend"]["db_path"]
    from agent_backend.app.database import update_job

    update_job(
        db_path,
        job_id,
        status="awaiting_input",
        history=[
            {"role": "user", "content": "pick"},
            {"role": "assistant", "content": "Which?"},
        ],
        pending_question={"question": "Which?", "options": []},
    )
    response = client.post(f"/jobs/{job_id}/cancel-question")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "queued"
    assert payload["pending_question"] is None
    assert payload["history"][-1] == {
        "role": "system",
        "content": "The user cancelled the pending question without answering it. Continue without inferring or inventing an answer.",
    }

def test_mcp_endpoint_reports_servers_and_tools(app_client) -> None:
    """Test mcp endpoint reports configured servers and tools function."""
    _, client = app_client

    response = client.get("/mcp")
    assert response.status_code == 200

    payload = response.get_json()
    assert payload == {
        "servers": [],
        "tools": [],
        "native_tools": [
            "ask_question",
            "generate_plan",
            "git_manage",
            "search_repository",
            "subagent_manage",
            "update_task_context",
        ],
    }

def test_mcp_native_tools_follow_registry_entries(app_client, monkeypatch) -> None:
    """Test mcp native tools follow registry entries function."""
    from agent_backend.app.agent.native_tool_registry import NATIVE_TOOL_REGISTRY

    _, client = app_client
    added: dict = {"description": "Temporary native tool", "schema": {"type": "object"}}
    monkeypatch.setitem(NATIVE_TOOL_REGISTRY, "temporary_native_tool", added)
    assert "temporary_native_tool" in client.get("/mcp").get_json()["native_tools"]
    del NATIVE_TOOL_REGISTRY["temporary_native_tool"]
    assert "temporary_native_tool" not in client.get("/mcp").get_json()["native_tools"]

def test_mcp_endpoint_reports_non_empty_tools_when_server_has_tools(
    tmp_path, monkeypatch
) -> None:
    """Test mcp endpoint tools list is non-empty when discovery finds tools."""
    db_path = tmp_path / "test-mcp-tools-len.db"
    config_path = tmp_path / "config-mcp-tools-len.json"
    config_path.write_text(
        json.dumps(
            {
                "app": {"db_path": str(db_path), "worker_threads": 1},
                "llm": [{"provider": "openai", "model": "gpt-4o-mini"}],
                "mcp": [
                    {
                        "name": "fake-tools-server",
                        "command": "python",
                        "args": ["-m", "fake_mcp_server"],
                    }
                ],
                "extras": {},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("NEXUS_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("AGENT_DB_PATH", str(db_path))
    monkeypatch.setenv("AGENT_WORKER_THREADS", "1")

    def _fake_discover(self, *, command, args, timeout_seconds) -> tuple:
        """Fake discover function."""
        del self, command, args, timeout_seconds
        return ["discovered_tool"], "live"

    monkeypatch.setattr(MCPClientManager, "_discover_tools_for_server", _fake_discover)

    _install_test_prompts(config_path)
    app = create_app()
    app.config["TESTING"] = True

    try:
        with app.test_client() as client:
            response = client.get("/mcp")
            assert response.status_code == 200
            payload = response.get_json()
            assert len(payload["tools"]) > 0
    finally:
        app.extensions["agent_backend"]["worker_manager"].stop()
        shutdown_database_queue()

def test_mcp_endpoint_reports_discovery_for_configured_server(
    tmp_path, monkeypatch
) -> None:
    """Test mcp endpoint includes discovery status for configured servers."""
    db_path = tmp_path / "test-mcp.db"
    config_path = tmp_path / "config-mcp.json"
    config_path.write_text(
        json.dumps(
            {
                "app": {"db_path": str(db_path), "worker_threads": 1},
                "llm": [{"provider": "openai", "model": "gpt-4o-mini"}],
                "mcp": [
                    {
                        "name": "fake-server",
                        "command": "python",
                        "args": ["-m", "fake_mcp_server"],
                    }
                ],
                "extras": {},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("NEXUS_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("AGENT_DB_PATH", str(db_path))
    monkeypatch.setenv("AGENT_WORKER_THREADS", "1")

    def _fake_discover(self, *, command, args, timeout_seconds) -> tuple:
        """Fake discover function."""
        del self, command, args, timeout_seconds
        return ["discovered_tool"], "live"

    monkeypatch.setattr(MCPClientManager, "_discover_tools_for_server", _fake_discover)

    _install_test_prompts(config_path)
    app = create_app()
    app.config["TESTING"] = True

    try:
        with app.test_client() as client:
            response = client.get("/mcp")
            assert response.status_code == 200
            payload = response.get_json()
            assert payload == {
                "servers": [
                    {
                        "name": "fake-server",
                        "command": "python",
                        "args": ["-m", "fake_mcp_server"],
                        "tools": ["discovered_tool"],
                        "discovery": "live",
                    }
                ],
                "tools": ["discovered_tool"],
                "native_tools": [
                    "ask_question",
                    "generate_plan",
                    "git_manage",
                    "search_repository",
                    "subagent_manage",
                    "update_task_context",
                ],
            }
    finally:
        app.extensions["agent_backend"]["worker_manager"].stop()
        shutdown_database_queue()

def test_mcp_endpoint_reports_fallback_discovery_for_configured_server(
    tmp_path, monkeypatch
) -> None:
    """Test mcp endpoint includes fallback status when discovery fails."""
    db_path = tmp_path / "test-mcp-fallback.db"
    config_path = tmp_path / "config-mcp-fallback.json"
    config_path.write_text(
        json.dumps(
            {
                "app": {"db_path": str(db_path), "worker_threads": 1},
                "llm": [{"provider": "openai", "model": "gpt-4o-mini"}],
                "mcp": [
                    {
                        "name": "fake-fallback-server",
                        "command": "python",
                        "args": ["-m", "fake_mcp_server"],
                    }
                ],
                "extras": {},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("NEXUS_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("AGENT_DB_PATH", str(db_path))
    monkeypatch.setenv("AGENT_WORKER_THREADS", "1")

    def _fake_discover(self, *, command, args, timeout_seconds) -> tuple:
        """Fake discover function."""
        del self, command, args, timeout_seconds
        return [], "fallback"

    monkeypatch.setattr(MCPClientManager, "_discover_tools_for_server", _fake_discover)

    _install_test_prompts(config_path)
    app = create_app()
    app.config["TESTING"] = True

    try:
        with app.test_client() as client:
            response = client.get("/mcp")
            assert response.status_code == 200
            payload = response.get_json()
            assert payload == {
                "servers": [
                    {
                        "name": "fake-fallback-server",
                        "command": "python",
                        "args": ["-m", "fake_mcp_server"],
                        "tools": [],
                        "discovery": "fallback",
                    }
                ],
                "tools": [],
                "native_tools": [
                    "ask_question",
                    "generate_plan",
                    "git_manage",
                    "search_repository",
                    "subagent_manage",
                    "update_task_context",
                ],
            }
    finally:
        app.extensions["agent_backend"]["worker_manager"].stop()
        shutdown_database_queue()

def test_job_flow_propagates_discovered_mcp_tools_to_litellm_request(
    tmp_path, monkeypatch, wait_for_status
) -> None:
    """It should send native nexus tool schemas to the LiteLLM request via the worker."""
    db_path = tmp_path / "test-job-mcp-tools.db"
    config_path = tmp_path / "config-job-mcp-tools.json"
    config_path.write_text(
        json.dumps(
            {
                "app": {"db_path": str(db_path), "worker_threads": 1},
                "llm": [{"provider": "openai", "model": "gpt-4o-mini"}],
                "extras": {},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("NEXUS_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("AGENT_DB_PATH", str(db_path))
    monkeypatch.setenv("AGENT_WORKER_THREADS", "1")

    observed_loop_kwargs: dict = {}

    def _fake_run_agent_loop(**kwargs):
        """Capture the kwargs passed to run_agent_loop and return immediately."""
        observed_loop_kwargs.update(kwargs)
        return {
            "status": "completed",
            "history": kwargs.get("history", []) + [{"role": "assistant", "content": "ok from fake completion"}],
            "output": "ok from fake completion",
            "error": None,
        }

    monkeypatch.setattr(loop_module, "run_agent_loop", _fake_run_agent_loop)
    monkeypatch.setattr(
        goals_module,
        "evaluate_goal",
        lambda **kwargs: {
            "criteria": [
                {**item, "status": "passed", "evidence": "stubbed evaluator evidence"}
                for item in kwargs["contract"].get("criteria", [])
            ],
            "pending_work": [],
            "blockers": [],
            "complete": True,
        },
    )

    _install_test_prompts(config_path)
    app = create_app()
    app.config["TESTING"] = True

    try:
        with app.test_client() as client:
            create_response = client.post("/jobs", json={"prompt": "hello backend", "working_directory": str(tmp_path)})
            assert create_response.status_code == 202
            job_id = create_response.get_json()["job_id"]

            final_job = wait_for_status(client, job_id, {"completed", "failed"})
            assert final_job["status"] == "completed"

            mcp_tool_schemas = observed_loop_kwargs.get("mcp_tool_schemas") or []
            schema_names = {s["name"] for s in mcp_tool_schemas if isinstance(s, dict)}
            assert "get_capabilities" in schema_names, f"get_capabilities not in {schema_names}"
            servers = {s.get("server") for s in mcp_tool_schemas if isinstance(s, dict)}
            assert "nexus-native" in servers
    finally:
        app.extensions["agent_backend"]["worker_manager"].stop()
        shutdown_database_queue()

def test_job_create_get_and_complete_flow(
    app_client, wait_for_status, monkeypatch
) -> None:
    """Test job create get and complete flow function."""
    _, client = app_client
    monkeypatch.setattr(
        loop_module,
        "completion",
        lambda **_kwargs: {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "answer from configured model",
                    }
                }
            ]
        },
    )

    create_response = client.post("/jobs", json={"prompt": "hello backend"})
    assert create_response.status_code == 202

    job_id = create_response.get_json()["job_id"]
    final_job = wait_for_status(client, job_id, {"completed", "failed"})

    assert final_job["id"] == job_id
    assert final_job["status"] == "completed"
    assert final_job["output"] == "answer from configured model"
    assert final_job["history"][0]["role"] == "user"
    assistant_message = final_job["history"][-1]
    assert assistant_message["model"] == "gpt-4o-mini"
    assert assistant_message["provider"] == "openai"

    fetched = client.get(f"/jobs/{job_id}").get_json()
    listed = client.get("/jobs").get_json()["jobs"][0]
    assert fetched["history"][-1] == assistant_message
    assert listed["history"][-1] == assistant_message

def test_task_context_patch_is_persisted_and_exposed_by_job_api(
    app_client, wait_for_status, monkeypatch
) -> None:
    """Test task context patch is persisted and exposed by job api function."""
    _, client = app_client
    requests: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        requests.append(kwargs)
        if len(requests) == 1:
            # update_task_context unlocks only after a task tool has returned.
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call-work",
                                    "type": "function",
                                    "function": {
                                        "name": "git_manage",
                                        "arguments": '{"action":"status"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        if len(requests) == 2:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call-memory",
                                    "type": "function",
                                    "function": {
                                        "name": "update_task_context",
                                        "arguments": '{"content":{"decisions":["Use SQLite"]}}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "The decision is SQLite."}}]}

    monkeypatch.setattr(loop_module, "completion", fake_completion)
    created = client.post("/jobs", json={"prompt": "Choose task-note storage"})
    job_id = created.get_json()["job_id"]

    final_job = wait_for_status(client, job_id, {"completed", "failed"})
    assert final_job["status"] == "completed"
    assert final_job["active_task"]["task_context"]["decisions"] == ["Use SQLite"]
    assert "task_context" not in final_job
    assert any(
        "Structured task context" in str(item.get("content", ""))
        for item in requests[2]["messages"]
    )

    fetched = client.get(f"/jobs/{job_id}").get_json()
    listed = client.get("/jobs").get_json()["jobs"][0]
    assert fetched["active_task"] == final_job["active_task"]
    assert "task_context" not in fetched
    assert "task_context" not in listed
    assert isinstance(fetched["session_context"], dict)
    assert "workspace" not in fetched["active_task"]["task_context"]
    assert fetched["session_context"]["workspace"] == fetched["working_directory"]
    assert isinstance(fetched["task_history"], list)
    assert "scratchpad" not in fetched
    assert listed["active_task"] == final_job["active_task"]

def test_respond_to_running_job_queues_and_processes_steering(
    app_client, wait_for_status, monkeypatch
) -> None:
    """It should queue running-job input and include it in the next LLM request."""
    from copy import deepcopy
    from threading import Event

    import agent_backend.app.agent.task_intake as task_intake
    from agent_backend.app.agent.task_intake import TaskSpec

    app, client = app_client
    completion_started = Event()
    release_completion = Event()
    observed_messages: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        observed_messages.append(deepcopy(kwargs["messages"]))
        if len(observed_messages) == 1:
            completion_started.set()
            if not release_completion.wait(timeout=5):
                raise TimeoutError("test did not release the first completion")
        return {
            "choices": [{"message": {"content": f"answer-{len(observed_messages)}"}}]
        }

    monkeypatch.setattr(loop_module, "completion", fake_completion)
    monkeypatch.setattr(
        task_intake,
        "compile_intake",
        lambda *, message, **_kwargs: TaskSpec(intent="modify_task", goal=message),
    )
    create_response = client.post("/jobs", json={"prompt": "first turn"})
    assert create_response.status_code == 202
    job_id = create_response.get_json()["job_id"]

    try:
        assert completion_started.wait(timeout=3)
        steering_response = client.post(
            f"/jobs/{job_id}/respond", json={"response": "steer this turn"}
        )
        assert steering_response.status_code == 200
        assert steering_response.get_json()["status"] == "running"
        assert steering_response.get_json()["steering_queued"] is True
        assert steering_response.get_json()["active_task"]["objective"] == "first turn"
        from agent_backend.app.database import get_job, update_task_context

        stale = get_job(app.extensions["agent_backend"]["db_path"], job_id)[
            "task_context"
        ]
        stale["goal"] = "stale goal"
        stale["acceptance_criteria"] = ["stale criterion"]
        update_task_context(
            app.extensions["agent_backend"]["db_path"], job_id, stale, 9
        )
    finally:
        release_completion.set()

    final_job = wait_for_status(client, job_id, {"completed", "failed"})

    assert final_job["status"] == "completed"
    # A mid-run steering turn adds work to the live episode; the compiled
    # specification records the steering goal while history keeps the origin.
    assert final_job["active_task"]["objective"] == "steer this turn"
    assert len(observed_messages) == 2
    # The raw steering text is replaced in the model request by a synthetic user
    # turn carrying the compiled goal; the durable history (asserted below) keeps it.
    assert not any(
        m.get("role") == "user" and m.get("content") == "steer this turn"
        for m in observed_messages[1]
    )
    assert any(
        m.get("role") == "user"
        and str(m.get("content")).startswith("Current task goal: steer this turn")
        for m in observed_messages[1]
    )
    # The goal is delivered once (in the synthetic user turn) and not repeated
    # inside the structured task context.
    assert not any(
        isinstance(message.get("content"), str)
        and "Structured task context" in message["content"]
        and '"goal": "steer this turn"' in message["content"]
        for message in observed_messages[1]
    )
    assert [
        message["content"]
        for message in final_job["history"]
        if message["role"] == "user"
    ] == [
        "first turn",
        "steer this turn",
    ]


def test_hitl_resume_flow_uses_explicit_ask_question(app_client, wait_for_status, monkeypatch) -> None:
    """An explicit ask_question call pauses and resumes with the user's reply."""
    _, client = app_client
    responses = iter([
        {"choices": [{"message": {"tool_calls": [{
            "id": "question-1", "type": "function",
            "function": {
                "name": "ask_question",
                "arguments": '{"question":"What detail should I use?","options":[]}',
            },
        }]}}]},
        {"choices": [{"message": {"content": "Received your answer: the detail is 42"}}]},
    ])
    monkeypatch.setattr(loop_module, "completion", lambda **_kwargs: next(responses))

    create_response = client.post(
        "/jobs", json={"prompt": "Ask me for the missing detail"}
    )
    assert create_response.status_code == 202
    job_id = create_response.get_json()["job_id"]

    paused_job = wait_for_status(client, job_id, {"awaiting_input", "failed"})
    assert paused_job["status"] == "awaiting_input"
    assert paused_job["pending_question"]["question"] == "What detail should I use?"

    respond_response = client.post(
        f"/jobs/{job_id}/respond", json={"response": "the detail is 42"}
    )
    assert respond_response.status_code == 200
    assert respond_response.get_json()["status"] == "queued"

    resumed_job = wait_for_status(client, job_id, {"completed", "failed"})
    assert resumed_job["status"] == "completed"
    assert resumed_job["goal"]["status"] == "completed"
    assert "the detail is 42" in resumed_job["output"]

def test_response_ingress_switches_task_before_queueing(
    app_client, monkeypatch
) -> None:
    """A compiled new task at ingress switches the episode before queueing."""
    from agent_backend.app.agent.task_intake import TaskSpec

    app, client = app_client
    monkeypatch.setattr(
        app.extensions["agent_backend"]["worker_manager"],
        "enqueue",
        lambda *_args: None,
    )
    import agent_backend.app.agent.task_intake as task_intake

    def compile_second(*, message, **_kwargs) -> TaskSpec:
        return TaskSpec(
            intent="new_task" if "second" in message else "modify_task",
            goal=message,
            criteria=[
                {
                    "id": "ac_1",
                    "description": message,
                    "status": "pending",
                    "evidence": None,
                }
            ],
        )

    monkeypatch.setattr(task_intake, "compile_intake", compile_second)
    created = client.post("/jobs", json={"prompt": "first objective"})
    job_id = created.get_json()["job_id"]
    from agent_backend.app.database import update_job

    update_job(app.extensions["agent_backend"]["db_path"], job_id, status="completed")
    initial = client.get(f"/jobs/{job_id}").get_json()
    initial["active_task"]["task_context"]["decisions"] = ["old decision"]
    app_context = client.patch(
        f"/jobs/{job_id}/context/task",
        json={"context": initial["active_task"]["task_context"]},
    )
    assert app_context.status_code == 200
    response = client.post(
        f"/jobs/{job_id}/respond", json={"response": "second objective"}
    )
    assert response.status_code == 200
    active = response.get_json()["active_task"]
    assert active["objective"] == "second objective"
    assert active["task_context"]["goal"] == "second objective"
    assert active["task_context"]["decisions"] == []
    assert active["task_context"]["files_changed"] == []


def test_each_response_applies_compiled_specification_and_preserves_fields(
    app_client, monkeypatch
) -> None:
    """Each compiled response updates the specification but keeps other fields."""
    app, client = app_client
    monkeypatch.setattr(
        app.extensions["agent_backend"]["worker_manager"],
        "enqueue",
        lambda *_args: None,
    )
    import agent_backend.app.agent.task_intake as task_intake
    from agent_backend.app.agent.task_intake import criteria_from_prompt

    def compile_message(*, message, **_kwargs) -> task_intake.TaskSpec:
        return task_intake.TaskSpec(
            intent="modify_task",
            goal=message,
            criteria=[
                {
                    "id": f"ac_{index}",
                    "description": description,
                    "status": "pending",
                    "evidence": None,
                }
                for index, description in enumerate(
                    criteria_from_prompt(message), 1
                )
            ],
            decisions=["keep decision"],
        )

    monkeypatch.setattr(task_intake, "compile_intake", compile_message)
    created = client.post("/jobs", json={"prompt": "initial objective"})
    job_id = created.get_json()["job_id"]
    from agent_backend.app.database import update_job

    update_job(app.extensions["agent_backend"]["db_path"], job_id, status="completed")

    before = client.get(f"/jobs/{job_id}").get_json()
    context = dict(before["active_task"]["task_context"])
    context.update(
        {
            "goal": "old goal",
            "acceptance_criteria": ["old criterion"],
            "decisions": ["keep decision"],
            "project_facts": ["keep fact"],
        }
    )
    assert (
        client.patch(
            f"/jobs/{job_id}/context/task", json={"context": context}
        ).status_code
        == 200
    )
    session_response = client.patch(
        f"/jobs/{job_id}/context/session",
        json={"context": {"project_facts": ["session fact"]}},
    )
    assert session_response.status_code == 200

    prompt = "please implement this follow-up"
    response = client.post(f"/jobs/{job_id}/respond", json={"response": prompt})
    assert response.status_code == 200
    refreshed = response.get_json()["active_task"]["task_context"]
    assert refreshed["goal"] == prompt
    # Steering adds work in the live episode; the new criterion leads and the
    # still-pending original one is preserved.
    assert refreshed["acceptance_criteria"][0] == prompt
    assert "old criterion" not in refreshed["acceptance_criteria"]
    assert all(item in refreshed["acceptance_criteria"] for item in criteria_from_prompt(prompt))
    assert "initial objective" in refreshed["acceptance_criteria"]
    assert refreshed["decisions"] == ["keep decision"]
    from agent_backend.app.database import get_job

    stored = get_job(app.extensions["agent_backend"]["db_path"], job_id)
    assert stored["task_context"]["project_facts"] == ["keep fact"]
    assert refreshed.get("project_facts", []) == []
    assert client.get(f"/jobs/{job_id}").get_json()["session_context"] == {
        "project_facts": ["session fact"]
    }


def test_response_ingress_compiler_failure_keeps_response_and_episode(
    app_client, monkeypatch
) -> None:
    """A compiler failure still queues the response and keeps the episode."""
    from agent_backend.app.agent import task_intake

    app, client = app_client
    monkeypatch.setattr(
        app.extensions["agent_backend"]["worker_manager"],
        "enqueue",
        lambda *_args: None,
    )

    def unavailable(**_kwargs) -> None:
        """Unavailable compiler."""
        raise task_intake.IntakeError("compiler unavailable")

    monkeypatch.setattr(task_intake, "compile_intake", unavailable)
    created = client.post("/jobs", json={"prompt": "keep this task"})
    job_id = created.get_json()["job_id"]
    from agent_backend.app.database import update_job

    update_job(app.extensions["agent_backend"]["db_path"], job_id, status="completed")
    original = client.get(f"/jobs/{job_id}").get_json()
    response = client.post(
        f"/jobs/{job_id}/respond", json={"response": "continue with details"}
    )

    assert response.status_code == 200
    resumed = response.get_json()
    assert resumed["history"][-1] == {
        "role": "user",
        "content": "continue with details",
    }
    assert resumed["status"] == "queued"

def test_llm_models_endpoint_returns_configured_entries(
    app_client, monkeypatch
) -> None:
    """It should return configured choices and selected ID."""
    app, client = app_client
    worker_manager = app.extensions["agent_backend"]["worker_manager"]
    worker_manager._responsive.add("test-alt")
    monkeypatch.setattr(worker_manager, "ensure_model_probe_started", lambda: None)
    response = client.get("/llm/models")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload == {
        "models": [
            {
                "id": "test-model",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "label": "openai / gpt-4o-mini",
                "available": False,
            },
            {
                "id": "test-alt",
                "provider": "anthropic",
                "model": "claude-test",
                "label": "anthropic / claude-test",
                "available": True,
            },
        ],
        "selected_model": "test-model",
    }

def test_llm_model_endpoint_updates_selection_without_mutating_entry(
    app_client,
) -> None:
    """It should persist selected ID without editing provider/model values."""
    app, client = app_client

    response = client.post("/llm/model", json={"id": "test-alt"})
    assert response.status_code == 200
    assert response.get_json() == {"selected_model": "test-alt"}

    backend_ext = app.extensions["agent_backend"]
    assert backend_ext["worker_manager"].llm_model == "claude-test"

    config_path = backend_ext["config_path"]
    updated = json.loads(Path(config_path).read_text(encoding="utf-8"))
    assert updated["llm"][0]["model"] == "gpt-4o-mini"
    assert updated["llm"][1]["model"] == "claude-test"
    assert updated["selected_model"] == "test-alt"

def test_llm_model_endpoint_accepts_utf8_bom(app_client) -> None:
    """It should accept a UTF-8 BOM before a valid JSON model selection."""
    _, client = app_client

    response = client.post(
        "/llm/model",
        data=b'\xef\xbb\xbf{"id":"test-alt"}',
        content_type="application/json",
    )

    assert response.status_code == 200
    assert response.get_json() == {"selected_model": "test-alt"}

def test_llm_model_endpoint_reports_malformed_json(app_client) -> None:
    """It should distinguish malformed JSON from a missing model ID."""
    _, client = app_client

    response = client.post(
        "/llm/model",
        data=b'{"id":',
        content_type="application/json",
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "Request body must contain valid JSON."}

def test_llm_model_endpoint_rejects_non_object_json(app_client) -> None:
    """It should reject valid JSON values that cannot contain a model ID."""
    _, client = app_client

    response = client.post("/llm/model", json=["test-alt"])

    assert response.status_code == 400
    assert response.get_json() == {"error": "Request body must be a JSON object."}

def test_failed_responses_are_logged_without_request_body(app_client, caplog) -> None:
    """It should log failed requests without recording submitted request data."""
    _, client = app_client
    secret_body: str = '{"id":"secret-model"}'

    invalid_response = client.post(
        "/llm/model",
        data=secret_body,
        content_type="application/json",
    )
    missing_response = client.get("/route-that-does-not-exist")

    assert invalid_response.status_code == 400
    assert missing_response.status_code == 404
    messages: list = [
        record.getMessage()
        for record in caplog.records
        if record.name == "nexus.backend"
    ]
    assert any("POST /llm/model returned 400" in message for message in messages)
    assert any(
        "GET /route-that-does-not-exist returned 404" in message for message in messages
    )
    assert all(secret_body not in message for message in messages)

def test_unhandled_request_exceptions_are_logged(app_client, caplog) -> None:
    """It should log the exception type and failed response, not request data."""
    app, client = app_client
    app.config["PROPAGATE_EXCEPTIONS"] = False

    def raise_error() -> None:
        """Raise error function."""
        raise RuntimeError("private request detail")

    app.add_url_rule("/test-unhandled-error", view_func=raise_error)
    response = client.get("/test-unhandled-error")

    assert response.status_code == 500
    messages: list = [
        record.getMessage()
        for record in caplog.records
        if record.name == "nexus.backend"
    ]
    assert any(
        "Unhandled request exception for GET /test-unhandled-error (RuntimeError)"
        in message
        for message in messages
    )
    assert any(
        "GET /test-unhandled-error returned 500" in message for message in messages
    )
    assert all("private request detail" not in message for message in messages)

def test_respond_endpoint_allows_continuing_completed_job(
    app_client, wait_for_status
) -> None:
    """It should keep the same job id when continuing a completed conversation."""
    _, client = app_client

    create_response = client.post("/jobs", json={"prompt": "first turn"})
    assert create_response.status_code == 202
    job_id = create_response.get_json()["job_id"]

    final_job = wait_for_status(client, job_id, {"completed", "failed"})
    assert final_job["status"] == "completed"

    respond_response = client.post(
        f"/jobs/{job_id}/respond", json={"response": "second turn"}
    )
    assert respond_response.status_code == 200
    assert respond_response.get_json()["id"] == job_id
    assert respond_response.get_json()["status"] == "queued"

    resumed_job = wait_for_status(client, job_id, {"completed", "failed"})
    assert resumed_job["status"] == "completed"
    user_turns: list = [
        item["content"] for item in resumed_job["history"] if item["role"] == "user"
    ]
    assert user_turns == ["first turn", "second turn"]

def test_endpoint_validation_and_not_found(app_client) -> None:
    """Test endpoint validation and not found function."""
    _, client = app_client

    assert client.post("/jobs", json={}).status_code == 400
    assert client.get("/jobs/missing-id").status_code == 404
    assert (
        client.post("/jobs/missing-id/respond", json={"response": "x"}).status_code
        == 404
    )

def test_create_job_accepts_thinking_levels(
    app_client,
) -> None:
    """Test create job accepts thinking levels function."""
    app, client = app_client
    from agent_backend.app.database import get_job

    manager = app.extensions["agent_backend"]["worker_manager"]
    enqueued: list = []
    manager.enqueue = enqueued.append
    for level in ("none", "low", "medium", "high", None):
        body: dict = {"prompt": "test"}
        if level is not None:
            body["thinking_level"] = level
        response = client.post("/jobs", json=body)
        assert response.status_code == 202
        job_id = response.get_json()["job_id"]
        fetched = client.get(f"/jobs/{job_id}").get_json()
        assert fetched["thinking_level"] == level
        assert (
            get_job(app.extensions["agent_backend"]["db_path"], job_id)[
                "thinking_level"
            ]
            == level
        )
    assert len(enqueued) == 5

def test_create_job_persists_api_default_and_requested_workspace_root(
    app_client, tmp_path
) -> None:
    """Test create job persists api default and requested workspace root function."""
    import os
    app, client = app_client
    manager = app.extensions["agent_backend"]["worker_manager"]
    manager.enqueue = lambda _job_id: None

    # Default workspace comes from NEXUS_DEFAULT_WORKSPACE_ROOT env var (set by conftest fixture)
    expected_default = os.environ.get("NEXUS_DEFAULT_WORKSPACE_ROOT", "/")
    default_response = client.post("/jobs", json={"prompt": "API default"})
    assert default_response.status_code == 202
    default_job = client.get(
        f"/jobs/{default_response.get_json()['job_id']}"
    ).get_json()
    assert default_job["working_directory"] == expected_default

    requested_response = client.post(
        "/jobs", json={"prompt": "requested", "working_directory": str(tmp_path)}
    )
    assert requested_response.status_code == 202
    requested_job = client.get(
        f"/jobs/{requested_response.get_json()['job_id']}"
    ).get_json()
    assert requested_job["working_directory"] == str(tmp_path.resolve())

    assert (
        client.post(
            "/jobs",
            json={"prompt": "bad", "working_directory": str(tmp_path / "missing")},
        ).status_code
        == 400
    )

def test_deleting_conversation_closes_its_handy_session(app_client) -> None:
    """Test deleting conversation closes its handy session function."""
    app, client = app_client
    manager = app.extensions["agent_backend"]["worker_manager"]
    manager.enqueue = lambda _job_id: None
    created = client.post("/jobs", json={"prompt": "delete"}).get_json()

    class Session:
        """Session class."""

        closed = False

        def close(self) -> None:
            """Close function."""
            self.closed = True

    session = Session()
    manager._conversation_mcp[created["job_id"]] = session
    response = client.delete(f"/jobs/{created['job_id']}")

    assert response.status_code == 200
    assert session.closed

def test_mcp_endpoint_lists_handy_proxies_before_and_tools_after_session(
    app_client,
) -> None:
    """Test mcp endpoint lists handy proxies before and tools after session function."""
    app, client = app_client
    manager = app.extensions["agent_backend"]["worker_manager"]
    configured = app.extensions["agent_backend"]["mcp_client"]
    configured.load({"nexus": {"command": "nexus", "args": []}})
    before = client.get("/mcp").get_json()
    assert before["tools"] == ["get_capabilities", "get_tool_details", "invoke_tool"]

    class ConversationSession:
        """ConversationSession class."""

        def list_server_configs(self) -> list:
            """List server configs function."""
            return [
                {"name": "nexus", "tools": ["invoke_tool"], "discovery": "live"}
            ]

        def list_tools(self) -> list:
            """List tools function."""
            return ["invoke_tool"]

        def tool_schemas(self) -> list:
            """Tool schemas function."""
            return [
                {
                    "server": "nexus",
                    "name": "invoke_tool",
                    "inputSchema": {"type": "object"},
                }
            ]

    manager._conversation_mcp["session-id"] = ConversationSession()
    after = client.get("/mcp?job_id=session-id").get_json()
    assert after["tools"] == ["invoke_tool"]
    assert after["servers"][0]["discovery"] == "live"
    assert after["schemas"][0]["inputSchema"] == {"type": "object"}

@pytest.mark.parametrize("level", ["invalid", "", 1, [], {}])
def test_create_job_rejects_invalid_thinking_level(app_client, level) -> None:
    """Test create job rejects invalid thinking level function."""
    _, client = app_client
    response = client.post("/jobs", json={"prompt": "test", "thinking_level": level})
    assert response.status_code == 400

def test_acknowledgement_respond_does_not_overwrite_objective(
    app_client, monkeypatch
) -> None:
    """A social /respond turn must not replace the specification."""
    app, client = app_client
    monkeypatch.setattr(
        app.extensions["agent_backend"]["worker_manager"], "enqueue", lambda *_: None
    )
    created = client.post("/jobs", json={"prompt": "implement the payment module"})
    assert created.status_code == 202
    job_id = created.get_json()["job_id"]

    from agent_backend.app.database import get_job, update_job

    db_path = app.extensions["agent_backend"]["db_path"]
    update_job(db_path, job_id, status="completed")
    original_job = get_job(db_path, job_id)
    original_objective = original_job["active_task"]["objective"]
    original_criteria = original_job["goal_contract"].get("criteria", [])

    response = client.post(f"/jobs/{job_id}/respond", json={"response": "continue"})
    assert response.status_code == 200
    payload = response.get_json()
    user_messages = [m["content"] for m in payload["history"] if m.get("role") == "user"]
    assert "continue" in user_messages
    assert payload["active_task"]["objective"] == original_objective
    assert payload["goal"].get("criteria", []) == original_criteria


def test_substantive_respond_starts_compiled_episode(app_client, monkeypatch) -> None:
    """A substantive /respond turn opens a compiled new episode."""
    from agent_backend.app.agent.task_intake import TaskSpec

    app, client = app_client
    monkeypatch.setattr(
        app.extensions["agent_backend"]["worker_manager"], "enqueue", lambda *_: None
    )
    import agent_backend.app.agent.task_intake as task_intake

    monkeypatch.setattr(
        task_intake,
        "compile_intake",
        lambda *, message, **_kwargs: TaskSpec(
            intent="new_task",
            goal=message,
            criteria=[
                {
                    "id": "ac_1",
                    "description": message,
                    "status": "pending",
                    "evidence": None,
                }
            ],
        ),
    )
    created = client.post("/jobs", json={"prompt": "old objective"})
    assert created.status_code == 202
    job_id = created.get_json()["job_id"]

    from agent_backend.app.database import update_job

    db_path = app.extensions["agent_backend"]["db_path"]
    update_job(db_path, job_id, status="completed")

    response = client.post(
        f"/jobs/{job_id}/respond", json={"response": "now implement the payment module"}
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["active_task"]["objective"] == "now implement the payment module"
    assert payload["active_task"]["compiled_state"]["intent"] == "new_task"
    assert [
        item["description"] for item in payload["goal"]["criteria"]
    ] == ["now implement the payment module"]


def test_substantive_respond_does_update_objective(app_client, monkeypatch) -> None:
    """A substantive /respond turn with requires_verification=True must update the goal."""
    app, client = app_client
    monkeypatch.setattr(
        app.extensions["agent_backend"]["worker_manager"], "enqueue", lambda *_: None
    )

    created = client.post("/jobs", json={"prompt": "old objective"})
    assert created.status_code == 202
    job_id = created.get_json()["job_id"]

    from agent_backend.app.database import update_job

    db_path = app.extensions["agent_backend"]["db_path"]
    update_job(db_path, job_id, status="completed")

    # Monkeypatch classifier to return substantive.

    response = client.post(
        f"/jobs/{job_id}/respond", json={"response": "now implement the payment module"}
    )
    assert response.status_code == 200
    payload = response.get_json()
    # The goal must be updated to the new instruction.
    assert (
        payload["active_task"]["task_context"]["goal"]
        == "now implement the payment module"
    )


def test_database_locked_returns_503(app_client, monkeypatch) -> None:
    """Test database lock error returns 503 with retry_after guidance."""
    import sqlite3
    import agent_backend.app.routes as routes_module

    app, client = app_client

    # 1. GET /jobs/<id> returns 503 when lock contention occurs
    def mock_get_job(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(routes_module, "get_job", mock_get_job)

    resp = client.get("/jobs/nonexistent")
    assert resp.status_code == 503
    payload = resp.get_json()
    assert payload["error"] == "Database temporarily unavailable due to high load"
    assert payload["retry_after"] == 5

    # 2. POST /jobs/<id>/cancel writes through a direct connection, so a plain
    # lookup failure must not turn a missing job into a 503.
    resp = client.post("/jobs/nonexistent/cancel")
    assert resp.status_code == 404
    assert resp.get_json()["error"] == "job_not_found"

