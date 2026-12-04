"""REST API routes for job lifecycle and human-in-the-loop resume."""

from __future__ import annotations

import datetime
import json
import os
import sqlite3
from pathlib import Path

from flask import Blueprint, Response, jsonify, request, stream_with_context

from .agent.mcp_client import MCPClientManager
from .agent.modes import is_valid_mode
from .agent.native_tool_registry import NATIVE_TOOL_REGISTRY
from .config import RuntimeConfig
from .database import (
    cancel_pending_question,
    create_job,
    delete_all_jobs,
    delete_job,
    get_job,
    list_jobs,
    retry_failed_job,
    retry_on_lock,
    start_task_episode,
    submit_human_response,
    update_job_mode,
    update_session_context,
    update_task_context,
)
from .provider_logging import sanitize_provider_error
from .worker import BACKEND_LOG, JobWorkerManager

def _compile_initial_prompt(
    prompt: str, *, mode: str, providers: list[dict[str, Any]] | None
) -> dict[str, Any] | None:
    """Compile the first user turn before the job is created.

    Returns ``None`` when the turn is conversational or the compiler cannot be
    reached; the job then starts from the deterministic contract derived from
    the prompt and the worker attaches a snapshot on its first pass.
    """
    if mode != "agent":
        return None
    from .agent.task_intake import (
        IntakeError,
        compile_intake,
        is_greeting,
        is_simple_task,
        merge_spec,
    )

    if is_greeting(prompt) or is_simple_task(prompt):
        return None
    try:
        spec = compile_intake(message=prompt, providers=providers)
    except IntakeError:
        return None
    if spec.intent in {"chat", "continue_task", "cancel_task"}:
        return None
    merged = merge_spec({}, spec, version=1)
    merged["intent"] = "new_task"
    return merged


def _append_prompt_history(workspace_root: str, prompt: str, job_id: str) -> None:
    """Append prompt to .nexus/prompt_history.json, keeping the last 20 entries.

    Only unique prompts are stored; repeated prompts are skipped.
    """
    history_file = Path(workspace_root) / ".nexus" / "prompt_history.json"
    history_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        entries: list = (
            json.loads(history_file.read_text(encoding="utf-8"))
            if history_file.exists()
            else []
        )
    except (json.JSONDecodeError, OSError):
        entries: list = []
    if any(e.get("prompt") == prompt for e in entries if isinstance(e, dict)):
        return
    entries.append(
        {
            "timestamp": datetime.datetime.now(datetime.UTC).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            ),
            "job_id": job_id,
            "prompt": prompt,
        }
    )
    history_file.write_text(
        json.dumps(entries[-20:], ensure_ascii=False, indent=2), encoding="utf-8"
    )

def _init_session_workspace(
    workspace_root: str, job_id: str, prompt: str
) -> tuple[str, str, str]:
    """Create .nexus session workspace. Returns (session_dir, context_file, context_text)."""
    nexus_dir = Path(workspace_root) / ".nexus"
    session_dir = nexus_dir / "sessions" / job_id
    (session_dir / "plans").mkdir(parents=True, exist_ok=True)
    (session_dir / "scratchpads").mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    (session_dir / "task-log.md").write_text(
        f"# Session {job_id}\n\n"
        f"**Started:** {now}  \n"
        f"**Workspace:** {workspace_root}  \n\n"
        f"## Initial Task\n\n{prompt}\n\n"
        f"## Log\n\n",
        encoding="utf-8",
    )
    context_file = nexus_dir / "context.md"
    if not context_file.exists():
        context_file.write_text(
            "# Project Context\n\n",
            encoding="utf-8",
        )
    context_text = context_file.read_text(encoding="utf-8").strip()
    return str(session_dir), str(context_file), context_text

def _serialize_job(job: dict) -> dict:
    """Serialize job function."""
    goal = job.get("goal_contract", {})
    if isinstance(goal, str):
        try:
            goal = json.loads(goal)
        except (TypeError, ValueError):
            goal: dict = {}
    return {
        "id": job["id"],
        "status": job["status"],
        "prompt": job["prompt"],
        "thinking_level": job.get("thinking_level"),
        "mode": job.get("mode", "agent"),
        "working_directory": job.get("workspace_root", "/"),
        "history": job.get("history", []),
        "output": job.get("output"),
        "error": job.get("error"),
        "pending_question": job.get("pending_question"),
        "session_context": job.get("session_context", {}),
        "active_task": job.get("active_task", {}),
        "task_history": job.get("task_history", []),
        "goal": goal if isinstance(goal, dict) else {},
        "created_at": job.get("created_at"),
        "updated_at": job.get("updated_at"),
        "latest_request_tokens": job.get("latest_request_tokens"),
        "latest_request_estimated": job.get("latest_request_estimated"),
        "total_tokens": job.get("total_tokens"),
        "input_tokens": job.get("input_tokens"),
        "usage_estimated": job.get("usage_estimated"),
        "token_usage": job.get("token_usage"),
    }

def create_blueprint(
    db_path: str,
    worker_manager: JobWorkerManager,
    mcp_client: MCPClientManager,
    runtime_config: RuntimeConfig,
    config_path: str,
) -> Blueprint:
    """Build and return API routes blueprint."""
    bp = Blueprint("jobs", __name__)

    @bp.post("/doctor")
    def doctor_endpoint() -> tuple:
        """Run the independent doctor agent against the configured model."""
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return jsonify({"error": "'prompt' (non-empty string) is required."}), 400
        try:
            from doctor.doctor import log_doctor_failure, run_doctor

            response = run_doctor(prompt.strip(), config_path)
        except Exception as exc:
            BACKEND_LOG.exception("POST /doctor failed (%s)", type(exc).__name__)
            try:
                log_doctor_failure(exc, config_path)
            except Exception:
                # Keep the API error useful even if Doctor logging itself fails.
                pass
            return jsonify({"error": str(exc) or type(exc).__name__}), 502
        return jsonify({"response": response}), 200

    @bp.errorhandler(sqlite3.OperationalError)
    def handle_database_lock_error(exc: sqlite3.OperationalError) -> tuple:
        """Handle SQLite OperationalError, distinguishing lock contention (503) from others (500)."""
        if "database is locked" in str(exc).lower():
            BACKEND_LOG.warning(
                "Database lock contention encountered on %s %s: %s",
                request.method,
                request.path,
                exc,
            )
            return (
                jsonify(
                    {
                        "error": "Database temporarily unavailable due to high load",
                        "retry_after": 5,
                    }
                ),
                503,
            )
        BACKEND_LOG.error(
            "Unhandled SQLite OperationalError on %s %s: %s",
            request.method,
            request.path,
            exc,
        )
        return jsonify({"error": "Internal database error"}), 500

    @bp.get("/mcp")
    def get_mcp_endpoint() -> tuple:
        """Return configured MCP servers and available MCP/native tools."""
        job_id = request.args.get("job_id")
        conversation_mcp = (
            worker_manager.get_conversation_mcp(job_id) if job_id else None
        )
        client = conversation_mcp or mcp_client
        payload: dict = {
            "servers": client.list_server_configs(),
            "tools": client.list_tools(),
            "native_tools": sorted(NATIVE_TOOL_REGISTRY),
        }
        if conversation_mcp is not None:
            payload["schemas"] = conversation_mcp.tool_schemas()
        return (
            jsonify(payload),
            200,
        )

    @bp.get("/llm/models")
    def get_llm_models_endpoint() -> tuple:
        """Return configured model choices and the selected ID."""
        worker_manager.ensure_model_probe_started()
        models, selected_model = worker_manager.get_configured_models()
        return jsonify({"models": models, "selected_model": selected_model}), 200

    @bp.post("/llm/model")
    def set_llm_model_endpoint() -> tuple:
        """Set a new model for subsequent jobs and persist it to config.json."""
        try:
            body = json.loads(request.get_data().decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return jsonify({"error": "Request body must contain valid JSON."}), 400
        if not isinstance(body, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400

        model_id = body.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            return jsonify({"error": "'id' (string) is required."}), 400

        cleaned_id = model_id.strip()
        is_configured = any(
            entry.get("id") == cleaned_id for entry in runtime_config.llm_providers
        )
        ad_entry = None if is_configured else worker_manager.get_autodiscovered_model(cleaned_id)
        if not is_configured and ad_entry is None:
            return jsonify({"error": "unknown model ID"}), 400

        all_entries = runtime_config.llm_providers + ([ad_entry] if ad_entry else [])
        secrets = tuple(
            entry.get("api_key")
            for entry in all_entries
            if isinstance(entry.get("api_key"), str) and entry.get("api_key")
        )
        try:
            worker_manager.set_model_id(cleaned_id)
            runtime_config.selected_model = cleaned_id
            selected = next(
                (entry for entry in all_entries if entry["id"] == cleaned_id),
                None,
            )
            if selected:
                runtime_config.llm_model = selected["model"]
                runtime_config.llm_provider = selected["provider"]
            return jsonify({"selected_model": cleaned_id}), 200
        except ValueError as exc:
            BACKEND_LOG.error(
                "POST /llm/model failed to persist selected model (%s: %s)",
                type(exc).__name__,
                sanitize_provider_error(exc, secrets),
            )
            return jsonify({"error": "Failed to update model configuration."}), 500
        except Exception as exc:
            if isinstance(exc, OSError):
                details = f"errno={exc.errno} reason={sanitize_provider_error(exc.strerror or type(exc).__name__, secrets)}"
            elif isinstance(exc, json.JSONDecodeError):
                details = f"line={exc.lineno} column={exc.colno}"
            else:
                details = sanitize_provider_error(exc, secrets)
            BACKEND_LOG.error(
                "POST /llm/model failed to persist selected model (%s: %s)",
                type(exc).__name__,
                details,
            )
            return jsonify({"error": "Failed to update model configuration."}), 500

    @bp.post("/llm/simple")
    def simple_llm_request_endpoint() -> tuple:
        """Issue a minimal single-turn LLM call with no tools and low reasoning effort."""
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400

        system_prompt = body.get("system_prompt")
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            return jsonify({"error": "'system_prompt' (non-empty string) is required."}), 400
        if len(system_prompt) > 150:
            return jsonify({"error": "'system_prompt' must be 150 characters or fewer."}), 400

        context = body.get("context")
        if not isinstance(context, str) or not context.strip():
            return jsonify({"error": "'context' (non-empty string) is required."}), 400

        from .agent.goals import simple_llm_request

        model = worker_manager.llm_model
        provider = worker_manager.llm_provider
        active_entry = next(
            (e for e in runtime_config.llm_providers if e.get("model") == model),
            None,
        )
        api_key = active_entry.get("api_key") if active_entry else None
        api_base = active_entry.get("base_url") if active_entry else None

        try:
            response_text = simple_llm_request(
                model=model,
                provider=provider,
                system_prompt=system_prompt.strip(),
                context=context.strip(),
                api_key=api_key,
                api_base=api_base,
            )
        except Exception as exc:
            BACKEND_LOG.exception("POST /llm/simple failed (%s)", type(exc).__name__)
            return jsonify({"error": str(exc) or type(exc).__name__}), 502

        return jsonify({"response": response_text}), 200

    @bp.get("/jobs")
    @retry_on_lock
    def list_jobs_endpoint() -> tuple:
        """List persisted jobs (newest first) so clients can restore history."""
        raw_limit = request.args.get("limit", "50")
        try:
            limit = int(raw_limit)
        except ValueError:
            return jsonify({"error": "'limit' must be an integer."}), 400

        jobs = list_jobs(db_path, limit=limit)
        return jsonify({"jobs": [_serialize_job(job) for job in jobs]}), 200

    @bp.delete("/jobs")
    @retry_on_lock
    def delete_all_jobs_endpoint() -> tuple:
        """Delete every persisted conversation."""
        worker_manager.close_all_conversation_mcp()
        return jsonify({"deleted": delete_all_jobs(db_path)}), 200

    @bp.post("/jobs")
    @retry_on_lock
    def create_job_endpoint() -> tuple:
        """Create job endpoint function."""
        body = request.get_json(silent=True)
        if body is None:
            body: dict = {}
        if not isinstance(body, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        prompt = body.get("prompt")
        if not prompt or not isinstance(prompt, str):
            return jsonify({"error": "'prompt' (string) is required."}), 400

        thinking_level = body.get("thinking_level")
        if thinking_level is not None and (
            not isinstance(thinking_level, str)
            or thinking_level not in {"none", "low", "medium", "high"}
        ):
            return jsonify(
                {"error": "'thinking_level' must be one of: none, low, medium, high."}
            ), 400

        mode = body.get("mode", "agent")
        if not is_valid_mode(mode):
            return jsonify(
                {"error": "'mode' must be one of: agent, plan."}
            ), 400

        workspace_root = body.get("working_directory") or os.environ.get("NEXUS_DEFAULT_WORKSPACE_ROOT", "/")
        if (
            not isinstance(workspace_root, str)
            or not Path(workspace_root).is_absolute()
        ):
            return jsonify(
                {"error": "'working_directory' must be an absolute path."}
            ), 400
        if not Path(workspace_root).is_dir():
            return jsonify(
                {"error": "'working_directory' must be an existing directory."}
            ), 400
        workspace_root = str(Path(workspace_root).resolve())
        compiled_state = _compile_initial_prompt(
            prompt,
            mode=mode,
            providers=runtime_config.llm_providers,
        )

        job = create_job(
            db_path,
            prompt=prompt,
            thinking_level=thinking_level,
            workspace_root=workspace_root,
            mode=mode,
            compiled_state=compiled_state,
        )
        session_dir, context_file, context_text = _init_session_workspace(
            workspace_root, job["id"], prompt
        )
        sc = dict(job.get("session_context") or {})
        sc["session_workspace"] = session_dir
        sc["context_file"] = context_file
        # Inline project context so the agent reads it from the system prompt
        # rather than issuing a redundant read_files call each turn.
        _default_context: str = "# Project Context"
        sc["project_context"] = (
            context_text if context_text and context_text != _default_context else ""
        )
        update_session_context(db_path, job["id"], sc)
        _append_prompt_history(workspace_root, prompt, job["id"])
        worker_manager.enqueue(job["id"])

        # Auto-register the current model if it was autodiscovered and a user
        # prompt is now being submitted to it.
        current_model = worker_manager.selected_model
        if current_model and worker_manager.is_autodiscovered(current_model):
            worker_manager.register_autodiscovered_model(current_model)

        return jsonify(
            {"job_id": job["id"], "status": job["status"], "mode": job["mode"]}
        ), 202

    @bp.get("/jobs/<job_id>")
    @retry_on_lock
    def get_job_endpoint(job_id: str) -> tuple:
        """Get job endpoint function."""
        job = get_job(db_path, job_id)
        if not job:
            return jsonify({"error": "job_not_found"}), 404

        return jsonify(_serialize_job(job)), 200

    @bp.post("/jobs/<job_id>/mode")
    @retry_on_lock
    def set_job_mode_endpoint(job_id: str) -> tuple:
        """Set job mode endpoint function."""
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        mode = body.get("mode")
        if not is_valid_mode(mode):
            return jsonify(
                {"error": "'mode' must be one of: agent, plan."}
            ), 400
        job = update_job_mode(db_path, job_id, mode)
        if not job:
            return jsonify({"error": "job_not_found"}), 404
        return jsonify(_serialize_job(job)), 200

    @bp.post("/jobs/<job_id>/cancel")
    def cancel_job_endpoint(job_id: str) -> tuple:
        """Stop a job immediately and kill everything it is running.

        The job row is written ``cancelled`` synchronously (see
        ``update_job_cancelled_direct``), so the response reflects the stop
        without waiting for the worker loop or the database queue.
        """
        if not worker_manager.cancel_job(job_id):
            return jsonify({"error": "job_not_found"}), 404
        job = get_job(db_path, job_id)
        if job is None:
            return jsonify({"error": "job_not_found"}), 404
        return jsonify(_serialize_job(job)), 200

    @bp.get("/jobs/<job_id>/progress")
    def job_progress_endpoint(job_id: str) -> Response | tuple:
        """Stream transient, job-scoped progress events as server-sent events."""
        if not get_job(db_path, job_id):
            return jsonify({"error": "job_not_found"}), 404
        channel = worker_manager.subscribe_progress(job_id)

        @stream_with_context
        def events() -> None:
            """Events function."""
            try:
                while True:
                    try:
                        event = channel.get(timeout=1.0)
                        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                    except Exception:
                        job = get_job(db_path, job_id)
                        if not job or job["status"] not in {"queued", "running"}:
                            yield "event: done\ndata: {}\n\n"
                            break
                        yield ": keep-alive\n\n"
            finally:
                worker_manager.unsubscribe_progress(job_id, channel)

        return Response(
            events(),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @bp.delete("/jobs/<job_id>")
    @retry_on_lock
    def delete_job_endpoint(job_id: str) -> tuple:
        """Delete one persisted conversation."""
        worker_manager.close_conversation_mcp(job_id)
        if not delete_job(db_path, job_id):
            return jsonify({"error": "job_not_found"}), 404
        return jsonify({"deleted": job_id}), 200

    @bp.post("/jobs/<job_id>/respond")
    @retry_on_lock
    def respond_job_endpoint(job_id: str) -> tuple:
        """Respond job endpoint function."""
        body = request.get_json(silent=True) or {}
        response_text = body.get("response")
        if not response_text or not isinstance(response_text, str):
            return jsonify({"error": "'response' (string) is required."}), 400

        # Compile at ingress so a running worker sees the new specification
        # before it builds its next model request.  Compilation happens before
        # the database write, never under the steering lock.
        from .agent.task_intake import (
            IntakeDecision,
            TaskSpec,
            evaluate_turn,
            is_short_followup,
            normalize_compiled_state,
        )

        _classification: dict = {"requires_verification": True, "intent": ""}

        while True:
            current = get_job(db_path, job_id)
            if not current:
                return jsonify({"error": "job_not_found"}), 404
            classified_task_id = (current.get("active_task") or {}).get("id")
            active = current.get("active_task") or {}
            current_state = normalize_compiled_state(active.get("compiled_state") or {})
            # A new episode is a new specification, so those turns are always
            # compiled; other turns only compile when they add actionable work.
            if current.get("status") == "running" and is_short_followup(response_text):
                decision = IntakeDecision(
                    spec=TaskSpec(
                        intent="continue_task",
                        goal=str(current_state.get("goal") or ""),
                    ),
                    requires_verification=True,
                    compiled=False,
                )
            else:
                decision = evaluate_turn(
                    response_text,
                    current_state=current_state,
                    providers=runtime_config.llm_providers,
                    running=current.get("status") == "running",
                    task_context=current.get("task_context") or {},
                    history_tail=[
                        str(m.get("content") or "")
                        for m in (current.get("history") or [])
                        if isinstance(m, dict) and m.get("role") == "user"
                    ][-4:],
                    idle=current.get("status") in {
                        "completed",
                        "failed",
                        "blocked",
                        "cancelled",
                        "awaiting_input",
                    },
                )
            _classification["requires_verification"] = decision.requires_verification
            _classification["intent"] = decision.spec.intent if decision.spec else ""
            switched: bool = False
            if decision.spec is not None and decision.spec.intent == "new_task":
                from .agent.task_intake import merge_spec

                objective = decision.spec.goal or response_text.strip()
                switched = (
                    start_task_episode(
                        db_path,
                        job_id,
                        objective,
                        len(current.get("history") or []),
                        expected_task_id=classified_task_id,
                        compiled_state=merge_spec({}, decision.spec, version=1),
                    )
                    is not None
                )
            current = get_job(db_path, job_id)
            if not current:
                return jsonify({"error": "job_not_found"}), 404
            task_id = (current.get("active_task") or {}).get("id")
            if task_id != classified_task_id and not switched:
                continue
            if (
                switched
                and (current.get("active_task") or {}).get("objective") != (
                    (decision.spec.goal if decision.spec else response_text).strip()
                )
            ):
                continue
            try:
                updated_job = submit_human_response(
                    db_path,
                    job_id,
                    response_text,
                    expected_task_id=task_id,
                    requires_verification=_classification["requires_verification"],
                )
                break
            except ValueError as exc:
                if str(exc) == "active_task_changed":
                    # A competing response switched the task after compilation.
                    # Recompile this response against that now active task.
                    continue
                if str(exc) == "job_not_resumable":
                    return jsonify({"error": "job_not_resumable"}), 409
                return jsonify({"error": "invalid_job_state"}), 409

        if not updated_job:
            return jsonify({"error": "job_not_found"}), 404

        steering_queued = updated_job.get("status") == "running"
        if decision.spec is not None and decision.mutates_spec and not switched:
            from .database import update_compiled_turn

            update_compiled_turn(
                db_path,
                job_id,
                decision.spec,
                expected_task_id=task_id,
                expected_version=int(current_state.get("version") or 0),
                running=steering_queued,
                message=response_text,
                current_state=current_state,
            )
        if not steering_queued:
            worker_manager.enqueue(job_id)
        updated_job = get_job(db_path, job_id) or updated_job
        response_payload = _serialize_job(updated_job)
        if steering_queued:
            response_payload["steering_queued"] = True
        return jsonify(response_payload), 200

    @bp.post("/jobs/<job_id>/cancel-question")
    @retry_on_lock
    def cancel_question_endpoint(job_id: str) -> tuple:
        """Cancel question endpoint function."""
        try:
            updated_job = cancel_pending_question(db_path, job_id)
        except ValueError:
            return jsonify({"error": "job_not_awaiting_input"}), 409
        if not updated_job:
            return jsonify({"error": "job_not_found"}), 404
        worker_manager.enqueue(job_id)
        return jsonify(_serialize_job(updated_job)), 200

    @bp.post("/jobs/<job_id>/retry")
    @retry_on_lock
    def retry_job_endpoint(job_id: str) -> tuple:
        """Retry a failed job by transitioning it back to queued status."""
        updated_job = retry_failed_job(db_path, job_id)
        if not updated_job:
            existing = get_job(db_path, job_id)
            if not existing:
                return jsonify({"error": "job_not_found"}), 404
            return jsonify({"error": "job_not_failed"}), 409
        worker_manager.enqueue(job_id)
        return jsonify(_serialize_job(updated_job)), 200

    @bp.patch("/jobs/<job_id>/context/session")
    @retry_on_lock
    def update_session_context_endpoint(job_id: str) -> tuple:
        """Update session context endpoint function."""
        body = request.get_json(silent=True) or {}
        context = body.get("context")
        if not isinstance(context, dict):
            return jsonify({"error": "'context' (object) is required."}), 400
        job = get_job(db_path, job_id)
        if not job:
            return jsonify({"error": "job_not_found"}), 404
        update_session_context(db_path, job_id, context)
        return jsonify(_serialize_job(get_job(db_path, job_id))), 200

    @bp.patch("/jobs/<job_id>/context/task")
    @retry_on_lock
    def update_task_context_endpoint(job_id: str) -> tuple:
        """Update task context endpoint function."""
        body = request.get_json(silent=True) or {}
        context = body.get("context")
        if not isinstance(context, dict):
            return jsonify({"error": "'context' (object) is required."}), 400
        job = get_job(db_path, job_id)
        if not job:
            return jsonify({"error": "job_not_found"}), 404
        update_task_context(db_path, job_id, context, job.get("context_checkpoint", 0))
        return jsonify(_serialize_job(get_job(db_path, job_id))), 200

    @bp.get("/admin/database/queue-stats")
    def database_queue_stats() -> tuple:
        """Get detailed database queue statistics for monitoring and debugging.

        Returns metrics about queue performance, pending operations, and worker health.
        Only available when database queue is enabled.
        """
        from .database import _db_queue_worker, get_database_queue_metrics

        metrics = get_database_queue_metrics()

        if metrics is None:
            return jsonify(
                {
                    "error": "Database queue is not enabled",
                    "hint": "Set USE_DATABASE_QUEUE=true to enable",
                }
            ), 404

        # Add queue snapshot if requested
        include_snapshot = (
            request.args.get("include_snapshot", "false").lower() == "true"
        )
        if include_snapshot and _db_queue_worker is not None:
            try:
                metrics["pending_operations"] = _db_queue_worker.get_queue_snapshot()
            except Exception as exc:
                BACKEND_LOG.warning("Failed to get queue snapshot: %s", exc)
                metrics["pending_operations"] = []

        return jsonify(
            {
                "enabled": True,
                "metrics": metrics,
                "recommendations": _get_queue_recommendations(metrics),
            }
        ), 200

    def _get_queue_recommendations(metrics: dict) -> list[str]:
        """Generate actionable recommendations based on queue metrics."""
        recommendations: list = []

        queue_depth = metrics.get("queue_depth", 0)
        if queue_depth > 100:
            recommendations.append(
                f"High queue depth ({queue_depth} operations pending). "
                "Consider scaling up worker resources or optimizing slow operations."
            )

        latency = metrics.get("latency_seconds", {})
        p95 = latency.get("p95", 0)
        if p95 > 1.0:
            recommendations.append(
                f"High operation latency (p95={p95:.2f}s). "
                "Review slow operations and consider breaking them into smaller chunks."
            )

        failed = metrics.get("operations_failed", 0)
        completed = metrics.get("operations_completed", 1)
        failure_rate = failed / max(completed, 1)
        if failure_rate > 0.01:  # > 1% failure rate
            recommendations.append(
                f"High failure rate ({failure_rate * 100:.1f}%). "
                "Check logs for recurring errors."
            )

        timed_out = metrics.get("operations_timed_out", 0)
        if timed_out > 0:
            recommendations.append(
                f"{timed_out} operations timed out. "
                "Consider increasing operation timeouts or optimizing slow queries."
            )

        if not recommendations:
            recommendations.append("Queue is healthy. No issues detected.")

        return recommendations

    return bp
