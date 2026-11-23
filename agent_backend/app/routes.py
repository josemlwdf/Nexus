"""REST API routes for job lifecycle and human-in-the-loop resume."""

from __future__ import annotations

import json
from pathlib import Path

from flask import Blueprint, Response, jsonify, request, stream_with_context

from .agent.mcp_client import MCPClientManager
from .agent.native_tool_registry import NATIVE_TOOL_REGISTRY
from .config import RuntimeConfig
from .database import (
    cancel_pending_question,
    classify_and_maybe_start_task,
    create_job,
    delete_all_jobs,
    delete_job,
    get_job,
    list_jobs,
    submit_human_response,
    update_job_mode,
    update_session_context,
    update_task_context,
)
from .provider_logging import sanitize_provider_error
from .worker import BACKEND_LOG, JobWorkerManager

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
        "parent_status": job.get("parent_status", "active"),
        "outstanding_jobs": job.get("outstanding_jobs", []),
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
        "usage_estimated": job.get("usage_estimated"),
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
        if not any(
            entry.get("id") == cleaned_id for entry in runtime_config.llm_providers
        ):
            return jsonify({"error": "unknown model ID"}), 400

        secrets = tuple(
            entry.get("api_key")
            for entry in runtime_config.llm_providers
            if isinstance(entry.get("api_key"), str) and entry.get("api_key")
        )
        try:
            worker_manager.set_model_id(cleaned_id)
            runtime_config.selected_model = cleaned_id
            selected = next(
                entry
                for entry in runtime_config.llm_providers
                if entry["id"] == cleaned_id
            )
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

    @bp.get("/jobs")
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
    def delete_all_jobs_endpoint() -> tuple:
        """Delete every persisted conversation."""
        worker_manager.close_all_conversation_mcp()
        return jsonify({"deleted": delete_all_jobs(db_path)}), 200

    @bp.post("/jobs")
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
        if not isinstance(mode, str) or mode not in {"agent", "multiagent", "plan"}:
            return jsonify(
                {"error": "'mode' must be one of: agent, multiagent, plan."}
            ), 400

        workspace_root = body.get("working_directory", "/")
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
        job = create_job(
            db_path,
            prompt=prompt,
            thinking_level=thinking_level,
            workspace_root=workspace_root,
            mode=mode,
        )
        worker_manager.enqueue(job["id"])

        return jsonify(
            {"job_id": job["id"], "status": job["status"], "mode": job["mode"]}
        ), 202

    @bp.get("/jobs/<job_id>")
    def get_job_endpoint(job_id: str) -> tuple:
        """Get job endpoint function."""
        job = get_job(db_path, job_id)
        if not job:
            return jsonify({"error": "job_not_found"}), 404

        return jsonify(_serialize_job(job)), 200

    @bp.post("/jobs/<job_id>/mode")
    def set_job_mode_endpoint(job_id: str) -> tuple:
        """Set job mode endpoint function."""
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        mode = body.get("mode")
        if not isinstance(mode, str) or mode not in {"agent", "multiagent", "plan"}:
            return jsonify(
                {"error": "'mode' must be one of: agent, multiagent, plan."}
            ), 400
        job = update_job_mode(db_path, job_id, mode)
        if not job:
            return jsonify({"error": "job_not_found"}), 404
        return jsonify(_serialize_job(job)), 200

    @bp.post("/jobs/<job_id>/cancel")
    def cancel_job_endpoint(job_id: str) -> tuple:
        """Request cooperative cancellation of a queued or running job."""
        if not worker_manager.cancel_job(job_id):
            if get_job(db_path, job_id) is None:
                return jsonify({"error": "job_not_found"}), 404
            return jsonify({"error": "job_not_running"}), 409
        job = get_job(db_path, job_id)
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
    def delete_job_endpoint(job_id: str) -> tuple:
        """Delete one persisted conversation."""
        worker_manager.close_conversation_mcp(job_id)
        if not delete_job(db_path, job_id):
            return jsonify({"error": "job_not_found"}), 404
        return jsonify({"deleted": job_id}), 200

    @bp.post("/jobs/<job_id>/respond")
    def respond_job_endpoint(job_id: str) -> tuple:
        """Respond job endpoint function."""
        body = request.get_json(silent=True) or {}
        response_text = body.get("response")
        if not response_text or not isinstance(response_text, str):
            return jsonify({"error": "'response' (string) is required."}), 400

        # Classify at ingress so a running worker sees the new episode before
        # it builds its next model request. Ambiguous or failed classification
        # preserves the active task and the response is still queued below.
        from .agent.goals import classify_task_turn

        # Capture the classification result once so both new_task and
        # requires_verification can be used consistently in this loop.
        # Default requires_verification=True (safe: don't silently drop requirements).
        _classification: dict = {"new_task": False, "requires_verification": True}

        while True:
            current = get_job(db_path, job_id)
            if not current:
                return jsonify({"error": "job_not_found"}), 404
            classified_task_id = (current.get("active_task") or {}).get("id")
            history_start = len(current.get("history") or [])
            switched: bool = False
            try:

                def _classifier(objective: str, message: str) -> dict:
                    """Classifier function."""
                    result = classify_task_turn(
                        model=worker_manager.llm_model,
                        provider=worker_manager.llm_provider,
                        objective=objective,
                        message=message,
                    )
                    # Capture the full result for use below.
                    # Handle both dict (new classifier) and bool (monkeypatched tests).
                    if isinstance(result, dict):
                        _classification.update(result)
                    else:
                        _classification["new_task"] = bool(result)
                        # Legacy bool classifier: assume substantive.
                        _classification["requires_verification"] = True
                    return result

                switched = classify_and_maybe_start_task(
                    db_path,
                    job_id,
                    response_text,
                    _classifier,
                    history_start_index=history_start,
                )
            except Exception:
                # Failed classification must not consume or lose the user response.
                pass
            current = get_job(db_path, job_id)
            if not current:
                return jsonify({"error": "job_not_found"}), 404
            task_id = (current.get("active_task") or {}).get("id")
            if task_id != classified_task_id and not switched:
                continue
            if (
                switched
                and (current.get("active_task") or {}).get("objective") != response_text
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
                    # A competing response switched the task after classification.
                    # Reclassify this response against that now active task.
                    continue
                if str(exc) == "job_not_resumable":
                    return jsonify({"error": "job_not_resumable"}), 409
                return jsonify({"error": "invalid_job_state"}), 409

        if not updated_job:
            return jsonify({"error": "job_not_found"}), 404

        steering_queued = updated_job.get("status") == "running"
        if not steering_queued:
            worker_manager.enqueue(job_id)
        response_payload = _serialize_job(updated_job)
        if steering_queued:
            response_payload["steering_queued"] = True
        return jsonify(response_payload), 200

    @bp.post("/jobs/<job_id>/cancel-question")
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

    @bp.patch("/jobs/<job_id>/context/session")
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

    return bp
