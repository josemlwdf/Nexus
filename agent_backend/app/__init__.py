"""Flask backend application factory."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flask import Flask

def create_app() -> Flask:
    """Create app function."""
    import atexit
    import logging
    import os
    import sqlite3
    import threading

    from flask import Flask, got_request_exception, jsonify, request

    from .agent.mcp_client import MCPClientManager
    from .config import load_runtime_config
    from .database import (
        delete_orphaned_subagent_jobs,
        init_database_queue,
        init_db,
        shutdown_database_queue,
    )
    from .prompts import load_agent_prompts
    from .routes import create_blueprint
    from .worker import BACKEND_LOG, JobWorkerManager, configure_logging

    app = Flask(__name__)
    logging.basicConfig(
        level=logging.ERROR, format="%(asctime)s %(levelname)s %(message)s"
    )

    @app.errorhandler(sqlite3.OperationalError)
    def handle_database_lock_error(exc: sqlite3.OperationalError) -> tuple:
        """Handle database lock error function."""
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

    @app.after_request
    def log_failed_response(response):
        """Log failed response function."""
        if response.status_code >= 400:
            BACKEND_LOG.error(
                "HTTP %s %s returned %s",
                request.method,
                request.path,
                response.status_code,
            )
        return response

    def log_unhandled_request_exception(sender, exception) -> None:
        """Log unhandled request exception function."""
        BACKEND_LOG.error(
            "Unhandled request exception for %s %s (%s)",
            request.method,
            request.path,
            type(exception).__name__,
        )

    got_request_exception.connect(log_unhandled_request_exception, app, weak=False)

    config_path = os.getenv(
        "NEXUS_CONFIG_PATH", os.path.join(os.getcwd(), "config.json")
    )
    configure_logging(config_path)
    runtime_config = load_runtime_config(config_path)
    agent_prompts = load_agent_prompts(config_path)

    db_path = os.getenv("AGENT_DB_PATH", runtime_config.db_path)
    worker_count = int(
        os.getenv("AGENT_WORKER_THREADS", str(runtime_config.worker_count))
    )
    llm_model = runtime_config.llm_model

    if runtime_config.llm_api_key:
        os.environ.setdefault(
            runtime_config.llm_api_key_env, runtime_config.llm_api_key
        )
    if runtime_config.llm_base_url:
        os.environ.setdefault("OPENAI_API_BASE", runtime_config.llm_base_url)

    init_db(db_path)
    init_database_queue(db_path)

    cleanup_interval_raw = os.getenv("AGENT_ORPHAN_CLEANUP_INTERVAL_SECONDS", "3600")
    try:
        cleanup_interval = max(1.0, float(cleanup_interval_raw))
    except ValueError:
        logging.getLogger(__name__).warning(
            "Invalid AGENT_ORPHAN_CLEANUP_INTERVAL_SECONDS; using 3600 seconds"
        )
        cleanup_interval: float = 3600.0

    cleanup_stop = threading.Event()

    def cleanup_orphaned_subagents() -> None:
        """Cleanup orphaned subagents function."""
        while not cleanup_stop.is_set():
            try:
                removed = delete_orphaned_subagent_jobs(db_path)
                if removed:
                    logging.getLogger(__name__).info(
                        "Removed %d orphaned subagent conversation(s)", len(removed)
                    )
            except Exception:
                logging.getLogger(__name__).exception(
                    "Periodic orphaned subagent cleanup failed"
                )
            if cleanup_stop.wait(cleanup_interval):
                return

    cleanup_thread = threading.Thread(
        target=cleanup_orphaned_subagents,
        name="orphaned-subagent-cleanup",
        daemon=True,
    )
    cleanup_thread.start()

    mcp_client = MCPClientManager()
    # MCP stdio discovery may start package managers or wait on remote servers.
    # Keep startup responsive and let configured tool names work immediately.
    mcp_discovery_thread = threading.Thread(
        target=mcp_client.load,
        args=(runtime_config.mcp_servers,),
        name="mcp-discovery",
        daemon=True,
    )
    mcp_discovery_thread.start()

    worker_manager = JobWorkerManager(
        db_path=db_path,
        mcp_client=mcp_client,
        worker_count=worker_count,
        llm_model=llm_model,
        llm_provider=runtime_config.llm_provider,
        llm_providers=runtime_config.llm_providers,
        selected_model=runtime_config.selected_model,
        config_path=config_path,
        context_budget_tokens=runtime_config.context_budget_tokens,
        model_request_budget_tokens=runtime_config.model_request_budget_tokens,
        compaction_request_budget_tokens=runtime_config.compaction_request_budget_tokens,
        task_context_budget_tokens=runtime_config.task_context_budget_tokens,
        session_context_budget_tokens=runtime_config.session_context_budget_tokens,
        tool_result_preview_chars=runtime_config.tool_result_preview_chars,
        compaction_trigger_ratio=runtime_config.compaction_trigger_ratio,
        overflow_compaction_retries=runtime_config.overflow_compaction_retries,
        agent_prompts=agent_prompts,
    )
    worker_manager.start()
    # Werkzeug starts the app twice in debug mode; only its serving child owns workers.
    if os.getenv("WERKZEUG_RUN_MAIN") != "true" and app.debug:
        worker_manager.stop()

    app.register_blueprint(
        create_blueprint(
            db_path,
            worker_manager,
            mcp_client,
            runtime_config,
            config_path,
        ),
        url_prefix="/",
    )

    app.extensions["agent_backend"] = {
        "db_path": db_path,
        "worker_manager": worker_manager,
        "mcp_client": mcp_client,
        "runtime_config": runtime_config,
        "config_path": config_path,
        "orphan_cleanup_thread": cleanup_thread,
        "orphan_cleanup_stop": cleanup_stop,
    }

    @app.get("/health")
    def health() -> tuple[dict, int]:
        """Health function."""
        from .database import get_database_queue_metrics

        health_data: dict = {
            "status": "ok",
            "workers": worker_manager.worker_count,
            "mcp_servers": mcp_client.list_servers(),
            "mcp_tools": mcp_client.list_tools(),
        }

        # Add database queue metrics if available
        queue_metrics = get_database_queue_metrics()
        if queue_metrics:
            health_data["database_queue"] = queue_metrics

        return health_data, 200

    atexit.register(worker_manager.stop)
    atexit.register(cleanup_stop.set)
    atexit.register(shutdown_database_queue)
    return app
