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
    import threading

    from flask import Flask, got_request_exception, request

    from .agent.mcp_client import MCPClientManager
    from .config import load_runtime_config
    from .prompts import load_agent_prompts
    from .database import init_db
    from .routes import create_blueprint
    from .worker import BACKEND_LOG, JobWorkerManager, configure_logging

    app = Flask(__name__)
    logging.basicConfig(level=logging.ERROR, format="%(asctime)s %(levelname)s %(message)s")

    @app.after_request
    def log_failed_response(response):
        if response.status_code >= 400:
            BACKEND_LOG.error(
                "HTTP %s %s returned %s",
                request.method,
                request.path,
                response.status_code,
            )
        return response

    def log_unhandled_request_exception(sender, exception):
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
    }

    @app.get("/health")
    def health() -> tuple[dict, int]:
        """Health function."""
        return {
            "status": "ok",
            "workers": worker_manager.worker_count,
            "mcp_servers": mcp_client.list_servers(),
            "mcp_tools": mcp_client.list_tools(),
        }, 200

    atexit.register(worker_manager.stop)
    return app
