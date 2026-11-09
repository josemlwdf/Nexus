"""Process entry point for a delegated child job."""

from __future__ import annotations

import os
import traceback
from typing import Any


def run_subagent_process(
    result_pipe: Any,
    *,
    db_path: str,
    child_job_id: str,
    working_path: str,
    selected_categories: list[str],
    mcp_servers: dict[str, dict[str, Any]],
    model: str,
    provider: str,
    llm_providers: list[dict[str, Any]],
    context_budget_tokens: int,
) -> None:
    """Run one child in its own process, persisting its final result."""
    from ..database import get_job, update_job
    from .loop import run_agent_loop
    from .mcp_client import MCPClientManager

    child = get_job(db_path, child_job_id)
    if child is None:
        result_pipe.send({"status": "failed", "error": "subagent_job_not_found"})
        result_pipe.close()
        return
    try:
        os.chdir(working_path)
        update_job(db_path, child_job_id, status="running", history=child["history"], output="Child started.", error=None)
        mcp = MCPClientManager()
        mcp.load(mcp_servers)
        restricted = mcp.restricted_to_categories(selected_categories)
        result = run_agent_loop(
            prompt=child["prompt"],
            history=child["history"],
            model=model,
            provider=provider,
            llm_providers=llm_providers,
            mcp_tools=restricted.list_tools(),
            mcp_tool_schemas=restricted.tool_schemas(),
            tool_executor=restricted.call_tool,
            thinking_level=child.get("thinking_level"),
            context_budget_tokens=context_budget_tokens,
            is_parent_agent=False,
        )
        status = result.get("status", "failed")
        if status not in {"completed", "failed", "awaiting_input", "cancelled"}:
            status = "failed"
        update_job(
            db_path,
            child_job_id,
            status=status,
            history=result.get("history", child["history"]),
            output=result.get("output"),
            error=result.get("error"),
            pending_question=result.get("pending_question"),
            pending_tool_call_id=result.get("pending_tool_call_id"),
        )
        result_pipe.send({"status": status, "output": result.get("output"), "error": result.get("error")})
    except BaseException as exc:
        try:
            update_job(db_path, child_job_id, status="failed", error=str(exc) or type(exc).__name__)
        except Exception:
            pass
        try:
            result_pipe.send({"status": "failed", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})
        except Exception:
            pass
    finally:
        result_pipe.close()
