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
    mcp_tools: list[str],
    mcp_tool_schemas: list[dict[str, Any]],
    model: str,
    provider: str,
    llm_providers: list[dict[str, Any]],
    context_budget_tokens: int,
    agent_prompt: str = "",
    conversation_id: str | None = None,
) -> None:
    """Run one child in its own process, persisting its final result."""
    from ..database import (
        get_job,
        record_model_request,
        update_goal_contract,
        update_job,
        update_model_request_usage,
    )
    from .loop import run_agent_loop

    child = get_job(db_path, child_job_id)
    if child is None:
        result_pipe.send({"status": "failed", "error": "subagent_job_not_found"})
        result_pipe.close()
        return
    try:
        os.chdir(working_path)
        update_job(
            db_path,
            child_job_id,
            status="running",
            history=child["history"],
            output="Child started.",
            error=None,
        )

        def call_parent_tool(name: str, arguments: dict[str, Any]) -> Any:
            """Call parent tool function."""
            request_id = os.urandom(12).hex()
            result_pipe.send(
                {
                    "type": "tool_call",
                    "id": request_id,
                    "name": name,
                    "arguments": arguments,
                    "agent_id": child_job_id,
                }
            )
            while True:
                response = result_pipe.recv()
                if isinstance(response, dict) and response.get("id") == request_id:
                    if "error" in response:
                        raise RuntimeError(response["error"])
                    return response.get("result")

        current_history = child["history"]
        contract = child.get("goal_contract") or {}
        while True:
            result = run_agent_loop(
                prompt=child["prompt"],
                history=current_history,
                model=model,
                provider=provider,
                llm_providers=llm_providers,
                # Children inherit the parent's complete MCP tool surface. Handy
                # Coder's invoke_tool dispatcher is the supported way to reach its
                # underlying operations, and must remain available for every
                # category rather than being narrowed to spawn-time selections.
                mcp_tools=mcp_tools,
                mcp_tool_schemas=mcp_tool_schemas,
                tool_executor=call_parent_tool,
                thinking_level=child.get("thinking_level"),
                context_budget_tokens=context_budget_tokens,
                agent_prompt=agent_prompt,
                is_parent_agent=False,
                execution_registry_callback=lambda arguments: call_parent_tool(
                    "manage_execution_registry", arguments
                ),
                execution_registry_conversation_id=conversation_id,
            )
            if result.get("status") != "completed" or not contract:
                break
            from .goals import configured_evaluation_entry, evaluate_goal

            evaluation_entry = configured_evaluation_entry(
                llm_providers, result.get("selected_model")
            )
            evaluation_api_key = evaluation_entry.get("api_key")
            if not evaluation_api_key and evaluation_entry.get("api_key_env"):
                evaluation_api_key = os.getenv(evaluation_entry["api_key_env"])
            evaluation = evaluate_goal(
                model=evaluation_entry["model"],
                provider=evaluation_entry["provider"],
                contract=contract,
                task_context=child.get("task_context"),
                api_key=evaluation_api_key,
                api_base=evaluation_entry.get("base_url"),
                history=result.get("history", current_history),
                request_recorder=lambda request: record_model_request(
                    db_path,
                    child_job_id,
                    request["model"],
                    request,
                    input_tokens=max(
                        1,
                        len(
                            __import__("json").dumps(
                                request.get("messages", []), ensure_ascii=False
                            )
                        )
                        // 4,
                    ),
                    request_type="goal_evaluator",
                ),
                usage_recorder=lambda request_id, input_tokens, output_tokens: (
                    update_model_request_usage(
                        db_path,
                        request_id,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                    )
                ),
            )
            contract.update(
                criteria=evaluation["criteria"],
                pending_work=evaluation["pending_work"],
                blockers=evaluation["blockers"],
                status="completed" if evaluation["complete"] else "active",
            )
            update_goal_contract(db_path, child_job_id, contract)
            if evaluation["complete"]:
                break
            if evaluation["blockers"]:
                blocker = evaluation["blockers"][0]
                question = (
                    blocker.get("question")
                    if isinstance(blocker, dict)
                    else str(blocker)
                )
                contract.update(status="blocked", stop_reason="decision_required")
                update_goal_contract(db_path, child_job_id, contract)
                result.update(
                    status="awaiting_input",
                    output=question or "Parent input is required.",
                    pending_question={
                        "question": question or "Parent input is required.",
                        "options": [],
                    },
                )
                break
            current_history = result.get("history", current_history)
            pending = "; ".join(str(item) for item in contract["pending_work"] if item)
            current_history.append(
                {
                    "role": "system",
                    "content": f"Continue delegated work. Remaining: {pending or 'verify the task against its criterion'}",
                }
            )
            update_job(
                db_path,
                child_job_id,
                status="running",
                history=current_history,
                error=None,
            )
        status = result.get("status", "failed")
        if status not in {"completed", "failed", "awaiting_input", "cancelled"}:
            status: str = "failed"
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
        result_pipe.send(
            {
                "status": status,
                "output": result.get("output"),
                "error": result.get("error"),
            }
        )
    except BaseException as exc:
        try:
            update_job(
                db_path,
                child_job_id,
                status="failed",
                error=str(exc) or type(exc).__name__,
            )
        except Exception:
            pass
        try:
            result_pipe.send(
                {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "trace": traceback.format_exc(),
                }
            )
        except Exception:
            pass
    finally:
        try:
            result_pipe.send({"type": "result"})
        except (EOFError, OSError):
            pass
        result_pipe.close()
