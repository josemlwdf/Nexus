"""Native deferred tool for delegating work to in-process subagents.

A plain agent decides on its own when delegation helps. ``subagent_manage``
exposes a single action-typed entry point over the in-process subagent runtime
(``..utils.subagents``): ``run``/``status``/``result``/``send_message``/``cancel``.
This module is model-facing only; it forwards to ``subagents.runtime`` lazily to
avoid import cycles.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

from ...utils.support import describe

Action = Literal["run", "status", "result", "send_message", "cancel"]

SUBAGENT_MANAGE_DESCRIPTION = (
    "Delegate a bounded task to an isolated in-process subagent, or manage one "
    "already running. Actions: run (role, task; optional context, deliverable, "
    "wait, verification flags), status (task_id), result (task_id, optional "
    "offset for paging), send_message (task_id, message to a queued/running "
    "subagent), cancel (task_id, confirm)."
)


def subagent_manage(
    action: Annotated[
        Action,
        Field(
            description=(
                "Operation: run | status | result | send_message | cancel. "
                "(Required: True)"
            )
        ),
    ],
    role: Annotated[
        str | None,
        Field(description="Subagent role for action=run. (Required: False)"),
    ] = None,
    task: Annotated[
        str | None,
        Field(description="Task for action=run. (Required: False)"),
    ] = None,
    context: Annotated[
        str | None,
        Field(description="Optional context for action=run. (Required: False)"),
    ] = None,
    deliverable: Annotated[
        str | None,
        Field(description="Optional deliverable format for action=run. (Required: False)"),
    ] = None,
    wait: Annotated[
        bool,
        Field(description="action=run: wait briefly for completion. (Required: False)"),
    ] = False,
    verify_workspace_claims: Annotated[
        bool,
        Field(description="action=run: verify workspace claims. (Required: False)"),
    ] = False,
    verification_policy: Annotated[
        Literal["report", "strict"],
        Field(description="Verification policy for action=run. (Required: False)"),
    ] = "report",
    strict_verification: Annotated[
        bool,
        Field(description="Alias for verification_policy='strict'. (Required: False)"),
    ] = False,
    dry_run: Annotated[
        bool,
        Field(description="action=run: validate without starting a task. (Required: False)"),
    ] = False,
    task_id: Annotated[
        str | None,
        Field(description="Target task id for status/result/send_message/cancel. (Required: False)"),
    ] = None,
    message: Annotated[
        str | None,
        Field(description="Message for action=send_message. (Required: False)"),
    ] = None,
    offset: Annotated[
        int | None,
        Field(ge=0, description="Character offset for paging action=result. (Required: False)"),
    ] = None,
    reason: Annotated[
        str | None,
        Field(description="Optional cancellation reason. (Required: False)"),
    ] = None,
    confirm: Annotated[
        bool,
        Field(description="Must be true for action=cancel. (Required: False)"),
    ] = False,
) -> dict:
    """Dispatch one subagent_manage action to the in-process subagent runtime."""
    from ...utils.subagents import runtime

    valid_actions = ("run", "status", "result", "send_message", "cancel")
    if action not in valid_actions:
        return {
            "error_code": "invalid_action",
            "available_actions": list(valid_actions),
            "message": f"Unknown action: {action!r}.",
        }
    if action == "run":
        if not role or not task:
            return {
                "error_code": "invalid_argument",
                "message": "action='run' requires 'role' and 'task'.",
            }
        return runtime.subagent_run(
            role=role,
            task=task,
            context=context,
            deliverable=deliverable,
            wait=wait,
            verify_workspace_claims=verify_workspace_claims,
            verification_policy=verification_policy,
            strict_verification=strict_verification,
            dry_run=dry_run,
        )
    if not task_id:
        return {
            "error_code": "invalid_argument",
            "message": f"action='{action}' requires 'task_id'.",
        }
    if action == "status":
        return runtime.subagent_status(task_id=task_id)
    if action == "result":
        return runtime.subagent_result(task_id=task_id, offset=offset)
    if action == "send_message":
        if not message:
            return {
                "error_code": "invalid_argument",
                "task_id": task_id,
                "message": "action='send_message' requires 'message'.",
            }
        return runtime.subagent_send_message(task_id=task_id, message=message)
    if action == "cancel":
        return runtime.subagent_cancel(task_id=task_id, reason=reason, confirm=confirm)
    return {
        "error_code": "invalid_action",
        "available_actions": list(valid_actions),
        "message": f"Unknown action: {action!r}.",
    }


def register(mcp: Any) -> Any:
    """Register subagent_manage on the native MCP server."""
    return mcp.tool(
        description=describe(SUBAGENT_MANAGE_DESCRIPTION)
    )(subagent_manage)
