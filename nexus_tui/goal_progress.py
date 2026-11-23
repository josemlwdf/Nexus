"""Formatting helpers for persistent goal status in terminal views."""

from typing import Any

def goal_progress_lines(goal: dict[str, Any]) -> list[str]:
    """Return concise objective, criterion, pending-work, and stop summaries."""
    if not isinstance(goal, dict) or not goal.get("objective"):
        return []
    criteria = goal.get("criteria") or []
    passed = sum(
        1
        for item in criteria
        if isinstance(item, dict) and item.get("status") == "passed"
    )
    lines: list = [
        f"GOAL {str(goal['objective'])[:150]}",
        f"CRITERIA {passed}/{len(criteria)} passed",
    ]
    for index, item in enumerate(criteria, 1):
        if not isinstance(item, dict):
            continue
        status = str(item.get("status", "pending")).upper()
        description = str(
            item.get("description") or item.get("id") or f"criterion {index}"
        )
        evidence = str(item.get("evidence") or "")
        detail = f" · {evidence}" if evidence else ""
        lines.append(f"{status} {description}{detail}"[:180])
    pending = goal.get("pending_work") or []
    if pending:
        lines.append(f"NEXT {str(pending[0])[:150]}")
    if goal.get("stop_reason"):
        lines.append(f"STOP {goal['stop_reason']}")
    return lines
