"""Formatting helpers for persistent goal status in terminal views."""

from typing import Any

def goal_progress_lines(goal: dict[str, Any]) -> list[str]:
    """Return concise objective and criterion summaries."""
    if not isinstance(goal, dict) or not goal.get("objective"):
        return []
    criteria = goal.get("criteria") or []
    passed = sum(
        1
        for item in criteria
        if isinstance(item, dict) and item.get("status") == "passed"
    )
    lines: list[str] = [
        f"GOAL {str(goal['objective'])}",
        f"CRITERIA {passed}/{len(criteria)} passed",
    ]
    for item in criteria:
        if not isinstance(item, dict):
            continue
        status = item.get("status", "pending")
        description = str(item.get("description") or "")
        evidence = str(item.get("evidence") or "")
        label = "PASSED" if status == "passed" else "PENDING"
        if status == "passed" and evidence:
            lines.append(f"{label} {description} · {evidence}")
        else:
            lines.append(f"{label} {description}")
    return lines
