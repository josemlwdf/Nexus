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
    lines = [
        f"GOAL {str(goal['objective'])}",
        f"CRITERIA {passed}/{len(criteria)} passed",
    ]
    for item in criteria:
        if not isinstance(item, dict):
            continue
        status = item.get("status", "pending")
        description = str(item.get("description") or "")
        evidence = str(item.get("evidence") or "")
        if status == "passed":
            line = f"PASSED {description}"
            if evidence:
                line += f" · {evidence}"
        else:
            line = f"PENDING {description}"
        lines.append(line)
    return lines
