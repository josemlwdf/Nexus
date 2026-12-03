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
    return lines
