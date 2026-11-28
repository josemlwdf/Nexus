from nexus_tui.goal_progress import goal_progress_lines


def test_goal_progress_includes_objective_and_criteria_without_next_or_stop():
    long_objective = "Implement persistent goals " + ("x" * 160)
    lines = goal_progress_lines({
        "objective": long_objective,
        "criteria": [{"status": "passed", "description": "API ready", "evidence": "health check passed"},
                     {"status": "pending", "description": "Docs updated"}],
        "pending_work": ["Add evaluator tests"],
        "stop_reason": "decision_required",
    })
    assert lines == [
        f"GOAL {long_objective}",
        "CRITERIA 1/2 passed",
        "PASSED API ready · health check passed",
        "PENDING Docs updated",
    ]
