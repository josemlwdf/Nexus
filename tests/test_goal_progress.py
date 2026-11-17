from nexus_tui.goal_progress import goal_progress_lines


def test_goal_progress_includes_objective_criteria_pending_work_and_stop_reason():
    lines = goal_progress_lines({
        "objective": "Implement persistent goals",
        "criteria": [{"status": "passed", "description": "API ready", "evidence": "health check passed"},
                     {"status": "pending", "description": "Docs updated"}],
        "pending_work": ["Add evaluator tests"],
        "stop_reason": "decision_required",
    })
    assert lines == [
        "GOAL Implement persistent goals",
        "CRITERIA 1/2 passed",
        "PASSED API ready · health check passed",
        "PENDING Docs updated",
        "NEXT Add evaluator tests",
        "STOP decision_required",
    ]
