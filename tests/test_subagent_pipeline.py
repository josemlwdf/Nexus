"""End-to-end delegated child execution through the background job worker."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import agent_backend.app.agent.loop as loop_module
from agent_backend.app.agent.mcp_client import MCPClientManager
from agent_backend.app.database import get_job, init_db, update_job
from agent_backend.app.worker import JobWorkerManager


def _pipeline_child_target(result_pipe, **kwargs) -> None:  # noqa: ANN001
    """Test process target that performs a visible filesystem task."""
    assert kwargs["agent_prompt"] == "Child prompt."
    child_id = kwargs["child_job_id"]
    path = Path(kwargs["working_path"])
    child = get_job(kwargs["db_path"], child_id)
    assert child is not None
    slow = "slow child" in child["prompt"]
    if slow:
        time.sleep(2.0)
    marker_name = "slow-child-result.txt" if slow else "fast-child-result.txt"
    marker = path / marker_name
    marker.write_text(
        json.dumps({
            "goal": child["prompt"],
            "categories": child["selected_categories"],
            "thinking_level": child["thinking_level"],
            "cwd": os.getcwd(),
            "pid": os.getpid(),
        }),
        encoding="utf-8",
    )
    update_job(
        kwargs["db_path"],
        child_id,
        status="completed",
        history=child["history"] + [{"role": "assistant", "content": f"Created {marker_name}."}],
        output=f"Created {marker_name}.",
        error=None,
    )
    result_pipe.send({"status": "completed", "output": f"Created {marker_name}."})
    result_pipe.close()


def test_parent_job_spawns_process_retrieves_result_and_validates(tmp_path, monkeypatch) -> None:
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    mcp = MCPClientManager()
    mcp.load({})
    manager = JobWorkerManager(
        db_path=db_path,
        mcp_client=mcp,
        worker_count=1,
        subagent_process_target=_pipeline_child_target,
        agent_prompts={"main_agent": "Parent prompt.", "subagent": "Child prompt."},
    )
    monkeypatch.setattr(
        MCPClientManager,
        "capability_map",
        lambda _self: {"file_management": []},
    )
    fast_marker = tmp_path / "fast-child-result.txt"
    slow_marker = tmp_path / "slow-child-result.txt"
    seen: dict[str, object] = {"calls": 0}

    from agent_backend.app.database import create_job

    parent = create_job(db_path, prompt="Delegate two tasks, then validate both results.")

    def fake_loop(*, history, spawn_subagent_callback=None, **kwargs):  # noqa: ANN001
        del kwargs
        seen["calls"] = int(seen["calls"]) + 1
        summaries = [
            item for item in history
            if item.get("system_type") == "subagent_result"
        ]
        if not summaries:
            receipts = []
            for goal in (
                "Create fast child result with execution settings.",
                "Create slow child result with execution settings.",
            ):
                receipts.append(spawn_subagent_callback({
                    "goal": goal,
                    "categories": ["file_management"] if "fast" in goal else ["git_management"],
                    "working_path": str(tmp_path),
                    "thinking_level": "high",
                }))
            seen["receipts"] = receipts
            return {"status": "completed", "history": history, "output": "Children launched."}
        if len(summaries) == 1:
            assert fast_marker.is_file()
            assert not slow_marker.exists()
            seen["independent_resume"] = True
            return {"status": "completed", "history": history, "output": "Validated fast child result."}
        assert fast_marker.is_file() and slow_marker.is_file()
        details = [json.loads(path.read_text(encoding="utf-8")) for path in (fast_marker, slow_marker)]
        assert [item["categories"] for item in details] == [["file_management"], ["git_management"]]
        assert all(item["thinking_level"] == "high" for item in details)
        assert all(item["cwd"] == str(tmp_path) for item in details)
        assert all(item["pid"] != os.getpid() for item in details)
        assert len({item["pid"] for item in details}) == 2
        seen["validated"] = True
        return {"status": "completed", "history": history, "output": "Validated both child results."}

    monkeypatch.setattr(loop_module, "run_agent_loop", fake_loop)
    manager._run_job(parent["id"])

    stored = get_job(db_path, parent["id"])
    assert stored is not None and stored["status"] == "completed"
    assert stored["parent_status"] == "active"
    assert len(stored["outstanding_jobs"]) == 2
    assert all(item["required_before_completion"] for item in stored["outstanding_jobs"])
    assert all(item["status"] == "completed" for item in stored["outstanding_jobs"])
    assert stored["output"] == "Validated both child results."
    assert seen["validated"] is True
    assert seen["independent_resume"] is True
    assert int(seen["calls"]) >= 3
    assert [receipt["id"] for receipt in seen["receipts"]] == [1, 2]
    assert all(set(receipt) == {"id", "objective", "status"} for receipt in seen["receipts"])
    assert all(isinstance(receipt["id"], int) and receipt["status"] == "running" for receipt in seen["receipts"])
    from agent_backend.app.database import list_subagent_jobs
    children = list_subagent_jobs(db_path, parent["id"])
    assert len(children) == 2
    assert all(child["parent_job_id"] == parent["id"] for child in children)
    from agent_backend.app.database import manage_execution_registry
    registry = manage_execution_registry(db_path, parent["id"], "list")
    linked = {entry["child_job_id"]: entry for entry in registry["jobs"] if entry["child_job_id"]}
    assert set(linked) == {child["id"] for child in children}
    receipts_json = json.dumps(seen["receipts"])
    assert all(child["id"] not in receipts_json for child in children)
    assert all(entry["id"] not in receipts_json for entry in linked.values())
    assert all(entry["conversation_id"] == parent["id"] for entry in linked.values())
    assert all(entry["worker"]["status"] == "completed" for entry in linked.values())
    assert all(entry["status"] == "running" for entry in linked.values())
    summaries = [
        item["content"] for item in stored["history"]
        if item.get("system_type") == "subagent_result"
    ]
    assert len(summaries) == 2
    assert all("Created " in summary for summary in summaries)
    assert all(
        item.get("role") == "assistant"
        for item in stored["history"]
        if item.get("system_type") == "subagent_result"
    )
    assert not any(
        "subagent_interrupted_by_backend_restart" in item.get("content", "")
        for item in stored["history"]
    )


def test_blocking_child_returns_parent_to_worker_without_persisting_notice(
    tmp_path, monkeypatch
) -> None:
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)
    mcp = MCPClientManager()
    mcp.load({})
    manager = JobWorkerManager(
        db_path=db_path,
        mcp_client=mcp,
        worker_count=1,
        subagent_process_target=_pipeline_child_target,
        agent_prompts={"main_agent": "Parent prompt.", "subagent": "Child prompt."},
    )
    monkeypatch.setattr(
        MCPClientManager,
        "capability_map",
        lambda _self: {"file_management": []},
    )
    marker = tmp_path / "slow-child-result.txt"
    from agent_backend.app.database import create_job

    parent = create_job(db_path, prompt="Wait for the child, then validate its result.")
    calls: list[list[dict]] = []

    def fake_completion(*, messages, **_kwargs):  # noqa: ANN001
        calls.append(messages)
        if len(calls) == 1:
            return {"choices": [{"message": {"content": "premature", "tool_calls": [{
                "id": "spawn-blocking-child",
                "type": "function",
                "function": {
                    "name": "spawn_subagent",
                    "arguments": json.dumps({
                        "goal": "slow child creates its result",
                        "categories": ["file_management"],
                        "working_path": str(tmp_path),
                        "thinking_level": "low",
                        "blocking": True,
                    }),
                },
            }]}}]}
        assert not any(
            item.get("role") == "assistant" and item.get("content") == "premature"
            for item in messages
        ), messages
        assert not any(
            "text was skipped" in str(item.get("content", "")) for item in messages
        ), messages
        if len(calls) == 2:
            return {"choices": [{"message": {"content": "still premature"}}]}
        assert len(calls) == 3
        assert marker.is_file()
        assert any(
            item.get("role") == "assistant"
            and "Created slow-child-result.txt" in str(item.get("content", ""))
            for item in messages
        )
        return {"choices": [{"message": {"content": "Validated child result."}}]}

    monkeypatch.setattr(loop_module, "completion", fake_completion)
    manager._run_job(parent["id"])

    stored = get_job(db_path, parent["id"])
    assert stored is not None and stored["status"] == "completed", (stored, len(calls))
    assert stored["output"] == "Validated child result."
    assert marker.is_file()
    assert len(calls) == 3
    assert not any(
        "text was skipped" in str(item.get("content", ""))
        for item in stored["history"]
    )
    assert not any(
        item.get("role") == "assistant"
        and item.get("content") in {"premature", "still premature"}
        for item in stored["history"]
    )
