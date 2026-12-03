"""Identical-failed-call circuit breaker and active-turn reasoning preservation."""

from __future__ import annotations

import json

import agent_backend.app.agent.loop as agent_loop

_GIT_SCHEMA = [{
    "server": "nexus-native", "name": "git_manage", "tool_id": "git_manage",
    "inputSchema": {"type": "object", "properties": {
        "action": {"type": "string"}, "message": {"type": "string"},
        "stage_all": {"type": "boolean"},
    }},
    "description": "git",
}]


def _call(call_id: str, args: dict, name: str = "git_manage", reasoning: str | None = None) -> dict:
    message = {
        "role": "assistant",
        "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }],
    }
    if reasoning:
        message["reasoning_content"] = reasoning
    return {"choices": [{"message": message}]}


def _run(monkeypatch, scripted, execute, **kwargs):
    requests: list[dict] = []
    queue = list(scripted)

    def completion(**kw):
        requests.append(kw)
        if queue:
            return queue.pop(0)
        return {"choices": [{"message": {"role": "assistant", "content": "Done"}}]}

    monkeypatch.setattr(agent_loop, "completion", completion)
    result = agent_loop.run_agent_loop(
        prompt="commit all",
        history=[{"role": "user", "content": "commit all"}],
        mode="agent",
        mcp_tool_schemas=_GIT_SCHEMA,
        tool_executor=execute,
        **kwargs,
    )
    return result, requests


def _commit(i: int) -> dict:
    return {"action": "commit", "stage_all": True, "message": f"feat: attempt {i}"}


def test_identical_tool_error_commits_execute_once(monkeypatch):
    executed: list[dict] = []

    def execute(name, args):
        executed.append(args)
        return {"error_code": "tool_error", "message": "Error executing tool git_manage"}

    scripted = [_call(f"c{i}", _commit(i)) for i in range(1, 4)]
    result, _ = _run(monkeypatch, scripted, execute)

    assert len(executed) == 1  # reworded messages are the same operation
    tool_results = [json.loads(m["content"]) for m in result["history"] if m.get("role") == "tool"]
    assert [r["error_code"] for r in tool_results] == [
        "tool_error", "duplicate_failed_call", "duplicate_failed_call",
    ]
    assert "hint" in tool_results[1]


def test_state_change_between_attempts_permits_retry(monkeypatch):
    executed: list[dict] = []

    def execute(name, args):
        executed.append(args)
        if args["action"] == "add":
            return {"exit_code": 0, "stdout": ""}
        return {"error_code": "tool_error", "message": "boom"} if len(executed) == 1 else {"exit_code": 0}

    scripted = [
        _call("c1", _commit(1)),
        _call("c2", {"action": "add", "stage_all": True}),
        _call("c3", _commit(1)),
    ]
    _run(monkeypatch, scripted, execute)

    assert [a["action"] for a in executed] == ["commit", "add", "commit"]


def test_readonly_git_state_result_does_not_reopen_failed_call(monkeypatch):
    executed: list[dict] = []

    def execute(name, args):
        executed.append(args)
        if args["action"] == "status":
            return {"exit_code": 0, "git_state": {"branch": "main", "modified_files": ["a"]}}
        return {"error_code": "tool_error", "message": "boom"}

    scripted = [
        _call("c1", _commit(1)),
        _call("c2", {"action": "status"}),
        _call("c3", _commit(1)),
    ]
    result, _ = _run(monkeypatch, scripted, execute)

    assert [a["action"] for a in executed] == ["commit", "status"]
    last = json.loads([m for m in result["history"] if m.get("role") == "tool"][-1]["content"])
    assert last["error_code"] == "duplicate_failed_call"


def test_diff_between_failed_commit_attempts_permits_retry(monkeypatch):
    executed: list[dict] = []

    def execute(name, args):
        executed.append(args)
        if args["action"] == "diff":
            return {"exit_code": 0, "stdout": "review"}
        if sum(1 for a in executed if a["action"] == "commit") == 1:
            return {"error_code": "unreviewed_staged_files", "error": "run diff first"}
        return {"exit_code": 0}

    scripted = [
        _call("c1", _commit(1)),
        _call("c2", {"action": "diff", "mode": "both"}),
        _call("c3", _commit(1)),
    ]
    result, _ = _run(monkeypatch, scripted, execute)

    assert [a["action"] for a in executed] == ["commit", "diff", "commit"]
    assert result["status"] == "completed"


def test_identical_readonly_call_returns_cached_receipt(monkeypatch):
    executed: list[dict] = []

    def execute(name, args):
        executed.append(args)
        return {"exit_code": 0, "stdout": "big diff output"}

    diff = {"action": "diff", "mode": "both"}
    scripted = [_call("c1", diff), _call("c2", diff), _call("c3", {"action": "status"}),
                _call("c4", {"action": "status"})]
    result, _ = _run(monkeypatch, scripted, execute)

    assert [a["action"] for a in executed] == ["diff", "status"]
    tool_results = [json.loads(m["content"]) for m in result["history"] if m.get("role") == "tool"]
    assert [r.get("status") for r in tool_results] == [None, "cached", None, "cached"]
    assert len(json.dumps(tool_results[1])) < 400


def test_mutation_invalidates_read_cache(monkeypatch):
    executed: list[dict] = []

    def execute(name, args):
        executed.append(args)
        return {"exit_code": 0}

    scripted = [
        _call("c1", {"action": "status"}),
        _call("c2", {"action": "add", "stage_all": True}),
        _call("c3", {"action": "status"}),
    ]
    _run(monkeypatch, scripted, execute)

    assert [a["action"] for a in executed] == ["status", "add", "status"]


def test_two_identical_duplicate_rejections_end_blocked(monkeypatch):
    executed: list[dict] = []

    def execute(name, args):
        executed.append(args)
        return {"error_code": "tool_error", "message": "boom"}

    scripted = [_call(f"c{i}", _commit(1)) for i in range(1, 6)]
    result, requests = _run(monkeypatch, scripted, execute)

    assert len(executed) == 1
    assert result["status"] == "blocked"
    assert result["error"] == "duplicate_failed_call_loop"
    assert len(requests) == 3  # attempt, first rejection, second rejection -> stop
    tool_ids = [m["tool_call_id"] for m in result["history"] if m.get("role") == "tool"]
    assert tool_ids == ["c1", "c2", "c3"]


def test_truncated_and_blocked_results_count_as_failures():
    truncated = {"role": "tool", "content": '{"error_code": "tool_error", "message": "x' + "y" * 50}
    blocked = {"role": "tool", "content": json.dumps({"status": "blocked"})}
    ok = {"role": "tool", "content": json.dumps({"exit_code": 0})}
    assert agent_loop._is_tool_result_failure(truncated)
    assert agent_loop._is_tool_result_failure(blocked)
    assert not agent_loop._is_tool_result_failure(ok)


def _reasoning_script():
    return [
        _call("r1", {"action": "status"}, reasoning="active step one"),
        _call("r2", {"action": "log"}, reasoning="active step two"),
    ]


def _assistant_reasoning(request: dict) -> list[str]:
    return [
        m["reasoning_content"] for m in request["messages"]
        if m.get("role") == "assistant" and m.get("reasoning_content")
    ]


def _history_with_prior_turn() -> list[dict]:
    return [
        {"role": "user", "content": "hello earlier"},
        {"role": "assistant", "content": "earlier answer", "reasoning_content": "old turn reasoning"},
        {"role": "user", "content": "commit all"},
    ]


def test_active_turn_reasoning_preserved_when_model_opts_in(monkeypatch):
    requests: list[dict] = []
    queue = _reasoning_script()

    def completion(**kw):
        requests.append(kw)
        return queue.pop(0) if queue else {"choices": [{"message": {"role": "assistant", "content": "Done"}}]}

    monkeypatch.setattr(agent_loop, "completion", completion)
    agent_loop.run_agent_loop(
        prompt="commit all",
        history=_history_with_prior_turn(),
        mode="agent",
        llm_providers=[{"id": "m", "provider": "openai", "model": "m", "preserve_reasoning": True}],
        mcp_tool_schemas=_GIT_SCHEMA,
        tool_executor=lambda name, args: {"exit_code": 0},
    )

    seen = _assistant_reasoning(requests[2])
    assert "active step one" in seen and "active step two" in seen
    assert "old turn reasoning" not in seen


def test_reasoning_stripped_by_default(monkeypatch):
    requests: list[dict] = []
    queue = _reasoning_script()

    def completion(**kw):
        requests.append(kw)
        return queue.pop(0) if queue else {"choices": [{"message": {"role": "assistant", "content": "Done"}}]}

    monkeypatch.setattr(agent_loop, "completion", completion)
    agent_loop.run_agent_loop(
        prompt="commit all",
        history=_history_with_prior_turn(),
        mode="agent",
        mcp_tool_schemas=_GIT_SCHEMA,
        tool_executor=lambda name, args: {"exit_code": 0},
    )
    assert _assistant_reasoning(requests[2]) == []
