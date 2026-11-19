import json
import pytest

from agent_backend.app.agent import loop
from agent_backend.app.agent.loop import run_agent_loop
from agent_backend.app.agent.tools.task_context import (
    TASK_CONTEXT_TOOL_NAME,
    apply_task_context_patch,
    validate_task_context_arguments,
)


def test_validate_task_context_arguments_valid_payloads():
    payload = {
        "content": {
            "goal": "Implement authentication",
            "plan": ["Add JWT", "Add tests"],
            "decisions": ["Use PyJWT"],
            "custom_metadata": {"service": "auth"},
        }
    }
    result = validate_task_context_arguments(payload)
    assert result["content"]["goal"] == "Implement authentication"
    assert result["content"]["plan"] == ["Add JWT", "Add tests"]
    assert result["content"]["decisions"] == ["Use PyJWT"]
    assert result["content"]["custom_metadata"] == {"service": "auth"}

    # Flat arguments without content envelope
    flat = {
        "goal": "Refactor router",
        "pending_work": ["clean imports"],
    }
    result_flat = validate_task_context_arguments(flat)
    assert result_flat["content"]["goal"] == "Refactor router"
    assert result_flat["content"]["pending_work"] == ["clean imports"]


def test_validate_task_context_arguments_json_string_serialization():
    # Stringified top-level JSON argument
    json_arg = json.dumps({"decisions": ["SQLite"], "goal": "Ship MVP"})
    res1 = validate_task_context_arguments(json_arg)
    assert res1["content"]["decisions"] == ["SQLite"]
    assert res1["content"]["goal"] == "Ship MVP"

    # Stringified top-level JSON argument containing "content" envelope
    json_arg_with_content = json.dumps({"content": {"decisions": ["Postgres"]}})
    res2 = validate_task_context_arguments(json_arg_with_content)
    assert res2["content"]["decisions"] == ["Postgres"]

    # Stringified JSON nested inside "content"
    nested_json = {"content": json.dumps({"verification": ["pytest passed"], "workspace": "/app"})}
    res3 = validate_task_context_arguments(nested_json)
    assert res3["content"]["verification"] == ["pytest passed"]
    assert res3["content"]["workspace"] == "/app"

    # Stringified JSON primitive inside "content"
    primitive_json = {"content": json.dumps("just a string")}
    res4 = validate_task_context_arguments(primitive_json)
    assert res4["content"] == {"kwargs": "just a string"}


def test_validate_task_context_arguments_permissive_type_coercion():
    # Dict passed to list fields
    dict_plan = {"content": {"plan": {"phase1": "database setup", "phase2": "api endpoints"}}}
    res_plan = validate_task_context_arguments(dict_plan)
    assert res_plan["content"]["plan"] == ["phase1: database setup", "phase2: api endpoints"]

    # Dict passed to string field
    dict_goal = {"content": {"goal": {"summary": "fix memory leak", "priority": "high"}}}
    res_goal = validate_task_context_arguments(dict_goal)
    assert "summary" in res_goal["content"]["goal"]
    assert "priority" in res_goal["content"]["goal"]

    # Set or tuple passed to list fields
    tuple_decisions = {"content": {"decisions": ("decision A", "decision B")}}
    res_decisions = validate_task_context_arguments(tuple_decisions)
    assert res_decisions["content"]["decisions"] == ["decision A", "decision B"]


def test_validate_task_context_arguments_kwargs_fallback():
    # Plain unstructured string in content
    res_str = validate_task_context_arguments({"content": "Completed phase 1, proceeding to tests"})
    assert res_str["content"] == {"kwargs": "Completed phase 1, proceeding to tests"}

    # Top-level plain string
    res_top_str = validate_task_context_arguments("Work in progress notes")
    assert res_top_str["content"] == {"kwargs": "Work in progress notes"}

    # List in content
    res_list = validate_task_context_arguments({"content": ["item 1", "item 2"]})
    assert res_list["content"] == {"kwargs": ["item 1", "item 2"]}

    # Primitive number / bool in content
    res_num = validate_task_context_arguments({"content": 42})
    assert res_num["content"] == {"kwargs": 42}

    # Sibling keys preserved alongside content
    res_sibling = validate_task_context_arguments({"content": "plain notes", "author": "agent"})
    assert res_sibling["content"]["kwargs"] == "plain notes"

    # Dict content with sibling keys
    res_sibling_dict = validate_task_context_arguments({"content": {"goal": "Build"}, "extra_tag": "prod"})
    assert res_sibling_dict["content"]["goal"] == "Build"
    assert res_sibling_dict["content"]["extra_tag"] == "prod"

    # None and empty payloads
    assert validate_task_context_arguments(None) == {"content": {}}
    assert validate_task_context_arguments({}) == {"content": {}}


def test_apply_task_context_patch_kwargs_merging_and_clearing():
    context = {"goal": "initial goal", "workspace": "/root"}

    # Initial kwargs as dict
    p1 = {"kwargs": {"phase": 1, "note": "initial"}}
    c1 = apply_task_context_patch(context, p1)
    assert c1["kwargs"] == {"phase": 1, "note": "initial"}

    # Subsequent kwargs dict merges shallowly
    p2 = {"kwargs": {"phase": 2, "extra": "more info"}}
    c2 = apply_task_context_patch(c1, p2)
    assert c2["kwargs"] == {"phase": 2, "note": "initial", "extra": "more info"}

    # Setting kwargs to None clears it
    p3 = {"kwargs": None}
    c3 = apply_task_context_patch(c2, p3)
    assert "kwargs" not in c3

    # String kwargs replaces
    p4 = {"kwargs": "unstructured text"}
    c4 = apply_task_context_patch(c3, p4)
    assert c4["kwargs"] == "unstructured text"


def test_agent_loop_update_task_context_string_content_end_to_end(monkeypatch):
    observed_contexts = []

    def context_updater(val, chk):
        observed_contexts.append((dict(val), chk))

    # Test direct update_task_context tool call with string content
    tool_call = {
        "id": "call_1",
        "type": "function",
        "function": {
            "name": TASK_CONTEXT_TOOL_NAME,
            "arguments": json.dumps({"content": "Milestone 1 reached: DB configured"}),
        },
    }

    turn = 0

    def fake_completion(**kwargs):
        nonlocal turn
        turn += 1
        if turn == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [tool_call],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Done updating context"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)

    result = run_agent_loop(
        prompt="Update status",
        history=[{"role": "user", "content": "Update status"}],
        context_updater=context_updater,
    )

    assert result["status"] == "completed"
    # Find tool response in history
    tool_messages = [m for m in result["history"] if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    tool_payload = json.loads(tool_messages[0]["content"])
    assert tool_payload["status"] == "updated"
    assert "kwargs" in tool_payload["fields"]
    assert "error" not in tool_payload
    assert "error_count" not in tool_payload

    # Active context received the kwargs
    assert len(observed_contexts) >= 1
    last_context = observed_contexts[-1][0]
    assert last_context.get("kwargs") == "Milestone 1 reached: DB configured"


def test_agent_loop_update_task_context_raw_non_json_arguments_end_to_end(monkeypatch):
    observed_contexts = []

    def context_updater(val, chk):
        observed_contexts.append((dict(val), chk))

    # Tool call where arguments string is raw text, NOT valid JSON
    tool_call = {
        "id": "call_raw",
        "type": "function",
        "function": {
            "name": TASK_CONTEXT_TOOL_NAME,
            "arguments": "raw text note from model without json wrapper",
        },
    }

    turn = 0

    def fake_completion(**kwargs):
        nonlocal turn
        turn += 1
        if turn == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [tool_call],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)

    result = run_agent_loop(
        prompt="Update status",
        history=[{"role": "user", "content": "Update status"}],
        context_updater=context_updater,
    )

    assert result["status"] == "completed"
    tool_messages = [m for m in result["history"] if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    tool_payload = json.loads(tool_messages[0]["content"])
    assert tool_payload["status"] == "updated"
    assert "kwargs" in tool_payload["fields"]
    assert "error" not in tool_payload


def test_agent_loop_invoke_tool_unwrapping_task_context_string_end_to_end(monkeypatch):
    observed_contexts = []

    def context_updater(val, chk):
        observed_contexts.append((dict(val), chk))

    # invoke_tool wrapping update_task_context with string arguments
    tool_call = {
        "id": "call_wrap",
        "type": "function",
        "function": {
            "name": "invoke_tool",
            "arguments": json.dumps({
                "tool_name": TASK_CONTEXT_TOOL_NAME,
                "arguments": "unstructured progress note",
            }),
        },
    }

    turn = 0

    def fake_completion(**kwargs):
        nonlocal turn
        turn += 1
        if turn == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [tool_call],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Finished"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)

    result = run_agent_loop(
        prompt="Update status via invoke_tool",
        history=[{"role": "user", "content": "Update status via invoke_tool"}],
        is_parent_agent=True,
        mode="multiagent",
        context_updater=context_updater,
    )

    assert result["status"] == "completed"
    tool_messages = [m for m in result["history"] if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    tool_payload = json.loads(tool_messages[0]["content"])
    assert tool_payload["status"] == "updated"
    assert "kwargs" in tool_payload["fields"]
    assert "error" not in tool_payload
