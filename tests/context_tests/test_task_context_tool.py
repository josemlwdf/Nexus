import json
import pytest

from agent_backend.app.agent import loop
from agent_backend.app.agent.loop import run_agent_loop
from agent_backend.app.agent.tools.task_context import (
    TASK_CONTEXT_TOOL_NAME,
    apply_task_context_patch,
    validate_task_context_arguments,
)


# update_task_context unlocks only after a task tool has returned; resumed
# conversations that already contain such an outcome start unlocked.
PRIOR_TASK_OUTCOME = {
    "role": "system",
    "system_type": "tool_usage",
    "events": [{"name": "read_files"}],
}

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

    # The content envelope itself must be an object, even when JSON encoded.
    with pytest.raises(ValueError, match="content must be a JSON object"):
        validate_task_context_arguments({"content": json.dumps({"verification": ["pytest passed"]})})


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
    # Plain unstructured string in content is invalid.
    with pytest.raises(ValueError, match="content must be a JSON object"):
        validate_task_context_arguments({"content": "Completed phase 1, proceeding to tests"})

    # Top-level plain string
    res_top_str = validate_task_context_arguments("Work in progress notes")
    assert res_top_str["content"] == {"kwargs": "Work in progress notes"}

    # List in content
    with pytest.raises(ValueError, match="content must be a JSON object"):
        validate_task_context_arguments({"content": ["item 1", "item 2"]})

    # Primitive number / bool in content
    with pytest.raises(ValueError, match="content must be a JSON object"):
        validate_task_context_arguments({"content": 42})

    # Sibling keys preserved alongside content
    with pytest.raises(ValueError, match="content must be a JSON object"):
        validate_task_context_arguments({"content": "plain notes", "author": "agent"})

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


def test_apply_task_context_patch_ignores_workspace():
    updated = apply_task_context_patch({"goal": "initial", "workspace": "/old"}, {"workspace": "/new"})
    assert "workspace" not in updated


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
        history=[PRIOR_TASK_OUTCOME, {"role": "user", "content": "Update status"}],
        task_context={"goal": "keep canonical goal", "decisions": ["existing"]},
        context_updater=context_updater,
    )

    assert result["status"] == "completed"
    # Find tool response in history
    tool_messages = [m for m in result["history"] if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    tool_payload = json.loads(tool_messages[0]["content"])
    assert "error" in tool_payload
    assert observed_contexts
    assert all(context.get("goal") == "keep canonical goal" for context, _ in observed_contexts)
    assert all(context.get("decisions") == ["existing"] for context, _ in observed_contexts)
    assert all("kwargs" not in context and "updated_fields" not in context
               for context, _ in observed_contexts)
    call_messages = [m for m in result["history"] if m.get("role") == "assistant" and m.get("tool_calls")]
    assert call_messages[0]["tool_calls"][0]["function"]["arguments"] == json.dumps(
        {"content": "Milestone 1 reached: DB configured"}
    )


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
        history=[PRIOR_TASK_OUTCOME, {"role": "user", "content": "Update status"}],
        context_updater=context_updater,
    )

    assert result["status"] == "completed"
    tool_messages = [m for m in result["history"] if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    tool_payload = json.loads(tool_messages[0]["content"])
    assert tool_payload["status"] == "updated"
    assert "kwargs" in tool_payload["fields"]
    assert "error" not in tool_payload
    direct_call = next(m for m in result["history"] if m.get("role") == "assistant" and m.get("tool_calls"))
    direct_args = json.loads(direct_call["tool_calls"][0]["function"]["arguments"])
    assert direct_args == {"content": {"kwargs": "raw text note from model without json wrapper"}}
    assert "kwargs" in tool_payload["fields"]


def test_agent_loop_update_task_context_flat_arguments_end_to_end(monkeypatch):
    tool_call = {
        "id": "flat_ctx",
        "type": "function",
        "function": {
            "name": TASK_CONTEXT_TOOL_NAME,
            "arguments": json.dumps({"goal": "flat goal", "pending_work": ["verify"]}),
        },
    }
    requests = []

    def fake_completion(**kwargs):
        requests.append(kwargs)
        if len(requests) == 1:
            return {"choices": [{"message": {"role": "assistant", "tool_calls": [tool_call]}}]}
        return {"choices": [{"message": {"role": "assistant", "content": "Done"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    result = run_agent_loop(
        prompt="Update flat context",
        history=[PRIOR_TASK_OUTCOME, {"role": "user", "content": "Update flat context"}],
        task_context={"goal": "old", "decisions": ["retain"]},
    )

    assert result["status"] == "completed"
    context_message = next(message["content"] for message in requests[1]["messages"]
                           if "Structured task context" in str(message.get("content", "")))
    assert '"goal": "flat goal"' in context_message
    assert '"pending_work": ["verify"]' in context_message
    assert '"decisions": ["retain"]' in context_message


def test_redacted_updated_fields_summary_is_metadata_on_replay():
    initial = {"goal": "keep this", "decisions": ["existing"]}
    patch = validate_task_context_arguments({"updated_fields": ["goal", "kwargs"]})["content"]
    assert patch == {}
    from agent_backend.app.agent.context import normalize_context
    assert apply_task_context_patch(initial, patch) == normalize_context(initial)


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
        history=[PRIOR_TASK_OUTCOME, {"role": "user", "content": "Update status via invoke_tool"}],
        mode="agent",
        context_updater=context_updater,
    )

    assert result["status"] == "completed"
    tool_messages = [m for m in result["history"] if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    tool_payload = json.loads(tool_messages[0]["content"])
    assert tool_payload["status"] == "updated"
    assert "kwargs" in tool_payload["fields"]
    assert "error" not in tool_payload
    wrapped_call = next(m for m in result["history"] if m.get("role") == "assistant" and m.get("tool_calls"))
    wrapped_args = json.loads(wrapped_call["tool_calls"][0]["function"]["arguments"])
    assert wrapped_args == {
        "tool_name": TASK_CONTEXT_TOOL_NAME,
        "arguments": {"content": {"kwargs": "unstructured progress note"}},
    }
    assert "kwargs" in tool_payload["fields"]

def test_unchanged_context_patch_tells_model_to_respond_now(monkeypatch):
    """A repeated patch is not persisted again and returns a stopping directive."""
    responses = iter([
        {"choices": [{"message": {"tool_calls": [{
            "id": "repeat", "type": "function",
            "function": {"name": TASK_CONTEXT_TOOL_NAME,
                        "arguments": json.dumps({"content": {"decisions": ["use SQLite"]}})},
        }]}}]},
        {"choices": [{"message": {"content": "Finished."}}]},
    ])
    monkeypatch.setattr(loop, "completion", lambda **kwargs: next(responses))
    persisted = []
    result = run_agent_loop(
        prompt="update context", history=[PRIOR_TASK_OUTCOME, {"role": "user", "content": "update context"}],
        task_context={"decisions": ["use SQLite"]},
        context_updater=lambda ctx, _: persisted.append(ctx.copy()),
    )
    tool_result = next(m for m in result["history"] if m.get("role") == "tool")
    assert "already persisted; respond now" in tool_result["content"]
    # The loop emits routine context checkpoints every iteration, but the
    # unchanged patch must not introduce a new distinct persisted state.
    assert persisted
    assert all(ctx.get("decisions") == ["use SQLite"] for ctx in persisted)
    assert len({json.dumps(ctx, sort_keys=True) for ctx in persisted}) == 1


def test_ephemeral_project_facts_are_rejected_with_corrective_feedback(monkeypatch):
    """Git status claims are filtered and the model is told where they belong."""
    responses = iter([
        {"choices": [{"message": {"tool_calls": [{
            "id": "facts", "type": "function",
            "function": {"name": TASK_CONTEXT_TOOL_NAME,
                        "arguments": json.dumps({"content": {"project_facts": [
                            "11 commits ahead of origin/main", "The project uses Flask"
                        ]}})},
        }]}}]},
        {"choices": [{"message": {"content": "Done."}}]},
    ])
    monkeypatch.setattr(loop, "completion", lambda **kwargs: next(responses))
    persisted = []
    result = run_agent_loop(
        prompt="update facts", history=[PRIOR_TASK_OUTCOME, {"role": "user", "content": "update facts"}],
        context_updater=lambda ctx, _: persisted.append(ctx.copy()),
    )
    assert persisted[-1]["project_facts"] == ["The project uses Flask"]
    tool_result = next(m for m in result["history"] if m.get("role") == "tool")
    assert "rejected from project_facts" in tool_result["content"]
    assert "git_state" in tool_result["content"]

def test_immediately_repeated_context_patch_returns_respond_now(monkeypatch):
    """A duplicate update is acknowledged once and lets the model finish."""
    patch = {"content": {"decisions": ["use SQLite"]}}
    responses = iter([
        {"choices": [{"message": {"tool_calls": [{
            "id": "first", "type": "function",
            "function": {"name": TASK_CONTEXT_TOOL_NAME, "arguments": json.dumps(patch)},
        }]}}]},
        {"choices": [{"message": {"tool_calls": [{
            "id": "second", "type": "function",
            "function": {"name": TASK_CONTEXT_TOOL_NAME, "arguments": json.dumps(patch)},
        }]}}]},
        {"choices": [{"message": {"content": "Finished."}}]},
    ])
    monkeypatch.setattr(loop, "completion", lambda **kwargs: next(responses))
    result = run_agent_loop(
        prompt="update context", history=[PRIOR_TASK_OUTCOME, {"role": "user", "content": "update context"}],
    )
    tool_results = [m for m in result["history"] if m.get("role") == "tool"]
    assert len(tool_results) == 2
    assert json.loads(tool_results[0]["content"])["status"] == "updated"
    assert "already persisted; respond now" in tool_results[1]["content"]
    assert result["output"] == "Finished."

def test_rejected_only_ephemeral_fact_preserves_existing_project_facts(monkeypatch):
    """Rejecting volatile facts must not clear durable facts already stored."""
    responses = iter([
        {"choices": [{"message": {"tool_calls": [{
            "id": "volatile", "type": "function",
            "function": {"name": TASK_CONTEXT_TOOL_NAME,
                        "arguments": json.dumps({"content": {"project_facts": [
                            "3 commits ahead of origin/main"
                        ]}})},
        }]}}]},
        {"choices": [{"message": {"content": "Done."}}]},
    ])
    monkeypatch.setattr(loop, "completion", lambda **kwargs: next(responses))
    result = run_agent_loop(
        prompt="update facts", history=[PRIOR_TASK_OUTCOME, {"role": "user", "content": "update facts"}],
        task_context={"project_facts": ["The codebase uses PostgreSQL"]},
    )
    tool_result = next(m for m in result["history"] if m.get("role") == "tool")
    assert "rejected from project_facts" in tool_result["content"]
    assert "already persisted; respond now" in tool_result["content"]
