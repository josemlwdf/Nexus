import json
import sys
from types import SimpleNamespace

import pytest

from agent_backend.app.agent import context as task_context


def test_compaction_updates_prior_context_with_only_checkpoint_delta(monkeypatch):
    prior = task_context.empty_context()
    prior["project_facts"] = ["SQLite is used"]
    history = [
        {"role": "user", "content": f"old-{i}"} for i in range(4)
    ] + [{"role": "assistant", "content": "answer"}] + [
        {"role": "user", "content": f"recent-{i}"} for i in range(6)
    ]
    observed = []
    result = task_context.empty_context()
    result["project_facts"] = ["SQLite is used", "new finding"]

    def completion(**kwargs):
        observed.append(kwargs)
        return {"choices": [{"message": {"content": json.dumps(result)}}]}

    monkeypatch.setattr(task_context, "token_counter", lambda **kwargs: 99999)
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    updated, checkpoint = task_context.compact_if_needed(
        model_entry={"provider": "openai", "model": "gpt-x"},
        providers=[{"provider": "openai", "model": "gpt-x"}],
        context=prior, checkpoint=0, history=history, budget=20,
    )

    assert checkpoint == 5
    assert updated["project_facts"] == ["SQLite is used", "new finding"]
    assert "summaries" not in updated
    prompt = observed[0]["messages"][0]["content"]
    assert "SQLite is used" in prompt
    assert "old-0" in prompt
    assert "keep this note" not in prompt
    assert "recent-0" not in prompt
    assert len(history) == 11


def test_successive_compactions_keep_prior_context_without_summary_stack(monkeypatch):
    monkeypatch.setattr(task_context, "token_counter", lambda **kwargs: 99999)
    observed = []

    def completion(**kwargs):
        prompt = kwargs["messages"][0]["content"]
        observed.append(prompt)
        result = task_context.empty_context()
        if "fact-1" in prompt:
            result["project_facts"] = ["fact-1", "fact-2"]
            result["decisions"] = ["decision-1", "decision-2"]
        else:
            result["project_facts"] = ["fact-1"]
            result["decisions"] = ["decision-1"]
        return {"choices": [{"message": {"content": json.dumps(result)}}]}

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    context = task_context.empty_context()
    for turn in (1, 2):
        history = ([{"role": "user", "content": f"new-{turn}"}] * 5
                   + [{"role": "assistant", "content": f"done-{turn}"}]
                   + [{"role": "user", "content": f"recent-{j}"} for j in range(6)])
        context, checkpoint = task_context.compact_if_needed(
            model_entry={"provider": "openai", "model": "gpt-x"},
            providers=[{"provider": "openai", "model": "gpt-x"}], context=context,
            checkpoint=0, history=history, budget=1,
        )
        assert checkpoint == 6
    assert context["project_facts"] == ["fact-1", "fact-2"]
    assert context["decisions"] == ["decision-1", "decision-2"]
    assert "new-1" not in observed[1]
    assert "fact-1" in observed[1]
    assert "summaries" not in context


@pytest.mark.parametrize(("model_entry", "expected"), [
    ({"provider": "openai", "model": "small", "context_window_tokens": 100}, 60),
    ({"provider": "openai", "model": "large", "context_window_tokens": 1000}, 600),
    ({"provider": "openai", "model": "legacy"}, 20000),
])
def test_trigger_uses_active_model_limit(monkeypatch, model_entry, expected):
    observed = []
    monkeypatch.setattr(task_context, "token_counter", lambda **kwargs: observed.append(kwargs["model"]) or expected)
    context, checkpoint = task_context.compact_if_needed(
        model_entry=model_entry, providers=[model_entry], context=task_context.empty_context(),
        checkpoint=0, history=[{"role": "user", "content": "one"}],
        budget=999999,
    )
    assert checkpoint == 0
    assert observed


def test_compaction_does_not_orphan_tool_results(monkeypatch):
    history = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
        {"role": "assistant", "content": "finished tool exchange"},
    ] + [{"role": "user", "content": f"recent-{i}"} for i in range(6)]
    monkeypatch.setattr(task_context, "token_counter", lambda **kwargs: 99999)
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=lambda **kwargs: {
        "choices": [{"message": {"content": json.dumps(task_context.empty_context())}}]
    }))
    _, checkpoint = task_context.compact_if_needed(
        model_entry={"provider": "openai", "model": "gpt-x"},
        providers=[{"provider": "openai", "model": "gpt-x"}],
        context=task_context.empty_context(), checkpoint=0, history=history, budget=1,
    )
    assert checkpoint == 4


def test_failed_summary_keeps_checkpoint_for_pruning_fallback(monkeypatch):
    history = [{"role": "user", "content": str(i)} for i in range(12)]
    monkeypatch.setattr(task_context, "token_counter", lambda **kwargs: 99999)
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=lambda **kwargs: {"choices": []}))
    original = task_context.empty_context()
    updated, checkpoint = task_context.compact_if_needed(
        model_entry={"provider": "openai", "model": "gpt-x"},
        providers=[{"provider": "openai", "model": "gpt-x"}],
        context=original, checkpoint=0, history=history, budget=1,
    )
    assert updated == original
    assert checkpoint == 0
    assert len(history) == 12


@pytest.mark.parametrize(
    ("level", "expected_kwargs"),
    [
        (None, {}),
        ("none", {"think": False}),
        ("low", {"reasoning_effort": "low"}),
        ("medium", {"reasoning_effort": "medium"}),
        ("high", {"reasoning_effort": "high"}),
    ],
)
def test_compaction_maps_thinking_level_and_records_effective_level(
    monkeypatch, level, expected_kwargs
):
    history = [{"role": "user", "content": str(i)} for i in range(11)]
    observed = []
    recorded = []

    def completion(**kwargs):
        observed.append(kwargs)
        return {"choices": [{"message": {"content": json.dumps(task_context.empty_context())}}]}

    monkeypatch.setattr(task_context, "token_counter", lambda **kwargs: 99999)
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    task_context.compact_if_needed(
        model_entry={"provider": "openai", "model": "gpt-x"},
        providers=[{"provider": "openai", "model": "gpt-x"}],
        context=task_context.empty_context(), checkpoint=0, history=history,
        budget=1, thinking_level=level, recorder=recorded.append,
    )

    assert {key: observed[0].get(key) for key in expected_kwargs} == expected_kwargs
    thinking_args = {key for key in ("think", "reasoning_effort") if key in observed[0]}
    assert thinking_args == set(expected_kwargs)
    assert recorded[0]["thinking_level"] == (level or "default")


def test_empty_context_contains_plan():
    ctx = task_context.empty_context()
    assert "plan" in ctx
    assert ctx["plan"] == []
    assert "workspace" not in ctx


def test_normalize_context_preserves_custom_keys_and_coerces_single_strings():
    raw = {
        "goal": "ship feature",
        "plan": "step 1: inspect code",
        "decisions": "use sqlite",
        "notes": "arbitrary note",
        "custom_state": {"nested": True, "count": 1},
    }
    normalized = task_context.normalize_context(raw)
    assert normalized["goal"] == "ship feature"
    assert normalized["plan"] == ["step 1: inspect code"]
    assert normalized["decisions"] == ["use sqlite"]
    assert normalized["notes"] == "arbitrary note"
    assert normalized["custom_state"] == {"nested": True, "count": 1}


def test_normalize_context_drops_legacy_workspace():
    normalized = task_context.normalize_context({"goal": "ship feature", "workspace": "/tmp/project"})
    assert "workspace" not in normalized


def test_valid_context_accepts_custom_keys_alongside_canonical_fields():
    ctx = task_context.empty_context()
    ctx["custom_meta"] = {"author": "agent"}
    ctx["custom_flag"] = True
    assert task_context._valid_context(ctx) is True


def test_bounded_tool_result_preview_string_retains_head_tail_marker():
    huge_str = "PREFIX_" + "X" * 15000 + "_SUFFIX"
    bounded = task_context.bounded_tool_result_preview(huge_str, max_chars=1000, event_id="evt_123")
    assert len(bounded) <= 1000
    assert bounded.startswith("PREFIX_")
    assert bounded.endswith("_SUFFIX")
    assert "truncated" in bounded
    assert "evt_123" in bounded


def test_bounded_tool_result_preview_dict_content_and_diagnostics():
    raw_dict = {
        "status": "error",
        "error_code": "read_failed",
        "error": "Access denied",
        "content": "DATA_" + "Y" * 20000 + "_END",
    }
    bounded = task_context.bounded_tool_result_preview(raw_dict, max_chars=800, event_id="call_789")
    assert isinstance(bounded, dict)
    assert bounded["status"] == "error"
    assert bounded["error_code"] == "read_failed"
    assert bounded["error"] == "Access denied"
    assert bounded["truncated"] is True
    assert bounded["event_id"] == "call_789"
    assert len(bounded["content"]) <= 800
    assert "truncated" in bounded["content"]


def test_compaction_sends_multiple_bounded_chunks_and_advances_checkpoint_on_success(monkeypatch):
    observed_chunks = []
    chunk_counter = 0

    def fake_completion(**kwargs):
        nonlocal chunk_counter
        chunk_counter += 1
        prompt = kwargs["messages"][0]["content"] if "messages" in kwargs else kwargs["messages"]
        observed_chunks.append(prompt)
        res = task_context.empty_context()
        res["project_facts"] = [f"fact_from_chunk_{chunk_counter}"]
        return {"choices": [{"message": {"content": json.dumps(res)}}]}

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=fake_completion))

    # Build history with multiple assistant/user interaction turns
    history = []
    for i in range(15):
        history.append({"role": "user", "content": f"User query {i}"})
        history.append({"role": "assistant", "content": f"Assistant response {i}"})

    # Token counter: returns 500 tokens for long transcript beyond checkpoint, but small for single message
    def mock_counter(**kwargs):
        msgs = kwargs.get("messages", [])
        if len(msgs) > 6:
            return 25000
        return 100

    monkeypatch.setattr(task_context, "token_counter", mock_counter)

    model_entry = {"provider": "openai", "model": "gpt-test", "context_window_tokens": 10000}
    # trigger = 6000 tokens
    updated_ctx, final_checkpoint = task_context.compact_if_needed(
        model_entry=model_entry,
        providers=[model_entry],
        context=task_context.empty_context(),
        checkpoint=0,
        history=history,
        budget=5000,
        tool_result_preview_chars=500,
    )

    assert final_checkpoint > 0
    assert chunk_counter >= 1
    assert "fact_from_chunk" in updated_ctx["project_facts"][0]


def test_compaction_failure_preserves_previous_context_and_checkpoint(monkeypatch):
    call_count = 0

    def failing_completion(**kwargs):
        nonlocal call_count
        call_count += 1
        # Fail the call
        raise RuntimeError("API timeout")

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=failing_completion))
    monkeypatch.setattr(task_context, "token_counter", lambda **kwargs: 50000)

    history = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Answer"},
    ] * 8

    initial_context = task_context.empty_context()
    initial_context["decisions"] = ["Preserve this exact decision"]

    updated_ctx, checkpoint = task_context.compact_if_needed(
        model_entry={"provider": "openai", "model": "gpt-test", "context_window_tokens": 1000},
        providers=[{"provider": "openai", "model": "gpt-test"}],
        context=initial_context,
        checkpoint=2,
        history=history,
        budget=2000,
    )

    assert checkpoint == 2
    assert updated_ctx["decisions"] == ["Preserve this exact decision"]


def test_oversized_task_context_deterministically_bounded():
    oversized = task_context.empty_context()
    oversized["goal"] = "Complete critical mission"
    oversized["custom_huge_data"] = ["X" * 300 for _ in range(50)]
    oversized["kwargs"] = {"extra_details": "Y" * 4000}
    oversized["project_facts"] = [f"fact {i}: " + ("Z" * 100) for i in range(20)]
    oversized["decisions"] = [f"decision {i}: " + ("D" * 100) for i in range(20)]
    oversized["plan"] = [f"step {i}: do something" for i in range(10)]

    bounded = task_context.bound_structured_context(oversized, budget_tokens=500, model="gpt-4o-mini")
    assert bounded.get("goal") == "Complete critical mission"
    assert bounded.get("context_truncated") is True
    # Custom huge data and kwargs were pruned first
    assert "custom_huge_data" not in bounded
    assert "kwargs" not in bounded
    # Token count is within budget
    assert task_context.estimate_tokens([{"role": "system", "content": json.dumps(bounded)}]) <= 500


def test_oversized_session_context_deterministically_bounded():
    session = {
        "project_facts": [f"fact_{i}: " + "W" * 200 for i in range(30)],
        "custom_notes": {"note": "N" * 5000},
    }
    bounded = task_context.bound_structured_context(session, budget_tokens=400, model="gpt-4o-mini")
    assert bounded.get("context_truncated") is True
    assert "custom_notes" not in bounded
    assert task_context.estimate_tokens([{"role": "system", "content": json.dumps(bounded)}]) <= 400


