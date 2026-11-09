import json
import sys
from types import SimpleNamespace

import pytest

from agent_backend.app.agent import context as task_context


def test_compaction_summarizes_complete_prefix_and_carries_existing_state(monkeypatch):
    prior = task_context.empty_context()
    prior["facts"] = ["SQLite is used"]
    history = [
        {"role": "user", "content": f"old-{i}"} for i in range(4)
    ] + [{"role": "assistant", "content": "answer"}] + [
        {"role": "user", "content": f"recent-{i}"} for i in range(6)
    ]
    observed = []
    result = task_context.empty_context()
    result["facts"] = ["SQLite is used", "new finding"]

    def completion(**kwargs):
        observed.append(kwargs)
        return {"choices": [{"message": {"content": json.dumps(result)}}]}

    monkeypatch.setattr(task_context, "token_counter", lambda **kwargs: 99999)
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    updated, checkpoint = task_context.compact_if_needed(
        model_entry={"provider": "openai", "model": "gpt-x"},
        providers=[{"provider": "openai", "model": "gpt-x"}],
        context=prior, checkpoint=0, history=history, scratchpad="keep this note", budget=20,
    )

    assert checkpoint == 5
    assert updated["facts"] == ["SQLite is used", "new finding"]
    prompt = observed[0]["messages"][0]["content"]
    assert "SQLite is used" in prompt
    assert "keep this note" in prompt
    assert "recent-0" not in prompt
    assert len(history) == 11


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
        context=task_context.empty_context(), checkpoint=0, history=history, scratchpad="", budget=1,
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
        context=original, checkpoint=0, history=history, scratchpad="", budget=1,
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
        scratchpad="", budget=1, thinking_level=level, recorder=recorded.append,
    )

    assert {key: observed[0].get(key) for key in expected_kwargs} == expected_kwargs
    thinking_args = {key for key in ("think", "reasoning_effort") if key in observed[0]}
    assert thinking_args == set(expected_kwargs)
    assert recorded[0]["thinking_level"] == (level or "default")
