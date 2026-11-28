"""Role prompt loading and request-only injection tests."""

from pathlib import Path
import json

import pytest

import agent_backend.app.agent.loop as loop
from agent_backend.app.prompts import load_agent_prompts
from agent_backend.app.agent.loop import run_agent_loop


def test_prompt_file_loads_each_labeled_section(tmp_path):
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "prompts.md").write_text(
        "## agent\nAgent prompt.\n\n## multiagent\nCoordinator prompt.\n\n## plan\nPlan prompt.\n\n## subagent\nChild prompt.\n",
        encoding="utf-8",
    )
    prompts = load_agent_prompts(str(tmp_path / "config.json"))
    assert prompts == {"agent": "Agent prompt.", "multiagent": "Coordinator prompt.", "plan": "Plan prompt.", "subagent": "Child prompt."}


def test_main_prompt_explains_subagent_wait_controls():
    prompts = load_agent_prompts(str(Path(__file__).resolve().parents[1] / "config.json"))
    main_prompt = prompts["multiagent"]
    assert "Orchestrator coding agent" in main_prompt
    assert "SUBAGENT RULES" in main_prompt
    assert "send_message" not in main_prompt


def test_model_prompts_use_native_discovery_contract():
    prompts = load_agent_prompts(str(Path(__file__).resolve().parents[1] / "config.json"))
    combined = "\n".join(prompts.values())
    assert "mcp_nexus_native_get_capabilities" in combined
    assert "mcp_handy_coder" not in combined
    assert "invoke_tool" not in combined
    assert "Handy Coder access" not in combined


def test_mode_change_instruction_is_plan_only():
    prompts = load_agent_prompts(str(Path(__file__).resolve().parents[1] / "config.json"))
    assert "change_mode" not in prompts["agent"]
    assert "change_mode" not in prompts["multiagent"]
    assert "change_mode" in prompts["plan"]


def test_git_and_terminal_context_contract_is_explicit():
    prompts = load_agent_prompts(str(Path(__file__).resolve().parents[1] / "config.json"))
    for role in ("agent", "multiagent"):
        prompt = prompts[role]
        assert "only `git_management`" in prompt or "Git work, discover only" in prompt
        assert "staged diff" in prompt
        assert "safety-flagged" in prompt
        assert "context-only" in prompt
    assert "replace shell-based Git steps" not in prompts["agent"]
    assert "MANDATORY: Update `files_changed`" not in prompts["agent"]


@pytest.mark.parametrize("role,prompt_text", [("agent", "Agent identity."), ("multiagent", "Multiagent identity."), ("plan", "Plan identity."), ("subagent", "Child identity.")])
def test_identity_prompt_is_sent_but_not_persisted(monkeypatch, role, prompt_text):
    requests = []

    def completion(**kwargs):
        requests.append(kwargs["messages"])
        return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

    monkeypatch.setattr(loop, "completion", completion)
    history = [{"role": "user", "content": "resume this"}]
    result = run_agent_loop(
        prompt="resume this", history=history, agent_prompt=prompt_text,
        is_parent_agent=(role == "multiagent"),
    )
    assert requests[0][0] == {"role": "system", "content": prompt_text}
    assert result["history"][0] == {"role": "user", "content": "resume this"}
    assert result["history"][1]["content"] == "done"
    assert all(item.get("content") != prompt_text for item in result["history"])


@pytest.mark.parametrize("content,match", [("", "missing section"), ("## agent\nOnly one.", "missing section")])
def test_malformed_prompt_file_fails_clearly(tmp_path, content, match):
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "prompts.md").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_agent_prompts(str(tmp_path / "config.json"))


def test_missing_prompt_file_fails_clearly(tmp_path):
    with pytest.raises(ValueError, match="Unable to load agent prompts"):
        load_agent_prompts(str(tmp_path / "config.json"))


def test_plan_mode_exposes_plan_writer_without_handy_or_subagent(monkeypatch):
    requests = []
    monkeypatch.setattr(loop, "completion", lambda **kwargs: (requests.append(kwargs) or {"choices": [{"message": {"content": "plan ready"}}]}))
    run_agent_loop(
        prompt="inspect",
        history=[{"role": "user", "content": "inspect"}],
        mode="plan",
        plan_path="/tmp/plan.md",
        is_parent_agent=True,
        mcp_tool_schemas=[
            {"server": "nexus-native", "name": name, "inputSchema": {"type": "object"}}
            for name in ("get_capabilities", "get_tool_details")
        ] + [
            {"server": "other", "name": "run_shell", "inputSchema": {"type": "object"}},
        ],
    )
    names = [item["function"]["name"] for item in requests[0]["tools"]]
    assert "generate_plan" in names
    assert "search_repository" in names
    assert "mcp_nexus_native_get_capabilities" in names
    assert "mcp_nexus_native_get_tool_details" in names
    assert "mcp_other_run_shell" not in names
    assert "spawn_subagent" not in names


def test_agent_mode_exposes_direct_native_tools_and_optional_delegation(monkeypatch):
    requests = []
    monkeypatch.setattr(loop, "completion", lambda **kwargs: (requests.append(kwargs) or {"choices": [{"message": {"content": "done"}}]}))
    run_agent_loop(
        prompt="work", history=[{"role": "user", "content": "work"}],
        mode="agent", allow_subagents=True,
        mcp_tool_schemas=[
            {"server": "nexus-native", "name": name, "inputSchema": {"type": "object"}}
            for name in ("get_capabilities", "get_tool_details", "read_files", "create_file", "apply_edits", "find_files", "list_dir", "git_manage", "terminal_exec")
        ] + [
            {"server": "handy-coder", "name": name, "inputSchema": {"type": "object"}}
            for name in ("get_capabilities", "get_tool_details", "invoke_tool")
        ],
    )
    names = [item["function"]["name"] for item in requests[0]["tools"]]
    assert "mcp_nexus_native_read_files" in names
    assert "mcp_nexus_native_git_manage" in names
    assert "mcp_nexus_native_terminal_exec" in names
    assert not any("handy_coder" in name or "invoke_tool" in name for name in names)
    assert "spawn_subagent" in names
    assert "manage_execution_registry" not in names


def test_plan_mode_writes_plan_file(tmp_path, monkeypatch):
    calls = 0
    plan_path = tmp_path / "plan.md"
    source_path = tmp_path / "sample.py"
    source_path.write_text("def target_function():\n    return 'needle-731'\n", encoding="utf-8")
    requests = []
    def completion(**kwargs):
        nonlocal calls
        calls += 1
        requests.append(kwargs)
        if calls == 1:
            return {"choices": [{"message": {"role": "assistant", "tool_calls": [{
                "id": "search-call", "type": "function",
                "function": {"name": "search_repository", "arguments": json.dumps({"query": "needle-731"})},
            }]}}]}
        if calls == 2:
            return {"choices": [{"message": {"role": "assistant", "tool_calls": [{
                "id": "plan-call", "type": "function",
                "function": {"name": "generate_plan", "arguments": json.dumps({"plan": "# Plan\n\n1. Inspect."})},
            }]}}]}
        return {"choices": [{"message": {"role": "assistant", "content": "Plan written."}}]}
    monkeypatch.setattr(loop, "completion", completion)
    result = run_agent_loop(prompt="plan", history=[{"role": "user", "content": "plan"}], mode="plan", plan_path=str(plan_path))
    assert result["status"] == "completed"
    assert plan_path.read_text(encoding="utf-8") == "# Plan\n\n1. Inspect.\n"
    second_messages = requests[1]["messages"]
    assert any(item.get("role") == "tool" and "needle-731" in item.get("content", "") for item in second_messages)


def test_plan_writer_replaces_plan_symlink_without_writing_outside_workspace(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("protected", encoding="utf-8")
    plan_file = workspace / "plan.md"
    plan_file.symlink_to(outside)
    calls = 0
    def completion_twice(**_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"choices": [{"message": {"role": "assistant", "tool_calls": [{
                "id": "plan", "type": "function", "function": {
                    "name": "generate_plan", "arguments": json.dumps({"plan": "new plan"}),
                },
            }]}}]}
        return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}
    monkeypatch.setattr(loop, "completion", completion_twice)
    run_agent_loop(prompt="plan", history=[{"role": "user", "content": "plan"}], mode="plan", plan_path=str(plan_file))
    assert not plan_file.is_symlink()
    assert plan_file.read_text(encoding="utf-8") == "new plan\n"
    assert outside.read_text(encoding="utf-8") == "protected"


@pytest.mark.parametrize("target_mode", ["agent", "multiagent"])
def test_plan_implementation_mode_change_requires_question_flow_approval(monkeypatch, target_mode):
    callback_modes = []
    monkeypatch.setattr(loop, "completion", lambda **_kwargs: {"choices": [{"message": {"role": "assistant", "tool_calls": [{
        "id": "mode-call", "type": "function",
        "function": {"name": "change_mode", "arguments": json.dumps({"mode": target_mode})},
    }]}}]})
    approval_history = [
        {"role": "user", "content": "Please implement the approved plan."},
        {"role": "assistant", "tool_calls": [{"id": "approval-question", "type": "function", "function": {"name": "ask_question", "arguments": json.dumps({"question": "May I implement this plan?"})}}]},
        {"role": "tool", "tool_call_id": "approval-question", "content": "Yes, proceed"},
    ]
    result = run_agent_loop(
        prompt="implement", history=approval_history, mode="plan",
        mode_change_callback=callback_modes.append,
    )
    assert result["status"] == "mode_changed"
    assert callback_modes == [target_mode]


def test_plan_mode_denies_mode_change_without_explicit_approval(monkeypatch):
    callback_modes = []
    calls = 0
    def completion(**_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"choices": [{"message": {"role": "assistant", "tool_calls": [{
                "id": "mode-call", "type": "function",
                "function": {"name": "change_mode", "arguments": json.dumps({"mode": "multiagent"})},
            }]}}]}
        return {"choices": [{"message": {"role": "assistant", "content": "Need approval."}}]}
    monkeypatch.setattr(loop, "completion", completion)
    result = run_agent_loop(
        prompt="implement", history=[{"role": "user", "content": "Go ahead"}], mode="plan",
        mode_change_callback=callback_modes.append,
    )
    assert result["status"] == "completed"
    assert callback_modes == []


def test_mode_provider_returns_to_worker_before_next_model_call(monkeypatch):
    modes = iter(["multiagent"])
    calls = []
    monkeypatch.setattr(loop, "completion", lambda **kwargs: calls.append(kwargs))
    result = run_agent_loop(
        prompt="continue", history=[{"role": "user", "content": "continue"}],
        mode="agent", mode_provider=lambda: next(modes),
    )
    assert result["status"] == "mode_changed"
    assert result["mode"] == "multiagent"
    assert calls == []


def test_plan_mode_cannot_spawn_even_if_model_attempts_it(monkeypatch):
    calls = 0
    spawned = []
    def completion(**_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"choices": [{"message": {"role": "assistant", "tool_calls": [{
                "id": "spawn-call", "type": "function",
                "function": {"name": "spawn_subagent", "arguments": json.dumps({
                    "goal": "do work", "categories": [], "working_path": "/tmp",
                    "thinking_level": "low", "wait_for_result": True,
                })},
            }]}}]}
        return {"choices": [{"message": {"role": "assistant", "content": "stopped"}}]}
    monkeypatch.setattr(loop, "completion", completion)
    result = run_agent_loop(
        prompt="plan", history=[{"role": "user", "content": "plan"}], mode="plan",
        is_parent_agent=True, allow_subagents=True, spawn_subagent_callback=spawned.append,
    )
    assert result["status"] == "completed"
    assert spawned == []


@pytest.mark.parametrize("operation,arguments", [
    ("create_file", {"path": "new.txt", "content": "x"}),
    ("terminal_exec", {"command": "touch forbidden"}),
    ("unknown_operation", {}),
])
def test_plan_mode_fails_closed_on_handy_operations(monkeypatch, operation, arguments):
    from agent_backend.app.worker import _plan_mode_tool_executor
    class Client:
        def __init__(self): self.calls = []
        def call_tool(self, name, args):
            self.calls.append((name, args))
            return {"ok": True}
    client = Client()
    result = _plan_mode_tool_executor(
        client, ' ["handy-coder","invoke_tool"]'.strip(),
        {"tool_name": operation, "arguments": arguments},
    )
    assert result.get("error_code") == "plan_mode_read_only"
    assert client.calls == []


def test_plan_mode_allows_verified_read_only_native_operation():
    from agent_backend.app.worker import _plan_mode_tool_executor
    class Client:
        calls = []
        def call_tool(self, name, args):
            self.calls.append((name, args))
            return {"files": ["README.md"]}
    client = Client()
    result = _plan_mode_tool_executor(
        client, "read_files",
        {"paths": ["README.md"]},
    )
    assert result == {"files": ["README.md"]}
    assert len(client.calls) == 1
