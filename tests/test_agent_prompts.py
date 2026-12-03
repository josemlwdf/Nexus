"""Role prompt loading and request-only injection tests."""

from pathlib import Path
import json

import pytest

import agent_backend.app.agent.loop as loop
from agent_backend.app.prompts import (
    load_agent_prompts,
    load_tool_instruction_modules,
)
from agent_backend.app.agent.loop import run_agent_loop


def test_prompt_file_loads_each_labeled_section(tmp_path):
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "prompts.md").write_text(
        "## agent\nAgent prompt.\n\n## plan\nPlan prompt.\n",
        encoding="utf-8",
    )
    prompts = load_agent_prompts(str(tmp_path / "config.json"))
    assert prompts == {"agent": "Agent prompt.", "plan": "Plan prompt."}


def test_model_prompts_use_native_discovery_contract():
    prompts = load_agent_prompts(str(Path(__file__).resolve().parents[1] / "config.json"))
    combined = "\n".join(prompts.values())
    assert "`get_tool_details`" in combined
    assert "AVAILABLE ON DEMAND" in combined
    assert "mcp_handy_coder" not in combined  # legacy prefix must not appear
    assert "invoke_tool" not in combined
    assert "Handy Coder access" not in combined


def test_plan_mode_describes_automatic_switch_and_no_change_mode_tool():
    prompts = load_agent_prompts(str(Path(__file__).resolve().parents[1] / "config.json"))
    assert "change_mode" not in prompts["agent"]
    assert "change_mode" not in prompts["plan"]
    assert "switches to agent" in prompts["plan"]


def test_git_and_terminal_context_contract_is_explicit():
    prompts = load_agent_prompts(str(Path(__file__).resolve().parents[1] / "config.json"))
    prompt = prompts["agent"]
    assert "terminal task mutation" in prompt
    assert "context-only" in prompt
    assert "replace shell-based Git steps" not in prompts["agent"]
    assert "MANDATORY: Update `files_changed`" not in prompts["agent"]
    # The Git workflow moved out of the core prompt into an on-demand module
    # delivered once git_manage is discovered/promoted.
    assert "git_manage" not in prompt
    assert "GIT WORKFLOW" not in prompt
    assert "digest_complete" not in prompt
    assert "risky_files" not in prompt
    # git_manage stays discoverable through the deferred one-liner index.
    from agent_backend.app.agent.toolset_tiers import TIER_2_ONE_LINERS

    assert "git_manage" in TIER_2_ONE_LINERS


def test_tool_instruction_modules_are_loaded_separately():
    modules = load_tool_instruction_modules(
        str(Path(__file__).resolve().parents[1] / "config.json")
    )
    assert set(modules) == {"git_manage", "subagent_manage"}
    assert "GIT WORKFLOW" in modules["git_manage"]
    assert "digest_complete" in modules["git_manage"]
    assert "SUBAGENT DELEGATION" in modules["subagent_manage"]
    # The core prompt carries neither module.
    prompts = load_agent_prompts(str(Path(__file__).resolve().parents[1] / "config.json"))
    assert "GIT WORKFLOW" not in prompts["agent"]
    assert "SUBAGENT DELEGATION" not in prompts["agent"]
    assert "SUBAGENT DELEGATION" not in prompts["plan"]


def test_module_sections_load_and_reject_malformed_input(tmp_path):
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "prompts.md").write_text(
        "## agent\nAgent prompt.\n\n## plan\nPlan prompt.\n\n"
        "## module:git_manage\nGit module.\n",
        encoding="utf-8",
    )
    assert load_tool_instruction_modules(str(tmp_path / "config.json")) == {
        "git_manage": "Git module."
    }

    (tmp_path / "prompts" / "prompts.md").write_text(
        "## agent\nAgent prompt.\n\n## plan\nPlan prompt.\n\n"
        "## module:git_manage\nGit module.\n\n## module:git_manage\nAgain.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate module"):
        load_tool_instruction_modules(str(tmp_path / "config.json"))

    (tmp_path / "prompts" / "prompts.md").write_text(
        "## agent\nAgent prompt.\n\n## plan\nPlan prompt.\n\n## module:git_manage\n\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="empty section"):
        load_tool_instruction_modules(str(tmp_path / "config.json"))


@pytest.mark.parametrize("role,prompt_text", [("agent", "Agent identity."), ("plan", "Plan identity.")])
def test_identity_prompt_is_sent_but_not_persisted(monkeypatch, role, prompt_text):
    requests = []

    def completion(**kwargs):
        requests.append(kwargs["messages"])
        return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

    monkeypatch.setattr(loop, "completion", completion)
    history = [{"role": "user", "content": "resume this"}]
    result = run_agent_loop(
        prompt="resume this", history=history, agent_prompt=prompt_text,
        mode=role,
    )
    assert requests[0][0]["role"] == "system"
    # The role identity leads the system prompt; the loop may append deferred
    # tool/skill indexes to it for agent-mode requests.
    assert requests[0][0]["content"].startswith(prompt_text)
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
    assert "get_capabilities" in names
    assert "get_tool_details" in names
    assert "subagent_manage" not in names
    assert "mcp_other_run_shell" not in names


def test_agent_mode_exposes_direct_native_tools_and_optional_delegation(monkeypatch):
    requests = []
    monkeypatch.setattr(loop, "completion", lambda **kwargs: (requests.append(kwargs) or {"choices": [{"message": {"content": "done"}}]}))
    run_agent_loop(
        prompt="implement and delegate subtasks", history=[{"role": "user", "content": "implement and delegate subtasks"}],
        mode="agent",
        mcp_tool_schemas=[
            {"server": "nexus-native", "name": name, "inputSchema": {"type": "object"}}
            for name in ("get_capabilities", "get_tool_details", "read_files", "create_file", "apply_edits", "find_files", "list_dir", "git_manage", "terminal_exec")
        ] + [
            {"server": "nexus", "name": name, "inputSchema": {"type": "object"}}
            for name in ("get_capabilities", "get_tool_details", "invoke_tool")
        ],
    )
    names = [item["function"]["name"] for item in requests[0]["tools"]]
    assert "read_files" in names
    assert "terminal_exec" in names
    assert not any("handy_coder" in name or "invoke_tool" in name for name in names)
    # subagent_manage is a deferred native tool: not in tools[] but listed in
    # AVAILABLE ON DEMAND so it stays discoverable via get_tool_details.
    assert "subagent_manage" not in names
    # git_manage is Tier 2: deferred from tools[] but always listed in the
    # AVAILABLE ON DEMAND index so it stays discoverable.
    assert "git_manage" not in names
    system = requests[0]["messages"][0]["content"]
    assert "AVAILABLE ON DEMAND" in system
    assert "git_manage" in system
    assert "subagent_manage" in system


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


def test_plan_approval_switches_to_agent_automatically(monkeypatch):
    callback_modes = []
    calls = []
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **kwargs: (calls.append(kwargs) or {"choices": [{"message": {"content": "implementing"}}]}),
    )
    approval_history = [
        {"role": "user", "content": "Please implement the approved plan."},
        {"role": "assistant", "tool_calls": [{"id": "approval-question", "type": "function", "function": {"name": "ask_question", "arguments": json.dumps({"question": "May I implement this plan?"})}}]},
        {"role": "tool", "tool_call_id": "approval-question", "content": "Yes, proceed"},
    ]
    result = run_agent_loop(
        prompt="implement", history=approval_history, mode="plan",
        plan_approval_callback=callback_modes.append,
    )
    assert result["status"] == "mode_changed"
    assert result["mode"] == "agent"
    assert callback_modes == ["agent"]
    assert calls == []


def test_plan_mode_without_approval_does_not_switch(monkeypatch):
    callback_modes = []
    monkeypatch.setattr(
        loop,
        "completion",
        lambda **_kwargs: {"choices": [{"message": {"role": "assistant", "content": "Need approval."}}]},
    )
    result = run_agent_loop(
        prompt="wait", history=[{"role": "user", "content": "Go ahead"}], mode="plan",
        plan_approval_callback=callback_modes.append,
    )
    assert result["status"] == "completed"
    assert callback_modes == []


def test_mode_provider_returns_to_worker_before_next_model_call(monkeypatch):
    modes = iter(["plan"])
    calls = []
    monkeypatch.setattr(loop, "completion", lambda **kwargs: calls.append(kwargs))
    result = run_agent_loop(
        prompt="continue", history=[{"role": "user", "content": "continue"}],
        mode="agent", mode_provider=lambda: next(modes),
    )
    assert result["status"] == "mode_changed"
    assert result["mode"] == "plan"
    assert calls == []


def test_plan_mode_rejects_subagent_manage_dispatch(monkeypatch):
    calls = 0
    dispatched: list = []
    def completion(**_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"choices": [{"message": {"role": "assistant", "tool_calls": [{
                "id": "sub-call", "type": "function",
                "function": {"name": "subagent_manage", "arguments": json.dumps({
                    "action": "run", "role": "generalist", "task": "do work",
                })},
            }]}}]}
        return {"choices": [{"message": {"role": "assistant", "content": "stopped"}}]}
    monkeypatch.setattr(loop, "completion", completion)
    requests: list = []
    result = run_agent_loop(
        prompt="plan", history=[{"role": "user", "content": "plan"}], mode="plan",
        tool_executor=lambda *args: dispatched.append(args) or {"ok": True},
    )
    assert result["status"] == "completed"
    assert dispatched == []
    assert any(
        item.get("role") == "tool" and "plan_mode_read_only" in item.get("content", "")
        for item in result["history"]
    )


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
        client, ' ["nexus","invoke_tool"]'.strip(),
        {"tool_name": operation, "arguments": arguments},
    )
    assert result.get("error_code") == "plan_mode_read_only"
    assert client.calls == []


def test_plan_mode_executor_rejects_subagent_manage():
    """The worker executor independently rejects subagent_manage in Plan mode."""
    from agent_backend.app.worker import _plan_mode_tool_executor

    class Client:
        def __init__(self):
            self.calls = []

        def call_tool(self, name, args):
            self.calls.append((name, args))
            return {"ok": True}

    client = Client()
    result = _plan_mode_tool_executor(
        client, "subagent_manage", {"action": "run", "role": "explorer", "task": "x"}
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
