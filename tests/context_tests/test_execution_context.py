from agent_backend.app.agent.execution_context import (
    select_instruction_modules,
    select_task_tools,
    select_tool_instruction_modules,
)
import agent_backend.app.agent.loop as loop


def test_instruction_selection_keeps_safeguards_and_adds_relevant_modules():
    prompt = """ROLE\nAgent\nCORE RULES\nNever invent tools.\nGOAL RULES\nTrack criteria.\nTASK CONTEXT MANAGEMENT\nUpdate context.\nCOMMUNICATION RULES\nReport blockers.\nCORE LOOP\nExecute safely."""
    simple = select_instruction_modules(prompt, task_text="read one file", mode="agent")
    assert "Never invent tools." in simple
    assert "Track criteria." in simple
    assert "Report blockers." in simple
    assert "Update context." not in simple

    complex_task = select_instruction_modules(
        prompt, task_text="Implement several independent changes and verify them", mode="agent"
    )
    assert "Update context." in complex_task


def test_tool_instruction_modules_require_promotion_and_registration():
    modules = {"git_manage": "GIT MODULE", "subagent_manage": "SUBAGENT MODULE"}
    registered = frozenset({"git_manage", "subagent_manage"})

    assert select_tool_instruction_modules(frozenset(), registered, modules) == []
    assert select_tool_instruction_modules(
        frozenset({"git_manage"}), registered, modules
    ) == ["GIT MODULE"]
    # Fixed order regardless of the promotion order.
    assert select_tool_instruction_modules(
        frozenset({"subagent_manage", "git_manage"}), registered, modules
    ) == ["GIT MODULE", "SUBAGENT MODULE"]
    # A promoted tool that is not registered in this runtime yields nothing.
    assert select_tool_instruction_modules(
        frozenset({"git_manage"}), frozenset({"subagent_manage"}), modules
    ) == []
    # A missing module text yields nothing.
    assert select_tool_instruction_modules(
        frozenset({"git_manage"}), registered, {}
    ) == []


def test_tool_selection_matches_current_task_and_keeps_capability_discovery():
    tools = [
        {"type": "function", "function": {"name": "read_files", "description": "Read project files"}},
        {"type": "function", "function": {"name": "git_commit", "description": "Create a Git commit"}},
        {"type": "function", "function": {"name": "get_capabilities", "description": "Discover available actions"}},
        {"type": "function", "function": {"name": "get_tool_details", "description": "Get details for a discovered tool"}},
    ]
    selected = select_task_tools(tools, task_text="Read project files")
    names = [item["function"]["name"] for item in selected]
    assert "read_files" in names
    assert "git_commit" not in names
    # get_capabilities is deferred (Tier-2, discoverable on demand); core
    # workspace + schema-lookup tools stay selected.
    assert "get_tool_details" in names


def test_agent_request_uses_selected_schemas_and_instruction_modules(monkeypatch):
    observed = {}

    def completion(**kwargs):
        observed.update(kwargs)
        return {"choices": [{"message": {"content": "file read"}}]}

    monkeypatch.setattr(loop, "completion", completion)
    prompt = """ROLE\nAgent\nCORE RULES\nNever guess tools.\nGOAL RULES\nTrack completion.\nTASK CONTEXT MANAGEMENT\nUpdate durable task notes.\nCOMMUNICATION RULES\nReport blockers."""
    result = loop.run_agent_loop(
        prompt="Read project files",
        history=[{"role": "user", "content": "Read project files"}],
        mode="agent", agent_prompt=prompt,
        mcp_tool_schemas=[
            {"server": "local", "name": "read_files", "description": "Read project files", "inputSchema": {"type": "object"}},
            {"server": "local", "name": "deploy_service", "description": "Deploy a service", "inputSchema": {"type": "object"}},
            {"server": "nexus-native", "name": "get_capabilities", "description": "Discover available actions", "inputSchema": {"type": "object"}},
            {"server": "nexus-native", "name": "get_tool_details", "description": "Get details for a discovered tool", "inputSchema": {"type": "object"}},
        ],
        tool_executor=lambda *_args: {},
    )
    names = [item["function"]["name"] for item in observed["tools"]]
    assert result["status"] == "completed"
    assert "mcp_local_read_files" in names
    assert "mcp_local_deploy_service" not in names
    # get_capabilities is Tier-2 (deferred) and advertised via AVAILABLE ON
    # DEMAND, not the tools[] surface; get_tool_details stays Tier-1.
    assert "get_capabilities" not in names
    assert "get_tool_details" in names
    system = observed["messages"][0]["content"]
    assert "get_capabilities" in system
    assert "Never guess tools." in system
    assert "Track completion." in system
    # update_task_context is deferred, so a simple read-only task does not pay
    # for its instruction module.
    assert "Update durable task notes." not in system
    assert "Report blockers." in system


def test_git_module_sent_as_separate_system_message_only_when_promoted(monkeypatch):
    requests: list = []

    def completion(**kwargs):
        requests.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", completion)
    modules = {"git_manage": "GIT MODULE TEXT", "subagent_manage": "SUBAGENT MODULE TEXT"}
    schemas = [
        {"server": "nexus-native", "name": name, "inputSchema": {"type": "object"}}
        for name in ("read_files", "get_tool_details", "git_manage", "subagent_manage")
    ]
    # A non-git request has no git module in any system message.
    loop.run_agent_loop(
        prompt="fix the parser",
        history=[{"role": "user", "content": "fix the parser"}],
        mode="agent",
        agent_prompt="ROLE\nAgent\nCORE RULES\nBe direct.",
        tool_instruction_modules=modules,
        mcp_tool_schemas=schemas,
    )
    system_blocks = [
        str(item.get("content"))
        for item in requests[0]["messages"]
        if item.get("role") == "system"
    ]
    assert not any("GIT MODULE TEXT" in block for block in system_blocks)
    assert not any("SUBAGENT MODULE TEXT" in block for block in system_blocks)

    # A git request brings the Git workflow as its own system message.
    loop.run_agent_loop(
        prompt="commit all changes",
        history=[{"role": "user", "content": "commit all changes"}],
        mode="agent",
        agent_prompt="ROLE\nAgent\nCORE RULES\nBe direct.",
        tool_instruction_modules=modules,
        mcp_tool_schemas=schemas,
    )
    system_messages = [
        item for item in requests[1]["messages"] if item.get("role") == "system"
    ]
    assert any(item["content"] == "GIT MODULE TEXT" for item in system_messages)
    assert not any("SUBAGENT MODULE TEXT" in item["content"] for item in system_messages)
    # The core prompt no longer carries the workflow text.
    assert "GIT MODULE TEXT" not in system_messages[0]["content"]


def test_subagent_module_appears_after_get_tool_details_discovery(monkeypatch):
    requests: list = []
    calls = 0

    def completion(**kwargs):
        nonlocal calls
        requests.append(kwargs)
        calls += 1
        if calls == 1:
            return {"choices": [{"message": {"role": "assistant", "tool_calls": [{
                "id": "details", "type": "function",
                "function": {
                    "name": "get_tool_details",
                    "arguments": '{"tool_name": "subagent_manage"}',
                },
            }]}}]}
        return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(loop, "completion", completion)
    modules = {"subagent_manage": "SUBAGENT MODULE TEXT"}
    result = loop.run_agent_loop(
        prompt="inspect the workspace",
        history=[{"role": "user", "content": "inspect the workspace"}],
        mode="agent",
        agent_prompt="ROLE\nAgent\nCORE RULES\nBe direct.",
        tool_instruction_modules=modules,
        mcp_tool_schemas=[
            {"server": "nexus-native", "name": name, "inputSchema": {"type": "object"}}
            for name in ("read_files", "get_tool_details", "subagent_manage")
        ],
        tool_executor=lambda *_args: {"tool_name": "subagent_manage"},
    )
    assert result["status"] == "completed"
    assert not any(
        item.get("role") == "system" and "SUBAGENT MODULE TEXT" == item.get("content")
        for item in requests[0]["messages"]
    )
    assert any(
        item.get("role") == "system" and "SUBAGENT MODULE TEXT" == item.get("content")
        for item in requests[-1]["messages"]
    )
