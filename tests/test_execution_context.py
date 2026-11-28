from agent_backend.app.agent.execution_context import select_instruction_modules, select_task_tools
import agent_backend.app.agent.loop as loop


def test_instruction_selection_keeps_safeguards_and_adds_relevant_modules():
    prompt = """ROLE\nAgent\nCORE RULES\nNever invent tools.\nGOAL RULES\nTrack criteria.\nTASK CONTEXT MANAGEMENT\nUpdate context.\nSUBAGENT RULES\nVerify child evidence.\nASYNC EXECUTION\nWait for children.\nCOMMUNICATION RULES\nReport blockers.\nCORE LOOP\nExecute safely."""
    simple = select_instruction_modules(prompt, task_text="read one file", mode="agent")
    assert "Never invent tools." in simple
    assert "Track criteria." in simple
    assert "Report blockers." in simple
    assert "Update context." not in simple
    assert "Wait for children." not in simple

    complex_task = select_instruction_modules(
        prompt, task_text="Implement several independent changes and verify them", mode="agent"
    )
    assert "Update context." in complex_task
    assert "Verify child evidence." not in complex_task
    assert "Wait for children." not in complex_task

    with_subagents = select_instruction_modules(
        prompt,
        task_text="Implement several independent changes and verify them",
        mode="agent",
        has_spawned_subagents=True,
    )
    assert "Update context." in with_subagents
    assert "Verify child evidence." in with_subagents
    assert "Wait for children." in with_subagents

    with_subagent_context = select_instruction_modules(
        prompt,
        task_text="Implement several independent changes and verify them",
        mode="agent",
        task_context={"subagents": [{"id": "sub-1"}]},
    )
    assert "Verify child evidence." in with_subagent_context
    assert "Wait for children." in with_subagent_context

    multiagent_task = select_instruction_modules(
        prompt, task_text="read one file", mode="multiagent"
    )
    assert "Verify child evidence." in multiagent_task
    assert "Wait for children." in multiagent_task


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
    assert "get_capabilities" in names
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
    assert "mcp_nexus_native_get_capabilities" in names
    assert "mcp_nexus_native_get_tool_details" in names
    system = observed["messages"][0]["content"]
    assert "Never guess tools." in system
    assert "Track completion." in system
    assert "Update durable task notes." not in system
    assert "Report blockers." in system
