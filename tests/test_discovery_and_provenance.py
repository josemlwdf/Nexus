"""Focused tests for discovery-call exclusion and per-claim provenance scoping.

Split into a separate file to allow fast targeted runs without loading the
full test_goals.py suite (which triggers slow DB/integration fixtures).
"""

from __future__ import annotations

import json
import pytest

from agent_backend.app.agent.goals import (
    _attach_verification_provenance,
    _claim_candidate_records,
    _extract_relevant_tool_results,
    _DISCOVERY_META_TOOLS,
)
from agent_backend.app.agent.tool_names import DISCOVERY_META_TOOLS

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_history_with_tool_call(
    tool_name: str,
    inner_name: str | None = None,
    output: str = "ok",
    call_id: str = "call-1",
) -> list[dict]:
    """Build a minimal conversation history with one assistant tool call."""
    if inner_name:
        args_str = json.dumps({"tool_name": inner_name, "arguments": {}})
        fn_name = "mcp_handy_coder_invoke_tool"
    else:
        args_str = "{}"
        fn_name = tool_name
    return [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": call_id,
                    "function": {"name": fn_name, "arguments": args_str},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": output,
        },
    ]

def _make_exec_record(
    tool: str,
    action: str | None,
    call_id: str,
    status: str = "SUCCESS",
    result: str = "ok",
) -> dict:
    return {
        "tool_call_id": call_id,
        "tool": tool,
        "action": action,
        "arguments": {"action": action} if action else {},
        "status": status,
        "result": result,
    }

# ---------------------------------------------------------------------------
# 1. DISCOVERY_META_TOOLS exported from tool_names (canonical source)
# ---------------------------------------------------------------------------

def test_discovery_meta_tools_exported_from_tool_names():
    """DISCOVERY_META_TOOLS must be accessible from tool_names module."""
    assert isinstance(DISCOVERY_META_TOOLS, frozenset)
    assert "get_capabilities" in DISCOVERY_META_TOOLS
    assert "get_tool_details" in DISCOVERY_META_TOOLS

def test_goals_discovery_meta_tools_matches_tool_names():
    """goals._DISCOVERY_META_TOOLS must equal tool_names.DISCOVERY_META_TOOLS."""
    assert _DISCOVERY_META_TOOLS == DISCOVERY_META_TOOLS

# ---------------------------------------------------------------------------
# 2. Discovery call exclusion from _extract_relevant_tool_results
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("discovery_tool", sorted(DISCOVERY_META_TOOLS))
def test_discovery_calls_excluded_from_relevant_tool_results(discovery_tool):
    """Every discovery tool must be excluded from extracted tool results."""
    history = _make_history_with_tool_call(
        tool_name=discovery_tool,
        output=json.dumps({"tools": {}}),
        call_id="call-disc-1",
    )
    results = _extract_relevant_tool_results(history)
    tools_seen = [r["tool"] for r in results]
    assert discovery_tool not in tools_seen, (
        f"{discovery_tool!r} must not appear in relevant_tool_results"
    )

def test_discovery_call_via_invoke_tool_wrapper_excluded():
    """A get_tool_details call wrapped inside invoke_tool is also excluded."""
    history = _make_history_with_tool_call(
        tool_name="mcp_handy_coder_invoke_tool",
        inner_name="get_tool_details",
        output=json.dumps({"description": "x" * 3000}),
        call_id="call-disc-2",
    )
    results = _extract_relevant_tool_results(history)
    tools_seen = [r["tool"] for r in results]
    assert "get_tool_details" not in tools_seen

def test_actionable_calls_survive_alongside_discovery():
    """A session with both discovery and action calls: only action calls appear."""
    history = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call-disc",
                    "function": {
                        "name": "mcp_handy_coder_invoke_tool",
                        "arguments": json.dumps(
                            {"tool_name": "get_capabilities", "arguments": {}}
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-disc", "content": "{}"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call-commit",
                    "function": {
                        "name": "mcp_handy_coder_invoke_tool",
                        "arguments": json.dumps(
                            {
                                "tool_name": "git_manage",
                                "arguments": {"action": "commit", "message": "done"},
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-commit",
            "content": json.dumps({"success": True, "commit": "abc1234"}),
        },
    ]
    results = _extract_relevant_tool_results(history)
    tools_seen = [r["tool"] for r in results]
    assert "get_capabilities" not in tools_seen
    assert "git_manage" in tools_seen

# ---------------------------------------------------------------------------
# 3. Per-claim scoping via _claim_candidate_records
# ---------------------------------------------------------------------------

def test_claim_candidate_records_scopes_git_status_claim():
    """A 'git status showed' claim must only get status records."""
    execution = [
        _make_exec_record("git_manage", "status", "call-status"),
        _make_exec_record("git_manage", "commit", "call-commit"),
        _make_exec_record("create_file", None, "call-file"),
    ]
    candidates = _claim_candidate_records("git status showed clean working tree", execution)
    ids = {r["tool_call_id"] for r in candidates}
    assert "call-status" in ids
    assert "call-commit" not in ids
    assert "call-file" not in ids

def test_claim_candidate_records_scopes_commit_claim():
    """A 'changes committed' claim gets commit records only."""
    execution = [
        _make_exec_record("git_manage", "status", "call-status"),
        _make_exec_record("git_manage", "commit", "call-commit"),
        _make_exec_record("create_file", None, "call-file"),
    ]
    candidates = _claim_candidate_records("changes committed successfully", execution)
    ids = {r["tool_call_id"] for r in candidates}
    assert "call-commit" in ids
    assert "call-status" not in ids
    assert "call-file" not in ids

def test_claim_candidate_records_scopes_file_claim():
    """A 'file created' claim gets file mutation records only."""
    execution = [
        _make_exec_record("git_manage", "status", "call-status"),
        _make_exec_record("git_manage", "commit", "call-commit"),
        _make_exec_record("create_file", None, "call-file"),
    ]
    candidates = _claim_candidate_records("file created successfully", execution)
    ids = {r["tool_call_id"] for r in candidates}
    assert "call-file" in ids
    assert "call-commit" not in ids
    assert "call-status" not in ids

def test_claim_candidate_records_unknown_claim_returns_all():
    """An unrecognised claim type returns all records (safe fallback)."""
    execution = [
        _make_exec_record("git_manage", "status", "call-status"),
        _make_exec_record("git_manage", "commit", "call-commit"),
    ]
    candidates = _claim_candidate_records("everything looks great", execution)
    ids = {r["tool_call_id"] for r in candidates}
    assert ids == {"call-status", "call-commit"}

# ---------------------------------------------------------------------------
# 4. All-to-all provenance bleed prevention
# ---------------------------------------------------------------------------

def test_attach_verification_provenance_no_all_to_all_bleed():
    """Each verification claim must only receive tool_call_ids from its own family."""
    execution = [
        _make_exec_record(
            "git_manage", "status", "call-status",
            result=json.dumps({"clean": True}),
        ),
        _make_exec_record(
            "git_manage", "commit", "call-commit",
            result=json.dumps({"success": True, "commit": "abc1234"}),
        ),
        _make_exec_record("create_file", None, "call-file", result="file written"),
    ]
    claims = [
        {
            "claim": "git status showed clean working tree",
            "source": "task_context.verification",
        },
        {
            "claim": "changes committed with hash abc1234",
            "source": "task_context.verification",
        },
    ]
    attached = _attach_verification_provenance(claims, execution)
    assert len(attached) == 2

    status_ids = {
        ref["tool_call_id"]
        for ref in attached[0].get("supporting_tool_provenance", [])
    }
    assert "call-commit" not in status_ids, "commit must not appear in status claim"
    assert "call-file" not in status_ids, "file must not appear in status claim"

    commit_ids = {
        ref["tool_call_id"]
        for ref in attached[1].get("supporting_tool_provenance", [])
    }
    assert "call-status" not in commit_ids, "status must not appear in commit claim"
    assert "call-file" not in commit_ids, "file must not appear in commit claim"

# ---------------------------------------------------------------------------
# 5. Commit->status wording guard
# ---------------------------------------------------------------------------

def test_status_wording_guard_blocks_commit_as_status_evidence():
    """'git status showed clean' must not be backed by a commit call alone."""
    execution = [
        _make_exec_record(
            "git_manage",
            "commit",
            "call-commit",
            result=json.dumps({
                "success": True,
                "commit": "abc1234",
                "uncommitted_changes": {
                    "staged": [],
                    "unstaged": [],
                    "untracked_files": [],
                },
            }),
        ),
    ]
    claims = [
        {
            "claim": "git status showed clean working tree after commit",
            "source": "task_context.verification",
        },
    ]
    attached = _attach_verification_provenance(claims, execution)
    ids = {ref["tool_call_id"] for ref in attached[0].get("supporting_tool_provenance", [])}
    assert "call-commit" not in ids, "commit must not support 'git status showed' claim"

def test_status_wording_guard_allows_actual_status_call():
    """'git status showed clean' IS supported when an actual status call exists."""
    execution = [
        _make_exec_record(
            "git_manage",
            "status",
            "call-status",
            result=json.dumps({"clean": True, "branch": "main"}),
        ),
        _make_exec_record(
            "git_manage",
            "commit",
            "call-commit",
            result=json.dumps({"success": True, "commit": "abc1234"}),
        ),
    ]
    claims = [
        {
            "claim": "git status showed clean working tree",
            "source": "task_context.verification",
        },
    ]
    attached = _attach_verification_provenance(claims, execution)
    ids = {ref["tool_call_id"] for ref in attached[0].get("supporting_tool_provenance", [])}
    assert "call-status" in ids, "status call must support 'git status showed' claim"
    assert "call-commit" not in ids, "commit must not bleed into status claim"

def test_status_wording_guard_non_status_wording_commit_claim_keeps_provenance():
    """A commit claim without 'status showed' wording still gets commit provenance."""
    execution = [
        _make_exec_record(
            "git_manage",
            "commit",
            "call-commit",
            result=json.dumps({"success": True, "commit": "abc1234"}),
        ),
    ]
    claims = [
        {
            "claim": "commit abc1234 was created",
            "source": "task_context.verification",
        },
    ]
    attached = _attach_verification_provenance(claims, execution)
    ids = {ref["tool_call_id"] for ref in attached[0].get("supporting_tool_provenance", [])}
    assert "call-commit" in ids, "commit claim must still get commit provenance"
