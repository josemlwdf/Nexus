"""Payload dedup, git_state caps, rename normalization, schema/description fixes."""

from __future__ import annotations

import json
import subprocess
import uuid

import pytest

from agent_backend.app.agent import loop as agent_loop
from agent_backend.app.agent.toolset_tiers import (
    GIT_ADVANCED_ACTIONS,
    GIT_CORE_ACTIONS,
    has_advanced_git_intent,
    scope_git_schema,
)
from agent_backend.app.tools.lib.utils import git_state as gs
from agent_backend.app.tools.lib.utils.tool_router import _brief


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    import agent_backend.app.tools.lib.utils.support as support

    monkeypatch.setattr(support, "ROOT", tmp_path)
    monkeypatch.setattr(support, "SESSION_ID", f"test-payload-{uuid.uuid4().hex[:8]}")
    for cmd in (
        ["git", "init"],
        ["git", "config", "user.email", "t@t.com"],
        ["git", "config", "user.name", "T"],
        ["git", "config", "core.autocrlf", "false"],
    ):
        subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True)
    return tmp_path


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _dirty_repo(repo, n=138):
    for i in range(n):
        d = repo / f"pkg{i % 9}"
        d.mkdir(exist_ok=True)
        (d / f"module_{i}.py").write_text("".join(f"line {j}\n" for j in range(30)))
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    for i in range(n):
        p = repo / f"pkg{i % 9}" / f"module_{i}.py"
        p.write_text(p.read_text() + "".join(f"added {j}\n" for j in range(12)))


def test_large_repo_diff_is_compact_and_deduplicated(repo):
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    _dirty_repo(repo)
    result = git_manage(action="diff", mode="both", include_status=True)
    size = len(json.dumps(result))
    assert size < 14_000, size
    status = result["status"]
    assert status["modified_count"] == 138
    # counts only: no second copy of every path
    assert not any(isinstance(v, list) for v in status.values())
    assert "risky_lines" not in result and "risk_details" not in result


def test_155_file_digest_fits_token_budget_and_reports_real_totals(repo):
    from agent_backend.app.agent.context import estimate_tokens
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    _dirty_repo(repo, n=155)
    result = git_manage(action="diff", mode="both", include_status=True)

    tokens = estimate_tokens([{"role": "tool", "content": json.dumps(result)}])
    assert tokens <= 2_600, tokens
    # 12 added lines per file, no deletions: real diff totals, not file sizes.
    assert (result["additions"], result["deletions"]) == (155 * 12, 0)
    assert "+1860/-0" in result["stdout"].splitlines()[0]
    # risky lines are never duplicated into stdout
    assert "  ! L" not in result["stdout"]


def test_hunk_headers_are_unique_ordered_and_capped():
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import (
        _section_hunk_headers,
    )

    section = "\n".join(
        f"@@ -{n},1 +{n},2 @@ {ctx}"
        for n, ctx in enumerate(["def a():", "def a():", "def b():", "", "def c():", "def d():"])
    )
    assert _section_hunk_headers(section) == ["def a():", "def b():", "def c():"]


def test_large_repo_git_state_prompt_tail_is_small(repo):
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    _dirty_repo(repo)
    state = git_manage(action="status")["git_state"]
    assert state["modified_files"] == []
    assert state["modified_count"] == 138
    assert len(agent_loop._git_state_summary(state)) < 300


def test_git_state_inline_path_limit_boundary():
    def derive(n):
        return gs.derive_git_state_from_status_payload(
            {"modified": [f"f{i}.py" for i in range(n)], "staged": [], "deleted": [],
             "untracked_files": [], "branch": "main", "head": "abc", "ahead": 0, "behind": 0}
        )

    assert len(derive(15)["modified_files"]) == 15
    big = derive(16)
    assert big["modified_files"] == [] and big["modified_count"] == 16
    assert big["working_tree_clean"] is False


def test_status_normalizes_renames_to_paths(repo):
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    (repo / "old.txt").write_text("hello world\n" * 5)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    _git(repo, "mv", "old.txt", "new.txt")
    result = git_manage(action="status")
    assert result["renames"] == [{"old": "old.txt", "new": "new.txt"}]
    assert "new.txt" in result["staged"]
    assert all("->" not in p for p in result["staged"] + result["git_state"]["modified_files"])


def test_porcelain_v1_fallback_normalizes_rename_display_string():
    state = gs.derive_git_state_from_status_payload(
        {"stdout": 'R  old/a.txt -> new/a.txt\n M "sp ace.txt"\n', "branch": "main", "head": "x"}
    )
    assert state["modified_files"] == ["new/a.txt", "sp ace.txt"]


def test_add_response_has_counts_not_duplicate_arrays(repo):
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import git_manage

    _dirty_repo(repo)
    added = git_manage(action="add", all=True, diff_reviewed=True)
    # +1: the tool seeds a .gitignore on first staging
    assert added["staged_count"] == 139
    assert "safe_staging_set" not in added
    assert "files" not in added["staged_diff_summary"]
    assert added["staged_diff_summary"]["additions"] >= 138 * 12
    assert len(json.dumps(added)) < 4_000


def test_brief_never_truncates_mid_word_and_keeps_action_mapping():
    long = ("Alpha beta gamma. " * 80).strip()
    out = _brief(long)
    assert out.endswith(".") and len(out) < 800
    words = ("word " * 400).strip()
    trimmed = _brief(words)
    assert trimmed.endswith("…") and trimmed[:-1].split()[-1] == "word"
    mapped = "Run git. ACTION-TO-ARGUMENT MAPPING: " + "add: all, add_paths; " * 60
    assert _brief(mapped).endswith("add_paths;")


def test_git_manage_description_is_complete():
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import _tool_description

    text = _tool_description()
    assert " ".join(_brief(text).split()) == " ".join(text.split())


# Every parameter git_manage accepts per action must appear on that action's line.
_EXPECTED_ACTION_PARAMS = {
    "add": ["all", "add_paths", "exclude_paths", "allow_risky_paths", "risk_policy"],
    "commit": [
        "message", "stage_all", "diff_reviewed", "exclude_paths",
        "allow_risky_paths", "risk_policy",
    ],
    "diff": ["mode", "diff_paths", "diff_stat", "name_only", "include_status", "diff_cursor"],
    "log": ["count", "oneline", "decorate", "all_refs", "path_regex"],
    "unstage": ["add_paths"],
}


def _action_lines(description: str) -> dict[str, str]:
    import re

    lines = {}
    for line in description.split("\n"):
        match = re.match(r"^\s+([a-z_]+)\s+\u2014", line)
        if match:
            lines[match.group(1)] = line
    return lines


def test_published_git_description_is_not_truncated_and_lists_all_params():
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import _tool_description
    from agent_backend.app.tools.lib.utils.tool_router import _published_description

    published = _published_description("git_manage", _tool_description())
    assert len(published) > 1500  # audited bug: hard cut at 743 characters
    lines = _action_lines(published)
    for action, params in _EXPECTED_ACTION_PARAMS.items():
        for param in params:
            assert param in lines[action], (action, param)
    assert {"diff", "log", "init"} <= set(lines)


def test_core_scoped_description_matches_action_enum():
    from agent_backend.app.tools.lib.git_management.git_manage.git_manage import _tool_description

    schema = _git_schema()
    schema["function"]["description"] = _tool_description()
    scoped = scope_git_schema([schema], advanced=False)[0]["function"]["description"]
    lines = _action_lines(scoped)
    assert set(lines) == set(GIT_CORE_ACTIONS)
    assert "init" not in scoped.split("ACTION-TO-ARGUMENT")[0]
    assert "Review before commit" in scoped  # prose after the mapping survives
    assert "commit" in lines and "stage_all" in lines["commit"]
    assert "  init " in _tool_description()  # source description is not mutated


def test_policy_rejections_do_not_trigger_tool_details():
    for code in ("validation_failed", "staging_blocked", "duplicate_failed_call"):
        assert not agent_loop._is_target_validation_error({"error_code": code})
    assert agent_loop._is_target_validation_error({"error_code": "invalid_argument"})
    # already carries its schema -> no second copy
    assert not agent_loop._is_target_validation_error(
        {"error_code": "invalid_argument", "parameter_schema": {"type": "object"}}
    )


def test_schema_in_request_detection():
    tools = [{"type": "function", "function": {"name": "git_manage"}}]
    assert agent_loop._schema_in_request("git_manage", tools)
    assert agent_loop._schema_in_request("mcp_nexus_native_git_manage", tools)
    assert not agent_loop._schema_in_request("code_intel", tools)


def _git_schema():
    all_actions = list(GIT_CORE_ACTIONS + GIT_ADVANCED_ACTIONS)
    return {
        "type": "function",
        "function": {
            "name": "git_manage",
            "description": "d",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"enum": all_actions},
                    "message": {"type": "string"},
                    "remote": {"type": "string"},
                    "refs": {"type": "array"},
                },
                "required": ["action"],
            },
        },
    }


def test_core_git_schema_hides_advanced_actions_without_mutating_input():
    original = _git_schema()
    scoped = scope_git_schema([original], advanced=False)[0]
    props = scoped["function"]["parameters"]["properties"]
    assert props["action"]["enum"] == list(GIT_CORE_ACTIONS)
    assert "remote" not in props and "refs" not in props and "message" in props
    assert len(original["function"]["parameters"]["properties"]["action"]["enum"]) == 15
    assert scope_git_schema([original], advanced=True)[0] is original


def test_advanced_intent_keywords():
    assert has_advanced_git_intent({"push", "it"})
    assert has_advanced_git_intent({"rebase"})
    assert not has_advanced_git_intent({"commit", "all", "changes"})
