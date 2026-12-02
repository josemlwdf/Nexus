"""Tests verifying consistency between prompts.md and tool schemas."""

from pathlib import Path

import pytest


PROMPTS_MD = Path(__file__).parent.parent / "prompts" / "prompts.md"
GIT_MANAGE_PY = (
    Path(__file__).parent.parent
    / "agent_backend/app/tools/lib/git_management/git_manage/git_manage.py"
)


def _prompts_text() -> str:
    return PROMPTS_MD.read_text(encoding="utf-8")


def test_set_thinking_level_not_in_prompts_md():
    assert "set_thinking_level" not in _prompts_text(), (
        "prompts.md still references removed set_thinking_level tool"
    )


def test_git_manage_registry_description_uses_canonical_workflow():
    """The registry description must align with the canonical pre-commit flow
    (diff(mode='both') -> commit(stage_all=true, diff_reviewed=true)) and must
    not instruct the contradictory diff(mode='staged') pre-commit review."""
    from agent_backend.app.agent.native_tool_registry import NATIVE_TOOL_REGISTRY

    git_manage_key = next(
        (k for k in NATIVE_TOOL_REGISTRY if "git_manage" in k),
        None,
    )
    assert git_manage_key is not None, "git_manage not found in NATIVE_TOOL_REGISTRY"
    description = NATIVE_TOOL_REGISTRY[git_manage_key].get("description", "")
    assert "diff(mode='both'" in description or 'diff(mode="both"' in description, (
        "git_manage description should instruct using diff(mode='both') for pre-commit review"
    )
    assert "diff(mode='staged'" not in description and 'diff(mode="staged"' not in description, (
        "git_manage description must not contradict CORE RULES with diff(mode='staged')"
    )


def test_truncated_files_hint_contains_batch_instruction():
    source = GIT_MANAGE_PY.read_text(encoding="utf-8")
    # Verify the hint text instructs batching — look for key phrases
    assert "SINGLE" in source or "one call" in source or "single call" in source, (
        "git_manage.py truncated_files_hint should instruct batching all paths in one call"
    )


def test_prompts_md_has_staged_mode_for_precommit():
    text = _prompts_text()
    assert 'mode="staged"' in text or "mode='staged'" in text, (
        "prompts.md should reference mode='staged' or mode=\"staged\" for pre-commit review"
    )
