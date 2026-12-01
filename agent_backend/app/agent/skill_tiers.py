"""Skill tier definitions for system-prompt injection."""

from __future__ import annotations

from pathlib import Path

# Tier 1: always baked into system prompt; never appear in the skills index.
SKILL_TIER_1_INLINE: frozenset[str] = frozenset({"caveman", "implement"})

# Tier 2A: always indexed — compact 1-line index, fetch via skills_manage.
SKILL_TIER_2A: dict[str, str] = {
    "batched-test-failure-reporting": "group and triage multi-test failures",
    "codebase-design": "structural design and architecture review",
    "diagnosing-bugs": "root-cause evidence workflow for non-obvious defects",
    "improve-codebase-architecture": "architectural refactoring",
    "plan": "multi-phase planning for complex tasks",
    "research": "deep codebase investigation",
}

# Tier 2B: stack-gated — only listed when matching files found in repo.
SKILL_TIER_2B_DOTNET: dict[str, str] = {
    "analyzing-dotnet-performance": "profiling and perf diagnostics for .NET",
    "dotnet-tests": ".NET test authoring and runner patterns",
    "dotnet-webapi": "ASP.NET Web API patterns and conventions",
}

SKILL_TIER_2B_PYTHON: dict[str, str] = {
    "python-fact-grounded-coding": "fact-grounded Python implementation patterns",
}

# Tier 3: hidden — never in agent index; user-only.
SKILL_TIER_3_HIDDEN: frozenset[str] = frozenset(
    {"grill-me", "handoff", "skill-authoring-optimizer"}
)

_SKILLS_HEADER = 'Load via skills_manage(action="retrieve", name="<skill>") when task demands it:\n'


def detect_active_stacks(repo_path: str | None = None) -> frozenset[str]:
    """Return active stack names ('dotnet', 'python') based on file presence in repo_path."""
    if repo_path is None:
        return frozenset()
    root = Path(repo_path)
    if not root.exists():
        return frozenset()
    stacks: set[str] = set()
    if any(root.glob("**/*.csproj")) or any(root.glob("**/*.sln")):
        stacks.add("dotnet")
    # Only check top-level indicators to avoid matching incidental Python files in non-Python repos.
    if (
        any(root.glob("*.py"))
        or (root / "pyproject.toml").exists()
        or (root / "setup.py").exists()
    ):
        stacks.add("python")
    return frozenset(stacks)


def build_skills_index(repo_path: str | None = None) -> str:
    """Return compact skills index string for injection into system prompt.

    Includes always-indexed Tier 2A skills plus stack-gated Tier 2B skills
    for detected stacks. Returns empty string if no skills to index.
    """
    entries: dict[str, str] = dict(SKILL_TIER_2A)
    stacks = detect_active_stacks(repo_path)
    if "dotnet" in stacks:
        entries.update(SKILL_TIER_2B_DOTNET)
    if "python" in stacks:
        entries.update(SKILL_TIER_2B_PYTHON)
    lines = [f"- {name}: {desc}" for name, desc in sorted(entries.items())]
    if not lines:
        return ""
    return "SKILLS INDEX\n" + _SKILLS_HEADER + "\n".join(lines)
