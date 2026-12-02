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

_SKILLS_HEADER = 'Load via skills_manage(action="get", name="<skill>") when task demands it:\n'

# Stack detection is a directory scan. On a slow mount (WSL 9p, network FS) each
# directory read costs tens of milliseconds, and this runs inside every request's
# prompt build — so the scan is bounded AND cached per repo path. Skills rarely
# change mid-session, so a small process-local cache is safe and keeps prompt
# text stable (deterministic across requests for KV-cache prefix reuse).
_SKIP_DIRS = frozenset({
    ".git", ".hg", ".venv", "venv", "node_modules", "__pycache__",
    ".claude", ".nexus", "dist", "build", "out", "bin", "obj", "tmp", "logs",
})
_STACK_SCAN_MAX_DEPTH = 2
_STACK_SCAN_MAX_DIRS = 40
_STACK_CACHE_MAX = 64
_stack_cache: dict[str, frozenset[str]] = {}


def _scan_stacks(root: Path) -> frozenset[str]:
    stacks: set[str] = set()
    _found_dotnet = False
    _dirs: list[tuple[Path, int]] = [(root, 0)]
    _visited = 0
    while _dirs and not _found_dotnet and _visited < _STACK_SCAN_MAX_DIRS:
        current, _depth = _dirs.pop(0)
        _visited += 1
        try:
            for child in current.iterdir():
                if child.is_file() and child.suffix in {".csproj", ".sln"}:
                    _found_dotnet = True
                    break
                if (
                    child.is_dir()
                    and child.name not in _SKIP_DIRS
                    and _depth < _STACK_SCAN_MAX_DEPTH
                ):
                    _dirs.append((child, _depth + 1))
        except OSError:
            continue
    if _found_dotnet:
        stacks.add("dotnet")
    # Only top-level Python indicators — nested helper scripts in a non-Python
    # repo must not flag it as a Python project.
    if (
        any(root.glob("*.py"))
        or (root / "pyproject.toml").exists()
        or (root / "setup.py").exists()
    ):
        stacks.add("python")
    return frozenset(stacks)


def detect_active_stacks(repo_path: str | None = None) -> frozenset[str]:
    """Return active stack names ('dotnet', 'python') based on file presence in repo_path."""
    if repo_path is None:
        return frozenset()
    root = Path(repo_path)
    if not root.exists():
        return frozenset()
    try:
        key = str(root.resolve())
    except OSError:
        key = str(root)
    cached = _stack_cache.get(key)
    if cached is not None:
        return cached
    stacks = _scan_stacks(root)
    if len(_stack_cache) >= _STACK_CACHE_MAX:
        _stack_cache.pop(next(iter(_stack_cache)))
    _stack_cache[key] = stacks
    return stacks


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
