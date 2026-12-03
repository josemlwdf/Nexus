"""Loading of role-specific agent prompts and tool instruction modules."""

from __future__ import annotations

from pathlib import Path

_REQUIRED_PROMPT_SECTIONS = frozenset({"agent", "plan"})
# Optional sections delivered on demand as separate system messages once the
# matching tool is discovered or promoted. The suffix is the tool name.
_MODULE_SECTION_PREFIX = "module:"


def _load_prompt_sections(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Return the role prompts and the tool instruction modules in *path*."""
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Unable to load agent prompts from {path}: {exc}") from exc

    sections: dict[str, list[str]] = {}
    modules: dict[str, list[str]] = {}
    current: str | None = None
    current_module: str | None = None

    for line in content.splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
            current = None
            current_module = None
            if heading in _REQUIRED_PROMPT_SECTIONS:
                if heading in sections:
                    raise ValueError(
                        f"Malformed agent prompts in {path}: duplicate {heading} section"
                    )
                current = heading
                sections[current] = []
            elif heading.startswith(_MODULE_SECTION_PREFIX):
                tool_name = heading[len(_MODULE_SECTION_PREFIX):].strip()
                if not tool_name:
                    raise ValueError(
                        f"Malformed agent prompts in {path}: module section without a tool name"
                    )
                if tool_name in modules:
                    raise ValueError(
                        f"Malformed agent prompts in {path}: duplicate module {tool_name}"
                    )
                current_module = tool_name
                modules[current_module] = []
        elif current is not None:
            sections[current].append(line)
        elif current_module is not None:
            modules[current_module].append(line)
    missing = _REQUIRED_PROMPT_SECTIONS - sections.keys()
    if missing:
        raise ValueError(
            f"Malformed agent prompts in {path}: missing section(s) {', '.join(sorted(missing))}"
        )
    result: dict = {name: "\n".join(lines).strip() for name, lines in sections.items()}
    result_modules: dict = {
        name: "\n".join(lines).strip() for name, lines in modules.items()
    }
    empty: list = [name for name, prompt in result.items() if not prompt]
    empty.extend(
        f"module:{name}" for name, prompt in result_modules.items() if not prompt
    )
    if empty:
        raise ValueError(
            f"Malformed agent prompts in {path}: empty section(s) {', '.join(empty)}"
        )
    return result, result_modules


def load_agent_prompts(config_path: str) -> dict[str, str]:
    """Load the required per-mode sections beside the config file."""
    path = Path(config_path).resolve().parent / "prompts" / "prompts.md"
    prompts, _ = _load_prompt_sections(path)
    return prompts


def load_tool_instruction_modules(config_path: str) -> dict[str, str]:
    """Load the on-demand instruction modules (tool name -> section text)."""
    path = Path(config_path).resolve().parent / "prompts" / "prompts.md"
    _, modules = _load_prompt_sections(path)
    return modules
