"""Loading of role-specific agent prompts."""

from __future__ import annotations

from pathlib import Path


def load_agent_prompts(config_path: str) -> dict[str, str]:
    """Load required main-agent and subagent sections beside the config file."""
    path = Path(config_path).resolve().parent / "prompts" / "prompts.md"
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Unable to load agent prompts from {path}: {exc}") from exc

    sections: dict[str, list[str]] = {}
    current: str | None = None
    
    for line in content.splitlines():
        if line.startswith("# ") or line.startswith("## "):
            heading = line[3:].strip()
            if heading in {"main_agent", "subagent"}:
                if heading in sections:
                    raise ValueError(f"Malformed agent prompts in {path}: duplicate {heading} section")
                current = heading
                sections[current] = []
            else:
                current = None
        elif current is not None:
            sections[current].append(line)
    missing = {"main_agent", "subagent"} - sections.keys()
    if missing:
        raise ValueError(f"Malformed agent prompts in {path}: missing section(s) {', '.join(sorted(missing))}")
    result = {name: "\n".join(lines).strip() for name, lines in sections.items()}
    empty = [name for name, prompt in result.items() if not prompt]
    if empty:
        raise ValueError(f"Malformed agent prompts in {path}: empty section(s) {', '.join(empty)}")
    return result
