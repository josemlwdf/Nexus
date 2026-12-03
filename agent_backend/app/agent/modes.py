"""Conversation modes.

Nexus supports exactly two conversation modes:

* ``agent`` — a normal coding agent that executes directly and may optionally
  delegate work to in-process subagents via the deferred ``subagent_manage`` tool.
* ``plan`` — a read-only planning agent that writes ``plan.md`` and switches to
  agent mode after user approval.

The process-spawning "multiagent" orchestrator mode no longer exists.
"""

from __future__ import annotations

VALID_MODES: frozenset[str] = frozenset({"agent", "plan"})
DEFAULT_MODE: str = "agent"


def is_valid_mode(value: object) -> bool:
    """Return whether *value* is a supported conversation mode."""
    return isinstance(value, str) and value in VALID_MODES
