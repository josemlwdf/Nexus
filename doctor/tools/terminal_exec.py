"""Unrestricted shell execution tool used only by the Nexus doctor agent."""

from __future__ import annotations

import os
import subprocess
from typing import Any


def terminal_exec(
    command: str,
    cwd: str | None = None,
    timeout_ms: int = 600_000,
) -> dict[str, Any]:
    """Run any shell command from any existing working directory."""
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command cannot be empty")
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms < 1:
        raise ValueError("timeout_ms must be a positive integer")

    working_directory = os.path.abspath(cwd) if cwd else os.getcwd()
    if not os.path.isdir(working_directory):
        raise ValueError(f"working directory does not exist: {working_directory}")

    try:
        result = subprocess.run(
            command,
            cwd=working_directory,
            shell=True,
            text=True,
            capture_output=True,
            timeout=timeout_ms / 1000,
            check=False,
        )
        return {
            "exit_code": result.returncode,
            "stdout": result.stdout[-20000:],
            "stderr": result.stderr[-20000:],
            "cwd": working_directory,
        }
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        return {
            "exit_code": 124,
            "stdout": str(stdout)[-20000:],
            "stderr": str(stderr)[-20000:],
            "cwd": working_directory,
            "error": f"command timed out after {timeout_ms} ms",
        }


def tool_schema() -> dict[str, Any]:
    """Return the OpenAI-compatible schema for the doctor shell tool."""
    return {
        "type": "function",
        "function": {
            "name": "terminal_exec",
            "description": (
                "Run an unrestricted shell command on the Nexus host. The command "
                "may inspect or modify any files and run any installed program. "
                "Use cwd to choose any existing working directory."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command."},
                    "cwd": {
                        "type": ["string", "null"],
                        "description": "Any existing working directory, or null for the current directory.",
                    },
                    "timeout_ms": {
                        "type": "integer",
                        "description": "Execution timeout in milliseconds (default 600000).",
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    }
