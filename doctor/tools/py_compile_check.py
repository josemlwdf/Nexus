"""py_compile syntax-check tool for the Nexus doctor agent."""
from __future__ import annotations

import os
import py_compile
import sys
from pathlib import Path
from typing import Any

# Directories / name patterns to exclude when collecting Python files
# All dot-prefixed directories are excluded by the startswith(".") check in _collect_py_files.
_EXCLUDE_DIRS = {
    "venv", "__pycache__",
}
_EXCLUDE_NAME_PREFIXES = ("test_",)
_EXCLUDE_FILENAMES = {"conftest.py"}


def _collect_py_files(root: Path) -> list[Path]:
    """Recursively collect application Python files, skipping test/venv dirs."""
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune excluded directories in-place (os.walk respects this)
        dirnames[:] = [
            d for d in dirnames
            if d not in _EXCLUDE_DIRS and not d.startswith(".")
        ]
        for name in filenames:
            if not name.endswith(".py"):
                continue
            if name in _EXCLUDE_FILENAMES:
                continue
            if any(name.startswith(p) for p in _EXCLUDE_NAME_PREFIXES):
                continue
            files.append(Path(dirpath) / name)
    return sorted(files)

def py_compile_check(
    nexus_root: str | None = None,
    handy_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run py_compile on all application Python files in the nexus project.

    Parameters
    ----------
    nexus_root:   Path to the Nexus project root (defaults to doctor's grandparent).

    Returns
    -------
    {
      "python": sys.executable,
      "projects": {
        "nexus":        {"root": str, "errors": {file: msg}},
        "nexus_mcp":    {"root": str | None, "errors": {file: msg},
                         "unreachable": bool},
      },
      "total_files": int,
      "total_errors": int,
    }
    """
    # --- Resolve roots ---
    nexus_path = Path(nexus_root).resolve() if nexus_root else Path(__file__).resolve().parents[2]

    results: dict[str, Any] = {
        "python": sys.executable,
        "projects": {},
        "total_files": 0,
        "total_errors": 0,
    }

    # --- Resolve nexus_mcp root from handy_config ---
    handy_args = (handy_config or {}).get("args") or []
    handy_entry = Path(handy_args[0]).resolve() if handy_args else None
    if not handy_args:
        handy_root = None
        handy_reason = "No args configured for nexus_mcp"
    elif handy_entry and not handy_entry.exists():
        handy_root = None
        handy_reason = f"Entry point does not exist: {handy_entry}"
    else:
        handy_root = handy_entry.parent if handy_entry else None
        handy_reason = None

    for label, root, reason in [
        ("nexus",       nexus_path, None if nexus_path.is_dir() else f"Nexus root does not exist: {nexus_path}"),
        ("nexus_mcp",   handy_root, handy_reason),
    ]:
        if root is None or reason is not None:
            results["projects"][label] = {
                "root": None,
                "errors": {},
                "files": [],
                "unreachable": True,
                "unreachable_reason": reason or "Path could not be resolved from config",
            }
            continue

        try:
            py_files = _collect_py_files(root)
        except OSError as exc:
            results["projects"][label] = {
                "root": str(root),
                "errors": {},
                "files": [],
                "unreachable": True,
                "unreachable_reason": f"Cannot walk directory: {exc}",
            }
            continue
        errors: dict[str, str] = {}

        for f in py_files:
            try:
                py_compile.compile(str(f), doraise=True)
            except py_compile.PyCompileError as exc:
                errors[str(f)] = str(exc)

        results["projects"][label] = {
            "root": str(root),
            "errors": errors,
            "files": [str(f) for f in py_files],
            "unreachable": False,
        }
        results["total_files"] += len(py_files)
        results["total_errors"] += len(errors)

    return results


def tool_schema() -> dict[str, Any]:
    """Return the OpenAI-compatible schema for the py_compile_check tool."""
    return {
        "type": "function",
        "function": {
            "name": "py_compile_check",
            "description": (
                "Detect the nexus MCP installation path from the MCP config, "
                "enumerate all application Python files (excluding tests, .venv, "
                "__pycache__, etc.) for the nexus project, run py_compile "
                "on each file, and return the full file lists and any syntax errors found."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    }
