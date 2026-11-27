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


def _resolve_handy_root(handy_config: dict[str, Any]) -> tuple[Path | None, str | None]:
    """Derive the handy-coder root directory directly from the MCP config entry."""
    args = handy_config.get("args") or []
    if not isinstance(args, list) or not args:
        return None, "No args configured for handy-coder in config.json"

    script_arg = next((str(a) for a in args if not str(a).startswith("-")), None)
    if not script_arg:
        return None, "Could not find handy-coder script path in config args"

    root = Path(script_arg).expanduser().parent
    if not root.is_dir():
        return None, f"Configured handy-coder directory does not exist: {root}"

    return root.resolve(), None


def py_compile_check(
    nexus_root: str | None = None,
    handy_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run py_compile on all application Python files in handy-coder and nexus.

    Parameters
    ----------
    nexus_root:   Path to the Nexus project root (defaults to doctor's grandparent).
    handy_config: The MCP handy-coder config dict (``{"command": ..., "args": [...]}``
                  as returned by ``load_doctor_config``).

    Returns
    -------
    {
      "python": sys.executable,
      "projects": {
        "nexus":        {"root": str, "errors": {file: msg}},
        "handy_coder":  {"root": str | None, "errors": {file: msg},
                         "unreachable": bool},
      },
      "total_files": int,
      "total_errors": int,
    }
    """
    # --- Resolve roots ---
    nexus_path = Path(nexus_root).resolve() if nexus_root else Path(__file__).resolve().parents[2]
    handy_path, handy_reason = _resolve_handy_root(handy_config or {})

    results: dict[str, Any] = {
        "python": sys.executable,
        "projects": {},
        "total_files": 0,
        "total_errors": 0,
    }

    for label, root, reason in [
        ("nexus",       nexus_path, None if nexus_path.is_dir() else f"Nexus root does not exist: {nexus_path}"),
        ("handy_coder", handy_path, handy_reason),
    ]:
        if root is None or reason is not None:
            results["projects"][label] = {
                "root": None,
                "errors": {},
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
                "Detect the handy-coder installation path from the MCP config, "
                "enumerate all application Python files (excluding tests, .venv, "
                "__pycache__, etc.) for both handy-coder and nexus, run py_compile "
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
