#!/usr/bin/env python3
"""One-time patch: replaces _maybe_auto_record_context in loop.py.

Run from repo root:
    python tests/scripts/patch_loop.py
"""
import sys
from pathlib import Path

LOOP_PATH = Path("agent_backend/app/agent/loop.py")

START_MARKER = "def _maybe_auto_record_context("
END_MARKER = "def _reconcile_available_tool_blockers("

NEW_BODY = """
def _maybe_auto_record_context(
    tool_name: str,
    result: dict | Any,
    active_context: dict[str, Any],
    *,
    failed: bool,
    tool_arguments: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    \"\"\"Return a context patch dict when the tool outcome warrants auto-recording.

    Patches fields that are otherwise frequently missed:
    - Persistent tool failures -> blockers
    - File write / commit successes -> files_changed
    - successful ``git_manage status`` -> git_state snapshot (replace semantics)
    - successful mutating ``git_manage`` actions -> invalidate git_state
    - on status or mutation, strip ephemeral Git facts from project_facts

    For ``git_manage`` commit calls, committed file paths are sourced directly
    from ``result[\"staged_diff_summary\"][\"files\"]`` so that ``files_changed``
    is populated automatically without requiring a manual ``update_task_context``
    call.
    Returns None when no auto-patch is needed.
    \"\"\"
    from .tools.task_context import (
        GIT_MUTATING_ACTIONS,
        _strip_ephemeral_git_facts,
        parse_git_state_from_status,
    )
    if not isinstance(result, dict):
        result: dict = {\"result\": result}
    patch: dict[str, Any] = {}
    if failed:
        if isinstance(result, dict) and (
            result.get(\"error_code\") == \"capability_category_not_a_tool\"
            or \"is a capability category, not a runtime tool\"
            in str(result.get(\"error\") or \"\")
        ):
            return None
        error_msg = str(result.get(\"error\") or result.get(\"message\") or \"\")
        if error_msg:
            blocker = f\"{tool_name}: {error_msg[:200]}\"
            existing = list(active_context.get(\"blockers\") or [])
            if blocker not in existing:
                patch[\"blockers\"] = existing + [blocker]
    else:
        _args = tool_arguments or {}
        _action = str(_args.get(\"action\") or _args.get(\"operation\") or \"\").casefold()
        _is_git = tool_name.casefold() == \"git_manage\"

        if _is_git and _action == \"status\":
            # --- Step 2: replace git_state snapshot ---
            snapshot = parse_git_state_from_status(result)
            patch[\"git_state\"] = snapshot
            # --- Step 4: strip stale ephemeral Git facts from project_facts ---
            existing_facts = list(active_context.get(\"project_facts\") or [])
            cleaned_facts = _strip_ephemeral_git_facts(existing_facts)
            if len(cleaned_facts) != len(existing_facts):
                patch[\"project_facts\"] = cleaned_facts

        elif _is_git and _action in GIT_MUTATING_ACTIONS:
            # --- Step 3: invalidate git_state on mutating actions ---
            if active_context.get(\"git_state\") is not None:
                patch[\"git_state\"] = None
            # Strip ephemeral Git facts after mutation too
            existing_facts = list(active_context.get(\"project_facts\") or [])
            cleaned_facts = _strip_ephemeral_git_facts(existing_facts)
            if len(cleaned_facts) != len(existing_facts):
                patch[\"project_facts\"] = cleaned_facts
            # For commits, also populate files_changed from staged_diff_summary
            if _action in {\"commit\", \"create_commit\"}:
                commit_paths = _extract_paths_from_staged_diff_summary(result)
                if commit_paths:
                    existing_changed = list(active_context.get(\"files_changed\") or [])
                    new_paths: list = [p for p in commit_paths if p not in existing_changed]
                    if new_paths:
                        patch[\"files_changed\"] = existing_changed + new_paths

        elif any(
            kw in tool_name.casefold() for kw in (\"write\", \"commit\", \"create\", \"move\")
        ):
            # Heuristic fallback: scrape path-like strings from the result JSON.
            paths = re.findall(
                r\"[^\\s\\\"']+\\.[\\w]+\", json.dumps(result, ensure_ascii=False)
            )
            if paths:
                existing_changed = list(active_context.get(\"files_changed\") or [])
                new_paths: list = [p for p in paths[:5] if p not in existing_changed]
                if new_paths:
                    patch[\"files_changed\"] = existing_changed + new_paths
    return patch or None

"""

def main() -> None:
    src = LOOP_PATH.read_text(encoding="utf-8")
    lines = src.splitlines(keepends=True)

    start_idx = None
    end_idx = None
    for i, line in enumerate(lines):
        if start_idx is None and line.strip().startswith(START_MARKER):
            start_idx = i
        elif start_idx is not None and line.strip().startswith(END_MARKER):
            end_idx = i
            break

    if start_idx is None or end_idx is None:
        print(
            f"ERROR: could not find markers. start={start_idx} end={end_idx}",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Replacing lines {start_idx + 1}..{end_idx} (0-based: {start_idx}..{end_idx - 1})")
    new_lines = lines[:start_idx] + [NEW_BODY] + lines[end_idx:]
    new_src = "".join(new_lines)
    LOOP_PATH.write_text(new_src, encoding="utf-8")
    print(f"Done. File is now {len(new_src)} chars ({len(new_src.splitlines())} lines).")

if __name__ == "__main__":
    main()
