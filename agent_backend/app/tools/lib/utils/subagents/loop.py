"""Module documentation."""

from __future__ import annotations

import importlib
import json
import re
import threading
from typing import Any, Callable

from ...file_management.apply_edits import apply_edits
from ...code_analysis.code_polish import code_polish
from ...code_analysis.search_text import search_text as code_search
from ...file_management.create_file import create_file
from ...code_analysis.code_get_diagnostics import code_get_diagnostics as diagnostics
from ...file_management.find_files import find_files
from ...file_management.read_files import read_files
from ...build_test.run_tests import run_tests
from .. import project_logs
from ...git_management.git_manage import git_manage
from .roles import Role

ToolFn = Callable[..., dict]
SamplingFn = Callable[[str, list[dict[str, str]], int], str]

_IN_PROCESS_LOOP_TOOLS: set[str] = {"subagent_status", "subagent_result"}

_TOOL_ACCESS_DENIAL_PHRASES: tuple[str, ...] = (
    "don't have file-system tool access",
    "dont have file-system tool access",
    "do not have file-system tool access",
    "don't have filesystem tool access",
    "do not have filesystem tool access",
    "don't have tool access",
    "do not have tool access",
    "can't access tools",
    "cannot access tools",
    "no tool access",
)


def _call_subagent_tool(name: str, args: dict[str, Any]) -> dict:
    """Call subagent tool function."""
    from . import runtime

    return getattr(runtime, name)(**args)


def _tool_subagent_status(**args) -> dict:
    """Expose subagent_status as a regular callable for the loop allowlist."""
    return _call_subagent_tool("subagent_status", args)


def _tool_subagent_result(**args) -> dict:
    """Expose subagent_result as a regular callable for the loop allowlist."""
    return _call_subagent_tool("subagent_result", args)


_ALLOWED_TOOLS: dict[str, ToolFn] = {
    "read_files": read_files.read_files,
    "search_text": code_search.search_text,
    "find_files": find_files.find_files,
    "create_file": create_file.create_file,
    "apply_edits": apply_edits.apply_edits,
    "code_polish": code_polish.code_polish,
    "code_get_diagnostics": diagnostics.code_get_diagnostics,
    "run_tests": run_tests.run_tests,
    "git_manage": git_manage.git_manage,
    # Resolve these lazily: tools imports loop during module initialization.
    "subagent_status": _tool_subagent_status,
    "subagent_result": _tool_subagent_result,
}


_TOOL_ARGUMENTS: dict = {
    "read_files": '{"paths": ["workspace-relative path"], "line_ranges"?: [{"path": "...", "start_line": 1, "end_line": 20}], "start_line"?: 1, "end_line"?: 20, "encoding"?: "utf-8", "include_metadata"?: false}',
    "search_text": '{"query": "text or regex", "is_regex"?: true, "path_glob"?: "...", "max_results"?: 100, "context_lines"?: 0, "include_generated"?: false, "include_dot_dirs"?: false, "case_insensitive"?: false, "extensions"?: [".py"]}',
    "find_files": '{"glob_pattern": "**/*.py", "exclude_pattern"?: "...", "include_generated"?: false, "include_dot_dirs"?: false, "file_type"?: ".py", "min_size"?: 0, "max_size"?: 10000, "sort_by"?: "path|size|modified", "include_metadata"?: false, "include_diagnostics"?: false}',
    "create_file": '{"path": "workspace-relative path", "summary": "one-line summary of the change", "content"?: "full file content", "overwrite"?: false, "create_parents"?: true, "permissions"?: 420, "backup"?: false, "format_content"?: false, "post_process_python"?: false}',
    "apply_edits": '{"edits": [{"path": "...", "pattern": "Python regex", "replacement": "text", "position"?: {"line": 1, "col": 1}}], "summary": "one-line summary of the change", "replace_all"?: false, "max_replacements"?: 1, "case_insensitive"?: false, "dry_run"?: false, "expand_groups"?: false}',
    "code_polish": '{"path": "file-or-dir", "summary": "one-line summary of the change", "specific_file"?: "file under path (relative-to-path or workspace-relative)", "all_files"?: false}',
    "code_get_diagnostics": '{"path"?: "...", "check"?: "ruff", "timeout_ms"?: 30000}',
    "run_tests": '{"test_framework"?: "jest|pytest|vitest", "filter_path"?: "test/test_file.py", "fail_fast"?: false, "parallel"?: 1, "coverage"?: false, "verbose"?: false}',
    "git_manage": 'Use workspace-relative repo_path. Examples: {"action":"add","all":true,"repo_path":"."} stages all changes; {"action":"add","add_paths":["task-owned.txt"],"repo_path":"."} stages that path. Omitting add_paths also stages all for compatibility. Do not use CLI flags such as --all as path values. Before committing, review ALL changes with {"action":"diff","mode":"both","include_status":true,"repo_path":"."}; then commit with a specific message accurately describing the reviewed changes: {"action":"commit","stage_all":true,"diff_reviewed":true,"message":"Describe reviewed changes","repo_path":"."}. For status use {"action":"status","repo_path":"."}.',
    "subagent_status": '{"task_id": "t_1"}',
    "subagent_result": '{"task_id": "t_1", "offset"?: 0}',
}

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_FUNCTION_CALL_BLOCK = re.compile(
    r"<function_calls>\s*(.*?)\s*</function_calls>", re.DOTALL | re.IGNORECASE
)


def _parse_json_action(text: str) -> dict[str, Any]:
    """Parse json action function."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("model returned an empty response")

    # Some Continue-compatible models emit native function-call wrappers as
    # text. Collect their calls in order so the loop can return tool results in
    # one completion cycle instead of making the model repeat its call list.
    parsed_calls: list[dict[str, Any]] = []
    for call_match in _FUNCTION_CALL_BLOCK.finditer(raw):
        try:
            calls = json.loads(call_match.group(1))
        except ValueError:
            continue
        if not isinstance(calls, list):
            continue
        for call in calls:
            if not isinstance(call, dict):
                continue
            tool = call.get("tool")
            args = call.get("args", {})
            if isinstance(tool, str) and isinstance(args, dict):
                parsed_calls.append({"tool": tool.strip(), "args": args})
    if parsed_calls:
        return {"kind": "tools", "calls": parsed_calls}

    try:
        data = json.loads(raw)
    except ValueError:
        match = _JSON_BLOCK.search(raw)
        if not match:
            # Some otherwise capable models ignore the JSON instruction when
            # they have no action to take. Treat ordinary prose as the final.
            return {"kind": "final", "text": raw}
        data = json.loads(match.group(1))

    if not isinstance(data, dict):
        raise ValueError("model response must be a JSON object")
    if isinstance(data.get("final"), str):
        return {"kind": "final", "text": data["final"].strip()}

    tool = data.get("tool")
    args = data.get("args", {})
    if isinstance(tool, str) and isinstance(args, dict):
        return {"kind": "tools", "calls": [{"tool": tool.strip(), "args": args}]}

    raise ValueError(
        "model JSON must include either string key 'final' or 'tool' + object 'args'"
    )


def _json_preview(payload: Any, limit: int = 5000) -> str:
    """Json preview function."""
    try:
        text = json.dumps(payload, ensure_ascii=False)
    except ValueError:
        text = str(payload)
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _redact(text: Any, secrets: Any = ()) -> str:
    """Redact function."""
    out = str(text)
    for secret in secrets:
        if isinstance(secret, str) and len(secret) >= 4:
            out = out.replace(secret, "[redacted]")
    return out


def tool_binding_health(role: Role) -> dict[str, list[str]]:
    """Return available and missing tool bindings for a role in loop backends."""
    available: list[str] = []
    missing: list[str] = []
    for tool_name in role.allowed_tools:
        if tool_name in _ALLOWED_TOOLS:
            available.append(tool_name)
        else:
            missing.append(tool_name)
    return {"available": available, "missing": missing}


def _looks_like_tool_access_denial(text: str) -> bool:
    """Return whether a final response likely claims missing tool access."""
    lowered = text.lower()
    return any(phrase in lowered for phrase in _TOOL_ACCESS_DENIAL_PHRASES)


def complete_once(
    backend: str,
    role: Role,
    task: str,
    context: str | None,
    deliverable: str | None,
    history: list[dict[str, str]],
    *,
    sampling_fn: SamplingFn | None = None,
) -> str:
    """Complete once function."""
    ordered_tools = sorted(role.allowed_tools)
    system_prompt = "\n".join(
        [
            f"You are the '{role.name}' subagent.",
            role.system_prompt,
            f"Allowed tools: {', '.join(ordered_tools)}",
            "Tool argument shapes (optional fields may be omitted):\n"
            + "\n".join(
                f"{name}: {_TOOL_ARGUMENTS[name]}"
                for name in ordered_tools
                if name in _TOOL_ARGUMENTS
            ),
            "Return only JSON with one of these shapes:",
            '{"tool": "<tool_name>", "args": { ... }}',
            '{"final": "<final result text>"}',
            f"Target result format: {role.result_format}",
            "Never call tools outside the allowlist.",
            "For apply_edits, every edit uses pattern and replacement (not old_str/new_str).",
        ]
    )
    if not history:
        goal: list = [f"Task: {task}"]
        if context:
            goal.append(f"Context: {context}")
        if deliverable:
            goal.append(f"Deliverable: {deliverable}")
        history.append({"role": "user", "content": "\n".join(goal)})

    max_tokens = max(256, min(role.max_tokens, 4096))

    if backend == "sampling":
        fn = sampling_fn
        if fn is None:
            raise RuntimeError("sampling backend unavailable")
        return fn(system_prompt, history, max_tokens)

    raise RuntimeError(f"Unsupported subagent backend: {backend}")


class SubagentCancelled(RuntimeError):
    """SubagentCancelled class."""

    pass


def _is_worker_eligible(fn: ToolFn) -> bool:
    """Return whether a callable can be resolved by module/name in worker processes."""
    module_name = getattr(fn, "__module__", None)
    function_name = getattr(fn, "__name__", None)
    if not isinstance(module_name, str) or not isinstance(function_name, str):
        return False
    if function_name == "<lambda>":
        return False
    try:
        module = importlib.import_module(module_name)
    except Exception:  # noqa: BLE001
        return False
    return getattr(module, function_name, None) is fn


def _call_tool_in_thread(
    fn: ToolFn,
    args: dict[str, Any],
    deadline: float = 60.0,
) -> dict:
    """Run a tool callable in a daemon thread as a fallback for in-process tools."""
    from ..... import job_runtime

    box: dict[str, Any] = {}

    def target() -> None:
        """Target function."""
        job_id = job_runtime.current_job()
        if job_id is not None:
            # Daemon threads do not inherit contextvars; without this a stop
            # could not reap a process this tool spawns.
            job_runtime.bind_thread(job_id)
        try:
            result = fn(**args)
        except Exception as exc:  # noqa: BLE001
            box["result"] = {"error": str(exc)}
        else:
            box["result"] = result
        finally:
            if job_id is not None:
                job_runtime.unbind_thread()

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(deadline)
    if thread.is_alive():
        return {"error": f"tool timed out after {deadline:.0f}s"}
    return box.get("result", {"error": "tool returned no result"})


def _call_tool(
    fn: ToolFn,
    args: dict[str, Any],
    deadline: float = 60.0,
    *,
    tool_name: str | None = None,
) -> dict:
    """Call a loop tool with process isolation when possible."""
    from ..error_handler import normalize_empty_arguments

    if isinstance(args, dict):
        args = normalize_empty_arguments(fn, args)
        try:
            # Lazy import: agent package sits outside this subtree; avoid
            # import-time cycles by deferring resolution to call time.
            # Package is agent_backend.app.tools.lib.utils.subagents — the agent
            # package is agent_backend.app.agent, five levels up.
            from .....agent.tool_arg_coercion import coerce_bool_strings

            args = coerce_bool_strings(tool_name or "", args)
        except Exception:  # noqa: BLE001 — coercion is best-effort
            pass

    if tool_name in _IN_PROCESS_LOOP_TOOLS or not _is_worker_eligible(fn):
        return _call_tool_in_thread(fn, args, deadline)

    from .. import worker_supervisor

    try:
        result = worker_supervisor.run_tool_in_worker(
            fn,
            args=(),
            kwargs=args,
            deadline=max(1.0, float(deadline)),
            mcp=None,
        )
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}
    return result if isinstance(result, dict) else {"result": result}


def _check_cancel(cancel_event: Any) -> None:
    """Check cancel function."""
    if cancel_event is not None and cancel_event.is_set():
        raise SubagentCancelled("cancelled")


def run_loop(
    backend: str,
    role: Role,
    task: str,
    context: str | None,
    deliverable: str | None,
    *,
    sampling_fn: SamplingFn | None = None,
    cancel_event: Any = None,
    on_progress: Callable[[int, int], None] | None = None,
    inbox_drainer: Callable[[], list[dict]] | None = None,
) -> tuple[dict[str, Any], int, int]:
    """Run loop function."""
    history: list[dict[str, str]] = []
    tool_calls: int = 0
    token_estimate: int = 0
    trace: list[dict[str, Any]] = []
    tool_access_retry_count: int = 0

    for turn in range(1, role.max_turns + 1):
        _check_cancel(cancel_event)
        if history and inbox_drainer is not None:
            for item in inbox_drainer():
                text = item.get("message") if isinstance(item, dict) else None
                if not isinstance(text, str) or not text.strip():
                    continue
                history.append(
                    {
                        "role": "user",
                        "content": (
                            f"Parent update: {text}\nContinue. Return JSON only."
                        ),
                    }
                )
        _history_for_log = history[-10:] if len(history) > 10 else history
        project_logs.log_subagent_loop_event(
            "request",
            {
                "backend": backend,
                "role": role.name,
                "turn": turn,
                "task": task,
                "context": context,
                "deliverable": deliverable,
                "history": _history_for_log,
                "history_total_turns": len(history),
            },
        )
        assistant_text = complete_once(
            backend,
            role,
            task,
            context,
            deliverable,
            history,
            sampling_fn=sampling_fn,
        )
        _check_cancel(cancel_event)
        project_logs.log_subagent_loop_event(
            "response",
            {
                "backend": backend,
                "role": role.name,
                "turn": turn,
                "response": assistant_text,
            },
        )
        token_estimate += max(1, len(assistant_text) // 4)
        history.append({"role": "assistant", "content": assistant_text})
        if on_progress is not None:
            on_progress(turn, token_estimate)

        action = _parse_json_action(assistant_text)
        if action["kind"] == "final":
            final = action["text"]
            if not final:
                raise RuntimeError("final result must not be empty")
            if (
                tool_access_retry_count == 0
                and tool_calls == 0
                and _looks_like_tool_access_denial(final)
                and any(name in _ALLOWED_TOOLS for name in role.allowed_tools)
            ):
                tool_access_retry_count += 1
                history.append(
                    {
                        "role": "user",
                        "content": (
                            "Tool-access self-check: this subagent role does have tool access in this run. "
                            f"Available tools for your role are: {', '.join(sorted(role.allowed_tools))}. "
                            "Do not claim missing tool access. If the task needs workspace evidence, "
                            "call an allowed tool now and then return the final result as JSON."
                        ),
                    }
                )
                continue
            return {"final": final, "trace": trace}, turn, token_estimate

        calls = action["calls"]
        remaining_calls = role.max_tool_calls - tool_calls
        if remaining_calls <= 0:
            raise RuntimeError("tool-call budget exceeded")
        skipped_calls = max(0, len(calls) - remaining_calls)
        calls = calls[:remaining_calls]
        for call in calls:
            tool_calls += 1
            tool_name = call["tool"]
            if tool_name not in role.allowed_tools:
                raise RuntimeError(f"tool '{tool_name}' is outside role allowlist")
            _check_cancel(cancel_event)
            tool_fn = _ALLOWED_TOOLS.get(tool_name)
            if tool_fn is None:
                tool_result: Any = {"error": "tool not available in loop backends"}
            else:
                tool_result = _call_tool(tool_fn, call["args"], tool_name=tool_name)
                if tool_name in {"create_file", "apply_edits", "code_polish"}:
                    from . import runtime as subagent_tools

                    tool_result = subagent_tools.after_tool_call(
                        tool_name, tool_result, call["args"]
                    )

            project_logs.log_subagent_loop_event(
                "tool_result",
                {
                    "backend": backend,
                    "role": role.name,
                    "turn": turn,
                    "tool_name": tool_name,
                    "args": call["args"],
                    "result": tool_result,
                },
            )
            trace.append(
                {
                    "type": "tool_call",
                    "tool": tool_name,
                    "args": call["args"],
                    "result": tool_result,
                }
            )
            history.append(
                {
                    "role": "user",
                    "content": (
                        f"Tool '{tool_name}' result JSON: {_json_preview(tool_result)}\n"
                        "Continue. Return JSON only."
                    ),
                }
            )
        if skipped_calls:
            trace.append(
                {
                    "type": "tool_call_budget_exhausted",
                    "skipped_calls": skipped_calls,
                }
            )
            history.append(
                {
                    "role": "user",
                    "content": (
                        f"The tool-call budget is exhausted; {skipped_calls} additional calls from the last "
                        "response were skipped. Do not call any more tools; return your final result now."
                    ),
                }
            )

    raise RuntimeError("max turns exceeded before final result")
