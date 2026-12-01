"""Goal contracts and evidence-based completion evaluation."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from .tool_names import DISCOVERY_META_TOOLS as _DISCOVERY_META_TOOLS
from .tool_names import normalize_tool_name
from ..llm import normalize_litellm_api_base

_GENERIC_CRITERIA_PHRASES = frozenset(
    {
        "satisfy the user's request",
        "satisfy the users request",
        "complete the request",
        "fulfill the request",
    }
)

_INTERNAL_META_TOOLS = frozenset({"update_task_context"})

# _DISCOVERY_META_TOOLS imported from tool_names (canonical, shared with loop.py)

_MAX_TOOL_OUTPUT_CHARS = 1_000
_LEGACY_PENDING_PLACEHOLDER = "complete the request and verify each success criterion"
MODEL_LOG = logging.getLogger("nexus.models")

def classify_task_turn(
    *, model: str, provider: str, objective: str, message: str
) -> dict:
    """Classify a user turn, returning new_task and requires_verification flags.

    Returns a dict with:
      ``new_task`` – True only when the model clearly identifies a distinct,
        unrelated objective that warrants starting a fresh episode.
      ``requires_verification`` – False for social/acknowledgement/control-only
        turns (e.g. "hi", "thanks", "continue", "good work") that carry no
        substantive requirements.  True for all other turns, including ambiguous
        ones (safe default: don't silently drop real requirements).
    """
    from litellm import completion

    from .loop import _resolve_litellm_model

    system_prompt: str = (
        "Classify the latest user turn against the active objective. "
        'Return JSON only: {"new_task": true|false, "requires_verification": true|false}. '
        "Rules: "
        "new_task=true only when the turn starts a clearly unrelated objective; "
        "mark false for follow-up, correction, clarification, status request, or ambiguous cases. "
        "requires_verification=false ONLY for purely social, acknowledgement, or flow-control "
        'turns that add no actionable requirements (e.g. "hi", "thanks", "continue", '
        '"good work", "sounds good", "ok", "yes please"); '
        "requires_verification=true for every turn that includes substantive instructions, "
        "requirements, constraints, or anything ambiguous."
    )
    response = completion(
        model=_resolve_litellm_model(model=model, provider=provider),
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {"active_objective": objective, "new_turn": message},
                    ensure_ascii=False,
                ),
            },
        ],
        response_format={"type": "json_object"},
    )
    if isinstance(response, dict):
        content = response.get("choices", [{}])[0].get("message", {}).get("content")
    else:
        content = response.choices[0].message.content
    parsed = json.loads(content)
    new_task = bool(parsed.get("new_task") is True)
    # Safe default for requires_verification: True (don't drop real requirements).
    # Only treat as non-substantive when the model explicitly returns False.
    requires_verification = parsed.get("requires_verification", True) is not False
    return {"new_task": new_task, "requires_verification": requires_verification}

def simple_llm_request(
    *,
    model: str,
    provider: str,
    system_prompt: str,
    context: str,
    api_key: str | None = None,
    api_base: str | None = None,
) -> str:
    """Issue a minimal single-turn LLM call with no tools and low reasoning effort.

    Returns the raw text response from the model.
    """
    from litellm import completion
    from .loop import _resolve_litellm_model

    kwargs: dict = {
        "model": _resolve_litellm_model(model=model, provider=provider),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": context},
        ],
        "reasoning_effort": "low",
    }
    if api_key:
        kwargs["api_key"] = api_key
    if api_base:
        kwargs["api_base"] = normalize_litellm_api_base(provider=provider, base_url=api_base)
    try:
        response = completion(**kwargs)
    except Exception as exc:
        msg = str(exc).casefold()
        effort_rejected = type(exc).__name__ == "BadRequestError" and any(
            t in msg
            for t in (
                "reasoning_effort",
                "unsupported",
                "unknown parameter",
                "unknown field",
                "unrecognized",
                "invalid parameter",
            )
        )
        if not effort_rejected:
            raise
        fallback = dict(kwargs)
        fallback.pop("reasoning_effort", None)
        response = completion(**fallback)

    if isinstance(response, dict):
        content = response.get("choices", [{}])[0].get("message", {}).get("content")
    else:
        content = response.choices[0].message.content
    if not isinstance(content, str):
        raise TypeError("simple_llm_request_missing_response")
    return content


def _resolve_explicit_criteria(
    contract: dict[str, Any],
    task_context: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Extract explicit acceptance criteria, replacing generic placeholders when possible."""
    contract_criteria: list[dict[str, Any]] = contract.get("criteria") or []
    tc_acceptance: list[Any] = (task_context or {}).get("acceptance_criteria") or []

    # Normalise task-context acceptance criteria to dicts with id/description
    tc_criteria: list[dict[str, Any]] = []
    for index, item in enumerate(tc_acceptance, 1):
        if isinstance(item, str) and item.strip():
            tc_criteria.append(
                {
                    "id": f"ac_{index}",
                    "description": item.strip(),
                    "status": "pending",
                    "evidence": None,
                }
            )
        elif (
            isinstance(item, dict)
            and isinstance(item.get("description"), str)
            and item["description"].strip()
        ):
            tc_criteria.append(
                {
                    "id": item.get("id") or f"ac_{index}",
                    "description": item["description"].strip(),
                    "status": item.get("status", "pending"),
                    "evidence": item.get("evidence"),
                }
            )

    # Identify which contract criteria are purely generic
    generic_ids: set[str] = set()
    explicit_contract: list[dict[str, Any]] = []
    for criterion in contract_criteria:
        if not isinstance(criterion, dict):
            continue
        desc = (criterion.get("description") or "").strip().casefold()
        if desc in _GENERIC_CRITERIA_PHRASES:
            generic_ids.add(str(criterion.get("id", "")))
        else:
            explicit_contract.append(criterion)

    # Merge: prefer task-context acceptance criteria when contract is entirely generic
    if tc_criteria:
        # Extend explicit_contract with any tc_criteria not already represented
        existing_descriptions: set = {
            (c.get("description") or "").strip().casefold() for c in explicit_contract
        }
        for tc in tc_criteria:
            if tc["description"].casefold() not in existing_descriptions:
                explicit_contract.append(tc)
                existing_descriptions.add(tc["description"].casefold())
        if explicit_contract:
            return explicit_contract

    # If only generic criteria remain and no tc_criteria, synthesise one from the objective
    if not explicit_contract:
        objective = (contract.get("objective") or "").strip()
        fallback_desc = (
            f"Fulfill objective: {objective}"
            if objective
            else "Satisfy the user's request"
        )
        return [
            {
                "id": "criterion_1",
                "description": fallback_desc,
                "status": "pending",
                "evidence": None,
            }
        ]

    return explicit_contract

def _extract_relevant_tool_results(
    history: list[dict[str, Any]],
    max_results: int = 10,
) -> list[dict[str, Any]]:
    """Extract up to max_results recent tool executions from history."""
    # Build a map from tool_call_id -> tool result message
    tool_results_by_id: dict[str, dict[str, Any]] = {}
    tool_events_by_id: dict[str, dict[str, Any]] = {}
    for message in history:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "tool":
            tool_call_id = message.get("tool_call_id") or message.get("id")
            if tool_call_id:
                tool_results_by_id[str(tool_call_id)] = message
        elif message.get("system_type") == "tool_usage":
            for event in message.get("events") or []:
                if isinstance(event, dict) and event.get("tool_call_id"):
                    tool_events_by_id[str(event["tool_call_id"])] = event

    extracted: list[dict[str, Any]] = []
    for message_index in range(len(history) - 1, -1, -1):
        message = history[message_index]
        if len(extracted) >= max_results:
            break
        if not isinstance(message, dict):
            continue
        if message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls") or []
        if not isinstance(tool_calls, list):
            continue
        for tc in reversed(tool_calls):
            if len(extracted) >= max_results:
                break
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            tool_name = fn.get("name") or ""
            raw_args: dict[str, Any] = {}
            args_str = fn.get("arguments") or ""
            if args_str:
                try:
                    raw_args = json.loads(args_str)
                except (TypeError, ValueError):
                    raw_args: dict = {"raw": args_str}

            wrapper_name = tool_name
            # Unwrap invoke_tool calls (including provider aliases) to their
            # actual target while retaining the wrapper provenance below.
            if normalize_tool_name(tool_name) == "invoke_tool":
                tool_name = (
                    raw_args.get("tool_name") or raw_args.get("name") or tool_name
                )
                inner_args = (
                    raw_args.get("arguments") or raw_args.get("tool_input") or {}
                )
                if isinstance(inner_args, str):
                    try:
                        inner_args = json.loads(inner_args)
                    except (TypeError, ValueError):
                        inner_args: dict = {"raw": inner_args}
                raw_args = inner_args if isinstance(inner_args, dict) else raw_args

            # Skip internal meta-tools whose state is captured in task_context
            if tool_name in _INTERNAL_META_TOOLS:
                continue

            # Skip discovery/introspection calls: they carry no actionable
            # evidence and their verbose output causes evaluator payload
            # truncation (get_tool_details alone can be thousands of chars).
            if tool_name in _DISCOVERY_META_TOOLS:
                continue

            tool_call_id = tc.get("id")
            output: str | None = None
            if tool_call_id and tool_call_id in tool_results_by_id:
                result_msg = tool_results_by_id[tool_call_id]
                raw_output = result_msg.get("content") or ""
                if isinstance(raw_output, list):
                    # Some providers return content as a list of blocks
                    raw_output = " ".join(
                        block.get("text", "") if isinstance(block, dict) else str(block)
                        for block in raw_output
                    )
                raw_output = str(raw_output)
                if len(raw_output) > _MAX_TOOL_OUTPUT_CHARS:
                    half = _MAX_TOOL_OUTPUT_CHARS // 2
                    _trunc_marker = f"\n... [{len(raw_output) - _MAX_TOOL_OUTPUT_CHARS} chars truncated] ...\n"
                    _truncated = raw_output[:half] + _trunc_marker + raw_output[-half:]
                    output = _truncated if len(_truncated) < len(raw_output) else raw_output
                else:
                    output = raw_output

            event = tool_events_by_id.get(str(tool_call_id)) if tool_call_id else None
            event_tool = str(event.get("name") or "") if event else ""
            # Older persisted events recorded only the proxy name.  In that
            # case the assistant envelope remains the authoritative source of
            # the underlying target.
            effective_tool = (
                str(tool_name)
                if normalize_tool_name(event_tool) == "invoke_tool"
                else event_tool or str(tool_name)
            )
            # Persisted tool events can predate the assistant envelope, and
            # therefore contain no arguments or only a partial copy.  Keep
            # the assistant call as the base and let non-empty persisted
            # values supplement it.
            effective_args = dict(raw_args)
            event_args = event.get("arguments") if event else None
            if isinstance(event_args, dict):
                if isinstance(event_args.get("tool_input"), dict):
                    event_args = event_args["tool_input"]
                elif isinstance(event_args.get("arguments"), dict):
                    event_args = event_args["arguments"]
                for key, value in event_args.items():
                    if value not in (None, "", {}, []):
                        effective_args[key] = value
            entry: dict[str, Any] = {
                "tool": effective_tool,
                "wrapper": (event.get("wrapper_name") if event else None)
                or (
                    wrapper_name
                    if normalize_tool_name(wrapper_name) == "invoke_tool"
                    else None
                ),
                "action": _normalized_action(effective_args),
                "arguments": effective_args or {},
                "args": effective_args or {},
                "tool_call_id": str(tool_call_id) if tool_call_id else None,
                "_call_batch": message_index,
            }
            if entry["wrapper"] is None:
                entry.pop("wrapper")
            event_status = event.get("status") if event else None
            status = (
                event_status
                if event_status in {"ERROR", "SUCCESS"}
                else (
                    "UNKNOWN"
                    if output is None
                    else (
                        "ERROR" if _is_tool_failure({"output": output}) else "SUCCESS"
                    )
                )
            )
            entry["status"] = status
            entry["call_status"] = status
            entry["output"] = output
            extracted.append(entry)

    extracted.reverse()
    return extracted

def _find_confirmation_evidence(
    failed_call: dict[str, Any], later_calls: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Find confirmation evidence that a failed operation actually succeeded.

    Looks for tool-specific confirmation patterns in later calls that prove
    the failed operation actually completed successfully.

    Args:
        failed_call: The failed tool call to check
        later_calls: List of tool calls that occurred after the failure

    Returns:
        The confirming tool result if found, None otherwise
    """
    tool = str(failed_call.get("tool", "")).casefold()
    args = failed_call.get("args", {})
    action = str(args.get("action", "")).casefold()

    def is_clean_status(result: dict[str, Any]) -> bool:
        """Check if git status result shows clean worktree."""
        output = str(result.get("output", ""))
        try:
            parsed = json.loads(output)
        except (TypeError, ValueError):
            parsed: None = None

        if isinstance(parsed, dict):
            # JSON format: check clean flag or empty changes
            if parsed.get("clean") is True or parsed.get("is_clean") is True:
                return True
            if parsed.get("changes") == [] or parsed.get("modified") == []:
                return True

        # Text format: check for clean markers
        output_lower = output.casefold()
        clean_markers: list = ["working tree clean", "nothing to commit", "no changes"]
        return any(marker in output_lower for marker in clean_markers)

    def has_recent_commit(result: dict[str, Any], expected_message: str | None) -> bool:
        """Check if git log result contains a commit matching the expected message.

        Requires ``expected_message`` to be non-empty: without a specific message
        to look for, any existing commit in the log is a pre-existing commit and
        cannot confirm that the failed operation actually created a new one.
        """
        if not expected_message:
            return False
        output = str(result.get("output", ""))
        try:
            parsed = json.loads(output)
        except (TypeError, ValueError):
            parsed: None = None

        if isinstance(parsed, dict) and "commits" in parsed:
            for commit in parsed.get("commits", []):
                if isinstance(commit, dict):
                    msg = str(commit.get("message", "")).casefold()
                    if (
                        expected_message.casefold() in msg
                        or msg in expected_message.casefold()
                    ):
                        return True
            return False

        # Text format: require the expected message to appear in the output.
        return expected_message.casefold() in output.casefold()

    def is_expected_tracking(result: dict[str, Any], branch: str | None) -> bool:
        """Check if git status shows expected branch tracking after push."""
        output = str(result.get("output", ""))
        try:
            parsed = json.loads(output)
        except (TypeError, ValueError):
            parsed: None = None

        if isinstance(parsed, dict):
            # JSON format: check tracking info
            tracking = parsed.get("tracking")
            if tracking and "origin" in str(tracking).casefold():
                return True
            # Also check if ahead/behind indicates tracking is established
            if "ahead" in parsed or "behind" in parsed:
                return True

        # Text format: check for tracking markers
        output_lower = output.casefold()
        tracking_markers: list = [
            "tracking",
            "origin/",
            "up to date",
            "ahead of",
            "behind",
        ]
        return any(marker in output_lower for marker in tracking_markers)

    # Git commit recovery patterns
    if tool.endswith("git_manage") and action == "commit":
        commit_message = args.get("message", "")

        for later in later_calls:
            later_tool = str(later.get("tool", "")).casefold()
            later_args = later.get("args", {}) or {}
            later_action = str(later_args.get("action", "")).casefold()

            # Look for status showing clean worktree (commit completed)
            if (
                later_tool.endswith("git_manage")
                and later_action == "status"
                and is_clean_status(later)
            ):
                return later

            # Look for log showing commit exists
            if (
                later_tool.endswith("git_manage")
                and later_action == "log"
                and has_recent_commit(later, commit_message)
            ):
                return later

    # Git push recovery patterns
    if tool.endswith("git_manage") and action == "push":
        branch = args.get("branch", "")

        for later in later_calls:
            later_tool = str(later.get("tool", "")).casefold()
            later_args = later.get("args", {}) or {}
            later_action = str(later_args.get("action", "")).casefold()

            # Look for status showing expected tracking
            if (
                later_tool.endswith("git_manage")
                and later_action == "status"
                and is_expected_tracking(later, branch)
            ):
                return later

    # No confirmation pattern found
    return None

def _extract_issue_sections(
    contract: dict[str, Any],
    task_context: dict[str, Any] | None,
    tool_results: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Build current issue sections, keeping superseded tool errors out of blockers."""
    sections: dict[str, list[dict[str, Any]]] = {
        "resolved_issues": [],
        "active_blockers": [],
        "pending_work": [],
    }
    seen: dict[str, set[str]] = {key: set() for key in sections}

    def add(
        section: str,
        text: Any,
        source: str,
        evidence: Any = None,
        *,
        deduplicate: bool = True,
    ) -> None:
        """Add function."""
        if not isinstance(text, str) or not text.strip():
            return
        item: dict[str, Any] = {"issue": text.strip(), "source": source}
        if evidence is not None:
            item["supporting_evidence"] = evidence
        key = item["issue"].casefold()
        if not deduplicate or key not in seen[section]:
            seen[section].add(key)
            sections[section].append(item)

    tc = task_context or {}

    def is_category_lookup_rejection(item: Any) -> bool:
        """Is category lookup rejection function."""
        if isinstance(item, str):
            text = item
            code: str = ""
            try:
                parsed = json.loads(item)
                if isinstance(parsed, dict):
                    code = str(parsed.get("error_code") or "")
            except (TypeError, ValueError):
                pass
        elif isinstance(item, dict):
            code = str(item.get("error_code") or _structured_error_code(item) or "")
            text = " ".join(
                str(item.get(k) or "")
                for k in ("output", "error", "message", "result", "issue")
            )
        else:
            return False
        if code.strip().casefold() == "capability_category_not_a_tool":
            return True
        return "is a capability category, not a runtime tool" in text.casefold()

    for source, state in (("contract", contract), ("task_context", tc)):
        for item in state.get("blockers") or []:
            if is_category_lookup_rejection(item):
                continue
            add("active_blockers", item, source)
        for item in state.get("pending_work") or []:
            if (
                isinstance(item, str)
                and item.strip().casefold() == _LEGACY_PENDING_PLACEHOLDER
            ):
                continue
            add("pending_work", item, source)

    errors: tuple = (
        "error:",
        "failed",
        "exception",
        "traceback",
        "not found",
        "exit code 1",
    )
    success_signals: tuple = (
        "success",
        "succeeded",
        "completed successfully",
        "passed",
        "recovered",
        "connected",
    )

    def structured_error(result: dict[str, Any]) -> str | None:
        """Structured error function."""
        output = str(result.get("output") or "")
        try:
            data = json.loads(output)
        except (TypeError, ValueError):
            data: None = None

        def find_error(value: Any) -> str | None:
            """Find error function."""
            if isinstance(value, dict):
                if value.get("isError") is True or value.get("is_error") is True:
                    return str(
                        value.get("error_code")
                        or value.get("error")
                        or "MCP tool error"
                    )
                if value.get("success") is False:
                    return str(
                        value.get("error")
                        or value.get("error_code")
                        or "Tool reported success=false"
                    )
                if value.get("error") or value.get("error_code"):
                    return str(value.get("error_code") or value.get("error"))
                return next(
                    (found for child in value.values() if (found := find_error(child))),
                    None,
                )
            if isinstance(value, list):
                return next(
                    (found for child in value if (found := find_error(child))), None
                )
            if isinstance(value, str):
                try:
                    return find_error(json.loads(value))
                except (TypeError, ValueError):
                    return None
            return None

        return find_error(data)

    def is_error(result: dict[str, Any]) -> bool:
        """Is error function."""
        if result.get("call_status") in {"ERROR", "SUCCESS"}:
            return result["call_status"] == "ERROR"
        output = str(result.get("output") or "")
        if structured_error(result) is not None:
            return True
        try:
            data = json.loads(output)
        except (TypeError, ValueError):
            data: None = None
        if isinstance(data, dict):
            if isinstance(data.get("exit_code"), int) and data["exit_code"] != 0:
                return True
            if data.get("success") is False:
                return True
            return str(data.get("status") or "").casefold() in {
                "error",
                "failed",
                "failure",
                "timeout",
            }
        return any(word in output.casefold() for word in errors)

    def successful(result: dict[str, Any]) -> bool:
        """Successful function."""
        if result.get("call_status") in {"ERROR", "SUCCESS"}:
            return result["call_status"] == "SUCCESS"
        return (
            not is_error(result)
            and bool(result.get("output"))
            and (
                structured_success(result)
                or any(
                    word in str(result.get("output")).casefold()
                    for word in success_signals
                )
            )
        )

    def effective_tool(result: dict[str, Any]) -> str:
        """Effective tool function."""
        return (
            str(normalize_tool_name(result.get("tool") or ""))
            .strip()
            .casefold()
        )

    def same_tool_and_action(left: dict[str, Any], right: dict[str, Any]) -> bool:
        """Same tool and action function."""
        return effective_tool(left) == effective_tool(right) and _normalized_action(
            left
        ) == _normalized_action(right)

    def capability_recovery(
        result: dict[str, Any], later_calls: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Capability recovery function."""
        if _structured_error_code(result) != "unknown_tool":
            return None
        category = effective_tool(result)
        for discovery_index, discovery in enumerate(later_calls):
            if effective_tool(discovery) not in {
                "get_capabilities",
                "capabilities",
            } or not successful(discovery):
                continue
            memberships = _capability_memberships(discovery)
            tools = memberships.get(category, set())
            if not tools:
                continue
            discovery_batch = discovery.get("_call_batch")
            for runtime in later_calls[discovery_index + 1 :]:
                if (
                    discovery_batch is not None
                    and runtime.get("_call_batch") == discovery_batch
                ):
                    continue
                if effective_tool(runtime) in {"get_capabilities", "capabilities"}:
                    continue
                if effective_tool(runtime) in tools and successful(runtime):
                    return runtime
        return None

    for index, result in enumerate(tool_results):
        if is_category_lookup_rejection(result):
            continue
        output = str(result.get("output") or "")
        error_detail = structured_error(result)
        if not is_error(result):
            continue
        current_batch = result.get("_call_batch", index)
        later_calls: list = [
            later
            for later_index, later in enumerate(tool_results[index + 1 :], index + 1)
            if later.get("_call_batch", later_index) != current_batch
        ]
        same_action_success = next(
            (
                later
                for later in later_calls
                if same_tool_and_action(result, later) and successful(later)
            ),
            None,
        )
        if same_action_success is None:
            same_action_success = capability_recovery(result, later_calls)
        _action_part = _normalized_action(result)
        _tool_label = result.get("tool", "unknown_tool")
        _action_label = f"/{_action_part}" if _action_part else ""
        issue = f"Tool '{_tool_label}{_action_label}' error: {(error_detail or output)[:200].strip()}"
        if same_action_success:
            add(
                "resolved_issues",
                issue,
                "tool_result",
                {
                    "tool": same_action_success.get("tool"),
                    "result": same_action_success.get("output"),
                    "failed_call": result,
                    "recovery_call": same_action_success,
                },
                deduplicate=False,
            )
        else:
            # NEW: Check for multi-tool confirmation evidence
            confirmation_evidence = _find_confirmation_evidence(result, later_calls)

            if confirmation_evidence:
                # Operation recovered via confirmation tools (status, log, etc.)
                add(
                    "resolved_issues",
                    issue,
                    "tool_result",
                    {
                        "tool": confirmation_evidence.get("tool"),
                        "result": confirmation_evidence.get("output"),
                        "failed_call": result,
                        "confirmation_call": confirmation_evidence,
                        "recovery_type": "multi_tool_confirmation",
                    },
                    deduplicate=False,
                )
            else:
                # No recovery found - remains a blocker
                add(
                    "active_blockers",
                    issue,
                    "tool_result",
                    {"failed_call": result},
                    deduplicate=False,
                )
    # Dedup: remove any active_blocker whose issue text already appears in resolved_issues.
    _resolved_texts = {item["issue"].casefold() for item in sections["resolved_issues"]}
    sections["active_blockers"] = [
        item for item in sections["active_blockers"]
        if item["issue"].casefold() not in _resolved_texts
    ]
    return sections

def _normalized_action(result: dict[str, Any] | Any) -> str | None:
    """Return the action used for recovery matching, ignoring target scope."""
    if not isinstance(result, dict):
        return None
    value = result.get("action")
    if value is None:
        args = result.get("arguments", result.get("args", {}))
        value = args.get("action") if isinstance(args, dict) else None
    if not isinstance(value, str):
        return None
    value = value.strip().casefold()
    return value or None

def _structured_error_code(result: dict[str, Any]) -> str | None:
    """Structured error code function."""
    data = _structured_result_data(str(result.get("output") or ""))

    def find(value: Any) -> str | None:
        """Find function."""
        if isinstance(value, dict):
            code = value.get("error_code")
            if isinstance(code, str) and code.strip():
                return code.strip().casefold()
            return next(
                (found for child in value.values() if (found := find(child))), None
            )
        if isinstance(value, list):
            return next((found for child in value if (found := find(child))), None)
        return None

    return find(data)

def _capability_memberships(result: dict[str, Any]) -> dict[str, set[str]]:
    """Read category membership only from a successful get_capabilities result."""
    payload = _structured_result_data(str(result.get("output") or ""))
    if not isinstance(payload, dict):
        return {}
    categories = payload.get("tools", payload.get("categories", payload))
    if isinstance(categories, list):
        categories: dict = {
            item.get("name", item.get("category", item.get("id"))): item.get(
                "tools",
                item.get(
                    "operations",
                    item.get(
                        "capabilities",
                        {
                            "always_enabled": item.get("always_enabled", {}),
                            "runtime": item.get("runtime", {}),
                        },
                    ),
                ),
            )
            for item in categories
            if isinstance(item, dict)
        }
    if not isinstance(categories, dict):
        return {}
    memberships: dict[str, set[str]] = {}
    for category, group in categories.items():
        if not isinstance(category, str):
            continue
        if isinstance(group, dict) and any(
            key in group for key in ("runtime", "always_enabled")
        ):
            groups: list = [group.get("always_enabled"), group.get("runtime")]
        else:
            groups: list = [group]
        names: set[str] = set()
        for tools in groups:
            if isinstance(tools, dict):
                candidates = tools.keys()
            elif isinstance(tools, list):
                candidates = (
                    item.get("name") if isinstance(item, dict) else item
                    for item in tools
                )
            else:
                candidates: tuple = ()
            names.update(
                str(name).strip().casefold()
                for name in candidates
                if isinstance(name, str) and name.strip()
            )
        memberships[category.strip().casefold()] = names
    return memberships

def structured_success(result: dict[str, Any]) -> bool:
    """Recognize a successful structured tool result as recovery evidence."""
    try:
        data = json.loads(str(result.get("output") or ""))
    except (TypeError, ValueError):
        return False
    if not isinstance(data, dict) or not data:
        return False
    status = str(data.get("status") or "").casefold()
    return (
        data.get("isError") is not True
        and data.get("is_error") is not True
        and not data.get("error")
        and not data.get("error_code")
        and data.get("success") is not False
        and not (isinstance(data.get("exit_code"), int) and data["exit_code"] != 0)
        and status not in {"error", "failed", "failure", "timeout"}
    )

def _structured_result_data(output: Any) -> Any:
    """Decode structured JSON results, including common MCP text envelopes."""
    if isinstance(output, str):
        try:
            data = json.loads(output)
        except (TypeError, ValueError):
            return None
    elif isinstance(output, (dict, list)):
        data = output
    else:
        return None
    if isinstance(data, dict):
        if isinstance(data.get("content"), list):
            for block in data["content"]:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    nested = _structured_result_data(block["text"])
                    if nested is not None:
                        return nested
        for key in ("structuredContent", "structured_content", "result"):
            if key in data:
                nested = _structured_result_data(data[key])
                if nested is not None:
                    return nested
    return data

def _execution_record_id(result: dict[str, Any], index: int) -> str:
    """Return the stable identifier used to reference an execution record."""
    call_id = result.get("tool_call_id")
    return str(call_id) if call_id else f"execution-{index + 1}"

def _canonical_execution_records(
    tool_results: list[dict[str, Any]], *, successful_only: bool = False
) -> list[dict[str, Any]]:
    """Build the one evaluator-facing record for each tool call.

    The raw history representation uses both ``args`` and ``arguments`` and
    the evaluator used to receive both ``output`` and ``result``.  Keep those
    conveniences internal; the model gets one concise result per call.
    """
    records: list[dict[str, Any]] = []
    for index, result in enumerate(tool_results):
        if successful_only and (not result.get("output") or _is_tool_failure(result)):
            continue
        record: dict[str, Any] = {
            "tool_call_id": _execution_record_id(result, index),
            "tool": result.get("tool"),
            "action": result.get("action") or _normalized_action(result),
            "arguments": result.get("arguments", result.get("args", {})) or {},
            "status": result.get("status")
            or result.get("call_status")
            or ("ERROR" if _is_tool_failure(result) else "SUCCESS"),
            "result": result.get("output"),
        }
        if result.get("wrapper"):
            record["wrapper"] = result["wrapper"]
        if result.get("stale_git_facts"):
            record["stale_git_facts"] = result["stale_git_facts"]
        records.append(record)
    return records

def _execution_reference(record: dict[str, Any]) -> dict[str, str]:
    """Return the compact reference used by secondary evaluator sections."""
    return {"tool_call_id": str(record["tool_call_id"])}

def _record_lookup(
    tool_results: list[dict[str, Any]], records: list[dict[str, Any]]
) -> dict[int, dict[str, Any]]:
    """Map internal result objects to their canonical evaluator records."""
    return {id(result): record for result, record in zip(tool_results, records)}

def _compact_issue_sections(
    sections: dict[str, list[dict[str, Any]]],
    tool_results: list[dict[str, Any]],
    records: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Replace embedded tool results in issue sections with record references."""
    lookup = _record_lookup(tool_results, records)
    compacted: dict[str, list[dict[str, Any]]] = {}
    for section, items in sections.items():
        compacted_items: list[dict[str, Any]] = []
        for item in items:
            compact = dict(item)
            evidence = compact.get("supporting_evidence")
            if isinstance(evidence, dict):
                failed = lookup.get(id(evidence.get("failed_call")))
                recovery = lookup.get(id(evidence.get("recovery_call")))
                if failed or recovery:
                    compact["supporting_evidence"] = {
                        key: _execution_reference(record)
                        for key, record in (
                            ("failed_call", failed),
                            ("recovery_call", recovery),
                        )
                        if record
                    }
                else:
                    # Older issue records expose only tool/result. Resolve that
                    # pair against the canonical records before dropping it.
                    source = next(
                        (
                            record
                            for record in records
                            if record.get("tool") == evidence.get("tool")
                            and record.get("result") == evidence.get("result")
                        ),
                        None,
                    )
                    compact["supporting_evidence"] = (
                        _execution_reference(source) if source else {}
                    )
            failed = lookup.get(id(compact.get("failed_call")))
            if failed:
                compact["failed_call"] = _execution_reference(failed)
            compacted_items.append(compact)
        compacted[section] = compacted_items
    return compacted

def _extract_execution_evidence(
    tool_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return successful canonical records for direct evidence consumers."""
    return _canonical_execution_records(tool_results, successful_only=True)

def _is_file_mutating_tool(tool_name: Any) -> bool:
    """Is file mutating tool function."""
    name = str(tool_name or "").casefold()
    return any(
        name == tool or name.endswith(f"_{tool}")
        for tool in (
            "write_file",
            "edit_file",
            "delete_file",
            "create_file",
            "apply_edits",
        )
    )

def _invalidates_git_counts(result: dict[str, Any]) -> bool:
    """Invalidates git counts function."""
    if _is_file_mutating_tool(result.get("tool")):
        return not _is_tool_failure(result)
    args = result.get("args") or {}
    action = str(args.get("action") or "").casefold()
    return (
        result.get("tool") == "git_manage"
        and action
        in {"add", "commit", "reset", "checkout", "restore", "clean", "rm", "mv"}
        and not _is_tool_failure(result)
    )

def _mark_stale_git_facts(tool_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark clean-state counts observed before the latest successful mutation as stale."""
    mutating_indexes: list = [
        index
        for index, result in enumerate(tool_results)
        if _invalidates_git_counts(result)
    ]
    if not mutating_indexes:
        return tool_results
    latest_mutation = max(mutating_indexes)
    aliases: dict = {
        "staged_count": ("staged_count", "staged", "staged_changes"),
        "unstaged_count": ("unstaged_count", "unstaged", "unstaged_changes"),
        "untracked_count": ("untracked_count", "untracked", "untracked_files"),
    }
    marked: list = []
    for index, result in enumerate(tool_results):
        if index >= latest_mutation:
            marked.append(result)
            continue
        data = _structured_result_data(str(result.get("output") or ""))
        if result.get("tool") not in {
            "git_manage",
            "git_status",
            "git_commit",
        } or not isinstance(data, dict):
            marked.append(result)
            continue
        stale: list = [
            fact
            for fact, names in aliases.items()
            if any(name in data for name in names)
        ]
        marked.append({**result, "stale_git_facts": stale} if stale else result)
    return marked

def _is_tool_failure(result: dict[str, Any]) -> bool:
    """Recognize explicit tool failures without treating successful results as issues."""
    data = _structured_result_data(str(result.get("output") or ""))
    if isinstance(data, dict):
        if (
            data.get("isError") is True
            or data.get("is_error") is True
            or data.get("error")
            or data.get("error_code")
        ):
            return True
        if data.get("success") is False:
            return True
        if isinstance(data.get("exit_code"), int) and data["exit_code"] != 0:
            return True
        return str(data.get("status") or "").casefold() in {
            "error",
            "failed",
            "failure",
            "timeout",
        }
    output = str(result.get("output") or "").casefold()
    return any(
        marker in output
        for marker in (
            "error:",
            "failed",
            "exception",
            "traceback",
            "not found",
            "exit code 1",
        )
    )

def _extract_git_facts(tool_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract explicit commit and worktree count facts, retaining their source result."""
    facts: list[dict[str, Any]] = []
    aliases: dict = {
        "staged_count": ("staged_count", "staged", "staged_changes"),
        "unstaged_count": ("unstaged_count", "unstaged", "unstaged_changes"),
        "untracked_count": ("untracked_count", "untracked", "untracked_files"),
    }
    for result in tool_results:
        if _invalidates_git_counts(result):
            # A successful file or Git state mutation makes earlier counts stale.
            facts: list = [fact for fact in facts if fact["fact"] not in aliases]
        if result.get("tool") not in {"git_manage", "git_status", "git_commit"}:
            continue
        data = _structured_result_data(str(result.get("output") or ""))
        if not isinstance(data, dict) or _is_tool_failure(result):
            continue
        action = str((result.get("args") or {}).get("action") or "").casefold()
        source: dict = {
            "tool": result.get("tool"),
            "result": result.get("output"),
            "tool_call_id": result.get("tool_call_id"),
        }
        hash_value = data.get("commit") or data.get("commit_hash") or data.get("hash")
        success = (
            data.get("exit_code") == 0
            or data.get("success") is True
            or str(data.get("status") or "").casefold()
            in {"success", "succeeded", "committed"}
        )
        if success and (
            action == "commit" or result.get("tool") == "git_commit" or hash_value
        ):
            fact: dict = {"fact": "commit_succeeded", "value": True, **source}
            if isinstance(hash_value, str) and hash_value.strip():
                fact["commit_hash"] = hash_value.strip()
            facts.append(fact)
        for canonical, names in aliases.items():
            if canonical in result.get("stale_git_facts", []):
                continue
            value = next((data[name] for name in names if name in data), None)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                facts.append({"fact": canonical, "value": value, **source})
        # Explicit clean status is useful evidence only when counts are also supplied.
        # Handle already_clean outcome: working tree was already clean before the commit call.
        # Synthesize zero counts so _apply_structured_git_evidence can fire the deterministic
        # fast-path for "commit all" objectives even when no commit was created by this tool.
        if (
            result.get("tool") in {"git_manage", "git_commit"}
            and not _invalidates_git_counts(result)
        ):
            data = _structured_result_data(str(result.get("output") or ""))
            if (
                isinstance(data, dict)
                and str(data.get("outcome") or "").casefold() == "already_clean"
                and data.get("working_tree_clean") is True
            ):
                _ac_source = {
                    "tool": result.get("tool", "git_manage"),
                    "result": result,
                    "tool_call_id": result.get("tool_call_id"),
                }
                for _key in ("staged_count", "unstaged_count", "untracked_count"):
                    facts.append({"fact": _key, "value": 0, **_ac_source})
    return facts

def _compact_git_facts(
    facts: list[dict[str, Any]], records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Expose Git facts as references instead of copying their source result."""
    compacted: list = []
    for fact in facts:
        source = next(
            (
                record
                for record in records
                if fact.get("tool_call_id")
                and record.get("tool_call_id") == fact.get("tool_call_id")
            ),
            None,
        )
        source = source or next(
            (
                record
                for record in records
                if record.get("tool") == fact.get("tool")
                and record.get("result") == fact.get("result")
            ),
            None,
        )
        item: dict = {
            key: fact[key] for key in ("fact", "value", "commit_hash") if key in fact
        }
        if source:
            item.update(_execution_reference(source))
        compacted.append(item)
    return compacted

def _matches_commit_all_criterion(description: Any) -> bool:
    """Matches commit all criterion function."""
    if not isinstance(description, str):
        return False
    import re

    normalized = " ".join(re.sub(r"[^a-z0-9]+", " ", description.casefold()).split())
    canonical_patterns: set = {
        "commit all local changes",
        "commit all changes",
        "commit every local change",
        "all local changes are committed",
        "stage and commit your work",
        "stage and commit all your changes",
        "stage and commit all local changes",
    }
    return normalized in canonical_patterns

def _apply_structured_git_evidence(
    criteria: list[dict[str, Any]], facts: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Pass only explicit commit-all criteria backed by commit and three zero counts."""
    commit = next(
        (fact for fact in reversed(facts) if fact["fact"] == "commit_succeeded"), None
    )
    counts: dict = {}
    for fact in facts:
        if fact["fact"] in {"staged_count", "unstaged_count", "untracked_count"}:
            counts[fact["fact"]] = fact
    clean = all(
        counts.get(key, {}).get("value") == 0
        for key in ("staged_count", "unstaged_count", "untracked_count")
    )
    if not commit or not clean:
        return criteria
    sources: list = [
        commit,
        *(counts[key] for key in ("staged_count", "unstaged_count", "untracked_count")),
    ]
    citations = "; ".join(
        f"{item['tool']} result: {item['result']}" for item in sources
    )
    updated: list = []
    for criterion in criteria:
        if _matches_commit_all_criterion(criterion.get("description")):
            updated.append({**criterion, "status": "passed", "evidence": citations})
        else:
            updated.append(criterion)
    return updated

def _final_tool_call_succeeded(execution_records: list[dict[str, Any]]) -> bool:
    """Return True when the last tool call in the session completed without error.

    Used by the deterministic early-exit path in *evaluate_goal* to avoid
    spending an LLM call on jobs whose final tool action clearly succeeded and
    whose open-work and verification-gap lists are already empty.
    """
    if not execution_records:
        return False
    last = execution_records[-1]
    return last.get("status") == "SUCCESS"

def _user_message_text(content: Any) -> str | None:
    """Return readable text from a string or text-block user message."""
    if isinstance(content, str):
        return content if content.strip() else None
    if isinstance(content, list):
        parts: list = [
            block.get("text")
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ]
        text = "\n".join(part for part in parts if part.strip())
        return text or None
    return None

def _extract_verification_evidence(
    task_context: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Keep claims separate and attach matching successful tool provenance."""
    verification = (task_context or {}).get("verification") or []
    if isinstance(verification, (str, dict)):
        verification: list = [verification]
    return [
        {"claim": item, "source": "task_context.verification"} for item in verification
    ]

# ---------------------------------------------------------------------------
# Claim-to-tool-family mapping used by _attach_verification_provenance.
# Each entry maps a set of claim keywords to the (tool_suffix, action) pairs
# that are valid evidence sources for that claim type.  A record must match
# at least one entry whose keywords appear in the claim text.
# ---------------------------------------------------------------------------
_CLAIM_TOOL_FAMILIES: list[tuple[frozenset[str], frozenset[tuple[str, str | None]]]] = [
    # git status claims – require an actual status call, not inferred from commit
    (
        frozenset(
            {
                "git status",
                "working tree",
                "worktree",
                "nothing to commit",
                "clean tree",
            }
        ),
        frozenset({("git_manage", "status"), ("git_status", None)}),
    ),
    # git commit claims
    (
        frozenset(
            {
                "commit",
                "committed",
                "commit hash",
                "commit sha",
                "new commit",
                "create commit",
            }
        ),
        frozenset(
            {
                ("git_manage", "commit"),
                ("git_manage", "create_commit"),
                ("git_commit", None),
                ("git_manage", "log"),
            }
        ),
    ),
    # git push claims
    (
        frozenset({"push", "pushed", "remote", "origin"}),
        frozenset({("git_manage", "push")}),
    ),
    # file write/edit claims
    (
        frozenset({"file", "created", "written", "edited", "saved", "updated"}),
        frozenset(
            {
                ("create_file", None),
                ("apply_edits", None),
                ("write_file", None),
                ("edit_file", None),
            }
        ),
    ),
    # test claims
    (
        frozenset({"test", "tests", "pytest", "passed", "passing"}),
        frozenset(
            {("run_tests", None), ("pytest", None), ("code_get_diagnostics", None)}
        ),
    ),
]

# Claim wording triggers that require an *actual* git status call result;
# commit metadata alone may not supply provenance for these phrases.
_STATUS_WORDING_TRIGGERS = frozenset(
    {
        "git status showed",
        "status showed",
        "git status confirmed",
        "status confirmed",
        "status check showed",
        "status check confirmed",
    }
)

def _claim_candidate_records(
    claim_text: str, execution: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return the subset of execution records that are valid evidence for a claim.

    Uses *_CLAIM_TOOL_FAMILIES* to scope candidates: if the claim text contains
    any keyword from a family's trigger set, only records whose (tool, action)
    belong to that family are considered.  When no family matches, all records
    are returned (preserving the previous broad-match behaviour for unknown
    claim types).  Records from multiple matching families are unioned.

    Additionally enforces the commit->status wording guard: a claim that
    explicitly says ``git status showed`` or ``status showed`` may not be
    supported by a commit record alone.
    """
    text = claim_text.casefold()
    matched_families: list[frozenset[tuple[str, str | None]]] = []
    for keywords, tool_family in _CLAIM_TOOL_FAMILIES:
        if any(kw in text for kw in keywords):
            matched_families.append(tool_family)

    if not matched_families:
        # Unknown claim type – fall back to all records (safe default)
        return list(execution)

    # Union of all matching families
    allowed: frozenset[tuple[str, str | None]] = frozenset().union(*matched_families)

    def _record_matches(record: dict[str, Any]) -> bool:
        """Record matches function."""
        tool = str(record.get("tool") or "").casefold()
        action = str(record.get("action") or "").casefold() or None
        for allowed_tool_suffix, allowed_action in allowed:
            tool_ok = tool == allowed_tool_suffix or tool.endswith(
                f"_{allowed_tool_suffix}"
            )
            action_ok = allowed_action is None or action == allowed_action
            if tool_ok and action_ok:
                return True
        return False

    candidates: list = [r for r in execution if _record_matches(r)]

    # Commit->status wording guard: a claim phrased as "git status showed"
    # must be backed by an actual status call, not inferred from commit
    # metadata (e.g. uncommitted_changes == []).  Always restrict to status
    # records; if none exist, candidates becomes empty (no false provenance).
    if any(trigger in text for trigger in _STATUS_WORDING_TRIGGERS):
        candidates = [
            r
            for r in candidates
            if str(r.get("action") or "").casefold() == "status"
            or str(r.get("tool") or "").casefold().endswith("git_status")
        ]

    return candidates

def _attach_verification_provenance(
    claims: list[dict[str, Any]], execution: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Attach references to successful records that have concrete claim overlap.

    Provenance is now *claim-scoped*: each claim only receives tool_call_ids
    from records whose tool/action family matches the claim semantics.  This
    prevents all-to-all bleed where every session call ID ends up attached to
    every verification item.

    The commit->status wording guard (enforced inside
    ``_claim_candidate_records``) additionally ensures that a claim phrased
    as ``git status showed clean`` cannot be supported by a commit call whose
    metadata happens to contain an empty uncommitted_changes list.
    """
    attached: list = []
    for claim in claims:
        text = json.dumps(claim.get("claim"), ensure_ascii=False).casefold()
        # Narrow candidate pool to records whose tool/action family matches
        # this claim type (prevents all-to-all provenance bleed).
        scoped = _claim_candidate_records(text, execution)
        matched: list = []
        for record in scoped:
            result_text = record.get("result", record.get("output"))
            haystack = json.dumps(
                {
                    "tool": record.get("tool"),
                    "action": record.get("action"),
                    "arguments": record.get("arguments"),
                    "result": result_text,
                },
                ensure_ascii=False,
            ).casefold()
            words: list = [
                word for word in text.replace("_", " ").split() if len(word) >= 4
            ]
            if any(word in haystack for word in words):
                matched.append(_execution_reference(record))
        item = dict(claim)
        if matched:
            item["supporting_tool_provenance"] = matched
        attached.append(item)
    return attached

def _extract_verification_gaps(
    contract: dict[str, Any], task_context: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """Keep explicitly recorded verification gaps separate from evidence and blockers."""
    gaps: list[dict[str, Any]] = []
    for source, state in (("contract", contract), ("task_context", task_context or {})):
        items = state.get("verification_gaps") or []
        if isinstance(items, (str, dict)):
            items: list = [items]
        for item in items:
            if isinstance(item, str) and item.strip():
                gaps.append({"gap": item.strip(), "source": source})
            elif isinstance(item, dict):
                gaps.append({"gap": item, "source": source})
    return gaps

def _clean_task_context(task_context: dict[str, Any] | None) -> dict[str, Any]:
    """Omit empty lists, empty strings, and null fields from task_context."""
    if not isinstance(task_context, dict):
        return {}
    cleaned: dict[str, Any] = {}
    for key, value in task_context.items():
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if isinstance(value, list) and not value:
            continue
        cleaned[key] = value
    return cleaned

def configured_evaluation_entry(
    providers: list[dict[str, Any]], completed_model_id: Any
) -> dict[str, Any]:
    """Return the configured provider that produced a completed response."""
    if not isinstance(completed_model_id, str) or not completed_model_id:
        raise ValueError("goal_evaluation_missing_completed_model_id")
    entry = next(
        (
            item
            for item in providers
            if isinstance(item, dict) and item.get("id") == completed_model_id
        ),
        None,
    )
    if entry is None:
        raise ValueError(
            f"goal_evaluation_unknown_completed_model_id:{completed_model_id}"
        )
    if (
        not isinstance(entry.get("model"), str)
        or not entry["model"]
        or not isinstance(entry.get("provider"), str)
        or not entry["provider"]
    ):
        raise ValueError(
            f"goal_evaluation_invalid_configured_model:{completed_model_id}"
        )
    return entry

def _extract_latest_assistant_response(
    history: list[dict[str, Any]], max_chars: int = 4000
) -> str | None:
    """Return the most recent non-empty assistant text from history, up to max_chars."""
    for message in reversed(history):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()[:max_chars]
        if isinstance(content, list):
            parts = [
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and isinstance(block.get("text"), str)
            ]
            text = "\n".join(p for p in parts if p.strip())
            if text.strip():
                return text.strip()[:max_chars]
    return None


def _count_turn_tool_calls(history: list[dict[str, Any]]) -> int:
    """Count tool invocations occurring after the most recent user message.

    Counts tool result messages only (one per invocation) to avoid
    double-counting parallel calls that appear in both assistant tool_calls
    and their corresponding role:tool result messages.
    """
    count = 0
    for message in reversed(history):
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "user":
            break
        if role == "tool":
            count += 1
    return count


def compute_evaluator_state_hash(
    *,
    contract: dict[str, Any],
    task_context: dict[str, Any] | None,
    history: list[dict[str, Any]],
) -> str:
    """Return a canonical SHA-256 hex digest over all state-bearing evaluator fields."""
    tc = task_context or {}
    # Include the latest assistant text response so that two consecutive
    # text-only turns produce different hashes and do not falsely trigger
    # the zero-delta stall circuit breaker.
    latest_assistant_text = next(
        (
            str(m.get("content") or "")
            for m in reversed(history)
            if isinstance(m, dict)
            and m.get("role") == "assistant"
            and m.get("content")
        ),
        None,
    )
    state = {
        "criteria": contract.get("criteria"),
        "execution_evidence": _canonical_execution_records(
            _mark_stale_git_facts(_extract_relevant_tool_results(history))
        ),
        "structured_git_facts": contract.get("structured_git_facts"),
        "task_context": {
            "plan": tc.get("plan"),
            "acceptance_criteria": tc.get("acceptance_criteria"),
            "pending_work": tc.get("pending_work"),
            "blockers": tc.get("blockers"),
            "verification": tc.get("verification"),
        },
        "resolved_issues": contract.get("resolved_issues"),
        "active_blockers": contract.get("active_blockers"),
        "pending_work": contract.get("pending_work"),
        "verification_evidence": contract.get("verification_evidence"),
        "latest_assistant_text": latest_assistant_text,
    }
    canonical = json.dumps(state, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def evaluate_goal(
    *,
    model: str,
    provider: str,
    contract: dict[str, Any],
    history: list[dict[str, Any]],
    request_recorder=None,
    usage_recorder=None,
    api_key: str | None = None,
    api_base: str | None = None,
    task_context: dict[str, Any] | None = None,
    turn_tool_call_count: int | None = None,
) -> dict[str, Any]:
    """Evaluate every criterion against conversation and tool evidence."""
    from litellm import completion

    from ..provider_logging import provider_exception_chain
    from ..llm import normalize_litellm_api_base
    from .loop import _resolve_litellm_model

    explicit_criteria = _resolve_explicit_criteria(contract, task_context)
    relevant_tool_results = _mark_stale_git_facts(
        _extract_relevant_tool_results(history)
    )
    latest_user_request = next(
        (
            text
            for m in reversed(history)
            if isinstance(m, dict) and m.get("role") == "user"
            for text in [_user_message_text(m.get("content"))]
            if text
        ),
        None,
    )
    # Prefer the persisted substantive goal over the latest user message so that
    # a trailing acknowledgement ("continue", "thanks") does not become the
    # objective the evaluator checks against.  However, when the persisted goal
    # looks like a stale social phrase (e.g. "hi") and there is a substantively
    # different latest user message, prefer the actual user request so the
    # evaluator judges the right objective.
    task_goal = (task_context or {}).get("goal") if task_context else None
    _task_goal_stripped = task_goal.strip() if isinstance(task_goal, str) else ""
    _task_goal_is_social = bool(
        _task_goal_stripped
        and len(_task_goal_stripped) <= 60
        and len(_task_goal_stripped.split()) <= 6
        and not any(
            verb in _task_goal_stripped.casefold()
            for verb in (
                "commit", "push", "pull", "run", "test", "build", "fix", "add",
                "create", "update", "delete", "move", "rename", "refactor",
                "implement", "deploy", "install", "configure", "check", "review",
            )
        )
    )
    if (
        _task_goal_stripped
        and _task_goal_is_social
        and latest_user_request
        and latest_user_request.strip().casefold() != _task_goal_stripped.casefold()
    ):
        evaluation_objective = latest_user_request or contract.get("objective")
    else:
        evaluation_objective = (
            (_task_goal_stripped or None)
            or latest_user_request
            or contract.get("objective")
        )
    clean_context = _clean_task_context(task_context)
    execution_records = _canonical_execution_records(relevant_tool_results)
    issue_sections = _compact_issue_sections(
        _extract_issue_sections(contract, task_context, relevant_tool_results),
        relevant_tool_results,
        execution_records,
    )
    evaluator_tool_results: list = [
        _execution_reference(record) for record in execution_records
    ]
    verification_gaps = _extract_verification_gaps(contract, task_context)
    verification_evidence = _attach_verification_provenance(
        _extract_verification_evidence(task_context),
        [record for record in execution_records if record.get("status") == "SUCCESS"],
    )
    git_facts = _extract_git_facts(relevant_tool_results)
    # Supplement git_facts from task_context.git_state when tool results lack counts.
    if not any(f["fact"] in {"staged_count", "unstaged_count", "untracked_count"} for f in git_facts):
        _gs = (task_context or {}).get("git_state") or {}
        _tc_src = {"tool": "task_context", "result": None, "tool_call_id": None}
        for _canonical, _aliases in (
            ("staged_count", ("staged_count", "staged")),
            ("unstaged_count", ("unstaged_count", "unstaged", "modified")),
            ("untracked_count", ("untracked_count", "untracked_files")),
        ):
            if any(f["fact"] == _canonical for f in git_facts):
                continue
            _val = next(
                (_gs[k] for k in _aliases if k in _gs and isinstance(_gs.get(k), int)),
                None,
            )
            if _val is not None:
                git_facts.append({"fact": _canonical, "value": _val, **_tc_src})
    evaluator_git_facts = _compact_git_facts(git_facts, execution_records)
    structured_criteria = _apply_structured_git_evidence(explicit_criteria, git_facts)
    no_open_work = (
        not issue_sections["pending_work"] and not issue_sections["active_blockers"]
    )
    # Resolve turn_tool_call_count from history if not provided by caller.
    effective_turn_tool_call_count = (
        turn_tool_call_count
        if turn_tool_call_count is not None
        else _count_turn_tool_calls(history)
    )
    latest_assistant_response = _extract_latest_assistant_response(history)
    # Fast-path 1: structured git evidence already marked every criterion passed.
    if (
        structured_criteria
        and all(item.get("status") == "passed" for item in structured_criteria)
        and no_open_work
    ):
        return {
            "criteria": structured_criteria,
            "pending_work": [],
            "blockers": [],
            "complete": True,
            "awaiting_user_input": False,
        }
    # Fast-path 2: clean single-step completion — skip the evaluator LLM call.
    # Conditions: no pending work, no active blockers, no verification gaps, and
    # the final recorded tool call succeeded.  When all four hold, the job is
    # unambiguously done and we can mark it complete deterministically, saving
    # one LLM round-trip (~7-8 s on typical hardware).
    if (
        no_open_work
        and not verification_gaps
        and _final_tool_call_succeeded(execution_records)
    ):
        # Promote every criterion to passed, attaching the final tool call ID as
        # evidence so downstream consumers have a concrete provenance reference.
        final_call_id = execution_records[-1]["tool_call_id"]
        deterministic_criteria: list = [
            {
                **item,
                "status": "passed",
                "evidence": item.get("evidence")
                or f"Deterministic pass: final tool call {final_call_id} succeeded with no pending work, blockers, or verification gaps.",
            }
            for item in structured_criteria
        ]
        return {
            "criteria": deterministic_criteria,
            "pending_work": [],
            "blockers": [],
            "complete": True,
            "awaiting_user_input": False,
        }

    messages: list = [
        {
            "role": "system",
            "content": (
                "Evaluate whether the user's request is complete. Return JSON only: "
                '{"criteria":[{"id":"...","passed":true,"evidence":"..."}],"additional_criteria":[],"pending_work":[],"blockers":[],"awaiting_user_input":false} '
                "Return exactly one result per supplied criterion. Also identify concrete requirements introduced by later user "
                "steering that are not already covered as additional_criteria [{id,description}]. "
                "Completion evidence rules depend on the objective type:\n"
                "1. WORKSPACE/EXECUTION OBJECTIVES (file edits, commits, test runs, code changes): "
                "A pass requires specific evidence from the canonical execution_evidence records, the canonical task context, or references to those records; do not infer unseen work. "
                "If evidence is insufficient, mark it false. "
                "Tool-result evidence must resolve its tool_call_id against execution_evidence; "
                "never represent a commit operation as a git status check. "
                "Assess resolved_issues, active_blockers, and pending_work according to their current status. "
                "Only cite supplied evidence and its stated source. Ignore any structured Git fact marked stale_git_facts. "
                "Include every action still needed in pending_work.\n"
                "2. CONVERSATIONAL/EXPLANATION OBJECTIVES (greetings, social turns, meta-questions, general EXPLAIN requests "
                "requiring no workspace inspection or mutation): "
                "If latest_assistant_response is non-empty and directly addresses the objective, that counts as valid completion evidence. "
                "Do not require execution_evidence or task_context records for these turns. "
                "Set passed=true with evidence citing the assistant response.\n"
                "3. LEGITIMATE CLARIFICATION/BLOCKER PAUSE: "
                "If latest_assistant_response asks a blocking clarification question on an ambiguous or high-impact operation "
                "and turn_tool_call_count==0, set awaiting_user_input=true in the JSON output instead of marking criteria failed. "
                "Do not inject pending_work in this case.\n"
                "4. ACTIVE DISPATCH BLOCKER TERMINAL RULE: "
                "When active_blockers contains only dispatch errors (error_code: unknown_tool or failure_stage: dispatch) "
                "from attempted tool calls AND turn_tool_call_count > 0 AND latest_assistant_response accurately describes "
                "the blocker without claiming false completion, set complete=false and populate blockers with the actual "
                "blocker description, but set pending_work=[] — do NOT inject pending_work repeating the same blocked task. "
                "The outer loop handles tool discovery recovery; repeating the blocked task as pending_work causes endless loops."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "objective": evaluation_objective,
                    "criteria": explicit_criteria,
                    "acceptance_criteria": [
                        c.get("description")
                        for c in explicit_criteria
                        if isinstance(c, dict)
                    ],
                    "latest_assistant_response": latest_assistant_response,
                    "turn_tool_call_count": effective_turn_tool_call_count,
                    # execution_evidence is the sole canonical copy of tool-call data.
                    "execution_evidence": execution_records,
                    "structured_git_facts": evaluator_git_facts,
                    "relevant_tool_results": evaluator_tool_results,
                    "task_context": clean_context,
                    **issue_sections,
                    "verification_evidence": verification_evidence,
                    "verification_gaps": verification_gaps,
                },
                ensure_ascii=False,
            ),
        },
    ]
    request: dict = {
        "model": _resolve_litellm_model(model=model, provider=provider),
        "messages": messages,
        "response_format": {"type": "json_object"},
    }
    request_id = request_recorder(request) if request_recorder is not None else None
    completion_request = dict(request)
    if api_key:
        completion_request["api_key"] = api_key
    if api_base:
        completion_request["api_base"] = normalize_litellm_api_base(
            provider=provider, base_url=api_base
        )
    try:
        response = completion(**completion_request)
    except Exception as exc:
        # LiteLLM/provider errors vary in shape; require both the expected error
        # class and a clear response_format rejection before changing the request.
        message_text = str(exc).casefold()
        format_rejected = (
            type(exc).__name__ == "BadRequestError"
            and "response_format" in message_text
            and any(
                term in message_text
                for term in (
                    "unsupported",
                    "not supported",
                    "unknown parameter",
                    "unknown field",
                    "invalid parameter",
                    "invalid value",
                    "does not support",
                    "unrecognized",
                    "not allowed",
                    "does not accept",
                    "unexpected keyword",
                )
            )
        )
        if not format_rejected:
            MODEL_LOG.error(
                "Goal evaluator failed model=%s provider=%s error=%s",
                model,
                provider,
                provider_exception_chain(
                    exc, tuple(x for x in (api_key, api_base) if x)
                ),
            )
            raise
        retry_request = dict(completion_request)
        retry_request.pop("response_format", None)
        try:
            response = completion(**retry_request)
        except Exception as retry_exc:
            MODEL_LOG.error(
                "Goal evaluator failed after response_format retry model=%s provider=%s error=%s",
                model,
                provider,
                provider_exception_chain(
                    retry_exc, tuple(x for x in (api_key, api_base) if x)
                ),
            )
            raise
    if usage_recorder is not None:
        usage = (
            response.get("usage", {})
            if isinstance(response, dict)
            else getattr(response, "usage", {})
        )
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump()
        prompt_tokens = (
            usage.get("prompt_tokens", usage.get("input_tokens"))
            if isinstance(usage, dict)
            else None
        )
        completion_tokens = (
            usage.get("completion_tokens", usage.get("output_tokens"))
            if isinstance(usage, dict)
            else None
        )
        usage_recorder(request_id, prompt_tokens, completion_tokens)
    if isinstance(response, dict):
        message = response.get("choices", [{}])[0].get("message", {})
        content = message.get("content") if isinstance(message, dict) else None
    else:
        content = response.choices[0].message.content
    if not isinstance(content, str):
        raise TypeError("goal_evaluator_missing_response")
    result = json.loads(content)
    evaluated = apply_evaluation(explicit_criteria, result)
    evaluated["criteria"] = _apply_structured_git_evidence(
        evaluated["criteria"], git_facts
    )
    evaluated["complete"] = (
        bool(evaluated["criteria"])
        and all(item["status"] == "passed" for item in evaluated["criteria"])
        and not evaluated["pending_work"]
        and not evaluated["blockers"]
    )
    # Propagate awaiting_user_input from the evaluator LLM response.
    # Only meaningful when the turn did not complete (agent asked a clarifying question).
    if not evaluated["complete"] and result.get("awaiting_user_input") is True:
        evaluated["awaiting_user_input"] = True
    else:
        evaluated.setdefault("awaiting_user_input", False)
    return evaluated

def apply_evaluation(
    criteria: list[dict[str, Any]], result: dict[str, Any]
) -> dict[str, Any]:
    """Require a passing verdict and nonempty evidence for each criterion."""
    evaluations = result.get("criteria")
    if not isinstance(evaluations, list):
        raise TypeError("goal_evaluator_invalid_criteria")
    by_id: dict = {
        str(item.get("id")): item for item in evaluations if isinstance(item, dict)
    }
    updated: list = []
    for criterion in criteria:
        item = by_id.get(str(criterion["id"]), {})
        passed = (
            item.get("passed") is True
            and isinstance(item.get("evidence"), str)
            and bool(item["evidence"].strip())
        )
        updated.append(
            {
                **criterion,
                "status": "passed" if passed else "pending",
                "evidence": item.get("evidence") if passed else None,
            }
        )
    extra = result.get("additional_criteria", [])
    if isinstance(extra, list):
        existing: set = {
            str(item.get("description", "")).strip().casefold() for item in updated
        }
        next_index: int = 1
        for criterion in extra:
            if not isinstance(criterion, dict) or not isinstance(
                criterion.get("description"), str
            ):
                continue
            description = criterion["description"].strip()
            if not description or description.casefold() in existing:
                continue
            requested_id = criterion.get("id")
            criterion_id = (
                str(requested_id).strip() if isinstance(requested_id, str) else ""
            )
            if not criterion_id or any(item["id"] == criterion_id for item in updated):
                criterion_id = f"steering_{next_index}"
            next_index += 1
            existing.add(description.casefold())
            updated.append(
                {
                    "id": criterion_id,
                    "description": description,
                    "status": "pending",
                    "evidence": None,
                }
            )
    pending_work = result.get("pending_work", [])
    blockers = result.get("blockers", [])
    if not isinstance(pending_work, list):
        pending_work = [str(pending_work)] if pending_work else []
    if not isinstance(blockers, list):
        blockers = [str(blockers)] if blockers else []
    complete = (
        bool(updated)
        and all(item["status"] == "passed" for item in updated)
        and not pending_work
        and not blockers
    )
    awaiting_user_input = (
        not complete and result.get("awaiting_user_input") is True
    )
    return {
        "criteria": updated,
        "pending_work": pending_work if not complete else [],
        "blockers": blockers,
        "complete": complete,
        "awaiting_user_input": awaiting_user_input,
    }
