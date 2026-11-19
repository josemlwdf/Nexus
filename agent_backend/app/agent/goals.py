"""Goal contracts and evidence-based completion evaluation."""

from __future__ import annotations

import json
from typing import Any

_GENERIC_CRITERIA_PHRASES = frozenset({
    "satisfy the user's request",
    "satisfy the users request",
    "complete the request",
    "fulfill the request",
})

_INTERNAL_META_TOOLS = frozenset({"update_task_context"})

_MAX_TOOL_OUTPUT_CHARS = 1_000


def classify_task_turn(*, model: str, provider: str, objective: str, message: str) -> bool:
    """Return true only when the model clearly identifies a distinct objective."""
    from litellm import completion
    from .loop import _resolve_litellm_model
    response = completion(model=_resolve_litellm_model(model=model, provider=provider),
        messages=[{"role": "system", "content": 'Classify whether the latest user turn starts a new, unrelated objective. Return JSON only: {"new_task": true|false}. Mark false for follow-up, correction, clarification, status request, or ambiguous cases.'},
                  {"role": "user", "content": json.dumps({"active_objective": objective, "new_turn": message}, ensure_ascii=False)}],
        response_format={"type": "json_object"})
    if isinstance(response, dict):
        content = response.get("choices", [{}])[0].get("message", {}).get("content")
    else:
        content = response.choices[0].message.content
    return bool(json.loads(content).get("new_task") is True)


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
            tc_criteria.append({
                "id": f"ac_{index}",
                "description": item.strip(),
                "status": "pending",
                "evidence": None,
            })
        elif isinstance(item, dict) and isinstance(item.get("description"), str) and item["description"].strip():
            tc_criteria.append({
                "id": item.get("id") or f"ac_{index}",
                "description": item["description"].strip(),
                "status": item.get("status", "pending"),
                "evidence": item.get("evidence"),
            })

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
        existing_descriptions = {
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
            f"Fulfill objective: {objective}" if objective
            else "Satisfy the user's request"
        )
        return [{
            "id": "criterion_1",
            "description": fallback_desc,
            "status": "pending",
            "evidence": None,
        }]

    return explicit_contract


def _extract_relevant_tool_results(
    history: list[dict[str, Any]],
    max_results: int = 10,
) -> list[dict[str, Any]]:
    """Extract up to max_results recent tool executions from history."""
    # Build a map from tool_call_id -> tool result message
    tool_results_by_id: dict[str, dict[str, Any]] = {}
    for message in history:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "tool":
            tool_call_id = message.get("tool_call_id") or message.get("id")
            if tool_call_id:
                tool_results_by_id[str(tool_call_id)] = message

    extracted: list[dict[str, Any]] = []
    for message in reversed(history):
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
                    raw_args = {"raw": args_str}

            # Unwrap invoke_tool calls to their actual target
            if tool_name == "invoke_tool":
                tool_name = raw_args.get("tool_name") or raw_args.get("name") or tool_name
                inner_args = raw_args.get("tool_input") or raw_args.get("arguments") or {}
                if isinstance(inner_args, str):
                    try:
                        inner_args = json.loads(inner_args)
                    except (TypeError, ValueError):
                        inner_args = {"raw": inner_args}
                raw_args = inner_args if isinstance(inner_args, dict) else raw_args

            # Skip internal meta-tools whose state is captured in task_context
            if tool_name in _INTERNAL_META_TOOLS:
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
                    output = (
                        raw_output[:half]
                        + f"\n... [{len(raw_output) - _MAX_TOOL_OUTPUT_CHARS} chars truncated] ...\n"
                        + raw_output[-half:]
                    )
                else:
                    output = raw_output

            entry: dict[str, Any] = {"tool": tool_name, "args": raw_args}
            if output is not None:
                entry["output"] = output
            extracted.append(entry)

    extracted.reverse()
    return extracted


def _extract_issue_sections(
    contract: dict[str, Any],
    task_context: dict[str, Any] | None,
    tool_results: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Build current issue sections; historical errors need direct later recovery evidence."""
    sections: dict[str, list[dict[str, Any]]] = {
        "resolved_issues": [], "active_blockers": [], "pending_work": [],
    }
    seen: dict[str, set[str]] = {key: set() for key in sections}

    def add(section: str, text: Any, source: str, evidence: Any = None) -> None:
        if not isinstance(text, str) or not text.strip():
            return
        item: dict[str, Any] = {"issue": text.strip(), "source": source}
        if evidence is not None:
            item["supporting_evidence"] = evidence
        key = item["issue"].casefold()
        if key not in seen[section]:
            seen[section].add(key)
            sections[section].append(item)

    tc = task_context or {}
    for source, state in (("contract", contract), ("task_context", tc)):
        for item in state.get("blockers") or []:
            add("active_blockers", item, source)
        for item in state.get("pending_work") or []:
            add("pending_work", item, source)

    errors = ("error", "failed", "exception", "traceback", "not found", "exit code 1")
    success_signals = ("success", "succeeded", "completed successfully", "passed", "recovered", "connected")
    for index, result in enumerate(tool_results):
        output = str(result.get("output") or "")
        if not any(word in output.casefold() for word in errors):
            continue
        recovery = next((later for later in tool_results[index + 1:]
                         if later.get("tool") == result.get("tool")
                         and later.get("output")
                         and not any(word in str(later.get("output")).casefold() for word in errors)
                         and any(word in str(later.get("output")).casefold() for word in success_signals)), None)
        if recovery:
            add("resolved_issues", f"Tool '{result.get('tool', 'unknown_tool')}' error: {output[:200].strip()}",
                "tool_result", {"tool": recovery.get("tool"), "result": recovery.get("output")})
    return sections


def _extract_verification_evidence(task_context: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Keep verification claims separate and identify their recorded source."""
    verification = (task_context or {}).get("verification") or []
    if isinstance(verification, (str, dict)):
        verification = [verification]
    return [{"claim": item, "source": "task_context.verification"} for item in verification]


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


def evaluate_goal(*, model: str, provider: str, contract: dict[str, Any], history: list[dict[str, Any]],
                  request_recorder=None, usage_recorder=None, api_key: str | None = None,
                  api_base: str | None = None, task_context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate every criterion against conversation and tool evidence."""
    from litellm import completion
    from .loop import _resolve_litellm_model

    explicit_criteria = _resolve_explicit_criteria(contract, task_context)
    relevant_tool_results = _extract_relevant_tool_results(history)
    clean_context = _clean_task_context(task_context)
    issue_sections = _extract_issue_sections(contract, task_context, relevant_tool_results)
    verification_evidence = _extract_verification_evidence(task_context)

    messages = [
        {"role": "system", "content": (
            "Evaluate whether the user's request is complete. Return JSON only: "
            '{"criteria":[{"id":"...","passed":true,"evidence":"..."}],"additional_criteria":[],"pending_work":[],"blockers":[]} '
            "Return exactly one result per supplied criterion. Also identify concrete requirements introduced by later user "
            "steering that are not already covered as additional_criteria [{id,description}]. A pass requires specific "
            "evidence from the canonical task context, relevant tool results, or verification evidence; do not infer unseen work. "
            "If evidence is insufficient, mark it false. Assess resolved_issues, active_blockers, and pending_work according to their current status. "
            "Only cite supplied evidence and its stated source. Tool-result evidence must name the originating tool and result; "
            "never represent a commit operation as a git status check. Include every action still needed in pending_work."
        )},
        {"role": "user", "content": json.dumps({
            "objective": contract.get("objective"),
            "criteria": explicit_criteria,
            "acceptance_criteria": [c.get("description") for c in explicit_criteria if isinstance(c, dict)],
            "relevant_tool_results": relevant_tool_results,
            "task_context": clean_context,
            **issue_sections,
            "verification_evidence": verification_evidence,
        }, ensure_ascii=False)},
    ]
    request = {"model": _resolve_litellm_model(model=model, provider=provider), "messages": messages,
               "response_format": {"type": "json_object"}}
    request_id = request_recorder(request) if request_recorder is not None else None
    completion_request = dict(request)
    if api_key:
        completion_request["api_key"] = api_key
    if api_base:
        completion_request["api_base"] = api_base
    response = completion(**completion_request)
    if usage_recorder is not None:
        usage = response.get("usage", {}) if isinstance(response, dict) else getattr(response, "usage", {})
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump()
        prompt_tokens = usage.get("prompt_tokens", usage.get("input_tokens")) if isinstance(usage, dict) else None
        completion_tokens = usage.get("completion_tokens", usage.get("output_tokens")) if isinstance(usage, dict) else None
        usage_recorder(request_id, prompt_tokens, completion_tokens)
    if isinstance(response, dict):
        message = response.get("choices", [{}])[0].get("message", {})
        content = message.get("content") if isinstance(message, dict) else None
    else:
        content = response.choices[0].message.content
    if not isinstance(content, str):
        raise ValueError("goal_evaluator_missing_response")
    result = json.loads(content)
    return apply_evaluation(explicit_criteria, result)


def apply_evaluation(criteria: list[dict[str, Any]], result: dict[str, Any]) -> dict[str, Any]:
    """Require a passing verdict and nonempty evidence for each criterion."""
    evaluations = result.get("criteria")
    if not isinstance(evaluations, list):
        raise ValueError("goal_evaluator_invalid_criteria")
    by_id = {str(item.get("id")): item for item in evaluations if isinstance(item, dict)}
    updated = []
    for criterion in criteria:
        item = by_id.get(str(criterion["id"]), {})
        passed = item.get("passed") is True and isinstance(item.get("evidence"), str) and bool(item["evidence"].strip())
        updated.append({**criterion, "status": "passed" if passed else "pending",
                        "evidence": item.get("evidence") if passed else None})
    extra = result.get("additional_criteria", [])
    if isinstance(extra, list):
        existing = {str(item.get("description", "")).strip().casefold() for item in updated}
        next_index = 1
        for criterion in extra:
            if not isinstance(criterion, dict) or not isinstance(criterion.get("description"), str):
                continue
            description = criterion["description"].strip()
            if not description or description.casefold() in existing:
                continue
            requested_id = criterion.get("id")
            criterion_id = str(requested_id).strip() if isinstance(requested_id, str) else ""
            if not criterion_id or any(item["id"] == criterion_id for item in updated):
                criterion_id = f"steering_{next_index}"
            next_index += 1
            existing.add(description.casefold())
            updated.append({"id": criterion_id, "description": description,
                            "status": "pending", "evidence": None})
    pending_work = result.get("pending_work", [])
    blockers = result.get("blockers", [])
    if not isinstance(pending_work, list):
        pending_work = [str(pending_work)] if pending_work else []
    if not isinstance(blockers, list):
        blockers = [str(blockers)] if blockers else []
    complete = (bool(updated) and all(item["status"] == "passed" for item in updated)
                and not pending_work and not blockers)
    return {"criteria": updated, "pending_work": pending_work if not complete else [],
            "blockers": blockers, "complete": complete}
