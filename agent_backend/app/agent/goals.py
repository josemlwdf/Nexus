"""Goal contracts and evidence-based completion evaluation."""

from __future__ import annotations

import json
from typing import Any


def evaluate_goal(*, model: str, provider: str, contract: dict[str, Any], history: list[dict[str, Any]],
                  request_recorder=None, usage_recorder=None, api_key: str | None = None,
                  api_base: str | None = None, task_context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate every criterion against conversation and tool evidence."""
    from litellm import completion
    from .loop import _resolve_litellm_model

    criteria = contract.get("criteria") or []
    messages = [
        {"role": "system", "content": (
            "Evaluate whether the user's request is complete. Return JSON only: "
            '{"criteria":[{"id":"...","passed":true,"evidence":"..."}],"additional_criteria":[],"pending_work":[],"blockers":[]} '
            "Return exactly one result per supplied criterion. Also identify concrete requirements introduced by later user "
            "steering that are not already covered as additional_criteria [{id,description}]. A pass requires specific "
            "evidence from the transcript, canonical task context, or tool results; do not infer unseen work. If evidence "
            "is insufficient, mark it false. Include every action still needed in pending_work."
        )},
        {"role": "user", "content": json.dumps({"objective": contract.get("objective"), "criteria": criteria,
                                                    "constraints": contract.get("constraints", []),
                                                    "task_context": task_context or {},
                                                    "transcript": history[-24:]}, ensure_ascii=False)},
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
    return apply_evaluation(criteria, result)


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
