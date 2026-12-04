"""Task Intent Compiler.

A single model request, exposing exactly one tool (``set_task_context``), that
combines the latest user instruction with the live task context into a
persistent, structured task specification.  The execution agent works from that
specification instead of re-reading the original conversation; the raw user
message is kept in the durable history but is not sent to the execution model.

Ownership model:

* The compiler owns ``goal``, ``acceptance_criteria`` and ``constraints``.
* The execution agent owns progress (``completed_work``, ``verification``,
  ``pending_work``, ``blockers``) and discovered facts/decisions.
* The evaluator is the only component allowed to mark a criterion ``passed``.

The compiler must therefore never be able to declare completion itself: any
proposed criterion status other than ``pending`` is coerced back to the status
already persisted for that criterion (or ``pending``).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from .usage import extract_usage

_INTAKE_LOG = logging.getLogger("nexus.models")

INTENTS = frozenset(
    {
        "new_task",
        "modify_task",
        "continue_task",
        "clarification",
        "cancel_task",
        "chat",
    }
)

# Intents that may change goal/criteria/constraints.
_MUTATING_INTENTS = frozenset({"new_task", "modify_task", "clarification"})
# Intents that keep the persisted specification untouched.
_PRESERVING_INTENTS = frozenset({"continue_task", "cancel_task", "chat"})

_ACTION_VERBS = frozenset(
    {
        "add", "apply", "build", "change", "check", "clean", "commit", "configure",
        "convert", "create", "debug", "delete", "deploy", "diagnose", "document",
        "edit", "ensure", "fix", "generate", "implement", "improve", "install",
        "investigate", "make", "merge", "modify", "move", "optimize", "perform",
        "pull", "push", "rebuild", "refactor", "release", "remove", "rename",
        "replace", "review", "revert", "rewrite", "run", "set", "setup", "ship",
        "show", "simplify", "solve", "stage", "start", "stop", "test", "update",
        "upgrade", "use", "validate", "verify", "write",
    }
)

_GREETING_TOKENS = frozenset(
    {
        "hi", "hello", "hey", "howdy", "yo", "sup", "hiya",
        "thanks", "thank", "ok", "okay", "cool", "great", "good",
        "nice", "yes", "sure", "perfect",
    }
)

_SHORT_FOLLOWUP_RE = re.compile(
    r"^\s*(?:please\s+)?(?:now\s+)?(?:just\s+)?(?:"
    r"continue|proceed|go\s+on|go\s+ahead|keep\s+going|carry\s+on|"
    r"push(?:\s+(?:it|them|these|those|the\s+changes|your\s+changes))?|"
    r"make\s+(?:a|the)\s+summary|summari[sz]e(?:\s+(?:it|this|that))?|summary|"
    r"finish(?:\s+(?:it|up))?|wrap\s+up|"
    r"retry|try\s+again|do\s+it|ship\s+it|commit(?:\s+it)?|"
    r"ok(?:ay)?|thanks|thank\s+you|sounds\s+good|nice|great|good\s+(?:job|work)|well\s+done"
    r")\s*[.!?]*\s*$",
    re.IGNORECASE,
)

_MAX_FIELD_CHARS = 500
_MAX_CRITERIA = 24


class IntakeError(ValueError):
    """Raised when the compiler response cannot be used."""


@dataclass
class TaskSpec:
    """Normalized compiler output plus the compiled criterion specifications."""

    intent: str
    goal: str
    criteria: list[dict[str, Any]] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    project_facts: list[str] = field(default_factory=list)
    completed_work: list[str] = field(default_factory=list)
    pending_work: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    verification: list[str] = field(default_factory=list)
    context: list[str] = field(default_factory=list)
    expected_outcome: str = ""
    unresolved_questions: list[str] = field(default_factory=list)

    def to_state(self, version: int, *, objective: str | None = None) -> dict[str, Any]:
        """Return the full structured state dictionary for persistence."""
        return {
            "version": int(version),
            "intent": self.intent,
            "objective": (objective or self.goal).strip(),
            "goal": self.goal,
            "expected_outcome": self.expected_outcome,
            "context": list(self.context),
            "unresolved_questions": list(self.unresolved_questions),
            "criteria": [dict(item) for item in self.criteria],
            "constraints": list(self.constraints),
            "decisions": list(self.decisions),
            "project_facts": list(self.project_facts),
            "completed_work": list(self.completed_work),
            "pending_work": list(self.pending_work),
            "blockers": list(self.blockers),
            "verification": list(self.verification),
        }


# ---------------------------------------------------------------------------
# Classification helpers (deterministic fast-path predicates)
# ---------------------------------------------------------------------------


def is_greeting(text: str) -> bool:
    """Return True when every word of the text is a greeting/social token.

    Punctuation is ignored, so "Hi!" and "hello, thanks." are greetings.  This is
    the single greeting predicate shared by the HTTP intake and the agent loop.
    """
    tokens = set(re.findall(r"[a-z0-9]+", str(text or "").casefold()))
    return bool(tokens) and tokens.issubset(_GREETING_TOKENS)


_SIMPLE_GIT_RE = re.compile(
    r"^\s*(?:please\s+|now\s+|just\s+)*(?:git\s+)?"
    r"(?:commit|stage|push|pull|diff|status|log)\b"
    r"(?:\s+(?:all|everything|the|my|your|these|those|this|changes|change|changed|"
    r"files|file|modified|pending|current|work|and|then|it|them|now|please|"
    r"to|with|a|message|git|commit|push|stage|status|diff|log))*"
    r"\s*[.!?]*\s*$",
    re.IGNORECASE,
)


def is_simple_task(text: str) -> bool:
    """Return True for single-step git requests such as "commit all".

    These carry no goal worth an LLM compile: the deterministic specification
    built from the user text is sufficient, so intake skips the compiler call.
    """
    value = str(text or "").strip()
    if not value or len(value.split()) > 8:
        return False
    return bool(_SIMPLE_GIT_RE.match(value))


def is_short_followup(text: str) -> bool:
    """Return True for flow-control follow-ups such as "continue" or "push"."""
    value = str(text or "").strip()
    if not value or len(value.split()) > 6:
        return False
    return bool(_SHORT_FOLLOWUP_RE.match(value))


def _has_actionable_content(text: str) -> bool:
    """Return True when the turn carries work, not just an informational question.

    Bullets, action verbs and multi-word instructions are actionable.  A
    multi-word question is informational and stays conversational.
    """
    value = str(text or "").strip()
    if not value:
        return False
    if any(re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)\S", line) for line in value.splitlines()):
        return True
    tokens = set(re.findall(r"[a-z]+", value.casefold()))
    if tokens & _ACTION_VERBS:
        return True
    if value.endswith("?") or value.split()[0].casefold() in {
        "what", "why", "how", "when", "where", "who", "which", "can", "could",
        "would", "should", "is", "are", "does", "did",
    }:
        return False
    return len(value.split()) >= 3


def should_compile(
    text: str,
    *,
    active_state: dict[str, Any] | None = None,
    running: bool = False,
    has_execution_started: bool = False,
) -> bool:
    """Decide whether the compiler must process this user turn.

    Greetings, bare acknowledgements and short flow-control follow-ups skip the
    compiler so conversational startup stays free of extra model calls.  While a
    job is running, a short "continue"/"push" is flow control over in-progress
    work and must not rewrite the task specification.  A short actionable
    follow-up (for example "commit all changes") is still compiled.
    """
    value = str(text or "").strip()
    if not value:
        return False
    if is_greeting(value):
        return False
    if is_simple_task(value):
        return False
    if running and is_short_followup(value):
        return False
    if has_execution_started and is_short_followup(value) and not _has_actionable_content(value):
        return False
    state = active_state or {}
    has_specification = bool(
        str(state.get("goal") or "").strip()
        or state.get("acceptance_criteria")
        or state.get("criteria")
    )
    if not has_specification:
        # First substantive turn: always compile so criteria exist up front.
        return True
    return _has_actionable_content(value)


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

INTAKE_TOOL_NAME = "set_task_context"

_STRING_LIST = {"type": "array", "items": {"type": "string"}}

# The only tool the intake request exposes. Its arguments are the full task
# specification: the compiler fills or reshapes the task context from the
# previous context plus the new user instruction.
INTAKE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": INTAKE_TOOL_NAME,
        "description": (
            "Record the task context the execution agent will work from. Combine the "
            "current task context with the latest user instruction and return the "
            "complete, reshaped specification."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "intent": {"type": "string", "enum": sorted(INTENTS)},
                "goal": {"type": "string"},
                "expected_outcome": {"type": "string"},
                "context": _STRING_LIST,
                "unresolved_questions": _STRING_LIST,
                "acceptance_criteria": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "description": {"type": "string"},
                        },
                        "required": ["description"],
                    },
                },
                "constraints": _STRING_LIST,
                "decisions": _STRING_LIST,
                "project_facts": _STRING_LIST,
                "completed_work": _STRING_LIST,
                "pending_work": _STRING_LIST,
                "blockers": _STRING_LIST,
                "verification": _STRING_LIST,
            },
            "required": ["intent", "goal"],
        },
    },
}

_COMPILER_SYSTEM_PROMPT = (
    "You are NEXUS's task intent compiler. Translate the latest user instruction "
    "and the current task context into a structured task specification for an "
    "execution agent. You never execute work. "
    f"Call the {INTAKE_TOOL_NAME} tool exactly once with the complete specification; "
    "do not answer in prose.\n"
    "The input holds latest_user_message, current_state (the compiled specification) "
    "and task_context (the live context the agent has been maintaining). Reshape and "
    "fill the specification from all three. The execution agent will not see the "
    "user's message, only your specification.\n"
    "intent must be one of: new_task, modify_task, continue_task, clarification, "
    "cancel_task, chat.\n"
    "Rules:\n"
    "1. goal is one sentence describing the concrete outcome the user wants. "
    "Rewrite it in your own words from the user's intent; never copy the user's "
    "message verbatim. expected_outcome is one sentence describing what the finished "
    "result looks like. context is a list of concise facts from the request that the "
    "agent needs (scope, targets, background). unresolved_questions lists ONLY "
    "information that is genuinely missing and blocks the work; otherwise return an "
    "empty list.\n"
    "2. acceptance_criteria is a list of objects "
    '{"id", "description"}. Use short stable ids such as ac_1, ac_2 and reuse the '
    "ids already present in current_state. You cannot verify work or mark criteria passed.\n"
    "3. constraints, decisions and project_facts are lists of concise strings.\n"
    "4. When modifying or clarifying an existing task, preserve every existing "
    "constraint, decision and passed criterion. Update the specification instead of "
    "reconstructing it. Never drop completed work that the supplied state records.\n"
    "5. Never mark criteria passed. Only execution evidence and the verifier can do that.\n"
    "6. Preserve verbatim values from the user text: file paths, names, branch names, "
    "commit messages and quoted strings.\n"
    "7. completed_work, pending_work, blockers and verification are progress notes. "
    "Return an empty list when you have no evidence for them.\n"
    "8. For a pure conversational turn set intent to chat and return empty lists."
)


def _state_for_prompt(
    current_state: dict[str, Any] | None,
    *,
    history_tail: list[str] | None = None,
) -> dict[str, Any]:
    """Bound the persisted state sent to the compiler."""
    state = current_state or {}
    return {
        "goal": str(state.get("goal") or ""),
        "expected_outcome": str(state.get("expected_outcome") or ""),
        "context": list(state.get("context") or [])[:20],
        "unresolved_questions": list(state.get("unresolved_questions") or []),
        "acceptance_criteria": [
            item
            for item in (state.get("acceptance_criteria") or state.get("criteria") or [])
            if isinstance(item, (str, dict))
        ],
        "constraints": list(state.get("constraints") or []),
        "decisions": list(state.get("decisions") or []),
        "project_facts": list(state.get("project_facts") or [])[:20],
        "completed_work": list(state.get("completed_work") or []),
        "pending_work": list(state.get("pending_work") or []),
        "blockers": list(state.get("blockers") or []),
        "verification": list(state.get("verification") or []),
        "recent_messages": list(history_tail or [])[-4:],
    }


def _task_context_for_prompt(task_context: dict[str, Any] | None) -> dict[str, Any]:
    """Bound the live structured task context sent to the compiler.

    Empty fields are dropped; long strings and lists are truncated so the intake
    request stays small.
    """
    if not isinstance(task_context, dict):
        return {}
    bounded: dict[str, Any] = {}
    for key, value in task_context.items():
        if value in (None, "", [], {}):
            continue
        if isinstance(value, str):
            bounded[key] = value[:_MAX_FIELD_CHARS]
        elif isinstance(value, list):
            bounded[key] = [
                item[:_MAX_FIELD_CHARS] if isinstance(item, str) else item
                for item in value[:20]
            ]
        else:
            bounded[key] = value
    return bounded


def criteria_from_prompt(prompt: str) -> list[str]:
    """Build criteria descriptions from Markdown bullets, else the whole text."""
    text = str(prompt or "").strip()
    if not text:
        return []
    bullets: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)(.+?)\s*$", line)
        if match and match.group(1).strip():
            bullets.append(match.group(1).strip())
    return bullets or [text]


def fallback_spec(
    message: str,
    *,
    intent: str = "modify_task",
    previous_state: dict[str, Any] | None = None,
) -> TaskSpec:
    """Deterministic specification used when the compiler is unavailable.

    This keeps a turn actionable without the LLM: the goal is the user text and
    the criteria are its explicit bullets (or the text itself).
    """
    text = str(message or "").strip()
    if intent not in INTENTS:
        intent = "modify_task"
    criteria = [
        {"id": f"ac_{index}", "description": description, "status": "pending", "evidence": None}
        for index, description in enumerate(criteria_from_prompt(text), 1)
    ]
    state = previous_state or {}
    return TaskSpec(
        intent=intent,
        goal=text,
        criteria=criteria,
        constraints=list(state.get("constraints") or []),
        decisions=list(state.get("decisions") or []),
        project_facts=list(state.get("project_facts") or []),
        completed_work=list(state.get("completed_work") or []),
    )


@dataclass
class IntakeDecision:
    """Outcome of routing one user turn through intake."""

    spec: TaskSpec | None
    requires_verification: bool
    compiled: bool

    @property
    def mutates_spec(self) -> bool:
        return self.spec is not None and self.spec.intent in _MUTATING_INTENTS


def evaluate_turn(
    message: str,
    *,
    current_state: dict[str, Any] | None = None,
    providers: list[dict[str, Any]] | None = None,
    running: bool = False,
    has_execution_started: bool = False,
    history_tail: list[str] | None = None,
    task_context: dict[str, Any] | None = None,
    completion_fn: Any = None,
    request_recorder: Any = None,
    usage_recorder: Any = None,
    idle: bool = False,
) -> IntakeDecision:
    """Decide how a turn is processed, compiling only when it is actionable.

    * Greetings and social turns are answered conversationally without a call.
    * Short flow-control follow-ups keep the existing specification.
    * Actionable turns are compiled; a compiler failure degrades to a
      deterministic specification built from the user text.
    * ``idle`` marks a turn that resumes a finished conversation, so it is
      always compiled (the compiler decides whether it is a new task).
    """
    text = str(message or "").strip()
    if idle:
        # A turn that resumes a finished conversation is always compiled so the
        # episode starts or continues with a real specification.  Social turns
        # after completion stay conversational.
        if not text or is_greeting(text) or is_short_followup(text):
            return IntakeDecision(
                spec=None, requires_verification=False, compiled=False
            )
        if is_simple_task(text):
            return IntakeDecision(
                spec=fallback_spec(text, intent="new_task", previous_state=None),
                requires_verification=True,
                compiled=False,
            )
        try:
            spec = compile_intake(
                message=text,
                current_state=current_state,
                providers=providers,
                history_tail=history_tail,
                task_context=task_context,
                completion_fn=completion_fn,
                request_recorder=request_recorder,
                usage_recorder=usage_recorder,
            )
        except IntakeError:
            spec = fallback_spec(
                text, intent="modify_task", previous_state=current_state
            )
        return IntakeDecision(
            spec=spec,
            requires_verification=True,
            compiled=spec.intent not in {"chat", "continue_task"},
        )
    if not text or is_greeting(text):
        return IntakeDecision(spec=None, requires_verification=False, compiled=False)
    if is_short_followup(text):
        return IntakeDecision(
            spec=TaskSpec(intent="continue_task", goal=str((current_state or {}).get("goal") or "")),
            requires_verification=True,
            compiled=False,
        )
    if is_simple_task(text):
        # Single-step request: deterministic specification, no compiler call.
        return IntakeDecision(
            spec=fallback_spec(text, previous_state=current_state),
            requires_verification=True,
            compiled=False,
        )
    if not should_compile(
        text,
        active_state=current_state,
        running=running,
        has_execution_started=has_execution_started,
    ):
        # Non-actionable informational turn: answer conversationally, no
        # specification change and no evaluation requirements.
        return IntakeDecision(spec=None, requires_verification=False, compiled=False)
    try:
        spec = compile_intake(
            message=text,
            current_state=current_state,
            providers=providers,
            history_tail=history_tail,
            task_context=task_context,
            completion_fn=completion_fn,
            request_recorder=request_recorder,
            usage_recorder=usage_recorder,
        )
        return IntakeDecision(spec=spec, requires_verification=True, compiled=True)
    except IntakeError:
        return IntakeDecision(
            spec=fallback_spec(text, previous_state=current_state),
            requires_verification=True,
            compiled=False,
        )


# ---------------------------------------------------------------------------
# Response normalization
# ---------------------------------------------------------------------------


def _clean_string(value: Any) -> str:
    text = str(value if value is not None else "").strip()
    return text[:_MAX_FIELD_CHARS]


def _clean_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        value = [value]
    result: list[str] = []
    for item in value:
        text = _clean_string(item)
        if text and text not in result:
            result.append(text)
    return result


def _normalize_criterion(
    item: Any, index: int, *, preserve_status: bool = False
) -> dict[str, Any] | None:
    """Normalize one criterion into {id, description, status, evidence}.

    Compiler output is coerced to ``pending`` (the compiler cannot verify work).
    Persisted state passes ``preserve_status=True`` so evaluator verdicts survive.
    """
    if isinstance(item, str):
        description = _clean_string(item)
        criterion_id = ""
        status = "pending"
        evidence = None
    elif isinstance(item, dict):
        description = _clean_string(item.get("description") or item.get("text"))
        criterion_id = _clean_string(item.get("id"))
        status = _clean_string(item.get("status")) or "pending"
        evidence = item.get("evidence")
    else:
        return None
    if not description:
        return None
    if not preserve_status:
        status = "pending"
    elif status not in {"pending", "passed"}:
        status = "pending"
    return {
        "id": criterion_id or f"ac_{index}",
        "description": description,
        "status": status,
        "evidence": evidence,
    }


def normalize_spec(raw: Any) -> TaskSpec:
    """Validate a compiler JSON object and return a normalized TaskSpec."""
    if not isinstance(raw, dict):
        raise IntakeError("intake_response_not_an_object")
    intent = str(raw.get("intent") or "").strip().casefold()
    if intent not in INTENTS:
        # Unknown intent: treat as a modification only when a goal is present.
        intent = "modify_task" if str(raw.get("goal") or "").strip() else "chat"
    goal = _clean_string(raw.get("goal"))
    raw_criteria = raw.get("acceptance_criteria")
    if raw_criteria is None:
        raw_criteria = raw.get("criteria")
    if isinstance(raw_criteria, str):
        raw_criteria = [raw_criteria]
    criteria: list[dict[str, Any]] = []
    if isinstance(raw_criteria, list):
        for index, item in enumerate(raw_criteria[:_MAX_CRITERIA], 1):
            criterion = _normalize_criterion(item, index)
            if criterion is not None:
                criteria.append(criterion)
    if intent in _MUTATING_INTENTS and not goal:
        raise IntakeError("intake_missing_goal")
    return TaskSpec(
        intent=intent,
        goal=goal,
        criteria=criteria,
        constraints=_clean_list(raw.get("constraints")),
        decisions=_clean_list(raw.get("decisions")),
        project_facts=_clean_list(raw.get("project_facts")),
        completed_work=_clean_list(raw.get("completed_work")),
        pending_work=_clean_list(raw.get("pending_work")),
        blockers=_clean_list(raw.get("blockers")),
        verification=_clean_list(raw.get("verification")),
        context=_clean_list(raw.get("context")),
        expected_outcome=_clean_string(raw.get("expected_outcome")),
        unresolved_questions=_clean_list(raw.get("unresolved_questions")),
    )


def _goal_is_verbatim(goal: str, message: str) -> bool:
    """True when the compiled goal is a long, unmodified copy of the user text."""
    norm_goal = re.sub(r"\s+", " ", str(goal or "")).strip().casefold().rstrip(".!?")
    norm_message = re.sub(r"\s+", " ", str(message or "")).strip().casefold().rstrip(".!?")
    return bool(norm_goal) and norm_goal == norm_message and len(norm_goal.split()) > 12


# ---------------------------------------------------------------------------
# Merge (deterministic; the compiler cannot drop or fabricate state)
# ---------------------------------------------------------------------------


def _criterion_key(description: str) -> str:
    return re.sub(r"\s+", " ", description.casefold()).strip()


def merge_spec(
    previous_state: dict[str, Any] | None,
    spec: TaskSpec,
    *,
    version: int,
) -> dict[str, Any]:
    """Merge a compiled specification onto the persisted state.

    * ``continue_task`` / ``cancel_task`` / ``chat`` never change the spec.
    * ``new_task`` starts a fresh specification (no inherited criteria).
    * ``modify_task`` / ``clarification`` preserve every existing criterion and
      constraint, retaining previously ``passed`` status and evidence.
    """
    previous = previous_state or {}
    previous_version = int(previous.get("version") or 0)
    next_version = max(previous_version + 1, int(version))

    if spec.intent in _PRESERVING_INTENTS:
        preserved = {
            key: list(value) if isinstance(value, list) else value
            for key, value in previous.items()
            if key != "version"
        }
        preserved.setdefault("objective", preserved.get("goal", ""))
        preserved["version"] = next_version
        preserved["intent"] = spec.intent
        return preserved

    if spec.intent == "new_task":
        return spec.to_state(next_version)

    previous_criteria = [
        item for item in (previous.get("criteria") or []) if isinstance(item, dict)
    ]
    by_key = {_criterion_key(item.get("description", "")): item for item in previous_criteria}
    by_id = {str(item.get("id")): item for item in previous_criteria}

    merged_criteria: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    index = 0
    for proposed in spec.criteria:
        index += 1
        key = _criterion_key(proposed["description"])
        existing = by_key.get(key) or by_id.get(str(proposed.get("id")))
        criterion_id = str(proposed.get("id") or f"ac_{index}")
        if existing is not None:
            criterion_id = str(existing.get("id") or criterion_id)
            if criterion_id in used_ids:
                criterion_id = f"ac_{index}"
        elif criterion_id in used_ids:
            criterion_id = f"ac_{index}"
        used_ids.add(criterion_id)
        merged_criteria.append(
            {
                "id": criterion_id,
                "description": proposed["description"],
                "status": "passed" if existing is not None and existing.get("status") == "passed" else "pending",
                "evidence": (existing or {}).get("evidence")
                if existing is not None and existing.get("status") == "passed"
                else None,
            }
        )
    # Preserve criteria the compiler omitted (never silently drop work).
    for existing in previous_criteria:
        key = _criterion_key(str(existing.get("description") or ""))
        if not key or key in {_criterion_key(c["description"]) for c in merged_criteria}:
            continue
        criterion_id = str(existing.get("id") or f"ac_{len(merged_criteria) + 1}")
        if criterion_id in used_ids:
            criterion_id = f"ac_{len(merged_criteria) + 1}"
        used_ids.add(criterion_id)
        merged_criteria.append(
            {
                "id": criterion_id,
                "description": str(existing.get("description") or ""),
                "status": "passed" if existing.get("status") == "passed" else "pending",
                "evidence": existing.get("evidence"),
            }
        )

    constraints = list(previous.get("constraints") or [])
    for item in spec.constraints:
        if item not in constraints:
            constraints.append(item)
    decisions = list(previous.get("decisions") or [])
    for item in spec.decisions:
        if item not in decisions:
            decisions.append(item)
    facts = list(previous.get("project_facts") or [])
    for item in spec.project_facts:
        if item not in facts:
            facts.append(item)

    context = list(previous.get("context") or [])
    for item in spec.context:
        if item not in context:
            context.append(item)

    # The persisted objective is the user's original intent source; a later
    # modification only replaces it when the compiler supplies a new goal.
    objective = spec.goal or str(previous.get("objective") or previous.get("goal") or "")
    return {
        "version": next_version,
        "intent": spec.intent,
        "objective": objective.strip(),
        "goal": spec.goal or str(previous.get("goal") or ""),
        "expected_outcome": spec.expected_outcome or str(previous.get("expected_outcome") or ""),
        "context": context,
        # Open questions describe the current turn; answered ones must not linger.
        "unresolved_questions": list(spec.unresolved_questions),
        "criteria": merged_criteria,
        "constraints": constraints,
        "decisions": decisions,
        "project_facts": facts,
        "completed_work": list(previous.get("completed_work") or []),
        "pending_work": list(previous.get("pending_work") or []),
        "blockers": list(previous.get("blockers") or []),
        "verification": list(previous.get("verification") or []),
    }


_STATE_LIST_FIELDS = (
    "context",
    "unresolved_questions",
    "constraints",
    "decisions",
    "project_facts",
    "completed_work",
    "pending_work",
    "blockers",
    "verification",
)


def normalize_compiled_state(value: Any) -> dict[str, Any]:
    """Normalize a persisted compiled state into the canonical specification shape."""
    state = value if isinstance(value, dict) else {}
    criteria: list[dict[str, Any]] = []
    raw_criteria = state.get("criteria")
    if not isinstance(raw_criteria, list):
        # Legacy acceptance_criteria may hold plain strings.
        raw_criteria = [
            {"description": str(item)}
            for item in (state.get("acceptance_criteria") or [])
            if str(item or "").strip()
        ]
    for index, item in enumerate(raw_criteria, 1):
        criterion = _normalize_criterion(item, index, preserve_status=True)
        if criterion is not None:
            criteria.append(criterion)
    goal = _clean_string(state.get("goal"))
    objective = _clean_string(state.get("objective")) or goal
    normalized: dict[str, Any] = {
        "version": int(state.get("version") or 0),
        "intent": str(state.get("intent") or "").strip().casefold() or "continue_task",
        "objective": objective,
        "goal": goal,
        "expected_outcome": _clean_string(state.get("expected_outcome")),
        "criteria": criteria,
    }
    for key in _STATE_LIST_FIELDS:
        normalized[key] = _clean_list(state.get(key))
    return normalized


SPEC_EXTRA_KEYS = ("expected_outcome", "context", "unresolved_questions")


def apply_spec_extras(context: dict[str, Any], state: dict[str, Any] | None) -> dict[str, Any]:
    """Mirror the compiled expected_outcome/context/unresolved_questions into task context.

    Empty values are removed so the structured context stays sparse.
    """
    source = state or {}
    for key in SPEC_EXTRA_KEYS:
        value = source.get(key)
        if value:
            context[key] = list(value) if isinstance(value, list) else str(value)
        else:
            context.pop(key, None)
    return context


def criteria_are_consistent(state: dict[str, Any], contract: dict[str, Any]) -> bool:
    """Return True when the persisted contract and state carry the same criteria."""
    contract_criteria = [
        item for item in (contract.get("criteria") or []) if isinstance(item, dict)
    ]
    state_criteria = [
        item for item in (state.get("criteria") or []) if isinstance(item, dict)
    ]
    if not contract_criteria:
        return bool(state_criteria)
    by_id = {str(item.get("id")): item for item in contract_criteria}
    for item in state_criteria:
        other = by_id.get(str(item.get("id")))
        if other is None:
            return False
        if other.get("status") != item.get("status"):
            return False
        if (other.get("description") or "") != (item.get("description") or ""):
            return False
    return len(state_criteria) == len(contract_criteria)


def contract_from_state(state: dict[str, Any], previous_contract: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a goal contract from compiled state, while keeping verification."""
    contract = dict(previous_contract or {})
    objective = str(state.get("objective") or state.get("goal") or contract.get("objective") or "").strip()
    criteria = [
        dict(item) for item in (state.get("criteria") or []) if isinstance(item, dict)
    ]
    contract["objective"] = objective
    contract["criteria"] = criteria
    contract["expected_outcome"] = str(state.get("expected_outcome") or "")
    contract["constraints"] = list(state.get("constraints") or [])
    contract["blockers"] = [
        str(item) for item in (state.get("blockers") or [])
    ]
    contract["pending_work"] = [
        str(item) for item in (state.get("pending_work") or [])
    ]
    contract.setdefault("stop_reason", None)
    contract.setdefault("status", "active")
    if state.get("intent") in _PRESERVING_INTENTS and (previous_contract or {}).get("criteria"):
        # A continuation must not rewrite the specification it is continuing.
        contract["criteria"] = list((previous_contract or {}).get("criteria") or [])
    return contract


# ---------------------------------------------------------------------------
# Model call
# ---------------------------------------------------------------------------


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _tool_call_arguments(response: Any) -> Any:
    """Return the parsed arguments of the intake tool call in a completion."""
    try:
        choices = _field(response, "choices")
        message = _field(choices[0], "message")
    except (IndexError, KeyError, TypeError) as exc:
        raise IntakeError("intake_empty_response") from exc
    for call in _field(message, "tool_calls") or []:
        function = _field(call, "function")
        if _field(function, "name") != INTAKE_TOOL_NAME:
            continue
        arguments = _field(function, "arguments")
        if isinstance(arguments, dict):
            return arguments
        try:
            return json.loads(arguments or "")
        except (TypeError, ValueError) as exc:
            raise IntakeError("intake_invalid_tool_arguments") from exc
    raise IntakeError("intake_no_tool_call")


def _is_tool_choice_rejection(exc: Exception) -> bool:
    return type(exc).__name__ == "BadRequestError" and "tool_choice" in str(exc).casefold()


def compile_intake(
    *,
    message: str,
    current_state: dict[str, Any] | None = None,
    users: list[dict[str, Any]] | None = None,
    providers: list[dict[str, Any]] | None = None,
    model: str | None = None,
    provider: str | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    history_tail: list[str] | None = None,
    task_context: dict[str, Any] | None = None,
    completion_fn: Any = None,
    request_recorder: Any = None,
    usage_recorder: Any = None,
) -> TaskSpec:
    """Issue the single intake request and return a normalized TaskSpec.

    The request exposes exactly one tool (``set_task_context``) with a forced
    tool choice; the specification is read from that call's arguments.
    Providers are tried in order until one returns a usable tool call.  Callers
    treat any :class:`IntakeError` as "skip compilation" and keep prior state.
    """
    if completion_fn is None:
        from litellm import completion as completion_fn  # type: ignore[no-redef]
    from .loop import _resolve_litellm_model

    payload = {
        "latest_user_message": str(message or ""),
        "current_state": _state_for_prompt(current_state, history_tail=history_tail),
        "task_context": _task_context_for_prompt(task_context),
    }
    entries: list[dict[str, Any]] = []
    if providers:
        entries.extend(entry for entry in providers if isinstance(entry, dict))
    if not entries:
        if not model or not provider:
            raise IntakeError("intake_no_provider_configured")
        entries.append({"model": model, "provider": provider, "api_key": api_key, "base_url": api_base})

    last_error: Exception | None = None
    for entry in entries:
        entry_model = entry.get("model") or model
        entry_provider = entry.get("provider") or provider
        if not entry_model or not entry_provider:
            continue
        entry_key = entry.get("api_key")
        if not entry_key and entry.get("api_key_env"):
            import os

            entry_key = os.getenv(entry["api_key_env"])
        entry_base = entry.get("base_url") or api_base
        request: dict[str, Any] = {
            "model": _resolve_litellm_model(
                model=entry_model, provider=entry_provider, base_url=entry_base
            ),
            "messages": [
                {"role": "system", "content": _COMPILER_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "tools": [INTAKE_TOOL],
            "tool_choice": {"type": "function", "function": {"name": INTAKE_TOOL_NAME}},
        }
        request_id = request_recorder(request) if request_recorder is not None else None
        kwargs = dict(request)
        if entry_key:
            kwargs["api_key"] = entry_key
        if entry_base:
            from ..llm import normalize_litellm_api_base

            kwargs["api_base"] = normalize_litellm_api_base(
                provider=entry_provider, base_url=entry_base
            )
        try:
            response = None
            try:
                response = completion_fn(**kwargs)
            except Exception as exc:
                if not _is_tool_choice_rejection(exc):
                    raise
                # Provider cannot force a named tool: require any tool call
                # (the intake request exposes only one).
                kwargs["tool_choice"] = "required"
                response = completion_fn(**kwargs)
            if usage_recorder is not None:
                usage = extract_usage(response)
                usage_recorder(
                    request_id, usage["prompt_tokens"], usage["completion_tokens"], usage
                )
            spec = normalize_spec(_tool_call_arguments(response))
            if spec.intent in _MUTATING_INTENTS and _goal_is_verbatim(spec.goal, message):
                # The goal must express intent, not echo the prompt: one corrective retry.
                retry_payload = dict(payload)
                retry_payload["correction"] = (
                    "goal repeated latest_user_message verbatim. Rewrite goal as a concise "
                    "statement of the user's intended outcome."
                )
                retry_kwargs = dict(kwargs)
                retry_kwargs["messages"] = [
                    request["messages"][0],
                    {"role": "user", "content": json.dumps(retry_payload, ensure_ascii=False)},
                ]
                try:
                    retried = normalize_spec(
                        _tool_call_arguments(completion_fn(**retry_kwargs))
                    )
                except Exception:
                    retried = None
                if retried is not None and not _goal_is_verbatim(retried.goal, message):
                    spec = retried
            return spec
        except IntakeError as exc:
            last_error = exc
            _INTAKE_LOG.warning(
                "task intake provider=%s model=%s failed: %s",
                entry_provider,
                entry_model,
                exc,
            )
        except Exception as exc:  # provider error: try the next entry
            last_error = exc
            _INTAKE_LOG.warning(
                "task intake provider=%s model=%s error: %s: %s",
                entry_provider,
                entry_model,
                type(exc).__name__,
                exc,
            )
    raise IntakeError(f"intake_unavailable:{type(last_error).__name__ if last_error else 'none'}")
