# Structured task context

Each job stores one canonical structured context. It contains the current goal,
plan, acceptance criteria, constraints, decisions, relevant project facts,
changed files, interfaces, completed work, verification, pending work, blockers,
and concise in-process subagent task references and results. In addition to these canonical fields,
arbitrary custom keys and flexible JSON objects are supported.

Git state is an application-managed snapshot sourced only from the structured
`git_state` returned by Git tools. A snapshot is stored only when it contains
the required fields with valid types and no contradictions (for example, a
clean working tree cannot list modified files). HEAD and ahead/behind values
are retained exactly as returned. Text output is never parsed to construct a
snapshot. Invalid or missing state preserves any existing snapshot and marks
it `stale: true`; a later valid status refresh replaces it and clears staleness.
Successful Git mutations replace the snapshot when they return valid state,
otherwise they mark the prior snapshot stale. Failed Git operations also mark
the prior snapshot stale. Model-authored context patches cannot create, edit,
or clear `git_state`. Unrelated context updates and context-budget trimming
preserve the complete snapshot, even when that exceeds the normal context
budget.

The `update_task_context` tool applies partial field patches at meaningful
milestones. Arrays replace their field; single strings for list fields are automatically
promoted to single-element lists. Setting a canonical field to `null` resets it
to an empty string or empty list, while setting an arbitrary key to `null` deletes
it. The application records concise directly observable outcomes without copying
raw tool output. The complete conversation and tool event history remains in
SQLite for audit and recovery. Model requests use the canonical context and a
bounded recent window, not the full historical transcript.

Existing job notes are migrated into project facts and legacy context keys are
normalized into the canonical shape. Obsolete summary stacks are discarded.
The old scratchpad column is cleared after migration and is not exposed by the
job API. Context is ordinary task data; do not store secrets or private
reasoning in it.
