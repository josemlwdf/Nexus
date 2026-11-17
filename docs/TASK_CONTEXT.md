# Structured task context

Each job stores one canonical structured context. It contains the current goal,
plan, acceptance criteria, constraints, decisions, workspace, relevant project facts,
changed files, interfaces, completed work, verification, pending work, blockers,
and concise subagent references/results. In addition to these canonical fields,
arbitrary custom keys and flexible JSON objects are supported.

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
