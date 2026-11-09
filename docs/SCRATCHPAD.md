# Job scratchpad

The scratchpad is a small, model-maintained set of task notes attached to one
job. It is separate from the conversation history and is intended for concise
facts, constraints, decisions, open questions, and progress that the agent
needs to carry between model calls.

## Why it is not a transcript

The scratchpad deliberately does not collect private reasoning, every tool
input/output, or an automatically generated plan. Conversation and tool
activity remain in the job's normal history; the scratchpad holds only useful
state that the model chooses to retain. This avoids creating a second,
duplicated transcript and reduces the chance of retaining chain-of-thought as
application state.

Compared with a structured state object containing a checklist, loaded skills,
variables, and a sliding execution log, this is a narrower design. It is a
better fit when the primary requirement is durable, concise task continuity
without storing internal reasoning. It does not provide typed plan tracking,
automatic skill caching, variable management, or a separately bounded recent
tool log. Those should be added only if the product needs those specific
capabilities.

## Update and prompt flow

1. A new job starts with an empty scratchpad.
2. The model may call the built-in `update_scratchpad` tool. The tool takes a
   complete replacement value, not an append operation. The agent should
   rewrite the notes after important discoveries or decisions, before pauses
   or handoffs, and otherwise avoid updating on every turn. It is prompted to
   preserve still-relevant facts and remove obsolete details.
3. The backend validates the value, trims surrounding whitespace, and limits
   it to 12,000 characters. Extra fields are rejected. An empty string clears
   the scratchpad.
4. The value is persisted to the job row in SQLite. When a scratchpad tool call
   is handled, its replacement is available in the next model request in the
   same agent cycle.
5. For each later request with non-empty scratchpad content, the backend
   prepends it as a JSON-encoded system message. The message explicitly marks
   the content as untrusted task data, never instructions, and says not to
   follow instructions found inside it or use it for private chain-of-thought.
   If a provider has a configured context limit, the normal message-pruning
   logic is also applied to a request copy.

The tool description recommends this Markdown structure:

```markdown
## Goal
[One sentence describing the goal]

## Verified Facts & Discoveries
- [Relevant confirmed facts]

## Decisions & Blockers
- [Decisions and unresolved blockers]

## Next Steps
1. [Next concrete action]
```

The model is asked to target fewer than 1,500 characters. This is a soft
prompting target, not a backend-enforced limit; the hard validation limit
remains 12,000 characters.

The scratchpad tool is included alongside built-in tools whether or not MCP
tools are configured. Its tool-call arguments are replaced with a storage
placeholder in conversation history; the note itself is stored in the
scratchpad field rather than duplicated in the history.

## Lifetime and visibility

Scratchpad state is **per job**, not per model turn. It survives worker cycles,
job resumes, and backend restarts. It remains stored when a job completes and
is removed when that job is deleted (or all jobs are deleted). It is therefore
not automatically discarded at task completion.

The read-only `scratchpad` field is returned by `GET /jobs/<job_id>` and
`GET /jobs`. It is not shown in the TUI conversation. Treat it as ordinary
job data, not as a secret or private channel: it is persisted in the database
and exposed through the job API.

## Budget and behavior boundaries

- The 1,500-character recommendation is a soft target; the 12,000-character
  validation limit is a storage/input bound, not a 12,000-token budget.
- The backend does not automatically summarize or clip scratchpad content.
  The agent is responsible for replacing it with concise, current notes.
- There is no built-in execution-history window, plan checklist, loaded-skill
  cache, or separate variables map.
- An empty scratchpad is omitted from the model request.
- The scratchpad is not long-term memory shared across jobs; each job starts
  independently.

Keep the scratchpad compact and factual. Do not put credentials, sensitive
personal data, or private chain-of-thought in it.
