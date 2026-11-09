# Subagent Delegation Plan

## Objective

Make each parent job a coordinator whose only model-callable tool is `spawn_subagent`. Each child runs in its own process with a goal, selected Handy Coder categories, absolute working directory, and `thinking_level` (`none`, `low`, `medium`, or `high`). Children retain native tools, receive only authorized Handy Coder categories at discovery and execution, and cannot delegate.

## Architecture

1. Keep the existing job submission and user prompt API. Add an internal parent/child relationship for delegated work and preserve requested child parameters.
2. The parent loop publishes only `spawn_subagent`. Its handler validates arguments, starts a dedicated child process, and returns a stable child identifier.
3. Child processes run the normal agent loop with native tools and a Handy Coder client restricted to categories selected by the parent. Restriction is applied both to exposed discovery results and at the final invocation boundary.
4. Child lifecycle is managed against its parent job. Completion appends a concise assistant entry to parent history and schedules the parent to resume. Multiple children may finish independently.
5. Parent cancellation terminates its active children. Startup reconciliation marks children interrupted by backend restart failed and resumes parents with those outcomes.
6. Add focused regression tests plus an end-to-end pipeline test: submit parent job, let it delegate a simple task, observe child work/result, and verify parent validation.

## Acceptance Criteria

- Parent model requests expose exactly `spawn_subagent` as a callable tool.
- Child requests include native tools and only selected Handy Coder categories; child has no delegation tool.
- Both discovery filtering and direct tool invocation reject unauthorized Handy Coder operations.
- Child execution uses a distinct process, selected absolute working path, and requested thinking level.
- Parallel children are tracked; each completion independently updates history and resumes the parent.
- Cancellation and restart reconciliation produce durable child failure/cancel outcomes and allow parent continuation.
- Existing API/prompt behavior remains compatible and the full regression suite and pipeline test pass.
