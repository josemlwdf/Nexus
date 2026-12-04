# Nexus Application Flow

This document maps how a request travels through Nexus: from the Textual TUI, through
the Flask API, into the background job worker, through the agent loop and its tools,
and back out as durable job state plus a transient progress stream.

## 1. System Overview

Nexus is two processes that share one SQLite database:

- **`nexus.py` → `nexus_tui/`** — a Textual TUI client. It owns no agent logic; it
  submits prompts, streams progress, polls job state, and renders conversations.
- **`service.py` → `agent_backend/`** — a Flask API plus a pool of background worker
  threads that run the agent loop, call the LLM, and execute tools.

```mermaid
graph TB
    subgraph Client["TUI process - nexus.py"]
        UI[Textual UI<br/>nexus_tui/app/app.py]
        HC[HTTP client mixin<br/>nexus_tui/app/http/client.py]
        UI --> HC
    end

    subgraph Server["Backend process - service.py"]
        API[Flask routes<br/>agent_backend/app/routes.py]
        WM[JobWorkerManager<br/>worker threads + job queue]
        LOOP[Agent loop<br/>agent_backend/app/agent/loop.py]
        INTAKE[Task Intake Compiler<br/>agent_backend/app/agent/task_intake.py]
        GOALS[Goal evaluator<br/>agent_backend/app/agent/goals.py]
        TOOLS[NativeToolClient<br/>in-process MCP 'nexus-native']
        MCP[MCPClientManager<br/>external MCP servers]
        QUEUE[Database queue worker<br/>single-writer priority queue]

        API --> WM
        API --> INTAKE
        WM --> LOOP
        WM --> GOALS
        LOOP --> TOOLS
        TOOLS --> MCP
        API --> QUEUE
        WM --> QUEUE
        LOOP --> QUEUE
    end

    LLM[(LiteLLM providers)]

    HC -->|HTTP REST + SSE| API
    LOOP -->|completion| LLM
    INTAKE -->|completion| LLM
    GOALS -->|completion| LLM
    QUEUE --> DB[(SQLite<br/>jobs · steering_messages<br/>model_requests · execution_events)]

    style DB fill:#87CEEB
    style WM fill:#90EE90
```

## 2. Backend Startup

`create_app()` in `agent_backend/app/__init__.py` wires everything before the server
accepts traffic.

```mermaid
flowchart TD
    A[service.py<br/>create_app] --> B[Load config.json<br/>or NEXUS_CONFIG_PATH]
    B --> C[configure_logging<br/>logs/backend.log · logs/models.log]
    C --> D[init_db + init_database_queue<br/>WAL SQLite schema + migrations]
    D --> E[Start MCP discovery thread<br/>non-blocking]
    E --> F[Construct JobWorkerManager<br/>N worker threads]
    F --> G[worker_manager.start<br/>spawn job-worker-1..N]
    G --> H[Register blueprint<br/>all /jobs, /llm, /mcp routes]
    H --> I[Expose app.extensions agent_backend]
    I --> J[GET /health]
    G -.->|atexit| K[worker_manager.stop<br/>shutdown_database_queue]
```

The worker count comes from `app.worker_count` in config or `AGENT_WORKER_THREADS`.
The model probe thread and provider autodiscovery start lazily, only when the TUI opens
`GET /llm/models`.

## 3. New Job Request

`POST /jobs` is the primary entry point.

```mermaid
sequenceDiagram
    autonumber
    participant T as TUI (NexusTUI._submit_text)
    participant API as Flask POST /jobs
    participant IC as Task Intake Compiler
    participant DB as SQLite
    participant WM as JobWorkerManager
    participant Q as Job queue

    T->>API: prompt, thinking_level, mode, working_directory
    API->>API: validate prompt, mode, absolute existing dir
    alt agent mode, non-greeting, non-simple task
        API->>IC: compile_intake(prompt)
        IC-->>API: TaskSpec → compiled_state (or None on failure)
    else greeting / simple task / plan mode
        API->>API: skip compilation
    end
    API->>DB: create_job(status=queued, goal_contract, compiled_state)
    Note over API: _init_session_workspace(.nexus/sessions/&lt;id&gt;)<br/>creates task-log.md, plans/, scratchpads/<br/>reads .nexus/context.md
    API->>DB: update_session_context(session_workspace, context_file, project_context)
    Note over API: _append_prompt_history(.nexus/prompt_history.json, last 20)
    API->>WM: enqueue(job_id)
    WM->>Q: put(job_id) once (dedup via _scheduled)
    API-->>T: 202 {job_id, status, mode}
    T->>T: start SSE listener + poll loop
```

The intake compiler is a single LLM request that exposes exactly one tool,
`set_task_context`, with a forced tool choice. It receives the user's message, the
persisted compiled specification and the live structured task context, and returns the
reshaped specification (`goal`, `expected_outcome`, `context`, `acceptance_criteria`,
`constraints`, …) as the tool-call arguments. The goal is rewritten from the user's
intent, not copied. See §3.1 for how that specification replaces the raw prompt in model
requests. If the compiler is unreachable, the job still starts from a deterministic
specification derived from the prompt, and the worker attaches a snapshot on its first
pass.

### 3.1 Task Intake and Raw-Prompt Handling

Every non-greeting turn is turned into a task specification before the agent sees it.
The user's original wording is stored for the user and withheld from the model.

```mermaid
flowchart TD
    A[User input<br/>POST /jobs or /respond] --> B{is_greeting?}
    B -- yes --> C[No intake call<br/>raw prompt, no tools, minimal prompt]
    B -- no --> D[Intake LLM call<br/>user input + current state + live task context<br/>one tool: set_task_context]
    D --> E[Tool arguments → new LLM-written goal<br/>+ reshaped task context]
    E --> F[(Persist: compiled_state + task_context<br/>history keeps the raw prompt)]
    F --> G[Agent request is built from the specification]
    G --> H[Raw user turns removed from the request<br/>one content-free placeholder user turn]
    H --> I[Main agent works from the task context only]
    D -. compiler unreachable .-> J[Deterministic fallback spec<br/>goal = prompt text]
    J --> F
```

- The raw prompt stays in `jobs.history`, so the TUI still renders it.
- In a model request, `_compiled_task_view` (`agent/loop.py`) replaces earlier user turns
  with a provenance pointer and the latest user turn with the fixed placeholder
  `Proceed.` (`_SYNTHETIC_USER_TURN`). The placeholder carries no task information or
  instructions, because providers only need a user turn to exist. Non-text blocks such as
  images are kept.
- The whole specification, goal included, rides once in a system message
  (`Compiled task specification (task-intake)`). Live structured task context fields that
  merely repeat it are dropped, and the rest follows the history.
- Turns that skip compilation (greetings, and requests made before any specification
  exists) are sent unchanged.

## 4. Worker Execution Loop

Each worker thread pulls job IDs from a shared `queue.Queue` and runs `_run_job`.

```mermaid
flowchart TD
    A[queue.get job_id] --> B{status == queued?}
    B -- no --> Z[task_done, ignore]
    B -- yes --> C[mark running]
    C --> D{status became cancelled?}
    D -- yes --> Z
    D -- no --> E[NativeToolClient for workspace_root]
    E --> F[Seed task_context.goal<br/>only for brand-new blank context]
    F --> G[Enter subagent runtime scope<br/>+ bind job_runtime cancel event]
    G --> H[run_agent_loop — one turn]
    H --> I{cancel_event set?}
    I -- yes --> J[finalize as cancelled] --> Z
    I -- no --> K{mode_changed?}
    K -- yes --> L[update_job running] --> H
    K -- no --> M{active task changed<br/>by steering?}
    M -- yes --> H
    M -- no --> N{status completed<br/>and agent mode?}
    N -- no --> P[finalize_job_or_continue]
    N -- yes --> O[Goal evaluation<br/>see §5]
    O -->|complete| P
    O -->|awaiting user input| P
    O -->|blocker| P
    O -->|unfinished work| R[append system nudge<br/>update_job running] --> H
    P --> S{steering arrived<br/>while last call ran?}
    S -- yes --> H
    S -- no --> T[record model responsiveness]
    T --> Z
    Z --> Z2[finally: cancel subagents,<br/>reset job scope, purge cancel state]
```

Key properties:

- The worker always starts from the persisted active episode; every received turn was
  already classified by the API before it was queued.
- A job is enqueued at most once (`_scheduled` set). The worker loop re-enqueues a job
  only if its row is still `queued` after the run.
- `run_agent_loop` is called once per turn. Continuation is decided by goal evaluation
  or by queued steering, never by an unbounded loop inside the worker.

## 5. Agent Loop — One Turn

`run_agent_loop` in `agent_backend/app/agent/loop.py` builds the request, calls the
model, executes tool calls, and returns a status. It is re-entered by the worker for
each continuation.

```mermaid
flowchart TD
    A[Start turn: messages = history<br/>request view drops raw user turns<br/>when a compiled spec exists, see 3.1] --> B{Greeting turn?}
    B -- yes --> C[Minimal conversational prompt<br/>tools = empty]
    B -- no --> D{Session instructions frozen?}
    D -- no --> E[select_instruction_modules<br/>freeze for session key]
    D -- yes --> F[Reuse frozen prompt]
    E --> G[Partition tools into tiers<br/>Tier 1 always in tools[]<br/>Tier 2 deferred index]
    F --> G
    C --> H
    G --> H[compact_if_needed<br/>context budget]
    H --> I[Provider chain: try entries in order]
    I --> J[record_model_request<br/>main_agent]
    J --> K[litellm completion<br/>cancellable daemon thread]
    K --> L{Response has tool calls?}
    L -- no --> M[Append assistant message<br/>return completed]
    L -- yes --> N{ask_question tool?}
    N -- yes --> O[return awaiting_input<br/>+ pending_question]
    N -- no --> P[Execute each tool call via<br/>NativeToolClient / plan-mode read-only executor]
    P --> Q[Append tool results<br/>record tool_outcome progress]
    Q --> R{Retry guard / duplicate<br/>failed call?}
    R -- blocked --> S[return blocked]
    R -- ok --> T[Steering consumer:<br/>drain queued user messages]
    T --> H
```

Error handling inside the loop:

- **Context overflow** → force `compact_if_needed` and retry, up to
  `overflow_compaction_retries`.
- **Transient 429/503** → one retry.
- **Provider failure** → try the next provider entry; the final error reports every
  attempt.
- **`llm_model_not_found`** → return `failed` with a machine-readable error the TUI uses
  to offer the model picker.
- **Cancellation** → `Cancelled` is raised from the blocking call and the turn returns
  `cancelled` immediately, without waiting for the provider.

### Tool surface

| Tier | Tools | How exposed |
|------|-------|-------------|
| 1 | `read_files`, `apply_edits`, `create_file`, `find_files`, `search_text`, `get_tool_details`, `code_get_diagnostics`, `run_tests`, `terminal_exec`, `skills_manage` | Full schema in every request |
| 2 | `git_manage`, `code_intel`, `build_project`, `code_polish`, `list_dir`, `web_search`, `web_fetch_docs`, `capture_url_screenshot`, `inspect_image`, `subagent_manage`, `get_capabilities`, `update_task_context` | One-line index in prompt; full schema on `get_tool_details` |

`git_manage` promotion is action-scoped: core actions are available by default and
advanced network/history actions are added when the request or context calls for them.

## 6. Goal Evaluation and Continuation

After a turn returns `completed` in agent mode, the worker evaluates the goal contract
before deciding the job is finished.

```mermaid
flowchart TD
    A[Turn completed] --> B{0 tool calls, text output,<br/>no plan/criteria/pending/blockers,<br/>objective not actionable?}
    B -- yes --> C[Conversational short-circuit<br/>mark criteria passed → completed]
    B -- no --> D{Evaluation state hash<br/>unchanged since last eval?}
    D -- yes --> E{Reply is non-actionable<br/>and non-progressing?}
    E -- yes --> F[Zero-delta short-circuit<br/>complete cleanly]
    E -- no --> G[Mark blocked:<br/>evaluator_zero_delta_stall]
    D -- no --> H[evaluate_goal LLM call<br/>criteria / pending_work / blockers]
    H --> I{Evaluation result}
    I -- complete --> J[contract completed]
    I -- awaiting_user_input --> K[contract completed<br/>stop_reason=awaiting_user_input]
    I -- blockers --> L[status blocked]
    I -- unfinished_work --> M[append system nudge<br/>status running → next turn]
    C --> N[finalize_job_or_continue]
    F --> N
    J --> N
    K --> N
    G --> N
    L --> N
    M --> A2[run_agent_loop again]
```

The evaluator is the only component allowed to mark a criterion `passed`. The intake
compiler owns goal/criteria/constraints; the execution agent owns progress
(`completed_work`, `verification`, `pending_work`, `blockers`).

## 7. Steering and Human-in-the-Loop

`POST /jobs/<id>/respond` serves three cases: steering a running job, resuming an idle
one, and answering an `ask_question` prompt.

```mermaid
sequenceDiagram
    autonumber
    participant T as TUI
    participant API as POST /jobs/<id>/respond
    participant IC as Intake compiler
    participant DB as SQLite
    participant W as Worker turn

    T->>API: response text
    API->>DB: get_job, current active_task + compiled_state
    alt job running and message is a short follow-up
        API->>API: decision = continue_task (no compile)
    else otherwise
        API->>IC: evaluate_turn(response, current_state, live task_context, running/idle)
        IC-->>API: IntakeDecision (spec, requires_verification)
    end
    alt intent == new_task
        API->>DB: start_task_episode(objective, history_len, compiled_state)
    end
    API->>DB: submit_human_response(...)
    alt job status == running
        DB-->>API: steering_messages row (FIFO)
        API-->>T: 200 {…, steering_queued: true}
    else job idle (completed/failed/blocked/awaiting_input)
        DB-->>API: status=queued, history appended
        API->>W: worker_manager.enqueue(job_id)
        API-->>T: 200 job snapshot
    end
```

While a turn runs, the loop drains `steering_messages` at the top of each iteration and
applies any separately compiled specification under a version check before building the
next model request. Steering text is handled like any other user turn (§3.1): it stays in
the durable history but the model sees only the updated specification. If the turn finishes first, `finalize_job_or_continue` sees the rows
and tells the worker to run another turn instead of completing the job.

`ask_question` is different: the loop returns `awaiting_input` with a `pending_question`
and `pending_tool_call_id`. The TUI renders the question; the user's answer is written as
the tool result for that call and the job resumes. `/jobs/<id>/cancel-question` performs
the same resume without an answer.

## 8. Cancellation

```mermaid
flowchart LR
    A[POST /jobs/<id>/cancel] --> B[update_job_cancelled_direct<br/>direct connection, status=cancelled]
    B --> C[set cancel event]
    C --> D[job_runtime.kill_job]
    D --> D1[set event]
    D --> D2[kill registered child processes<br/>taskkill /T or killpg]
    D --> D3[run cancel handlers, e.g.<br/>cancel_all subagents]
    D --> E[close conversation tool client]
    E --> F[publish status=cancelled progress]
    F --> G[worker sees cancel_event<br/>finalizes cancelled / returns]
```

The row is written synchronously on a direct connection, so the client observes
`cancelled` as soon as the request returns, regardless of database-queue backlog.

## 9. Progress Stream vs. Durable State

Nexus separates **transient** live signals from **durable** truth.

```mermaid
graph LR
    subgraph Transient
        L[agent loop<br/>record_progress] --> P[publish_progress<br/>in-memory queues]
        P --> SSE[GET /jobs/id/progress<br/>SSE]
    end
    subgraph Durable
        L --> U[update_job / execution_events]
        U --> DB[(SQLite)]
        DB --> G[GET /jobs/id<br/>GET /jobs]
    end
    SSE --> TUI[TUI refreshes snapshot]
    G --> TUI
    TUI --> R[Re-render conversation<br/>from durable history]

    style P fill:#FFD700
    style DB fill:#87CEEB
```

Event types: `reasoning`, `tool_outcome`, `assistant_message`, `status_change`. The SSE
endpoint sends keep-alives while the job is queued/running and an `event: done` frame at
the end. The TUI treats every event as a hint to refetch the job, so a dropped stream
never corrupts the rendered conversation — polling remains the fallback.

## 10. TUI Submission Decision

`NexusTUI._submit_text` in `nexus_tui/app/app.py` decides what to do with input.

```mermaid
flowchart TD
    A[Enter pressed] --> B{Doctor prompt pending?}
    B -- yes --> C[POST /doctor]
    C --> N
    B -- no --> D{Slash command?}
    D -- yes --> E{Dispatch}
    E --> E1["/stop → cancel active job"]
    E --> E2["/mode agent|plan"]
    E --> E3["/models → GET /llm/models"]
    E --> E4["/mcp → GET /mcp"]
    E --> E5["/doctor → Doctor mode"]
    E --> E6["/new,/clear → reset local view"]
    E --> E7["/service … → systemd unit"]
    E --> E8["/help, /copy"]
    D -- no --> F{Active job queued/running?}
    F -- yes --> G[POST respond → steering_queued]
    F -- no --> H{Reusable completed job?}
    H -- yes --> I[POST respond → resume]
    H -- no --> J[POST /jobs → create]
    J --> K[active_job_id = new id<br/>start SSE listener<br/>wait for terminal state]
    K --> L{Terminal state failed?}
    L -- yes --> M[Offer model picker / retry]
    L -- no --> N[_render_job from durable snapshot]
    Z --> N
```

On mount the TUI loads prior sessions from `GET /jobs`, so history survives backend
restarts and TUI restarts. Rendering always comes from the backend job snapshot;
live SSE events only trigger refreshes.

## 11. Persistence and Concurrency

```mermaid
graph TB
    subgraph Writers
        R[Flask request threads]
        W[Job worker threads]
        S[Subagent runtime]
    end
    subgraph DBQueue["Database queue"]
        Q[Priority queue<br/>STOP → CRITICAL → STANDARD → BULK]
        DQW[Single DB worker thread<br/>one long-lived WAL connection]
        Q --> DQW
    end
    Writers -->|submit operation| Q
    DQW --> DB[(SQLite<br/>WAL mode)]
    DBW[Cancellation path<br/>JobWorkerManager.cancel_job] -->|direct synchronous connection| DB

    style DQW fill:#90EE90
    style DB fill:#87CEEB
```

- **`jobs`** — one row per conversation: status, history, task context, active task,
  goal contract, session context, thinking level, mode, workspace root.
- **`steering_messages`** — FIFO queue of user messages and their compiled specs while a
  job runs.
- **`model_requests`** — audit of every LLM request and its token usage (main agent,
  intake, evaluator, compaction, probes).
- **`execution_events`** — durable event log used to reconstruct history.

Job statuses: `queued → running → completed | failed | blocked | cancelled`, plus
`awaiting_input` when the agent asks a question.

## 12. Key Files

| Concern | File |
|---------|------|
| App factory, startup, health | `agent_backend/app/__init__.py` |
| REST + SSE routes | `agent_backend/app/routes.py` |
| Worker pool and job run loop | `agent_backend/app/worker.py` |
| Agent turn loop and tools | `agent_backend/app/agent/loop.py` |
| Intent compiler | `agent_backend/app/agent/task_intake.py` |
| Goal evaluation | `agent_backend/app/agent/goals.py` |
| Structured task context | `agent_backend/app/agent/context.py` |
| Tool tiers / deferred discovery | `agent_backend/app/agent/toolset_tiers.py` |
| Native tool registry | `agent_backend/app/agent/native_tool_client.py` |
| Per-job cancellation and process reaping | `agent_backend/app/job_runtime.py` |
| SQLite schema and state transitions | `agent_backend/app/database.py` |
| Single-writer DB queue | `agent_backend/app/database_queue.py` |
| TUI app and submission logic | `nexus_tui/app/app.py` |
| TUI HTTP/SSE client | `nexus_tui/app/http/client.py` |
| Doctor agent | `doctor/doctor.py` |
