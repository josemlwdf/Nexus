# Nexus Agent Backend

Backend service exposing a 3-endpoint async job workflow for the TUI.

## Run the backend service

```bash
python service.py
```

The server listens on `http://127.0.0.1:8000`.

## Run the TUI client

```bash
python nexus.py
```

All TUI files live under `nexus_tui/`.

TUI MCP view options:

- Type `/mcp` in the command input to display configured MCP servers and available tools.
- Type `/models` to list configured provider/model choices; green and red dots show whether each model passed or failed its latest availability probe, and the selected entry is marked in the picker.
- If a job fails because the configured LLM model is not found, the TUI offers the configured entries. Selecting one saves its ID in `selected_model` for future jobs.
- Type `/doctor` to enter Doctor mode, then send diagnostic messages normally. `/new` starts a fresh conversation and exits Doctor mode.

## Nexus Doctor

The doctor runs outside Nexus's job system and uses the configured selected model, `terminal_exec`, and a persistent scratchpad at `doctor/scratchpad.md`. It reads `NEXUS_CONFIG_PATH` or `./config.json`. Doctor starts a fresh model conversation for each request and carries useful findings forward in the scratchpad. From the Nexus checkout, run it with the project virtual environment when present:

```bash
.venv/bin/python doctor/doctor.py "Diagnose why the API service will not start"
```

On Windows, use `.venv\Scripts\python.exe doctor\doctor.py "Diagnose the issue"`. The configured MCP server command and arguments are included in the model context to help locate that installation. The API provides the same agent while Nexus is running:

```bash
curl -sS -X POST http://127.0.0.1:8000/doctor \\
  -H 'Content-Type: application/json' \\
  -d '{"prompt":"Diagnose why the MCP server is unavailable"}'
```

The endpoint returns `{"response":"..."}`. The standalone CLI is the recovery path when the Nexus API is unavailable.

TUI redesign interactions (`docs/TUI_REDESIGN.md`) now available:

- CLI-style static metadata header and divider above the main log.
- Slash commands are entered directly in the prompt (for example `/mcp` and `/help`).
- Built-in slash commands: `/help`, `/mcp`, `/models`, `/refresh`, `/stop`, and `/service`.
- `/service` groups `/service install`, `/service uninstall`, `/service start`, and `/service restart`; type `/service` and a space to see its actions.
- `/service` manages a per-user `systemd` unit on Linux. Install enables it at login and starts it immediately; these commands require a working `systemctl --user` manager.
- Prompt commands: `Enter` submits; `/stop` cancels the selected active session.
- `Ctrl+Delete` opens a focused confirmation to delete the selected session; press `Enter` to confirm or `Esc` to cancel. Deletion uses `DELETE /jobs/<id>`.
- Persistent in-app status hint line for navigation/actions.

On startup (once the backend is reachable) the TUI loads previously stored sessions from the backend database via `GET /jobs`, so history survives backend restarts. Selecting a session shows its conversation history, labelled with your local username (`whoami`) for user messages and `nexus` for assistant messages. Confirmed deletion removes the selected session from the backend and TUI list.

TUI runtime settings are configured in `nexus_tui/tui.json`.

Optional override: set `NEXUS_TUI_CONFIG_PATH` to use a custom config file path.

Default keys in `tui.json` (lowercase):

- `nexus_api_url`
- `nexus_poll_seconds`
- `nexus_refresh_seconds`
- `nexus_healthcheck_seconds`
- `nexus_max_consecutive_failures_before_disconnect` (`null` to disable threshold)
- `nexus_theme`

Legacy uppercase keys are still accepted for backward compatibility.

Suggested `tui.json` values:

- Fast local dev (snappy UI): lower intervals like `0.5`–`1.0`
- Production/stable terminal usage: moderate intervals like `2.0`–`5.0`

Example:

```json
{
  "nexus_api_url": "http://127.0.0.1:8000",
  "nexus_poll_seconds": 0.75,
  "nexus_refresh_seconds": 2.5,
  "nexus_healthcheck_seconds": 1.0,
  "nexus_theme": "textual-dark"
}
```

## Root configuration (`config.json`)

The application now loads configuration from `./config.json` (or from `NEXUS_CONFIG_PATH` if set).

Supported sections:

- `app`: runtime settings such as DB location and worker count
- `llm`: configured provider entries; each entry has a stable `id`, `provider`, and `model`. Missing IDs are generated and saved on first load.
- `selected_model`: ID of the active LLM entry. The entry itself is never edited when selection changes.
- `mcp`: array of enabled MCP server definitions
- `extras`: reserved object for future configuration

Environment variables still override file values (`AGENT_DB_PATH`, `AGENT_WORKER_THREADS`).
The backend also runs a daemon cleanup thread that removes subagent conversations
whose parent conversation has been deleted, including any nested subagents. Main
conversations and subagents with an existing parent are retained. The default
cleanup interval is one hour and can be changed with
`AGENT_ORPHAN_CLEANUP_INTERVAL_SECONDS`.

Example:

```json
{
  "llm": [
    { "id": "openai-mini", "provider": "openai", "model": "gpt-4o-mini", "api_key_env": "OPENAI_API_KEY" },
    { "id": "anthropic-sonnet", "provider": "anthropic", "model": "claude-3-5-sonnet-latest", "api_key_env": "ANTHROPIC_API_KEY" },
    {
      "provider": "openai", "model": "gemini-3.5-flash-lite", "context_window_tokens": 128000, "api_key": "ANTIGRAVITY_API_KEY", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai"
    }
  ],
  "selected_model": "openai-mini",
  "mcp": [
    { "name": "filesystem", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/path/to/dir"] }
  ]
}
```

Each LLM entry may also set `api_key` or `base_url`. Each MCP entry may include `tools` metadata. MCP server names may contain only ASCII letters, digits, underscores, and hyphens; legacy object forms are rejected.

## Exact curl commands for the 3 endpoints

### 1) Create a job — `POST /jobs`

```bash
curl -sS -X POST http://127.0.0.1:8000/jobs \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"need_input please summarize this"}'
```

### 2) Get job status — `GET /jobs/<job_id>`

```bash
curl -sS http://127.0.0.1:8000/jobs/<job_id>
```

### 3) Respond to or steer a job — `POST /jobs/<job_id>/respond`

```bash
curl -sS -X POST http://127.0.0.1:8000/jobs/<job_id>/respond \
  -H 'Content-Type: application/json' \
  -d '{"response":"Here are the missing details."}'
```

The same endpoint accepts messages while a job is running and returns `steering_queued: true`. Messages are stored in FIFO order and appended to the conversation before its next LLM request. If the current turn finishes first, the worker automatically starts another turn with the queued messages.

Each job has one persistent structured task context. The agent patches it at meaningful milestones with `update_task_context`; tool outcomes remain in tool history, while `verification` is reserved for checks and evidence. Full conversation and tool history remain in SQLite for audit and recovery, while model requests receive the canonical context and a bounded recent message window. The job API exposes the context as `task_context`.

See [docs/TASK_CONTEXT.md](docs/TASK_CONTEXT.md) for task context lifecycle and migration details.

### List stored jobs — `GET /jobs?limit=50`

```bash
curl -sS 'http://127.0.0.1:8000/jobs?limit=50'
```

Returns `{"jobs": [...]}` newest first, each with its full `history`.

## Export a stored conversation

Use the standalone `extract_conversation.py` script to inspect stored conversation IDs or export one conversation without starting the backend:

```bash
python extract_conversation.py --list
python extract_conversation.py <conversation-id>
python extract_conversation.py <conversation-id> --format json --output conversation.json
python extract_conversation.py <conversation-id> --model-input --output model-requests.json
python extract_conversation.py --full ./exports
```

`--full <output-dir>` selects the newest conversation (the first result from `--list`) and writes `model-input-<id>.json` and `conversation-<id>.json` in that directory, creating it if needed. `--model-input` exports the message/tool payloads passed to LiteLLM immediately before each model request, including requests made during tool rounds or model fallback. It does not record API credentials. Request snapshots are available for model calls made after the backend has been updated and restarted; older conversations do not have them. By default, the script reads `app.db_path` from `config.json` (or `NEXUS_CONFIG_PATH`). `AGENT_DB_PATH` overrides that path, and `--db` takes precedence over both. Exports are read-only; the default text format goes to stdout.

### 4) Read configured MCP servers/tools — `GET /mcp`

```bash
curl -sS http://127.0.0.1:8000/mcp
```

### 5) List configured LLM entries — `GET /llm/models`

```bash
curl -sS http://127.0.0.1:8000/llm/models
```

### 6) Set active LLM entry — `POST /llm/model`

```bash
curl -sS -X POST http://127.0.0.1:8000/llm/model \
  -H 'Content-Type: application/json' \
  -d '{"id":"openai-mini"}'
```

The models response contains every configured entry with its `id`, provider, model name, display label, and `available` boolean, plus the `selected_model` ID. `available` is false until a probe succeeds and becomes false again if the latest probe fails. The worker manager probes every configured entry at startup and retries unresponsive entries every 3 minutes while none respond, or hourly once at least one responds. Probe health is kept in memory and rebuilt on restart. Jobs start with the selected entry and fall back through configured entries.

Backend exceptions and runtime failures are written to `logs/backend.log`; per-model probe and request failures are written to `logs/models.log` with the exception type and sanitized provider message. Doctor failures include a traceback in `logs/doctor.log`. The `logs` directory is created beside the active config file (including when `NEXUS_CONFIG_PATH` is set). Common credential patterns, including API keys and bearer tokens, are redacted. LiteLLM output written to stdout or stderr is suppressed during probes and requests; application file logging remains available.

## Database Queue for Lock-Free Concurrency

The backend uses a database queue system to eliminate SQLite "database is locked" errors and improve performance under concurrent load. This system serializes all database operations through a dedicated worker thread with a priority queue.

### Features

- **Zero lock contention** - Single writer thread eliminates database lock conflicts
- **Priority-based execution** - Critical operations (status checks, cancellations) execute before bulk operations (history sync, listings)
- **WAL mode** - Write-Ahead Logging enables better read concurrency
- **Automatic fallback** - Falls back to original lock-based implementation if disabled

### Configuration

The database queue is **enabled by default**. To disable it:

```bash
export USE_DATABASE_QUEUE=false
```

When disabled, the system uses the original `threading.RLock` with retry logic.

### Monitoring

Check queue health via the `/health` endpoint:

```bash
curl http://127.0.0.1:8000/health
```

The response includes database queue metrics:

```json
{
  "status": "ok",
  "database_queue": {
    "queue_depth": 5,
    "operations_completed": 1234,
    "operations_failed": 0,
    "worker_alive": true,
    "latency_seconds": {
      "p50": 0.002,
      "p95": 0.015,
      "p99": 0.045
    }
  }
}
```

For detailed statistics and recommendations:

```bash
curl http://127.0.0.1:8000/admin/database/queue-stats
```

### Documentation

See [docs/database-queue-architecture.md](docs/database-queue-architecture.md) for:
- Architecture diagrams
- Operation priority guidelines
- Performance tuning recommendations
- Troubleshooting guide
- Migration guide for custom operations

## Test (CI-friendly)

```bash
pytest -q
```
