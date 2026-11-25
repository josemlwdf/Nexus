Fantastic. Your architecture is fully mapped out and validated:

1. **FastMCP Role**: Client (consuming external tools)
2. **Execution / Concurrency**: Flask backend with background worker threads
3. **TUI API**: Pure REST API with polling
4. **Persistence**: SQLite database
5. **Human-in-the-Loop**: Pause and state update (`awaiting_input`) with a resume/respond endpoint
6. **MCP Discovery**: Inline `config.json` `mcp.servers` configuration loaded at startup
7. **Agent Engine**: Lightweight custom agent loop using `litellm`

---

## Recommended MVP Project Structure

To get started quickly, here is a clean, modular project layout you can set up:

```text
agent_backend/
│
├── app/
│   ├── __init__.py          # Flask app factory
│   ├── database.py          # SQLite connection and schema models
│   ├── routes.py            # REST API endpoints (/jobs, /jobs/<id>, etc.)
│   ├── worker.py            # Background thread worker queue
│   └── agent/
│       ├── loop.py          # Custom agent loop using litellm
│       └── mcp_client.py    # FastMCP client manager (reads mcp.servers from config)
│
├── requirements.txt         # Dependencies (Flask, litellm, fastmcp, etc.)
└── service.py               # Entry point

```

---

## Core Component Drafts

### 1. `requirements.txt`

```text
flask>=3.0.0
litellm>=1.0.0
fastmcp>=0.1.0  # Or official MCP Python SDK package
pydantic>=2.0.0

```

### 2. `config.json` MCP Section (Example)

```json
{
  "mcp": {
    "servers": {
      "filesystem": {
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "/path/to/allowed/dir"]
      }
    }
  }
}
```

### 3. SQLite Schema (`app/database.py`)

```sql
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,         -- 'queued', 'running', 'awaiting_input', 'completed', 'failed'
    prompt TEXT NOT NULL,
    history TEXT,                 -- JSON serialized conversation / message history
    output TEXT,                  -- Final response or current status message
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

```

### 4. REST API Endpoints (`app/routes.py`)

* `POST /jobs` — Submit a new agent prompt. Spawns a background worker thread and returns a `job_id` with `status: "queued"`.
* `GET /jobs/<id>` — Poll for job status, current output, and whether it is `awaiting_input`.
* `POST /jobs/<id>/respond` — Resume a paused conversation or queue steering input for a running job; running-job messages are appended before the next LLM request.
* `POST /jobs/<id>/retry` — Retry a `failed` job by transitioning it back to `queued` status while preserving its existing `history`, `active_task`, `task_context`, and `goal_contract` without appending a new user message.

---

## Context Window Auto-Adjustment & Recovery

The agent loop (`agent_backend/app/agent/loop.py`) enforces input-token budgets via `_messages_within_context_limit` before each LLM call. When normal turn-by-turn pruning exhausts all removable interaction groups and the remaining messages still exceed the configured `context_window_tokens` limit, a two-tier automatic recovery pipeline runs instead of immediately failing with `context_window_limit_exceeded`.

### 1. Tier 1: Automatic Config Adjustment

When a model's configured `context_window_tokens` is below its actual hardware/API capacity, the system automatically scales the limit up in `config.json`:

* **Trigger Condition**: Normal pruning raises `context_window_limit_exceeded`, the model is recognized by `get_model_max_context(model, provider)`, a `model_id` and valid `config_path` are resolved, and `current_limit < model_max * 0.95`.
* **New Limit Calculation**: `new_limit = min(int(estimated_tokens * 1.2), model_max)` (20% headroom, capped at `model_max`).
* **Thread-Safe Persistence**: `auto_adjust_context_window` (`agent_backend/app/llm.py`) acquires a module-level `threading.Lock` (`_CONFIG_LOCK`), validates `current_limit < new_limit <= model_max`, writes the updated JSON to a temporary file in the same directory, calls `os.fsync()`, and atomically replaces `config.json` via `os.replace()`.
* **Retry**: `_messages_within_context_limit` retries with `new_limit`. If pruning still cannot fit (e.g., `new_limit` hit `model_max`), execution falls through to Tier 2.

### 2. Tier 2: Middle-Out Context Stripping

When config adjustment is skipped (unknown model, missing config, or `current_limit >= model_max * 0.95`) or insufficient, `apply_middle_out_stripping` (`agent_backend/app/agent/context_recovery.py`) reduces token count to `target_tokens = int(limit * 0.9)`:

* **Preservation Rules**:
  * All `system` messages are preserved.
  * The first `preserve_start=2` interaction groups (initial context establishment) and last `preserve_end=3` interaction groups (recent activity and live request) are preserved.
* **Group Selection & Summarization**:
  * `select_middle_groups_for_removal` selects middle groups from oldest to newest until `current_tokens - (target_tokens * 0.9)` tokens are reclaimed.
  * Removed groups are condensed by `summarize_interaction_groups` (extracting user prompts, assistant decisions, tool calls/outcomes, and errors; ~200 tokens max per group) and injected as a synthetic `system` message via `inject_summary_message` right after leading system messages.
  * If summary generation fails or returns empty, a fallback group-count notice is injected.
* **Large-Message Condensation Fallback**: If removing middle groups is still insufficient (or no removable middle groups exist), the largest non-system string messages (>500 chars) are progressively condensed from the middle (`_condense_text_middle`), retaining head and tail with a truncation marker.
* **Failure Handling**: If `final_tokens > limit` after stripping, `_messages_within_context_limit` logs detailed token counts and raises `ValueError` with `context_window_limit_exceeded` suggesting a model upgrade.

### 3. Model Maximum Lookup Table (`MODEL_MAX_CONTEXT_MAP`)

`get_model_max_context(model, provider)` in `agent_backend/app/llm.py` normalizes provider prefixes (e.g., `openai/gpt-4o`, `azure/gpt-4o`) and falls back to model-family matching. Known capacities include:

| Model Family / Variant | Max Context (Tokens) |
| :--- | :--- |
| `gpt-4o`, `gpt-4o-mini`, `gpt-4-turbo`, `gpt-5.3-codex` | `128,000` |
| `gpt-4` / `gpt-4-32k` | `8,192` / `32,768` |
| `gpt-3.5-turbo` | `16,385` |
| `claude-3-5-sonnet`, `claude-3-opus`, `claude-3-sonnet`, `claude-3-haiku`, `claude-3-5-haiku`, `claude-haiku-4-5-swc-gmdt` | `200,000` |
| `gemini-1.5-pro` | `2,000,000` |
| `gemini-1.5-flash`, `gemini-2.0-flash`, `gemini-3.5-flash-lite` | `1,000,000` |
| Unknown models | `None` (skips Tier 1, uses Tier 2) |

### 4. Troubleshooting Context Limit Issues

* **`context_window_limit_exceeded` even after recovery**: All remaining messages are protected (e.g., an oversized system prompt or final tool output that cannot be condensed below `limit`). Switch to a model with a larger context window or trim the system prompt. In the TUI, switching models after a `context_window_limit_exceeded` failure automatically calls `POST /jobs/<id>/retry` to resume the failed job with its preserved history. Users can also type `continue` on any `failed` session to trigger `POST /jobs/<id>/retry`.
* **`config.json` not updated**: Check that `NEXUS_CONFIG_PATH` (or `./config.json`) exists, is valid JSON, and contains a matching `llm` entry by `id` or `model`. For unknown model names, Tier 1 is intentionally skipped and Tier 2 handles reduction.
* **Preserving more recent turns**: Adjust `preserve_start` / `preserve_end` in `select_middle_groups_for_removal` if more early or recent turns must remain unsummarized.

---