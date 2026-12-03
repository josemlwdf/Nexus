Here is a comprehensive design plan for the future **Terminal User Interface (TUI)**, tailored to connect seamlessly with your Flask backend via its REST API and polling architecture.

## Current prompt and session controls

* `Enter` submits the prompt once and clears the editor. `/stop` requests cancellation of the selected active session; it takes effect after any current model or tool call returns.
* `/service` shows the service management group; use `/service install`, `/service uninstall`, `/service start`, or `/service restart`. Typing `/service` or `/service ` lists the actions.
* Commands with subcommands (`/service`, `/mode`) are registered once and get autocompletion and help automatically; `/mode` lists its valid modes the same way.
* `/doctor <prompt>` sends a diagnostic request to the independent doctor agent and displays its response or API error in the log.
* `/mode` shows the conversation mode group; use `/mode agent` or `/mode plan`.
* Submitting another prompt while a session is running steers that session.
* The prompt header shows current context-window usage and the cumulative token usage for the selected session. A `~` marks estimated usage.
* Type `/mcp` in the command input to show MCP server status and available tools.
* `/copy` opens an inline message picker styled like the slash-command picker. Use `↑`/`↓` to select, `Enter` to copy, or `Esc` to return to the prompt.
* Conversation message panels use compact vertical spacing. The log scrolls to the bottom when the user submits a prompt or new agent message text arrives, but stays put during reasoning-only and other transcript refreshes.
* Interactive pickers take focus while open; dismissing a picker or modal returns focus to the main prompt.
* For an agent question, choose **Other (write your own)** to open the inline single-line answer panel above the prompt. `Enter` submits the answer and `Esc` returns focus to the main prompt. The prompt is single-line per submission.
* `Ctrl+Delete` opens a focused confirmation for the selected session. `Enter` confirms and `Esc` cancels. The TUI deletes that session through `DELETE /jobs/<id>`; it has no delete-all shortcut.
* Type `continue` (case-insensitive) when the active session is in `failed` status to retry it via `POST /jobs/<id>/retry` with its original conversation history preserved.
* When a session fails with `context_window_limit_exceeded`, the TUI opens the model picker and automatically retries the failed session immediately after you switch to a model with a larger context window (without showing the confirmation modal).
* The visible session list and status messages use “session” terminology. Backend routes and response fields retain their existing `/jobs` names.

For the technology stack, **Python's `Textual` library** (by Textualize) is the ideal choice. It provides a modern, CSS-styled, widget-driven framework that natively supports reactive states, background workers, and asynchronous HTTP clients (like `httpx`).

---

## 1. Core Architecture & Design Philosophy

* **Decoupled Client**: The TUI is a standalone client executable (`agent-tui`). It contains no business logic or agent code; it communicates entirely over HTTP REST calls (`GET` / `POST`) to your Flask backend service.
* **Polling & State Synchronization**: Since the backend uses background worker threads and a SQLite database, the TUI runs a background worker loop (e.g., polling `GET /jobs/<id>` every 1–2 seconds) to fetch live execution updates, logs, and state shifts for sessions.
* **Interactive Human-in-the-Loop Input**: When a session transitions to `awaiting_input`, the TUI shows the question choices. Choosing **Other (write your own)** opens a reusable inline single-line input panel to resume execution via `POST /jobs/<id>/respond`; `Esc` restores the choices and their focus.

---

## 2. Layout & Screen Blueprint (Multi-Pane Dashboard)

The TUI will use a structured 3-pane layout optimized for terminal windows (split horizontally and vertically):

```text
┌────────────────────────────────────────────────────────────────────────┐
│ Agent Control TUI v0.1.0                   [Status: Connected · Workers: 2 · MCP tools: 8 / Idle]  │
├──────────────────────────────┬─────────────────────────────────────────┤
│                             │                                         │
│  Session History / Sidebar   │  Active Session Output & Reasoning      │
│  [ListView]                  │  [RichLog / ScrollableContainer]        │
│  - Session #104 (Completed)  │                                         │
│  - Session #105 (Running) *  │  > Initializing LiteLLM agent loop...   │
│  - Session #106 (Awaiting)   │  > Loading FastMCP tools from config...  │
│                              │  > Calling tool: filesystem/read_dir    │
│                              │                                         │
│                              │                                         │
│                              │                                         │
├──────────────────────────────┴─────────────────────────────────────────┤
│ Command Input: [Type prompt or command here...                       ] │
└────────────────────────────────────────────────────────────────────────┘

```

### Component Breakdown:

1. **Sidebar (`ListView` / `DirectoryTree`)**:
* Displays recent sessions, their current statuses (`queued`, `running`, `awaiting_input`, `completed`, `failed`), and timestamps.
* Allows users to navigate through past execution runs.


2. **Main Content Pane (`RichLog` / `TabbedContent`)**:
* Shows the conversation, concise tool-use notices, and final LLM answers. Raw tool results remain in agent history for the model and are not displayed.


3. **Command Bar (`Input`)**:
* Used to submit new prompts (`POST /jobs`) or supply inputs when the agent is paused (`POST /jobs/<id>/respond`). `Enter` submits; `/stop` stops the selected active session.



---

## 3. Screen States & State Machine

| Backend Session Status | TUI Visual Representation & Behavior |
| --- | --- |
| **`queued` / `running**` | Spinner animation active next to the session ID; output pane live-polls and appends new chunks. Command input can be disabled or used to send cancel/interrupt signals. |
| **`awaiting_input`** | Flashing warning indicator and question choices; **Other** opens inline single-line text entry, with `Enter` to submit and `Esc` to return to the choices. |
| **`completed`** | Success icon (`[green]✔[/green]`); locks the polling loop for this session and displays final stats (tokens, runtime). |
| **`failed`** | Error banner (`[red]✖[/red]`); displays backend exception trace in the output log. |

---

## 4. Key Textual Components & Implementation Sketch

Here is a structural sketch of how the Textual application code will look when built:

```python
from textual.app import App, ComposeResult
from textual.widgets import Header, Footer, Input, ListView, ListItem, Label, RichLog
from textual.containers import Horizontal, Vertical
import httpx

class AgentTUI(App):
    CSS_PATH = "tui_styles.tcss"
    
    def __init__(self, api_base_url: str = "http://localhost:5000"):
        super().__init__()
        self.api_url = api_base_url
        self.active_job_id = None

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            with Vertical(id="sidebar"):
                yield Label("Sessions")
                yield ListView(id="job-list")
            with Vertical(id="main-content"):
                yield RichLog(id="log-output", highlight=True, markup=True)
                yield Input(placeholder="Type a new prompt or response...")
        yield Footer()

    async def on_input_submitted(self, message: Input.Submitted) -> tf.EventResult:
        prompt = message.value
        message.input.value = ""
        
        if not self.active_job_id:
            # Submit new job
            async with httpx.AsyncClient() as client:
                res = await client.post(f"{self.api_url}/jobs", json={"prompt": prompt})
                data = res.json()
                self.active_job_id = data["job_id"]
                self.query_one("#log-output", RichLog).write(f"[bold blue]Started session:[/bold blue] {self.active_job_id} . You'll be redirected soon...")
                # Start polling worker
                self.set_interval(1.5, self.poll_active_job)
        else:
            # Respond to job awaiting input
            async with httpx.AsyncClient() as client:
                await client.post(f"{self.api_url}/jobs/{self.active_job_id}/respond", json={"input": prompt})
                self.active_job_id = None

    async def poll_active_job(self):
        if not self.active_job_id:
            return
        async with httpx.AsyncClient() as client:
            res = await client.get(f"{self.api_url}/jobs/{self.active_job_id}")
            data = res.json()
            status = data["status"]
            output = data.get("output", "")
            
            log_widget = self.query_one("#log-output", RichLog)
            log_widget.clear()
            log_widget.write(f"Status: {status}\n{output}")
            
            if status in ["completed", "failed"]:
                self.active_job_id = None

if __name__ == "__main__":
    app = AgentTUI()
    app.run()

```

---

## 5. Next Steps for TUI Development

1. **Define API contract schemas** for job responses so the TUI poller can gracefully handle structured logs (e.g., separating tool calls from LLM textual reasoning).
2. **Implement keyboard shortcuts** (e.g., `ctrl+n` for a new prompt, `ctrl+c` to quit, `tab` to switch between sidebar and log window).
