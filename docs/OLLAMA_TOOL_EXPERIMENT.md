# Ollama MCP tool experiment

**Run date:** 2026-10-31 (Europe/Paris)  
**Model:** `ollama-gemma4` / `gemma4:e2b`  
**Result:** The model and Nexus backend exercised the registered Handy Coder tool set. Of 22 registry entries, 19 completed successfully, 2 were partial, and 1 failed at the tool level. Full job transcripts and a consolidated summary are saved under `tmp/ollama-tool-experiment/20261031-122230-158b5d03/evidence/`.

## Scope and setup

The configured MCP server is `handy-coder`. It exposes four tools directly to Nexus: `discover_tools`, `get_capabilities`, `get_tool_details`, and `invoke_tool`. Calling `discover_tools` with `query="*"` through a Nexus job returned 22 registry entries. This distinction matters: Gemma receives the four wrapper functions, and it reaches the 22 registered operations through `invoke_tool`.

The selected model in the current config is `ollama-gemma4`. The running backend was reachable at `http://127.0.0.1:8000`; `GET /mcp` reported live discovery of all four wrapper tools, and `GET /llm/models` reported Ollama selected. The Handy Coder server and Nexus app are running in the Kali WSL distro. The earlier zero-tool run used the default WSL distro (CTFEnum), where `/opt/handy-coder-mcp` is absent. That earlier result was an environment selection mistake and is superseded by the live API evidence below.

The original API instance left two probe jobs running without tool history (`apply_edits` and `code_get_diagnostics`). To avoid queueing more work behind those jobs, I launched a separate Nexus `create_app()` instance on port 8001 with an isolated database and a 30-second MCP timeout. It used the same config and MCP server, with Ollama selected. The app was started by [run_ollama_sweep_backend.py](../scripts/run_ollama_sweep_backend.py).

## How the experiment works

1. `POST /jobs` sends prompts to the real Nexus worker. The worker sends the configured Ollama model the live MCP schemas.
2. A discovery job asks Gemma to call `discover_tools` with `{"query":"*"}`. The resulting `role=assistant` function call, `role=tool` result, and model answer are preserved in `backend-api-discovery/job.json`.
3. The per-tool runner uses one job per operation. It asks Gemma to call `invoke_tool` with a specific registry tool name and a constrained test argument object. Nexus executes that wrapper through its ordinary `MCPClientManager.call_tool` path.
4. The runner saves the complete backend job, including the assistant tool call, tool result, final model response, and extracted status. Test files and writable tool targets live under the run fixture directory. The edit probe uses `dry_run=true`; Git uses `status`; shell execution is limited to `python --version`; web probes use `example.com`.

The runner is [ollama_tool_sweep.py](../scripts/ollama_tool_sweep.py). The first pass ran with the saved model-produced inventory and generated the transcripts in `evidence/`. A few calls with malformed wrapper arguments or invalid fixtures were retried with a clearer prompt or a valid fixture; both attempts are retained. [final-summary.json](../tmp/ollama-tool-experiment/20261031-122230-158b5d03/evidence/final-summary.json) combines the final outcomes and retry job IDs.

## Results by registered tool

| Tool | Outcome | Evidence |
|---|---|---|
| `apply_edits` | Pass | Dry run matched one marker; `written_files` was empty. |
| `build_project` | Pass after fixture correction | A disposable Node package built successfully with exit code 0. Earlier probes correctly reported no project, then rejected a BOM-prefixed `package.json`; the valid package and build receipt are preserved. |
| `capture_url_screenshot` | Failed | `gowitness` produced no image. Its stderr reports a `CookiePartitionKey` JSON unmarshal error. |
| `code_get_diagnostics` | Pass | `json_parse` succeeded for four fixture files. |
| `code_intel` | Pass after argument correction | Search for `MCPClientManager` returned source references. The first model call omitted the wrapper's nested `arguments` object. |
| `code_polish` | Pass | Formatted only the fixture Python file. |
| `create_file` | Pass | Created a proof file inside the disposable fixture. |
| `find_files` | Pass | Listed the fixture text files. A separate single-call probe also returned the expected marker file. |
| `get_capabilities` | Pass | Direct top-level call returned runtime capabilities. An earlier wrapper-form prompt was malformed; the direct call is saved separately. |
| `get_tool_details` | Pass | Returned the `get_capabilities` schema, both through the registry and as a direct wrapper call. |
| `git_manage` | Pass | Read-only `status` completed. |
| `inspect_image` | Pass after fixture correction | A one-pixel PNG fixture was rejected as invalid. Retrying with `nexus_tui/DesignExample.png` succeeded and returned a description. This tool delegates image analysis to the configured generalist backend. |
| `invoke_tool` | Partial | The wrapper successfully dispatched the other registry tools. Asking it to invoke itself recursively returned `unknown_tool`; the inventory includes the dispatcher even though it is not callable as its own nested target. |
| `orchestrator` | Pass | Bootstrap wrote its plan and task files under the disposable fixture directory. |
| `read_files` | Pass | Read the fixture marker file. |
| `run_tests` | Pass | Ran the fixture pytest file: 1 test passed. |
| `search_text` | Pass after argument correction | Corrected call found two fixture marker matches. The first call omitted `query`; a second prompt produced no tool call, and a concise retry succeeded. |
| `skills_manage` | Pass | Read-only `list` returned skill metadata. |
| `subagent_manage` | Partial | `run` returned task `t_1` as running. A later `status` call returned `unknown_task_id`. Since Nexus starts a fresh stdio server process for each tool call, the task state did not survive between calls. |
| `terminal_exec` | Pass | `python --version` returned Python 3.13.9. |
| `web_fetch_docs` | Pass | Fetched `https://example.com` with HTTP 200. |
| `web_search` | Pass | Returned 10 search results. |

**Counts:** 19 pass, 2 partial, 1 tool-level failure. The four wrapper tools were all exercised: discovery succeeded; direct capabilities and detail calls succeeded; `invoke_tool` dispatched the nested operations. The `invoke_tool` partial above refers specifically to recursive self-dispatch.

## Model and backend failures

- A prompt asking Gemma to list the tools produced `discover_tools({})`; the server returned `query: Field required`. The model then named the four wrapper functions it had been given, rather than listing the nested registry. A corrected call with `{"query":"*"}` returned the full inventory.
- A four-case prompt hit the agent loop's default `max_steps=3` after three separate tool rounds and ended with `max_steps_exceeded`. Later runs used one operation per backend job.
- Gemma sometimes flattened or omitted the nested `invoke_tool.arguments` object. Separate, explicit prompts fixed `code_intel` and `search_text`; their bad first calls remain in the evidence.
- The default-timeout backend on port 8000 left two jobs in `running` with no persisted tool result during the experiment. The isolated app on port 8001, configured with a 30-second MCP timeout, completed the remaining probes. The old jobs are retained in that API database and were not deleted.
- `subagent_manage` is stateful, but the MCP client starts a new server process per call. The `run` response's task ID could not be looked up by the later `status` call.

## Evidence files

- `backend-api-discovery/job.json`: successful model-originated `discover_tools(query="*")` call and result.
- `backend-api-discovery/registered-tools.json`: the complete 22-entry inventory and parameter descriptions.
- `backend-api-discovery/initial-screenshot-job.json`: earlier model call with missing `query` and its error.
- `backend-probe-20261031/find-files.json` and `get-capabilities.json`: early single-tool receipts.
- `20261031-122230-158b5d03/evidence/`: complete per-tool job histories, failed attempts, corrected retries, and `final-summary.json`.
- `20261031-121514-896f907f/evidence/`: timed-out observations from the original backend instance.

Each successful transcript includes the Ollama function call and matching backend `role=tool` message. The final assistant answer reports a receipt. Tool failures also have the exact arguments and returned error content, rather than being counted as model success.

## Reproduction

Start an isolated backend from the Kali WSL distro while the current `config.json` selects `ollama-gemma4`:

```bash
cd /mnt/d/nexus
env NEXUS_CONFIG_PATH=/mnt/d/nexus/config.json \
  AGENT_DB_PATH=/mnt/d/nexus/tmp/ollama-tool-experiment/backend-isolated/agent.db \
  NEXUS_MCP_DISCOVERY_TIMEOUT_SECONDS=30 NEXUS_SWEEP_PORT=8001 \
  .venv/bin/python scripts/run_ollama_sweep_backend.py
```

In another terminal, run the sweep with the saved discovery result to avoid another long inventory response:

```bash
cd /mnt/d/nexus
.venv/bin/python scripts/ollama_tool_sweep.py \
  --base-url http://127.0.0.1:8001 \
  --tools-file tmp/ollama-tool-experiment/backend-api-discovery/registered-tools.json \
  --job-timeout 180
```

The first full pass was started at case 2 because case 1 was being observed in the original backend. Its retry receipts complete case 1 and correct the setup/argument errors. The consolidated result is `final-summary.json`.

## Security note

`config.json` contains literal API credentials. They are intentionally omitted here. Treat them as exposed: rotate them and move replacements into environment variables or an untracked secrets file. No credential values were copied into this report.
