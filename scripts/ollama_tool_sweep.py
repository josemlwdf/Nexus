"""Exercise the connected Handy Coder tools through live Nexus backend jobs.

Example (run inside the Kali WSL distro where Nexus is listening):
    .venv/bin/python scripts/ollama_tool_sweep.py --base-url http://127.0.0.1:8000

The script never calls a tool directly. Ollama generates each `invoke_tool`
call through Nexus's /jobs worker; job history is the source of call/result
proof. Tool arguments are constrained to a disposable fixture where possible.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MARKER = "NEXUS_OLLAMA_TOOL_PROBE"


def _request(base_url: str, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def _wait_job(base_url: str, job_id: str, timeout_seconds: int) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        job = _request(base_url, "GET", f"/jobs/{job_id}")
        if job.get("status") in {"completed", "failed", "awaiting_input"}:
            return job
        time.sleep(1)
    raise TimeoutError(f"job {job_id} did not reach a terminal state")


def _submit_job(base_url: str, prompt: str, timeout_seconds: int) -> dict[str, Any]:
    created = _request(base_url, "POST", "/jobs", {"prompt": prompt})
    return _wait_job(base_url, created["job_id"], timeout_seconds)


def _tool_receipt(job: dict[str, Any], expected_tool: str, expected_args: dict[str, Any]) -> dict[str, Any]:
    calls: list[dict[str, Any]] = []
    for message in job.get("history", []):
        for call in message.get("tool_calls", []) if isinstance(message, dict) else []:
            try:
                args = json.loads(call.get("function", {}).get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"id": call.get("id"), "function": call.get("function", {}).get("name"), "arguments": args})

    matching = next(
        (
            call for call in calls
            if (
                call["function"] == "invoke_tool"
                and call["arguments"].get("tool_name") == expected_tool
            )
            or call["function"] == expected_tool
        ),
        None,
    )
    tool_message = next(
        (
            message for message in job.get("history", [])
            if message.get("role") == "tool" and matching and message.get("tool_call_id") == matching["id"]
        ),
        None,
    )
    raw_result = tool_message.get("content") if tool_message else None
    envelope: Any = None
    nested_result: Any = None
    if isinstance(raw_result, str):
        try:
            envelope = json.loads(raw_result)
            text = envelope.get("content", [{}])[0].get("text") if isinstance(envelope, dict) else None
            if isinstance(text, str):
                try:
                    nested_result = json.loads(text)
                except json.JSONDecodeError:
                    nested_result = text
        except json.JSONDecodeError:
            nested_result = raw_result

    actual_args = (
        matching["arguments"].get("arguments")
        if matching and matching["function"] == "invoke_tool"
        else matching["arguments"] if matching else None
    )
    exact_args = actual_args == expected_args
    is_error = bool(envelope.get("is_error")) if isinstance(envelope, dict) else False
    result_error = isinstance(nested_result, dict) and bool(
        nested_result.get("error")
        or nested_result.get("error_code")
        or nested_result.get("success") is False
        or nested_result.get("ok") is False
        or nested_result.get("status") in {"failed", "error"}
    )
    proof_text = str(job.get("output") or "")
    proof_present = expected_tool in proof_text and bool(proof_text.strip())
    executed = matching is not None and tool_message is not None
    return {
        "executed": executed,
        "exact_arguments": exact_args,
        "model_proof_present": proof_present,
        "tool_call": matching,
        "tool_result_message": tool_message,
        "nested_result": nested_result,
        "result_error": result_error or is_error,
        "assistant_output": job.get("output"),
        "job_status": job.get("status"),
        "job_error": job.get("error"),
        "all_model_calls": calls,
    }


def _decode_discovery(job: dict[str, Any]) -> list[dict[str, Any]]:
    for message in job.get("history", []):
        if message.get("role") != "tool":
            continue
        try:
            envelope = json.loads(message.get("content", ""))
            text = envelope.get("content", [{}])[0].get("text")
            payload = json.loads(text) if isinstance(text, str) else {}
            tools = payload.get("tools") if isinstance(payload, dict) else None
            if isinstance(tools, list):
                return tools
        except (json.JSONDecodeError, AttributeError, TypeError):
            continue
    return []


def _fixtures(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "probe.txt").write_text(MARKER + "\n", encoding="utf-8")
    (path / "probe.json").write_text(json.dumps({"probe": MARKER}) + "\n", encoding="utf-8")
    (path / "probe.py").write_text(f"VALUE = '{MARKER}'\n", encoding="utf-8")
    (path / "test_probe.py").write_text("def test_probe():\n    assert True\n", encoding="utf-8")
    (path / "probe.png").write_bytes(base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jPFsAAAAASUVORK5CYII="
    ))


def _cases(fixture: str) -> list[dict[str, Any]]:
    text_file = f"{fixture}/probe.txt"
    py_file = f"{fixture}/probe.py"
    return [
        {"name": "apply_edits", "arguments": {"edits": [{"path": text_file, "pattern": MARKER, "replacement": MARKER}], "dry_run": True, "summary": "Dry-run fixture marker replacement"}},
        {"name": "build_project", "arguments": {"path": fixture, "timeout_ms": 20000}},
        {"name": "capture_url_screenshot", "arguments": {"url": "https://example.com", "timeout_seconds": 2}},
        {"name": "code_get_diagnostics", "arguments": {"path": fixture, "check": "json_parse", "timeout_ms": 10000}},
        {"name": "code_intel", "arguments": {"action": "search_code", "query": MARKER, "limit": 5}},
        {"name": "code_polish", "arguments": {"path": py_file}},
        {"name": "create_file", "arguments": {"path": f"{fixture}/created.txt", "content": MARKER + " created\n", "summary": "Create an experiment fixture receipt"}},
        {"name": "find_files", "arguments": {"glob_pattern": f"{fixture}/**/*.txt"}},
        {"name": "get_capabilities", "arguments": {}},
        {"name": "get_tool_details", "arguments": {"tool_name": "get_capabilities"}},
        {"name": "git_manage", "arguments": {"action": "status", "repo_path": "."}},
        {"name": "inspect_image", "arguments": {"image_path": f"{fixture}/probe.png", "prompt": "Describe this one-pixel fixture image.", "output_mode": "concise"}},
        {"name": "invoke_tool", "arguments": {"tool_name": "get_capabilities", "arguments": {}}},
        {"name": "orchestrator", "arguments": {"action": "bootstrap", "user_task": "Disposable tool sweep fixture", "output_dir": f"{fixture}/orchestrator", "overwrite": False}},
        {"name": "read_files", "arguments": {"paths": [text_file]}},
        {"name": "run_tests", "arguments": {"test_framework": "pytest", "filter_path": f"{fixture}/test_probe.py", "fail_fast": True}},
        {"name": "search_text", "arguments": {"query": MARKER, "is_regex": False, "path_glob": f"{fixture}/**/*.txt"}},
        {"name": "skills_manage", "arguments": {"action": "list"}},
        {"name": "subagent_manage", "arguments": {"action": "run", "role": "explorer", "task": f"Read only: inspect {text_file}, report whether it contains {MARKER}, and do not edit files.", "context": f"Fixture only: {fixture}", "wait": False}},
        {"name": "terminal_exec", "arguments": {"command": "python --version", "cwd": fixture, "timeout_ms": 10000}},
        {"name": "web_fetch_docs", "arguments": {"url": "https://example.com"}},
        {"name": "web_search", "arguments": {"query": "example.com example domain", "fallback": False}},
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--discovery-job-id", help="Reuse a completed discover_tools(query='*') job")
    parser.add_argument("--tools-file", type=Path, help="Reuse saved JSON from a successful discover_tools(query='*') result")
    parser.add_argument("--job-timeout", type=int, default=180)
    parser.add_argument("--start-at", type=int, default=1, help="1-based case index to resume from")
    args = parser.parse_args()

    status = _request(args.base_url, "GET", "/health")
    mcp = _request(args.base_url, "GET", "/mcp")
    models = _request(args.base_url, "GET", "/llm/models")
    if status.get("status") != "ok" or models.get("selected_model") != "ollama-gemma4":
        raise RuntimeError(f"Expected a healthy backend with Ollama selected; health={status}, model={models.get('selected_model')}")
    if "invoke_tool" not in mcp.get("tools", []) or "discover_tools" not in mcp.get("tools", []):
        raise RuntimeError(f"Expected Handy Coder wrapper tools; got {mcp.get('tools')}")

    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    fixture_rel = f"tmp/ollama-tool-experiment/{run_id}"
    fixture_abs = ROOT / fixture_rel
    _fixtures(fixture_abs)
    evidence = fixture_abs / "evidence"
    evidence.mkdir()

    if args.tools_file:
        discovery_payload = json.loads(args.tools_file.read_text(encoding="utf-8-sig"))
        discovered_tools = discovery_payload.get("tools", []) if isinstance(discovery_payload, dict) else []
        discovery = {
            "id": "saved-tool-inventory",
            "status": "completed",
            "source": str(args.tools_file),
            "tools": discovered_tools,
        }
    elif args.discovery_job_id:
        discovery = _request(args.base_url, "GET", f"/jobs/{args.discovery_job_id}")
        discovered_tools = _decode_discovery(discovery)
    else:
        discovery = _submit_job(
            args.base_url,
            'Call discover_tools once with exactly {"query":"*"}. Return all tool names.',
            args.job_timeout,
        )
        discovered_tools = _decode_discovery(discovery)
    (evidence / "discovery-job.json").write_text(json.dumps(discovery, indent=2) + "\n", encoding="utf-8")
    if discovery.get("status") != "completed" or len(discovered_tools) != 22:
        summary = {"run_id": run_id, "status": "discovery_failed", "discovery_job": discovery.get("id"), "count": len(discovered_tools), "mcp_tools": mcp.get("tools")}
        (evidence / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 2

    names = {entry.get("name") for entry in discovered_tools if isinstance(entry, dict)}
    cases = _cases(fixture_rel)
    missing = sorted({case["name"] for case in cases} - names)
    if missing:
        raise RuntimeError(f"Registry omitted expected tools: {missing}")

    results: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        if index < args.start_at:
            continue
        expected = {"tool_name": case["name"], "arguments": case["arguments"]}
        if case["name"] == "get_capabilities":
            prompt = (
                "Call the direct get_capabilities tool once with no arguments. Do not use invoke_tool. "
                "After the result arrives, report the tool name and one returned capability."
            )
        else:
            prompt = (
                "Call the MCP tool invoke_tool once. Set its top-level tool_name parameter to "
                + json.dumps(case["name"]) + " and its top-level arguments parameter to "
                + json.dumps(case["arguments"], separators=(",", ":"), ensure_ascii=False)
                + ". Do not put tool_name inside arguments and do not wrap these two top-level parameters "
                "inside another arguments object. Do not call any other tool. After the result arrives, report "
                "the tool name, exact arguments, whether the operation succeeded, and a short result excerpt."
            )
        try:
            created = _request(args.base_url, "POST", "/jobs", {"prompt": prompt})
            try:
                job = _wait_job(args.base_url, created["job_id"], args.job_timeout)
            except TimeoutError:
                job = _request(args.base_url, "GET", f"/jobs/{created['job_id']}")
                timeout_receipt = {
                    "tool": case["name"],
                    "index": index,
                    "job_id": created["job_id"],
                    "status": "timeout_pending",
                    "job_status": job.get("status"),
                    "history": job.get("history", []),
                }
                (evidence / f"{index:02d}-{case['name']}-timeout.json").write_text(json.dumps(timeout_receipt, indent=2) + "\n", encoding="utf-8")
                results.append(timeout_receipt)
                print(json.dumps({"tool": case["name"], "status": "timeout_pending", "job_id": created["job_id"]}))
                break
            receipt = _tool_receipt(job, case["name"], case["arguments"])
            receipt["tool"] = case["name"]
            receipt["index"] = index
            receipt["job_id"] = job.get("id")
            if case["name"] == "subagent_manage" and isinstance(receipt.get("nested_result"), dict) and receipt["nested_result"].get("status") == "running":
                receipt["status"] = "partial"
            else:
                receipt["status"] = "pass" if (
                    receipt["executed"]
                    and receipt["exact_arguments"]
                    and receipt["model_proof_present"]
                    and not receipt["result_error"]
                ) else "failed"
            (evidence / f"{index:02d}-{case['name']}.json").write_text(json.dumps({"job": job, "receipt": receipt}, indent=2) + "\n", encoding="utf-8")
        except Exception as exc:
            receipt = {"tool": case["name"], "index": index, "status": "harness_error", "error": f"{type(exc).__name__}: {exc}"}
        results.append(receipt)
        print(json.dumps({"tool": case["name"], "status": receipt["status"], "job_id": receipt.get("job_id"), "error": receipt.get("job_error", receipt.get("error"))}))

    summary = {
        "run_id": run_id,
        "status": "completed" if all(item["status"] == "pass" for item in results) else "partial_failure",
        "ollama_model_id": models.get("selected_model"),
        "ollama_model": next((item.get("model") for item in models.get("models", []) if item.get("id") == models.get("selected_model")), None),
        "backend_mcp_tools": mcp.get("tools"),
        "registered_tool_count": len(discovered_tools),
        "discovery_job_id": discovery.get("id"),
        "fixture": fixture_rel,
        "evidence_dir": (Path(fixture_rel) / "evidence").as_posix(),
        "passed": sum(item["status"] == "pass" for item in results),
        "failed": sum(item["status"] != "pass" for item in results),
        "results": results,
    }
    (evidence / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
