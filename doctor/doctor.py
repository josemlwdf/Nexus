"""Standalone Nexus doctor agent. This module has no Nexus runtime dependencies."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

try:
    from .tools.py_compile_check import py_compile_check
    from .tools.py_compile_check import tool_schema as py_compile_tool_schema
    from .tools.scratchpad import scratchpad
    from .tools.scratchpad import tool_schema as scratchpad_tool_schema
    from .tools.terminal_exec import terminal_exec, tool_schema
except ImportError:  # direct ``python doctor/doctor.py`` execution
    from tools.terminal_exec import terminal_exec, tool_schema

    try:
        from tools.py_compile_check import py_compile_check
        from tools.py_compile_check import tool_schema as py_compile_tool_schema
        from tools.scratchpad import scratchpad
        from tools.scratchpad import tool_schema as scratchpad_tool_schema
    except Exception as e:
        SCRATCHPAD_PATH = Path(__file__).resolve().parents[0] / "scratchpad.md"
        with open(SCRATCHPAD_PATH, "a") as file:
            file.write(f"\nDoctor own tools import error: {e}\n")
SYSTEM_PROMPT = """You are the Nexus Doctor, an independent diagnostic and repair agent.
Diagnose the user's issue by checking relevant services, configuration, and logs.
You may run shell commands and make repairs when needed. Explain findings and
changes clearly. The configured Handy Coder command and arguments are supplied
below so you can locate or start that installation if needed.

Record useful findings and solutions in the Doctor scratchpad for future requests.
Only replace or clean the scratchpad when the user explicitly requests it.

Configured Handy Coder command: {handy_command}
Configured Handy Coder arguments: {handy_args}
"""

DOCTOR_LOG = logging.getLogger("nexus.doctor")

def _configure_doctor_logging(config_path: str | None = None) -> None:
    """Write Doctor diagnostics beside the active configuration."""
    directory = _config_path(config_path).parent / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    log_path = str((directory / "doctor.log").resolve())
    if not any(
        getattr(handler, "baseFilename", None) == log_path
        for handler in DOCTOR_LOG.handlers
    ):
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        DOCTOR_LOG.addHandler(handler)
    DOCTOR_LOG.setLevel(logging.ERROR)

def log_doctor_failure(exc: Exception, config_path: str | None = None) -> None:
    """Record a Doctor failure and its traceback without recording the prompt."""
    _configure_doctor_logging(config_path)
    DOCTOR_LOG.error(
        "Doctor failed (%s: %s)",
        type(exc).__name__,
        str(exc) or type(exc).__name__,
        exc_info=(type(exc), exc, exc.__traceback__),
    )

def _config_path(config_path: str | None = None) -> Path:
    """Config path function."""
    return Path(
        config_path or os.environ.get("NEXUS_CONFIG_PATH") or "./config.json"
    ).resolve()

def load_doctor_config(
    config_path: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load doctor config function."""
    path = _config_path(config_path)
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("config root must be a JSON object")
    providers = config.get("llm")
    if not isinstance(providers, list) or not providers:
        raise ValueError("config.llm must contain at least one provider entry")
    selected_id = config.get("selected_model")
    selected = next(
        (
            entry
            for entry in providers
            if isinstance(entry, dict) and entry.get("id") == selected_id
        ),
        None,
    )
    if selected is None:
        selected = next((entry for entry in providers if isinstance(entry, dict)), None)
    if (
        not selected
        or not isinstance(selected.get("provider"), str)
        or not isinstance(selected.get("model"), str)
    ):
        raise ValueError("selected model must define provider and model")
    key = selected.get("api_key")
    key_env = selected.get("api_key_env")
    if not key and isinstance(key_env, str):
        key = os.getenv(key_env)
    model_cfg: dict = {**selected, "api_key": key, "model_id": selected.get("id")}
    handy = next(
        (
            server
            for server in config.get("mcp", [])
            if isinstance(server, dict)
            and str(server.get("name", "")).casefold() == "nexus"
        ),
        {},
    )
    return model_cfg, handy

def run_doctor(
    prompt: str, config_path: str | None = None, *, completion_fn=None
) -> str:
    """Run a tool-enabled doctor conversation and return its final response."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    model_cfg, handy = load_doctor_config(config_path)
    if completion_fn is None:
        import litellm

        if model_cfg["provider"].casefold() == "puter":
            # The standalone Doctor does not load the Nexus agent loop, which
            # normally registers the custom Puter /drivers/call provider.
            project_root = str(Path(__file__).resolve().parents[1])
            if project_root not in sys.path:
                sys.path.insert(0, project_root)
            from agent_backend.app import puter_provider  # noqa: F401

        completion_fn = litellm.completion
    provider_prefix = f"{model_cfg['provider']}/"
    configured_model = model_cfg["model"]
    model_name = (
        configured_model
        if configured_model.casefold().startswith(provider_prefix.casefold())
        else f"{provider_prefix}{configured_model}"
    )
    system = SYSTEM_PROMPT.format(
        handy_command=handy.get("command", "(not configured)"),
        handy_args=json.dumps(handy.get("args", []), ensure_ascii=False),
    )
    scratchpad_content = scratchpad(action="read")["content"]
    messages: list = [
        {"role": "system", "content": system},
        {"role": "system", "content": f"Doctor scratchpad:\n{scratchpad_content}"},
        {"role": "user", "content": prompt.strip()},
    ]
    tools: list = [tool_schema(), scratchpad_tool_schema(), py_compile_tool_schema()]
    budget = model_cfg.get("context_window_tokens") or 20000
    while True:
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": prune_messages(messages, budget, model_name, tools),
            "tools": tools,
            "tool_choice": "auto",
        }
        if model_cfg.get("api_key"):
            kwargs["api_key"] = model_cfg["api_key"]
        if model_cfg.get("base_url"):
            kwargs["api_base"] = model_cfg["base_url"]
        response = completion_fn(**kwargs)
        choice = response.choices[0].message
        calls = getattr(choice, "tool_calls", None) or []
        content = getattr(choice, "content", None)
        if not calls:
            return content if isinstance(content, str) else str(content or "")
        assistant_calls: list = []
        for call in calls:
            function = call.function
            assistant_calls.append(
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": function.name,
                        "arguments": function.arguments,
                    },
                }
            )
        messages.append(
            {"role": "assistant", "content": content, "tool_calls": assistant_calls}
        )
        for call in calls:
            if call.function.name not in {
                "terminal_exec",
                "scratchpad",
                "py_compile_check",
            }:
                result: dict = {"error": "Unknown Doctor tool."}
            else:
                try:
                    arguments = json.loads(call.function.arguments or "{}")
                    if call.function.name == "terminal_exec":
                        result = terminal_exec(**arguments)
                    elif call.function.name == "scratchpad":
                        result = scratchpad(**arguments)
                    else:
                        result = py_compile_check(handy_config=handy, **arguments)
                except Exception as exc:
                    result: dict = {"error": f"{type(exc).__name__}: {exc}"}
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

def _estimate_doctor_tokens(
    items: list[dict[str, Any]], model: str, tools: list[dict[str, Any]]
) -> int:
    """Estimate doctor tokens function."""
    try:
        from litellm.utils import token_counter

        return int(token_counter(model=model, messages=items, tools=tools))
    except Exception:
        return max(1, len(json.dumps([items, tools], ensure_ascii=False)) // 4)

def prune_messages(
    messages: list[dict[str, Any]], budget: int, model: str, tools: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Drop oldest completed tool interactions while preserving request anchors."""

    protected = messages[:3]
    interactions = messages[3:]
    groups: list[list[dict[str, Any]]] = []
    index: int = 0
    while index < len(interactions):
        message = interactions[index]
        group: list = [message]
        index += 1
        if message.get("role") == "assistant" and message.get("tool_calls"):
            pending: set = {call.get("id") for call in message["tool_calls"]}
            results: list = []
            while index < len(interactions) and pending:
                result = interactions[index]
                if result.get("role") == "tool":
                    pending.discard(result.get("tool_call_id"))
                    results.append(result)
                index += 1
            if not pending:
                group.extend(results)
            else:
                group: list = []
        groups.append(group)

    def fits(items: list[dict[str, Any]]) -> bool:
        """Fits function."""
        return _estimate_doctor_tokens(items, model, tools) <= budget

    retained: list = [*protected, *(item for group in groups for item in group)]
    while not fits(retained) and groups:
        groups.pop(0)
        retained: list = [*protected, *(item for group in groups for item in group)]
    if not fits(retained):
        raise RuntimeError(
            f"Doctor context exceeds the {budget}-token context limit even after pruning completed tool interactions."
        )
    return retained

def main(argv: list[str] | None = None) -> int:
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Diagnose and repair Nexus or Handy Coder."
    )
    parser.add_argument("prompt", nargs="?", help="Issue to diagnose")
    parser.add_argument(
        "--check-syntax",
        action="store_true",
        help="Run py_compile on all application Python files and print results.",
    )
    args = parser.parse_args(argv)

    if args.check_syntax:
        _, handy = load_doctor_config()
        result: dict = {"total_errors": 0}
        try:
            result = py_compile_check(handy_config=handy)
        except Exception as e:
            print(f"Doctor failed: {e}")
            result: dict = {"total_errors": 1}
        import json as _json

        print(_json.dumps(result, indent=2, ensure_ascii=False))
        return 1 if result["total_errors"] > 0 else 0

    if not args.prompt:
        parser.error("prompt is required unless --check-syntax is used")

    try:
        print(run_doctor(args.prompt))
    except Exception as exc:
        try:
            log_doctor_failure(exc)
        except OSError:
            pass
        print(f"Doctor failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
