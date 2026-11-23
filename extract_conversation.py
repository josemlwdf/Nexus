#!/usr/bin/env python3
"""Export conversations stored in the Nexus SQLite database."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_db_path(cli_path: str | None) -> Path:
    """Resolve the database path using CLI, environment, then app config."""
    if cli_path:
        return Path(cli_path).expanduser().resolve()

    env_path = os.getenv("AGENT_DB_PATH")
    if env_path:
        return Path(env_path).expanduser().resolve()

    config_path = Path(
        os.getenv("NEXUS_CONFIG_PATH", str(PROJECT_ROOT / "config.json"))
    ).expanduser()
    if config_path.exists():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unable to read config file {config_path}: {exc}") from exc
        if not isinstance(config, dict):
            raise ValueError(f"Config file {config_path} must contain a JSON object")
        app_config = config.get("app", {})
        if not isinstance(app_config, dict):
            raise ValueError(f"'app' in {config_path} must be a JSON object")
        configured_path = app_config.get("db_path")
    else:
        configured_path = None

    if configured_path is None or configured_path == "":
        return (Path.cwd() / "agent_backend" / "agent.db").resolve()
    if not isinstance(configured_path, str):
        raise ValueError(f"'app.db_path' in {config_path} must be a non-empty string")
    path = Path(configured_path).expanduser()
    if not path.is_absolute():
        path = config_path.resolve().parent / path
    return path.resolve()


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        raise FileNotFoundError(f"Database file not found: {db_path}")
    connection = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def list_conversations(db_path: Path) -> list[sqlite3.Row]:
    with closing(_connect_readonly(db_path)) as connection:
        return connection.execute(
            """
            SELECT id, status, prompt, created_at, updated_at
            FROM jobs
            ORDER BY created_at DESC
            """
        ).fetchall()


def get_conversation(db_path: Path, job_id: str) -> dict[str, Any] | None:
    with closing(_connect_readonly(db_path)) as connection:
        row = connection.execute(
            """
            SELECT id, status, prompt, history, output, error, created_at, updated_at
            FROM jobs
            WHERE id = ?
            """,
            (job_id,),
        ).fetchone()

    if row is None:
        return None
    try:
        history = json.loads(row["history"] or "[]")
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Conversation {job_id} has invalid history JSON: {exc}"
        ) from exc
    if not isinstance(history, list):
        raise ValueError(f"Conversation {job_id} history must be a JSON array")

    conversation = dict(row)
    conversation["history"] = history
    return conversation


def get_model_requests(db_path: Path, job_id: str) -> list[dict[str, Any]]:
    with closing(_connect_readonly(db_path)) as connection:
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'model_requests'"
        ).fetchone()
        if not table:
            return []
        rows = connection.execute(
            "SELECT model, request FROM model_requests WHERE job_id = ? ORDER BY id",
            (job_id,),
        ).fetchall()
    requests = []
    for row in rows:
        try:
            request = json.loads(row["request"])
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Conversation {job_id} has invalid recorded request JSON: {exc}"
            ) from exc
        if not isinstance(request, dict):
            raise ValueError(f"Conversation {job_id} has an invalid recorded request")
        # Context-compaction snapshots historically added this bookkeeping
        # field after capturing the LiteLLM kwargs. It is not a LiteLLM
        # completion argument, so omit it from the exported request payload.
        request.pop("thinking_level", None)
        requests.append(request)
    return requests


def get_execution_events(db_path: Path, job_id: str) -> list[dict[str, Any]]:
    with closing(_connect_readonly(db_path)) as connection:
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'execution_events'"
        ).fetchone()
        if not table:
            return []
        rows = connection.execute(
            "SELECT id, job_id, sequence, event_type, payload, source, created_at "
            "FROM execution_events WHERE job_id = ? ORDER BY sequence",
            (job_id,),
        ).fetchall()
    events = []
    for row in rows:
        item = dict(row)
        try:
            item["payload"] = json.loads(item["payload"])
        except (TypeError, ValueError):
            item["payload"] = {"raw": item["payload"]}
        events.append(item)
    return events


def _format_text(conversation: dict[str, Any]) -> str:
    lines = [
        f"Conversation: {conversation['id']}",
        f"Status: {conversation['status']}",
        f"Created: {conversation['created_at']}",
        f"Updated: {conversation['updated_at']}",
        "",
    ]
    for index, message in enumerate(conversation["history"], start=1):
        if not isinstance(message, dict):
            lines.extend(
                (f"--- Message {index} ---", json.dumps(message, ensure_ascii=False), "")
            )
            continue
        role = message.get("role", "unknown")
        lines.extend((f"--- {role} ---", ""))
        content = message.get("content")
        if isinstance(content, str):
            lines.append(content)
        elif content is not None:
            lines.append(json.dumps(content, ensure_ascii=False, indent=2))
        additional_fields = {key: value for key, value in message.items() if key != "content"}
        if additional_fields:
            lines.extend(
                (
                    "",
                    "Message data:",
                    json.dumps(additional_fields, ensure_ascii=False, indent=2),
                )
            )
        lines.append("")
    return "\n".join(lines)


def _write_output(content: str, output_path: str | None) -> None:
    if output_path:
        Path(output_path).expanduser().write_text(content + "\n", encoding="utf-8")
    else:
        print(content)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id", nargs="?", help="ID of the conversation to export")
    parser.add_argument(
        "--db", help="SQLite database path (overrides AGENT_DB_PATH and config)"
    )
    parser.add_argument("--list", action="store_true", help="List stored conversation IDs")
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default=None,
        help="Export format (default: text)",
    )
    parser.add_argument(
        "--model-input",
        action="store_true",
        help=(
            "Export the recorded LiteLLM request kwargs as JSON, in send order "
            "(API keys are omitted; only requests recorded after this feature "
            "was installed are available)"
        ),
    )
    parser.add_argument(
        "--events",
        action="store_true",
        help="Export the ordered execution events for the conversation as JSON",
    )
    parser.add_argument(
        "--full",
        metavar="OUTPUT_DIR",
        help=(
            "Export the newest conversation as separate model-input and "
            "conversation JSON files in OUTPUT_DIR"
        ),
    )
    parser.add_argument("--output", help="Write the export to a file instead of stdout")
    args = parser.parse_args(argv)

    if args.full is None and args.list == bool(args.job_id):
        parser.error("provide a conversation ID, or use --list")
    if args.list and (args.output or args.format or args.model_input or args.events or args.full is not None):
        parser.error("--format, --model-input, --events, and --output require a conversation ID")
    exclusive_flags = sum(bool(x) for x in (args.format, args.model_input, args.events))
    if exclusive_flags > 1:
        parser.error("--format, --model-input, and --events are mutually exclusive")
    if args.full is not None and (args.job_id or args.output or args.format or args.model_input or args.events):
        parser.error("--full cannot be combined with a conversation ID or other export options")

    try:
        db_path = resolve_db_path(args.db)
        if args.list:
            rows = list_conversations(db_path)
            if not rows:
                print("No conversations found.")
                return 0
            print(f"{'ID':36}  {'STATUS':16}  {'CREATED':25}  PROMPT")
            for row in rows:
                prompt = row["prompt"].replace("\n", " ") if row["prompt"] else ""
                print(
                    f"{row['id']:36}  {row['status']:16}  "
                    f"{row['created_at']:25}  {prompt}"
                )
            return 0

        if args.full is not None:
            rows = list_conversations(db_path)
            if not rows:
                print("No conversations found.", file=sys.stderr)
                return 1
            job_id = rows[0]["id"]
            conversation = get_conversation(db_path, job_id)
            if conversation is None:
                print(f"Conversation not found: {job_id}", file=sys.stderr)
                return 1
            requests = get_model_requests(db_path, job_id)
            if not requests:
                print(
                    f"No model request snapshots found for conversation {job_id}.",
                    file=sys.stderr,
                )
                return 1
            output_dir = Path(args.full).expanduser()
            output_dir.mkdir(parents=True, exist_ok=True)
            model_path = output_dir / f"model-input-{job_id}.json"
            conversation_path = output_dir / f"conversation-{job_id}.json"
            model_path.write_text(
                json.dumps({"requests": requests}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            conversation_path.write_text(
                json.dumps(conversation, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            events = get_execution_events(db_path, job_id)
            if events:
                events_path = output_dir / f"events-{job_id}.json"
                events_path.write_text(
                    json.dumps({"events": events}, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                print(f"Events: {events_path}")
            print(f"Model input: {model_path}")
            print(f"Conversation: {conversation_path}")
            return 0

        if args.events:
            if get_conversation(db_path, args.job_id) is None:
                print(f"Conversation not found: {args.job_id}", file=sys.stderr)
                return 1
            events = get_execution_events(db_path, args.job_id)
            _write_output(
                json.dumps({"events": events}, ensure_ascii=False, indent=2),
                args.output,
            )
            return 0

        if args.model_input:
            if get_conversation(db_path, args.job_id) is None:
                print(f"Conversation not found: {args.job_id}", file=sys.stderr)
                return 1
            requests = get_model_requests(db_path, args.job_id)
            if not requests:
                print(
                    "No model request snapshots found. Snapshots are recorded "
                    "for requests made after this feature was installed.",
                    file=sys.stderr,
                )
                return 1
            _write_output(
                json.dumps({"requests": requests}, ensure_ascii=False, indent=2),
                args.output,
            )
            return 0

        conversation = get_conversation(db_path, args.job_id)
        if conversation is None:
            print(f"Conversation not found: {args.job_id}", file=sys.stderr)
            return 1
        if args.format == "json":
            content = json.dumps(conversation, ensure_ascii=False, indent=2)
        else:
            content = _format_text(conversation)
        _write_output(content, args.output)
        return 0
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
