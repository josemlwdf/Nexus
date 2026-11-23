"""Tests for the standalone conversation exporter."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "extract_conversation.py"


def _create_database(db_path: Path) -> dict:
    conversation = {
        "id": "job-1",
        "status": "completed",
        "prompt": "say hello",
        "history": [
            {"role": "user", "content": "say hello"},
            {"role": "assistant", "content": "hello"},
        ],
        "output": "hello",
        "error": None,
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:01+00:00",
    }
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY, status TEXT NOT NULL, prompt TEXT NOT NULL,
                history TEXT, output TEXT, error TEXT, created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE model_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                model TEXT NOT NULL,
                request TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                conversation["id"],
                conversation["status"],
                conversation["prompt"],
                json.dumps(conversation["history"]),
                conversation["output"],
                conversation["error"],
                conversation["created_at"],
                conversation["updated_at"],
            ),
        )
    return conversation


def test_standalone_exporter_outputs_json_without_modifying_database(tmp_path) -> None:
    db_path = tmp_path / "jobs.db"
    expected = _create_database(db_path)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--db",
            str(db_path),
            expected["id"],
            "--format",
            "json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == expected


def test_standalone_exporter_lists_conversations(tmp_path) -> None:
    db_path = tmp_path / "jobs.db"
    _create_database(db_path)

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--db", str(db_path), "--list"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "job-1" in result.stdout
    assert "say hello" in result.stdout


def test_standalone_exporter_writes_text_to_file(tmp_path) -> None:
    db_path = tmp_path / "jobs.db"
    output_path = tmp_path / "conversation.txt"
    _create_database(db_path)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--db",
            str(db_path),
            "job-1",
            "--output",
            str(output_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    output = output_path.read_text(encoding="utf-8")
    assert "Conversation: job-1" in output
    assert "say hello" in output
    assert "hello" in output


def test_standalone_exporter_outputs_recorded_model_requests(tmp_path) -> None:
    db_path = tmp_path / "jobs.db"
    expected = _create_database(db_path)
    request = {
        "model": "openai/example-model",
        "messages": [
            {"role": "user", "content": "say hello"},
            {"role": "system", "content": "Scratchpad"},
        ],
        "tools": [{"type": "function", "function": {"name": "example"}}],
    }
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "INSERT INTO model_requests(job_id, model, request, created_at) "
            "VALUES (?, ?, ?, ?)",
            (expected["id"], "openai/example-model", json.dumps(request), "now"),
        )

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--db",
            str(db_path),
            expected["id"],
            "--model-input",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"requests": [request]}


def test_standalone_exporter_outputs_ordered_and_complete_execution_events(tmp_path) -> None:
    db_path = tmp_path / "jobs.db"
    expected = _create_database(db_path)
    events = [
        {"job_id": expected["id"], "sequence": 0, "event_type": "user_message", "payload": json.dumps({"content": "hi"}), "source": "runtime", "created_at": "2026-01-01T00:00:00Z"},
        {"job_id": expected["id"], "sequence": 1, "event_type": "tool_call", "payload": json.dumps({"tool": "echo"}), "source": "runtime", "created_at": "2026-01-01T00:00:01Z"},
        {"job_id": expected["id"], "sequence": 2, "event_type": "tool_result", "payload": json.dumps({"output": "ok"}), "source": "runtime", "created_at": "2026-01-01T00:00:02Z"},
    ]
    with sqlite3.connect(db_path) as connection:
        connection.execute("""
            CREATE TABLE execution_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL, sequence INTEGER NOT NULL,
                event_type TEXT NOT NULL, payload TEXT NOT NULL,
                source TEXT NOT NULL, created_at TEXT NOT NULL
            )
        """)
        for e in events:
            connection.execute(
                "INSERT INTO execution_events(job_id, sequence, event_type, payload, source, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (e["job_id"], e["sequence"], e["event_type"], e["payload"], e["source"], e["created_at"]),
            )

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--db",
            str(db_path),
            expected["id"],
            "--events",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert "events" in data
    exported = data["events"]
    assert len(exported) == 3
    assert [e["sequence"] for e in exported] == [0, 1, 2]
    assert [e["event_type"] for e in exported] == ["user_message", "tool_call", "tool_result"]
    assert exported[0]["payload"] == {"content": "hi"}
    assert exported[1]["payload"] == {"tool": "echo"}
    assert exported[2]["payload"] == {"output": "ok"}

