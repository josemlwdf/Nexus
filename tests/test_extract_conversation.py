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
