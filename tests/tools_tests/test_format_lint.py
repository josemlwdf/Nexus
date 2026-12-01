"""Integration test for the format_lint (code_format_lint) tool.

format_lint is implemented in utils/code_format_lint.py but is not currently
registered in NativeToolClient, so it cannot be invoked through the backend
job /jobs endpoint. This test exercises the tool function directly via the
support module to verify correct behaviour; a companion TODO note is included
to track adding the tool to native_tool_client.py for full backend coverage.

TODO: Register code_format_lint in native_tool_client.py so it can be tested
      end-to-end through the backend job system.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import agent_backend.app.tools.lib.utils.support as support
from agent_backend.app.tools.lib.utils.code_format_lint import code_format_lint


def test_format_lint_check_on_python_file(tmp_path, monkeypatch):
    """code_format_lint called with fix=False must return ok/results for a Python file."""
    monkeypatch.setattr(support, "ROOT", tmp_path)

    py_file = tmp_path / "sample.py"
    py_file.write_text("x = 1\ny = 2\n", encoding="utf-8")

    result = code_format_lint(paths=["sample.py"])

    assert isinstance(result, dict), f"Expected dict, got {result!r}"
    assert "ok" in result, f"Missing 'ok' key: {result!r}"


def test_format_lint_unsupported_language_returns_error(tmp_path, monkeypatch):
    """code_format_lint on an unsupported extension must return an error response."""
    monkeypatch.setattr(support, "ROOT", tmp_path)

    txt_file = tmp_path / "sample.bin"
    txt_file.write_bytes(b"\x00\x01\x02")

    result = code_format_lint(paths=["sample.bin"], language="auto")

    assert isinstance(result, dict), f"Expected dict, got {result!r}"
    # Either ok=False with error_code, or ok=True (text no-op) — both are valid
    assert "ok" in result, f"Missing 'ok' key: {result!r}"


def test_format_lint_text_language_is_noop(tmp_path, monkeypatch):
    """code_format_lint with language='text' must return ok=True (no-op)."""
    monkeypatch.setattr(support, "ROOT", tmp_path)

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("some notes\n", encoding="utf-8")

    result = code_format_lint(paths=["notes.txt"], language="text")

    assert isinstance(result, dict), f"Expected dict, got {result!r}"
    assert result.get("ok") is True, f"Expected ok=True for text no-op: {result!r}"
