"""Regression tests for register_model_to_config in agent_backend.app.llm."""

from __future__ import annotations

import json
import threading

import pytest

from agent_backend.app.llm import register_model_to_config


def _write_config(path, llm_entries=None):
    config = {"llm": llm_entries or [], "selected_model": "test"}
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def _read_llm(path):
    return json.loads(path.read_text(encoding="utf-8"))["llm"]


def test_returns_false_when_config_path_missing(tmp_path):
    result = register_model_to_config(
        config_path=str(tmp_path / "nonexistent.json"),
        entry={"id": "my-model", "provider": "openai", "model": "gpt-4"},
    )
    assert result is False


def test_returns_false_when_entry_id_missing(tmp_path):
    config_path = _write_config(tmp_path / "config.json")
    result = register_model_to_config(config_path=config_path, entry={"provider": "openai"})
    assert result is False


def test_returns_false_when_entry_id_empty(tmp_path):
    config_path = _write_config(tmp_path / "config.json")
    result = register_model_to_config(config_path=config_path, entry={"id": "", "provider": "openai"})
    assert result is False


def test_returns_false_when_duplicate_id(tmp_path):
    existing = {"id": "already-there", "provider": "openai", "model": "gpt-4"}
    config_file = tmp_path / "config.json"
    config_path = _write_config(config_file, llm_entries=[existing])
    result = register_model_to_config(
        config_path=config_path,
        entry={"id": "already-there", "provider": "openai", "model": "gpt-4"},
    )
    assert result is False
    assert len(_read_llm(config_file)) == 1


def test_internal_keys_stripped(tmp_path):
    config_file = tmp_path / "config.json"
    config_path = _write_config(config_file)
    entry = {
        "id": "new-model",
        "provider": "openai",
        "model": "gpt-4",
        "autodiscovered": True,
        "source_provider_id": "src",
        "label": "My Label",
        "available": False,
    }
    result = register_model_to_config(config_path=config_path, entry=entry)
    assert result is True
    written = _read_llm(config_file)[0]
    for key in ("autodiscovered", "source_provider_id", "label", "available"):
        assert key not in written, f"Internal key '{key}' should have been stripped"


def test_returns_true_and_entry_persisted(tmp_path):
    config_file = tmp_path / "config.json"
    config_path = _write_config(config_file)
    entry = {"id": "new-model", "provider": "openai", "model": "gpt-4"}
    result = register_model_to_config(config_path=config_path, entry=entry)
    assert result is True
    written = _read_llm(config_file)
    assert len(written) == 1
    assert written[0]["id"] == "new-model"
    assert written[0]["model"] == "gpt-4"


def test_malformed_config_non_dict_root(tmp_path):
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    result = register_model_to_config(
        config_path=str(config_file),
        entry={"id": "x", "provider": "openai", "model": "gpt-4"},
    )
    assert result is False


def test_malformed_config_non_list_llm(tmp_path):
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps({"llm": "not-a-list"}), encoding="utf-8")
    result = register_model_to_config(
        config_path=str(config_file),
        entry={"id": "x", "provider": "openai", "model": "gpt-4"},
    )
    assert result is False


def test_concurrent_calls_produce_one_entry(tmp_path):
    config_file = tmp_path / "config.json"
    config_path = _write_config(config_file)
    entry = {"id": "race-model", "provider": "openai", "model": "gpt-4"}

    results = []
    barrier = threading.Barrier(2)

    def _call():
        barrier.wait()
        results.append(register_model_to_config(config_path=config_path, entry=entry))

    t1 = threading.Thread(target=_call)
    t2 = threading.Thread(target=_call)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    written = _read_llm(config_file)
    assert len(written) == 1, f"Expected 1 entry, got {len(written)}: {written}"
    assert results.count(True) == 1
    assert results.count(False) == 1
