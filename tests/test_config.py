"""Tests for runtime configuration loading."""

import json

import pytest

from agent_backend.app.config import load_runtime_config


def test_load_runtime_config_from_file(tmp_path) -> None:
    """It should load app, llm and mcp values from config.json."""
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "app": {"db_path": "data/app.db", "worker_threads": 4},
                "llm": [{
                    "id": "stable-id",
                    "provider": "openai",
                    "model": "gpt-4o",
                    "api_key_env": "OPENAI_API_KEY",
                    "api_key": "secret-key",
                    "base_url": "https://api.openai.com/v1",
                }],
                "selected_model": "stable-id",
                "mcp": [{
                    "name": "filesystem",
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-filesystem"],
                    "tools": ["read_file", "list_dir"],
                }],
                "extras": {"feature_flags": {"example": True}},
            }
        ),
        encoding="utf-8",
    )

    runtime = load_runtime_config(str(config_path))

    assert runtime.db_path.endswith("data/app.db")
    assert runtime.worker_count == 4
    assert runtime.context_budget_tokens == 20000
    assert runtime.llm_model == "gpt-4o"
    assert runtime.selected_model == "stable-id"
    assert runtime.llm_api_key == "secret-key"
    assert runtime.mcp_servers == {
        "filesystem": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem"],
            "tools": ["read_file", "list_dir"],
        }
    }
    assert runtime.extras == {"feature_flags": {"example": True}}


def test_load_runtime_config_with_utf8_bom(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_bytes(
        b"\xef\xbb\xbf"
        + json.dumps(
            {
                "app": {"db_path": "data/app.db"},
                "llm": [{"provider": "openai", "model": "gpt-x"}],
            }
        ).encode("utf-8")
    )

    runtime = load_runtime_config(str(config_path))

    assert runtime.db_path.endswith("data/app.db")


def test_load_runtime_config_invalid_shape_raises(tmp_path) -> None:
    """It should validate top-level config sections."""
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"app": []}), encoding="utf-8")

    with pytest.raises(ValueError, match="config.app must be an object"):
        load_runtime_config(str(config_path))


@pytest.mark.parametrize("value", [0, -1, 1.5, True, None, "100"])
def test_context_window_tokens_must_be_positive_integer(tmp_path, value) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"llm": [{"provider": "openai", "model": "gpt-x", "context_window_tokens": value}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"context_window_tokens must be a positive integer"):
        load_runtime_config(str(config_path))


def test_context_window_tokens_is_optional(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"llm": [{"provider": "openai", "model": "gpt-x"}]}),
        encoding="utf-8",
    )
    runtime = load_runtime_config(str(config_path))
    assert "context_window_tokens" not in runtime.llm_providers[0]


def test_config_generates_and_persists_ids_and_selected_model(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"llm": [
        {"provider": "openai", "model": "one"},
        {"id": "kept", "provider": "anthropic", "model": "two"},
    ]}), encoding="utf-8")
    runtime = load_runtime_config(str(config_path))
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved["llm"][0]["id"] == runtime.llm_providers[0]["id"]
    assert saved["llm"][0]["id"]
    assert saved["llm"][1]["id"] == "kept"
    assert runtime.selected_model == saved["llm"][0]["id"]
    assert saved["selected_model"] == runtime.selected_model


def test_duplicate_model_ids_are_rejected(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"llm": [
        {"id": "same", "provider": "openai", "model": "one"},
        {"id": "same", "provider": "openai", "model": "two"},
    ], "selected_model": "same"}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate id"):
        load_runtime_config(str(config_path))


@pytest.mark.parametrize("name", ["Alpha9", "alpha_beta", "alpha-beta", "A_9-x"])
def test_mcp_server_names_allow_ascii_letters_digits_underscore_hyphen(tmp_path, name):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"llm": [{"provider": "openai", "model": "x"}],
        "mcp": [{"name": name, "command": "server"}]}), encoding="utf-8")
    assert list(load_runtime_config(str(config_path)).mcp_servers) == [name]


@pytest.mark.parametrize("name", ["bad*name", "bad.name", "with space", " padded ", "ümlaut", "slash/name"])
def test_mcp_server_names_reject_unsupported_characters(tmp_path, name):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"llm": [{"provider": "openai", "model": "x"}],
        "mcp": [{"name": name, "command": "server"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="only ASCII letters"):
        load_runtime_config(str(config_path))


def test_invalid_selected_model_is_replaced_and_persisted(tmp_path) -> None:
    """A stale selected ID should be normalized to a configured model on load."""
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "llm": [
            {"id": "first", "provider": "openai", "model": "gpt-first"},
            {"id": "second", "provider": "openai", "model": "gpt-second"},
        ],
        "selected_model": "stale-generated-id",
    }), encoding="utf-8")

    runtime = load_runtime_config(str(config_path))
    saved = json.loads(config_path.read_text(encoding="utf-8"))

    assert runtime.selected_model == "first"
    assert runtime.llm_model == "gpt-first"
    assert saved["selected_model"] == "first"


def test_missing_selected_model_defaults_to_first_configured_entry(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"llm": [
        {"provider": "openai", "model": "one"},
        {"provider": "anthropic", "model": "two"},
    ]}), encoding="utf-8")
    runtime = load_runtime_config(str(config_path))
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    assert runtime.selected_model == saved["llm"][0]["id"]
    assert saved["selected_model"] == runtime.selected_model
    assert all(entry.get("id") for entry in saved["llm"])
