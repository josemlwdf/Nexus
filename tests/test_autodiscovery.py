"""Regression tests for autodiscovery system (worker.py) and related routes (routes.py)."""

from __future__ import annotations

import threading
from unittest.mock import patch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _seed_autodiscovered(worker_manager, entries: list[dict]) -> None:
    """Directly seed the in-memory autodiscovered list (bypasses background threads)."""
    with worker_manager._autodiscovery_lock:
        worker_manager._autodiscovered = list(entries)


def _make_ad_entry(model_id: str = "ad-test-some-model") -> dict:
    return {
        "id": model_id,
        "provider": "openai",
        "model": "some/model",
        "base_url": "http://localhost:1234",
        "api_key": None,
        "api_key_env": "OPENAI_API_KEY",
        "autodiscovered": True,
        "source_provider_id": "test",
        "label": "openai / some/model",
    }


# ---------------------------------------------------------------------------
# Worker unit tests (use app_client fixture to get a real manager cheaply)
# ---------------------------------------------------------------------------

def test_start_autodiscovery_is_idempotent(app_client) -> None:
    """Calling start_autodiscovery twice doesn't reset or duplicate the flag."""
    app, _client = app_client
    wm = app.extensions["agent_backend"]["worker_manager"]
    # Reset flag so we can test from a known state
    with wm._autodiscovery_start_lock:
        wm._autodiscovery_started = False

    wm.start_autodiscovery()
    assert wm._autodiscovery_started is True

    wm.start_autodiscovery()
    assert wm._autodiscovery_started is True


def test_start_autodiscovery_skips_entries_without_base_url(app_client) -> None:
    """Entries lacking base_url must not spawn discovery threads."""
    app, _client = app_client
    wm = app.extensions["agent_backend"]["worker_manager"]
    with wm._autodiscovery_start_lock:
        wm._autodiscovery_started = False

    spawned: list[str] = []
    original_thread_init = threading.Thread.__init__

    def _patched_init(self, *args, **kwargs):
        original_thread_init(self, *args, **kwargs)
        if "autodiscovery" in (kwargs.get("name") or ""):
            spawned.append(kwargs.get("name"))

    with patch.object(threading.Thread, "__init__", _patched_init):
        wm.start_autodiscovery()

    assert spawned == [], f"Expected no autodiscovery threads; got {spawned}"


def test_get_autodiscovered_model_returns_none_for_unknown(app_client) -> None:
    app, _client = app_client
    wm = app.extensions["agent_backend"]["worker_manager"]
    _seed_autodiscovered(wm, [])
    assert wm.get_autodiscovered_model("definitely-not-a-model") is None


def test_get_autodiscovered_model_returns_entry(app_client) -> None:
    app, _client = app_client
    wm = app.extensions["agent_backend"]["worker_manager"]
    entry = _make_ad_entry("ad-prov-cool-model")
    _seed_autodiscovered(wm, [entry])
    result = wm.get_autodiscovered_model("ad-prov-cool-model")
    assert result is not None
    assert result["id"] == "ad-prov-cool-model"


def test_is_autodiscovered_true_for_seeded(app_client) -> None:
    app, _client = app_client
    wm = app.extensions["agent_backend"]["worker_manager"]
    entry = _make_ad_entry("ad-prov-special")
    _seed_autodiscovered(wm, [entry])
    assert wm.is_autodiscovered("ad-prov-special") is True


def test_is_autodiscovered_false_for_configured(app_client) -> None:
    app, _client = app_client
    wm = app.extensions["agent_backend"]["worker_manager"]
    _seed_autodiscovered(wm, [])
    # "test-model" is in llm_providers (configured), not in _autodiscovered
    assert wm.is_autodiscovered("test-model") is False


def test_register_autodiscovered_model_returns_false_for_unknown(app_client) -> None:
    app, _client = app_client
    wm = app.extensions["agent_backend"]["worker_manager"]
    _seed_autodiscovered(wm, [])
    assert wm.register_autodiscovered_model("unknown-id") is False


def test_register_autodiscovered_model_removes_from_list_and_adds_to_providers(app_client) -> None:
    app, _client = app_client
    wm = app.extensions["agent_backend"]["worker_manager"]
    entry = _make_ad_entry("ad-prov-to-register")
    _seed_autodiscovered(wm, [entry])
    # config_path is set so register_model_to_config would be called; patch it out
    with patch("agent_backend.app.worker.register_model_to_config", return_value=True):
        result = wm.register_autodiscovered_model("ad-prov-to-register")
    assert result is True
    # Must be removed from _autodiscovered
    assert wm.get_autodiscovered_model("ad-prov-to-register") is None
    # Must be added to llm_providers
    with wm._model_lock:
        ids = [e["id"] for e in wm.llm_providers]
    assert "ad-prov-to-register" in ids


def test_list_models_includes_autodiscovered(app_client) -> None:
    app, client = app_client
    wm = app.extensions["agent_backend"]["worker_manager"]
    entry = _make_ad_entry("ad-prov-listable")
    _seed_autodiscovered(wm, [entry])
    models, _selected = wm.get_configured_models()
    ad_models = [m for m in models if m.get("autodiscovered")]
    assert any(m["id"] == "ad-prov-listable" for m in ad_models), f"ad model not in list: {models}"
    for m in ad_models:
        assert m["available"] is False
        assert m["autodiscovered"] is True


# ---------------------------------------------------------------------------
# Route tests — POST /llm/model (set_model)
# ---------------------------------------------------------------------------

def test_set_model_with_autodiscovered_id_returns_200(app_client) -> None:
    app, client = app_client
    wm = app.extensions["agent_backend"]["worker_manager"]
    entry = _make_ad_entry("ad-prov-setme")
    _seed_autodiscovered(wm, [entry])
    resp = client.post("/llm/model", json={"id": "ad-prov-setme"})
    assert resp.status_code == 200, resp.get_json()


def test_set_model_with_unknown_id_returns_400(app_client) -> None:
    app, client = app_client
    wm = app.extensions["agent_backend"]["worker_manager"]
    _seed_autodiscovered(wm, [])
    resp = client.post("/llm/model", json={"id": "definitely-unknown-xyz"})
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Route tests — POST /llm/simple
# ---------------------------------------------------------------------------

def test_simple_non_json_body_returns_400(app_client) -> None:
    _app, client = app_client
    resp = client.post("/llm/simple", data="not json", content_type="text/plain")
    assert resp.status_code == 400


def test_simple_missing_system_prompt_returns_400(app_client) -> None:
    _app, client = app_client
    resp = client.post("/llm/simple", json={"context": "some context"})
    assert resp.status_code == 400


def test_simple_system_prompt_too_long_returns_400(app_client) -> None:
    _app, client = app_client
    resp = client.post("/llm/simple", json={"system_prompt": "x" * 151, "context": "ctx"})
    assert resp.status_code == 400


def test_simple_missing_context_returns_400(app_client) -> None:
    _app, client = app_client
    resp = client.post("/llm/simple", json={"system_prompt": "valid prompt"})
    assert resp.status_code == 400


def test_simple_empty_context_returns_400(app_client) -> None:
    _app, client = app_client
    resp = client.post("/llm/simple", json={"system_prompt": "valid prompt", "context": "   "})
    assert resp.status_code == 400


def test_simple_success_returns_200_with_response(app_client) -> None:
    _app, client = app_client
    with patch("agent_backend.app.agent.goals.simple_llm_request", return_value="stubbed response"):
        resp = client.post("/llm/simple", json={"system_prompt": "short prompt", "context": "some context"})
    assert resp.status_code == 200
    assert resp.get_json()["response"] == "stubbed response"


def test_simple_exception_returns_502(app_client) -> None:
    _app, client = app_client
    with patch("agent_backend.app.agent.goals.simple_llm_request", side_effect=RuntimeError("fail")):
        resp = client.post("/llm/simple", json={"system_prompt": "short prompt", "context": "some context"})
    assert resp.status_code == 502
