"""Live integration test: get a real response from the configured Gemini model.

Reads the Gemini provider entry from ``config.json`` and verifies that:
1. A direct HTTP call to the OpenAI-compatible endpoint returns a non-empty reply.
2. The Nexus ``run_agent_loop`` can complete a simple prompt using that provider.

Run with::

    NEXUS_RUN_GEMINI_INTEGRATION=1 .venv/bin/pytest -v tests/test_gemini_model_integration.py

The env-var guard keeps this out of the regular CI suite (live network required).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx
import pytest

# ---------------------------------------------------------------------------
# Guard: only run when explicitly opted-in
# ---------------------------------------------------------------------------
pytestmark = pytest.mark.skipif(
    os.getenv("NEXUS_RUN_GEMINI_INTEGRATION") != "1",
    reason="set NEXUS_RUN_GEMINI_INTEGRATION=1 to run live Gemini requests",
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = Path(os.getenv("NEXUS_CONFIG_PATH", str(_ROOT / "config.json")))


def _load_gemini_entry() -> dict:
    """Return the first llm entry whose model name contains 'gemini'."""
    if not _CONFIG_PATH.exists():
        pytest.skip(f"config file not present: {_CONFIG_PATH}")
    config = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    providers = config.get("llm", [])
    for entry in providers:
        if "gemini" in entry.get("model", "").lower():
            return entry
    pytest.skip("No Gemini provider entry found in config.json llm list")


def _resolve_key(entry: dict) -> str:
    key = entry.get("api_key") or os.getenv(entry.get("api_key_env", "")) or ""
    if not key:
        pytest.skip(
            f"No API key available for Gemini provider "
            f"(api_key_env={entry.get('api_key_env')!r})"
        )
    return key


def _openai_chat(
    *,
    base_url: str,
    model: str,
    api_key: str,
    prompt: str,
    timeout: float = 30.0,
    retries: int = 3,
    retry_delay: float = 2.0,
) -> dict:
    """POST to the OpenAI-compatible /chat/completions endpoint (HTTP/1.1).

    Retries on 503 (temporary model overload) up to *retries* times.
    Forces HTTP/1.1 to avoid H2 connection stalls observed on this endpoint.
    """
    endpoint_base = base_url.rstrip("/")
    if not endpoint_base.endswith("/openai"):
        endpoint_base += "/openai"
    url = endpoint_base + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with httpx.Client(http2=False, timeout=timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
            if resp.status_code == 503:
                if attempt < retries - 1:
                    time.sleep(retry_delay)
                    continue
                pytest.skip(
                    f"Gemini model '{model}' returned 503 after {retries} attempts "
                    "(high demand — try again later)"
                )
            if resp.status_code == 429:
                pytest.skip(
                    f"Gemini model '{model}' quota/rate limit reached: "
                    f"{resp.text[:500]}"
                )
            resp.raise_for_status()
            return resp.json()
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(retry_delay)
    if last_exc:
        raise last_exc
    raise RuntimeError("Unreachable")


# ---------------------------------------------------------------------------
# Test 1: direct HTTP – connectivity + response content
# ---------------------------------------------------------------------------

def test_gemini_direct_http_response() -> None:
    """The configured Gemini model must return a non-empty reply over HTTP."""
    entry = _load_gemini_entry()
    api_key = _resolve_key(entry)
    base_url: str = entry.get("base_url", "https://generativelanguage.googleapis.com/v1beta")
    # The model field may be prefixed (e.g. "gemini/gemini-3.8-flash"); the
    # OpenAI-compat endpoint only wants the bare model name after the last '/'.
    raw_model: str = entry["model"]
    model = raw_model.split("/")[-1]

    result = _openai_chat(
        base_url=base_url,
        model=model,
        api_key=api_key,
        prompt="Respond with exactly the word PONG and nothing else.",
    )

    choices = result.get("choices", [])
    assert choices, f"Response had no choices: {result}"
    content: str = choices[0].get("message", {}).get("content", "")
    assert content.strip(), (
        f"Gemini returned an empty response body.\n"
        f"Full response: {json.dumps(result, indent=2)}"
    )
    assert "PONG" in content.upper(), (
        f"Expected 'PONG' in response but got: {content!r}"
    )


# ---------------------------------------------------------------------------
# Test 2: via Nexus agent loop
# ---------------------------------------------------------------------------

def test_gemini_via_nexus_agent_loop() -> None:
    """run_agent_loop must complete a simple prompt using the Gemini provider."""
    from agent_backend.app.agent.loop import run_agent_loop

    entry = _load_gemini_entry()
    api_key = _resolve_key(entry)

    result = run_agent_loop(
        prompt="Say exactly: NEXUS_GEMINI_OK",
        history=[],
        model=entry["model"],
        provider=entry["provider"],
        llm_providers=[{**entry, "api_key": api_key}],
        mcp_tools=[],
        mcp_tool_schemas=[],
        tool_executor=None,
    )

    error = str(result.get("error") or "")
    if any(marker in error.casefold() for marker in ("429", "quota exceeded", "rate limit")):
        pytest.skip(f"Gemini quota/rate limit reached: {error[:500]}")

    assert result.get("status") == "completed", (
        f"Agent loop did not complete.\n"
        f"status={result.get('status')!r}  error={result.get('error')!r}\n"
        f"output={result.get('output')!r}"
    )
    output: str = result.get("output", "")
    assert "NEXUS_GEMINI_OK" in output, (
        f"Expected 'NEXUS_GEMINI_OK' in agent output but got: {output!r}"
    )


# ---------------------------------------------------------------------------
# Test 3: via Nexus backend (/jobs endpoint)
# ---------------------------------------------------------------------------

def test_gemini_via_nexus_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /jobs must succeed end-to-end with the configured Gemini provider."""
    from agent_backend.app import create_app

    entry = _load_gemini_entry()
    api_key = _resolve_key(entry)

    backend_config = {
        "app": {"db_path": str(tmp_path / "gemini-test.db"), "worker_threads": 1},
        "llm": [{**entry, "api_key": api_key}],
        "selected_model": entry["id"],
        "mcp": [],
        "extras": {},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(backend_config), encoding="utf-8")

    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir()
    prompt_dir.joinpath("prompts.md").write_text(
        (_ROOT / "prompts" / "prompts.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    monkeypatch.setenv("NEXUS_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("AGENT_DB_PATH", str(tmp_path / "gemini-test.db"))

    app = create_app()
    worker_manager = app.extensions["agent_backend"]["worker_manager"]

    try:
        with app.test_client() as client:
            post = client.post(
                "/jobs",
                json={"prompt": "Say exactly: NEXUS_BACKEND_GEMINI_OK"},
            )
            assert post.status_code == 202, (
                f"Expected 202 from /jobs, got {post.status_code}: {post.get_data(as_text=True)}"
            )
            job_id = post.get_json()["job_id"]

            deadline = time.monotonic() + 240
            job: dict = {}
            while time.monotonic() < deadline:
                resp = client.get(f"/jobs/{job_id}")
                job = resp.get_json() or {}
                if job.get("status") in {"completed", "failed", "awaiting_input"}:
                    break
                time.sleep(0.3)

            if job.get("status") != "completed":
                error = str(job.get("error") or "")
                if any(marker in error.casefold() for marker in ("429", "quota exceeded", "rate limit")):
                    pytest.skip(f"Gemini quota/rate limit reached: {error[:500]}")
                pytest.fail(
                    f"Job did not complete in time.\n"
                    f"status={job.get('status')!r}  error={error!r}\n"
                    f"output={job.get('output')!r}"
                )
            assert "NEXUS_BACKEND_GEMINI_OK" in str(job.get("output", "")), (
                f"Expected marker in job output: {job.get('output')!r}"
            )
    finally:
        worker_manager.stop()
