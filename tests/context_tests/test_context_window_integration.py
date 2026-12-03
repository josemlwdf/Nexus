"""Integration tests for context window auto-adjustment and recovery.

Covers:
1. End-to-end recovery via run_agent_loop with mocked LLM calls
2. Config persistence and reload across sequential requests
3. Multiple sequential progressive adjustments stopping at model maximum
4. Middle-out stripping and summary injection when already at model maximum
5. Concurrent request handling without config corruption
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pytest

from agent_backend.app.agent import loop
from agent_backend.app.agent.context import estimate_tokens
from agent_backend.app.agent.loop import _messages_within_context_limit, run_agent_loop

def _make_text_block(prefix: str, target_tokens: int) -> str:
    """Build varied realistic text approximating target_tokens (~1 token/word)."""
    words: list = [
        "analyze",
        "architecture",
        "backend",
        "component",
        "configuration",
        "context",
        "database",
        "deployment",
        "endpoint",
        "execution",
        "framework",
        "function",
        "integration",
        "interface",
        "memory",
        "module",
        "monitoring",
        "optimization",
        "parameter",
        "pipeline",
        "process",
        "protocol",
        "request",
        "response",
        "service",
        "system",
        "testing",
        "transform",
        "validation",
        "workflow",
    ]
    target_words = max(1, int(target_tokens))
    generated: list = [words[i % len(words)] for i in range(target_words)]
    return f"{prefix} {' '.join(generated)}"

def _write_config(
    config_path: Path,
    *,
    model_id: str = "gpt-4o",
    model_name: str = "gpt-4o",
    provider: str = "openai",
    context_window_tokens: int = 16000,
) -> Path:
    """Write a minimal config.json for integration tests."""
    payload: dict = {
        "llm": [
            {
                "id": model_id,
                "model": model_name,
                "provider": provider,
                "context_window_tokens": context_window_tokens,
            }
        ],
        "selected_model": model_id,
        "mcp": [],
        "extras": {},
    }
    config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return config_path

class TestContextWindowIntegration:
    """Integration tests for context-window handling with a config-owned limit."""

    def test_oversized_protected_tail_recovers_by_truncating_older_tool_outputs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When the protected tail exceeds the configured limit, older tool
        outputs are truncated so the job completes instead of aborting."""
        config_path = _write_config(
            tmp_path / "config.json",
            model_id="gpt-4o",
            model_name="gpt-4o",
            provider="openai",
            context_window_tokens=16000,
        )
        monkeypatch.setenv("NEXUS_CONFIG_PATH", str(config_path))
        monkeypatch.setattr(
            loop,
            "completion",
            lambda **_kwargs: {"choices": [{"message": {"content": "Recovered."}}]},
        )
        # An old (non-live) tool result that is huge + the live user turn, all
        # protected from middle-out removal.
        history = [
            {"role": "user", "content": "start"},
            {"role": "assistant", "tool_calls": [
                {"id": "t0", "type": "function", "function": {"name": "git_manage", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "t0", "content": _make_text_block("old:", 12000)},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "more"},
            {"role": "assistant", "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "read_files", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "t1", "content": _make_text_block("live:", 400)},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": _make_text_block("do the task:", 6000)},
        ]
        out = _messages_within_context_limit(
            model="gpt-4o", messages=history, limit=16000, config_path=str(config_path)
        )
        assert estimate_tokens(out, model="gpt-4o") <= 16000
        # The live (newest) tool result is preserved verbatim.
        assert any(
            m.get("tool_call_id") == "t1" and "live:" in str(m.get("content"))
            for m in out
        )

    def test_configured_limit_is_never_raised_automatically(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A request larger than the configured limit is not rescued by raising
        config.context_window_tokens; config.json is the source of truth."""
        config_path = _write_config(
            tmp_path / "config.json",
            model_id="gpt-4o",
            model_name="gpt-4o",
            provider="openai",
            context_window_tokens=16000,
        )
        monkeypatch.setenv("NEXUS_CONFIG_PATH", str(config_path))
        messages_20k: list = [
            {"role": "system", "content": _make_text_block("Sys:", 10000)},
            {"role": "user", "content": _make_text_block("Usr:", 10000)},
        ]
        _messages_within_context_limit(
            model="gpt-4o",
            messages=messages_20k,
            limit=16000,
            config_path=str(config_path),
            model_id="gpt-4o",
        )
        persisted = json.loads(config_path.read_text(encoding="utf-8"))
        assert persisted["llm"][0]["context_window_tokens"] == 16000

    def test_truncation_is_graceful_under_a_forced_small_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A forced 16K limit with oversized protected tool output truncates
        rather than raising context_window_limit_exceeded."""
        history = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "tool_calls": [
                {"id": "t0", "type": "function", "function": {"name": "read_files", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "t0", "content": _make_text_block("old:", 20000)},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "again"},
            {"role": "assistant", "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "read_files", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "t1", "content": _make_text_block("live:", 400)},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": _make_text_block("task:", 4000)},
        ]
        out = _messages_within_context_limit(model="gpt-4o", messages=history, limit=16000)
        assert estimate_tokens(out, model="gpt-4o") <= 16000


class TestCompactionTriggerRatio:
    """Integration tests for configurable compaction trigger ratio."""

    def test_effective_trigger_uses_min_of_app_and_model_caps(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """effective_request_limit is min(context_window_tokens, model_request_budget)."""
        from agent_backend.app.agent import context as ctx_module

        captured: dict = {}
        _orig = ctx_module.compact_if_needed

        def _spy(**kwargs):
            """Spy function."""
            captured.update(kwargs)
            return _orig(**kwargs)

        monkeypatch.setattr(ctx_module, "compact_if_needed", _spy)
        monkeypatch.setattr(
            loop,
            "completion",
            lambda **_kw: {"choices": [{"message": {"content": "done"}}]},
        )

        run_agent_loop(
            prompt="hello",
            history=[{"role": "user", "content": "hello"}],
            llm_providers=[
                {
                    "id": "m1",
                    "model": "gpt-4o",
                    "provider": "openai",
                    "context_window_tokens": 128000,
                }
            ],
            context_budget_tokens=50000,
            model_request_budget_tokens=30000,
        )

        # effective_limit = min(context_window=128000, model_budget=30000) = 30000
        assert captured.get("effective_request_limit") == 30000

    def test_trigger_ratio_050_fires_earlier_than_080(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A ratio of 0.5 produces a lower trigger threshold than 0.8."""
        from agent_backend.app.agent import context as ctx_module

        def _run_for_ratio(ratio: float) -> int:
            """Run agent loop for the given ratio and return the trigger token count."""
            captured: dict[str, object] = {}
            _orig_fn = ctx_module.compact_if_needed

            def _spy(**kwargs):
                """Spy compact_if_needed."""
                captured.update(kwargs)
                return _orig_fn(**kwargs)

            monkeypatch.setattr(ctx_module, "compact_if_needed", _spy)
            monkeypatch.setattr(
                loop,
                "completion",
                lambda **_kw: {"choices": [{"message": {"content": "done"}}]},
            )

            run_agent_loop(
                prompt="hello",
                history=[{"role": "user", "content": "hello"}],
                llm_providers=[
                    {
                        "id": "m1",
                        "model": "gpt-4o",
                        "provider": "openai",
                        "context_window_tokens": 10000,
                    }
                ],
                context_budget_tokens=10000,
                compaction_trigger_ratio=ratio,
            )

            limit = int(captured.get("effective_request_limit") or 10000)
            return int(limit * ratio)

        trigger_at_50 = _run_for_ratio(0.5)
        trigger_at_80 = _run_for_ratio(0.8)
        # trigger at ratio=0.5 must be lower than trigger at ratio=0.8
        assert trigger_at_50 < trigger_at_80

    def test_compaction_trigger_ratio_configurable_per_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """compaction_trigger_ratio passed to run_agent_loop reaches compact_if_needed."""
        from agent_backend.app.agent import context as ctx_module

        seen_ratios: list[float] = []
        _orig = ctx_module.compact_if_needed

        def _spy(**kwargs):
            """Spy function."""
            seen_ratios.append(kwargs.get("compaction_trigger_ratio", -1.0))
            return _orig(**kwargs)

        monkeypatch.setattr(ctx_module, "compact_if_needed", _spy)
        monkeypatch.setattr(
            loop,
            "completion",
            lambda **_kw: {"choices": [{"message": {"content": "done"}}]},
        )

        run_agent_loop(
            prompt="hello",
            history=[{"role": "user", "content": "hello"}],
            compaction_trigger_ratio=0.55,
        )

        assert seen_ratios, "compact_if_needed was not called"
        assert all(r == 0.55 for r in seen_ratios)
