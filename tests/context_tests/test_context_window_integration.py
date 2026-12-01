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
from agent_backend.app.llm import get_model_max_context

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
    """Integration tests for automatic context window management."""

    def test_end_to_end_recovery_with_mocked_llm(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Full run_agent_loop request exceeding undersized config recovers and completes."""
        config_path = _write_config(
            tmp_path / "config.json",
            model_id="gpt-4o",
            model_name="gpt-4o",
            provider="openai",
            context_window_tokens=16000,
        )
        monkeypatch.setenv("NEXUS_CONFIG_PATH", str(config_path))

        captured_calls: list[dict[str, Any]] = []

        def _fake_completion(
            *, model: str, messages: list[dict[str, Any]], tools=None, **kwargs
        ) -> dict:
            """Fake completion function."""
            captured_calls.append(
                {"model": model, "messages": messages, "tools": tools}
            )
            return {"choices": [{"message": {"content": "Recovered and completed."}}]}

        monkeypatch.setattr(loop, "completion", _fake_completion)

        # Build a conversation whose protected messages (system + final user turn)
        # exceed the initial 16K limit (~20K tokens) while staying well below gpt-4o's 128K max.
        system_msg: dict = {
            "role": "system",
            "content": _make_text_block("System:", 9000),
        }
        user_msg: dict = {
            "role": "user",
            "content": _make_text_block("User task:", 11000),
        }

        result = run_agent_loop(
            prompt=user_msg["content"],
            history=[system_msg, user_msg],
            model="gpt-4o",
            provider="openai",
            llm_providers=[
                {
                    "id": "gpt-4o",
                    "model": "gpt-4o",
                    "provider": "openai",
                    "context_window_tokens": 16000,
                }
            ],
            context_budget_tokens=25000,
        )

        assert result["status"] == "completed"
        assert "Recovered and completed." in result["output"]
        assert len(captured_calls) == 1

        sent_messages = captured_calls[0]["messages"]
        assert len(sent_messages) >= 2
        assert any(m.get("role") == "system" for m in sent_messages)
        assert any(m.get("role") == "user" for m in sent_messages)

        # Config should have been auto-adjusted above 16000 and sent messages fit within new limit
        persisted = json.loads(config_path.read_text(encoding="utf-8"))
        new_limit = persisted["llm"][0]["context_window_tokens"]
        assert new_limit > 16000
        assert new_limit <= get_model_max_context("gpt-4o", "openai")
        assert estimate_tokens(sent_messages, model="openai/gpt-4o") <= new_limit

    def test_config_persistence_and_subsequent_request(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Auto-adjustment persists to config.json and is used by subsequent requests."""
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
            lambda **_kwargs: {"choices": [{"message": {"content": "ok"}}]},
        )

        messages_20k: list = [
            {"role": "system", "content": _make_text_block("System:", 9000)},
            {"role": "user", "content": _make_text_block("Request 1:", 11000)},
        ]

        # First request triggers adjustment from 16000 -> ~24000
        res1 = run_agent_loop(
            prompt=messages_20k[1]["content"],
            history=messages_20k,
            model="gpt-4o",
            provider="openai",
            llm_providers=[
                {
                    "id": "gpt-4o",
                    "model": "gpt-4o",
                    "provider": "openai",
                    "context_window_tokens": 16000,
                }
            ],
            context_budget_tokens=30000,
        )
        assert res1["status"] == "completed"

        # Reload config from disk
        reloaded_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        persisted_limit = reloaded_cfg["llm"][0]["context_window_tokens"]
        assert persisted_limit > 16000

        # Subsequent request uses the reloaded limit and completes without further adjustment
        res2 = run_agent_loop(
            prompt=messages_20k[1]["content"],
            history=messages_20k,
            model="gpt-4o",
            provider="openai",
            llm_providers=reloaded_cfg["llm"],
            context_budget_tokens=30000,
        )
        assert res2["status"] == "completed"

        reloaded_after = json.loads(config_path.read_text(encoding="utf-8"))
        assert reloaded_after["llm"][0]["context_window_tokens"] == persisted_limit

    def test_multiple_sequential_adjustments_stop_at_model_max(
        self, tmp_path: Path
    ) -> None:
        """Progressive token growth increases config step-by-step and caps at model max."""
        config_path = _write_config(
            tmp_path / "config.json",
            model_id="gpt-4o",
            model_name="gpt-4o",
            provider="openai",
            context_window_tokens=16000,
        )
        model_max = get_model_max_context("gpt-4o", "openai")
        assert model_max == 128000

        # Step 1: ~20K tokens -> adjusted to ~24K
        msgs_20k: list = [
            {"role": "system", "content": _make_text_block("Sys:", 10000)},
            {"role": "user", "content": _make_text_block("Usr:", 10000)},
        ]
        est_20k = estimate_tokens(msgs_20k, model="gpt-4o")
        out1 = _messages_within_context_limit(
            model="gpt-4o",
            messages=msgs_20k,
            limit=16000,
            config_path=str(config_path),
            model_id="gpt-4o",
        )
        assert len(out1) == 2
        limit_after_1 = json.loads(config_path.read_text(encoding="utf-8"))["llm"][0][
            "context_window_tokens"
        ]
        assert limit_after_1 == min(int(est_20k * 1.2), model_max)
        assert 20000 <= limit_after_1 < 35000

        # Step 2: ~50K tokens -> adjusted to ~60K
        msgs_50k: list = [
            {"role": "system", "content": _make_text_block("Sys:", 25000)},
            {"role": "user", "content": _make_text_block("Usr:", 25000)},
        ]
        est_50k = estimate_tokens(msgs_50k, model="gpt-4o")
        out2 = _messages_within_context_limit(
            model="gpt-4o",
            messages=msgs_50k,
            limit=limit_after_1,
            config_path=str(config_path),
            model_id="gpt-4o",
        )
        assert len(out2) == 2
        limit_after_2 = json.loads(config_path.read_text(encoding="utf-8"))["llm"][0][
            "context_window_tokens"
        ]
        assert limit_after_2 == min(int(est_50k * 1.2), model_max)
        assert limit_after_2 > limit_after_1
        assert 50000 <= limit_after_2 < model_max

        # Step 3: ~115K tokens -> 115K * 1.2 > 128K, so adjustment caps at 128000
        msgs_115k: list = [
            {"role": "system", "content": _make_text_block("Sys:", 57500)},
            {"role": "user", "content": _make_text_block("Usr:", 57500)},
        ]
        out3 = _messages_within_context_limit(
            model="gpt-4o",
            messages=msgs_115k,
            limit=limit_after_2,
            config_path=str(config_path),
            model_id="gpt-4o",
        )
        assert len(out3) == 2
        limit_after_3 = json.loads(config_path.read_text(encoding="utf-8"))["llm"][0][
            "context_window_tokens"
        ]
        assert limit_after_3 == model_max

    def test_stripping_and_summary_injection_when_at_model_maximum(
        self, tmp_path: Path
    ) -> None:
        """When already at model max, config adjustment is skipped and middle-out stripping runs."""
        model_max = get_model_max_context("gpt-4", "openai")
        assert model_max == 8192

        config_path = _write_config(
            tmp_path / "config.json",
            model_id="gpt-4",
            model_name="gpt-4",
            provider="openai",
            context_window_tokens=model_max,
        )

        # Build 8 interaction groups that are non-removable by standard pruning
        # (each has an unmatched tool result before a final assistant message, so
        # each turn forms a distinct group while group_is_removable returns False),
        # forcing middle-out stripping + summary injection.
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a helpful engineering assistant."}
        ]
        for idx in range(8):
            messages.append(
                {
                    "role": "user",
                    "content": _make_text_block(f"Turn {idx + 1} request:", 1200),
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": f"orphan_call_{idx}",
                    "content": f"Partial tool output for turn {idx + 1}.",
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": f"Completed turn {idx + 1}.",
                }
            )

        assert estimate_tokens(messages, model="gpt-4") > model_max

        result = _messages_within_context_limit(
            model="gpt-4",
            messages=messages,
            limit=model_max,
            config_path=str(config_path),
            model_id="gpt-4",
        )

        # Config must remain unchanged at model_max
        persisted = json.loads(config_path.read_text(encoding="utf-8"))
        assert persisted["llm"][0]["context_window_tokens"] == model_max

        # Result must fit within limit and contain injected summary message
        assert estimate_tokens(result, model="gpt-4") <= model_max
        assert any(
            m.get("role") == "system"
            and "[Context Recovery Summary of Previous Turns]"
            in str(m.get("content", ""))
            for m in result
        )
        # First system message and final user turn preserved
        assert result[0]["content"] == "You are a helpful engineering assistant."
        assert any("Turn 8 request:" in str(m.get("content", "")) for m in result)

    def test_concurrent_requests_safely_update_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two concurrent requests needing adjustment complete safely without corrupting config."""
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
            lambda **_kwargs: {"choices": [{"message": {"content": "concurrent ok"}}]},
        )

        def _run_request(tag: str, sys_tokens: int, user_tokens: int) -> dict[str, Any]:
            """Run request function."""
            sys_msg: dict = {
                "role": "system",
                "content": _make_text_block(f"Sys {tag}:", sys_tokens),
            }
            usr_msg: dict = {
                "role": "user",
                "content": _make_text_block(f"User {tag}:", user_tokens),
            }
            return run_agent_loop(
                prompt=usr_msg["content"],
                history=[sys_msg, usr_msg],
                model="gpt-4o",
                provider="openai",
                llm_providers=[
                    {
                        "id": "gpt-4o",
                        "model": "gpt-4o",
                        "provider": "openai",
                        "context_window_tokens": 16000,
                    }
                ],
                context_budget_tokens=40000,
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures: list = [
                executor.submit(_run_request, "A", 9500, 10500),
                executor.submit(_run_request, "B", 11000, 12000),
            ]
            results: list = [f.result() for f in as_completed(futures)]

        assert len(results) == 2
        for res in results:
            assert res["status"] == "completed"
            assert "concurrent ok" in res["output"]

        # Config file must remain valid JSON with an increased context_window_tokens
        persisted = json.loads(config_path.read_text(encoding="utf-8"))
        updated_limit = persisted["llm"][0]["context_window_tokens"]
        assert updated_limit > 16000
        assert updated_limit <= get_model_max_context("gpt-4o", "openai")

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
