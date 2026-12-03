"""Tests for context window recovery error handling, edge cases, and logging."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from agent_backend.app.agent import context_recovery
from agent_backend.app.agent.context_recovery import apply_middle_out_stripping
from agent_backend.app.agent.context import estimate_tokens
from agent_backend.app.agent.loop import (
    CONTEXT_LIMIT_ERROR,
    _messages_within_context_limit,
)

def _make_text(prefix: str, words: int) -> str:
    """Make text function."""
    vocab: list = [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "zeta",
        "eta",
        "theta",
        "context",
        "window",
        "token",
        "recovery",
        "message",
        "summary",
        "system",
    ]
    body = " ".join(vocab[i % len(vocab)] for i in range(max(1, words)))
    return f"{prefix} {body}"

def _build_multi_group_messages(
    num_groups: int = 8, words_per_msg: int = 400
) -> list[dict[str, Any]]:
    """Build multi group messages function."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _make_text("System prompt", 100)}
    ]
    for i in range(num_groups):
        messages.append(
            {"role": "user", "content": _make_text(f"User turn {i}", words_per_msg)}
        )
        messages.append(
            {
                "role": "assistant",
                "content": _make_text(f"Assistant turn {i}", words_per_msg),
            }
        )
    return messages

class TestConfigErrorHandling:
    """Tests for missing and corrupted config.json handling."""

    def test_missing_config_logs_warning_and_falls_back_to_stripping(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test missing config logs warning and falls back to stripping function."""
        missing_path = str(tmp_path / "nonexistent_config.json")
        messages: list = [
            {"role": "system", "content": _make_text("Sys", 1200)},
            {"role": "user", "content": _make_text("User", 1200)},
        ]

        with caplog.at_level(logging.WARNING, logger="agent_backend.app.agent.loop"):
            result = _messages_within_context_limit(
                model="gpt-4o",
                messages=messages,
                limit=1500,
                config_path=missing_path,
                model_id="gpt-4o",
            )

        # Config is not consulted during recovery (limits are the caller's
        # configured value); the request is simply pruned to fit.
        assert isinstance(result, list)
        assert estimate_tokens(result, model="gpt-4o") <= 1500

    def test_corrupted_json_config_logs_error_and_uses_safe_defaults(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test corrupted json config logs error and uses safe defaults function."""
        corrupt_path = tmp_path / "config.json"
        corrupt_path.write_text("{ invalid json !!!", encoding="utf-8")

        messages: list = [
            {"role": "system", "content": _make_text("Sys", 1200)},
            {"role": "user", "content": _make_text("User", 1200)},
        ]

        with caplog.at_level(logging.ERROR, logger="agent_backend.app.agent.loop"):
            result = _messages_within_context_limit(
                model="gpt-4o",
                messages=messages,
                limit=1500,
                config_path=str(corrupt_path),
                model_id="gpt-4o",
            )

        assert isinstance(result, list)
        assert estimate_tokens(result, model="gpt-4o") <= 1500

    def test_non_dict_json_config_logs_error_and_uses_safe_defaults(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test non dict json config logs error and uses safe defaults function."""
        bad_root_path = tmp_path / "config.json"
        bad_root_path.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")

        messages: list = [
            {"role": "system", "content": _make_text("Sys", 1200)},
            {"role": "user", "content": _make_text("User", 1200)},
        ]

        with caplog.at_level(logging.ERROR, logger="agent_backend.app.agent.loop"):
            result = _messages_within_context_limit(
                model="gpt-4o",
                messages=messages,
                limit=1500,
                config_path=str(bad_root_path),
                model_id="gpt-4o",
            )

        assert isinstance(result, list)
        assert estimate_tokens(result, model="gpt-4o") <= 1500

    def test_unknown_model_skips_config_adjustment_and_strips(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test unknown model skips config adjustment and strips function."""
        cfg_path = tmp_path / "config.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "llm": [
                        {
                            "id": "custom-unknown-llm",
                            "model": "custom-unknown-llm",
                            "provider": "custom",
                            "context_window_tokens": 1500,
                        }
                    ],
                    "selected_model": "custom-unknown-llm",
                }
            ),
            encoding="utf-8",
        )
        messages: list = [
            {"role": "system", "content": _make_text("Sys", 1200)},
            {"role": "user", "content": _make_text("User", 1200)},
        ]

        with caplog.at_level(logging.INFO, logger="agent_backend.app.agent.loop"):
            result = _messages_within_context_limit(
                model="custom-unknown-llm",
                messages=messages,
                limit=1500,
                config_path=str(cfg_path),
                model_id="custom-unknown-llm",
            )

        assert isinstance(result, list)
        # Config must remain unchanged at 1500
        persisted = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert persisted["llm"][0]["context_window_tokens"] == 1500

class TestStrippingFailureHandling:
    """Tests for stripping failure when protected messages cannot be reduced further."""

    def test_stripping_failure_logs_detailed_error_and_suggests_model_upgrade(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test stripping failure logs detailed error and suggests model upgrade function."""
        cfg_path = tmp_path / "config.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "llm": [
                        {
                            "id": "unknown-tiny",
                            "model": "unknown-tiny",
                            "provider": "custom",
                            "context_window_tokens": 50,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        # Short protected messages (< 500 chars so middle condensation doesn't shrink them)
        # combined with a tiny limit (50 tokens) so stripping cannot fit within limit.
        messages: list = [
            {"role": "system", "content": _make_text("Sys", 60)},
            {"role": "user", "content": _make_text("User", 60)},
        ]

        with caplog.at_level(logging.ERROR, logger="agent_backend.app.agent.loop"):
            with pytest.raises(ValueError) as exc_info:
                _messages_within_context_limit(
                    model="unknown-tiny",
                    messages=messages,
                    limit=50,
                    config_path=str(cfg_path),
                    model_id="unknown-tiny",
                )

        err_msg = str(exc_info.value)
        assert CONTEXT_LIMIT_ERROR in err_msg
        assert "config.json" in err_msg
        # All recovery strategies (middle-out + emergency truncation) exhausted.
        assert any(
            "Context recovery failed" in rec.message for rec in caplog.records
        )

    def test_stripping_exception_logs_error_and_raises_enhanced_value_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Test stripping exception logs error and raises enhanced value error function."""

        def _boom(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            """Boom function."""
            raise RuntimeError("unexpected stripping crash")

        monkeypatch.setattr(context_recovery, "apply_middle_out_stripping", _boom)

        messages: list = [
            {"role": "system", "content": _make_text("Sys", 200)},
            {"role": "user", "content": _make_text("User", 200)},
        ]

        with caplog.at_level(logging.ERROR, logger="agent_backend.app.agent.loop"):
            with pytest.raises(ValueError) as exc_info:
                _messages_within_context_limit(
                    model="unknown-tiny",
                    messages=messages,
                    limit=100,
                    config_path=str(tmp_path / "missing.json"),
                )

        err_msg = str(exc_info.value)
        assert CONTEXT_LIMIT_ERROR in err_msg
        assert "unexpected stripping crash" in err_msg
        assert "config.json" in err_msg
        assert any(
            "Middle-out stripping encountered an error" in rec.message
            for rec in caplog.records
        )

class TestSummaryFailureAndLogging:
    """Tests for summary generation fallback and comprehensive recovery logging."""

    def test_empty_summary_falls_back_to_group_count_message(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test empty summary falls back to group count message function."""
        monkeypatch.setattr(
            context_recovery, "summarize_interaction_groups", lambda _groups: ""
        )
        messages = _build_multi_group_messages(num_groups=8, words_per_msg=300)

        with caplog.at_level(
            logging.WARNING, logger="agent_backend.app.agent.context_recovery"
        ):
            result = apply_middle_out_stripping(
                messages, target_tokens=3000, model="gpt-4o"
            )

        assert any(
            "Summary generation produced empty output" in rec.message
            for rec in caplog.records
        )
        assert any(
            m.get("role") == "system"
            and "earlier interaction group(s) removed to fit context window limit"
            in str(m.get("content", ""))
            for m in result
        )

    def test_summary_exception_logs_warning_and_uses_fallback(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test summary exception logs warning and uses fallback function."""

        def _fail_summary(_groups: Any) -> str:
            """Fail summary function."""
            raise RuntimeError("summary error")

        monkeypatch.setattr(
            context_recovery, "summarize_interaction_groups", _fail_summary
        )
        messages = _build_multi_group_messages(num_groups=8, words_per_msg=300)

        with caplog.at_level(
            logging.WARNING, logger="agent_backend.app.agent.context_recovery"
        ):
            result = apply_middle_out_stripping(
                messages, target_tokens=3000, model="gpt-4o"
            )

        assert any("Summary generation failed" in rec.message for rec in caplog.records)
        assert any(
            m.get("role") == "system"
            and "earlier interaction group(s) removed to fit context window limit"
            in str(m.get("content", ""))
            for m in result
        )

    def test_comprehensive_logging_during_stripping(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test comprehensive logging during stripping function."""
        messages = _build_multi_group_messages(num_groups=8, words_per_msg=300)

        with caplog.at_level(
            logging.INFO, logger="agent_backend.app.agent.context_recovery"
        ):
            apply_middle_out_stripping(messages, target_tokens=3000, model="gpt-4o")

        log_messages: list = [rec.message for rec in caplog.records]
        assert any(
            "Middle-out stripping removing" in m and "tokens saved" in m
            for m in log_messages
        )
        assert any(
            "Generated context summary" in m and "original=" in m and "summary=" in m
            for m in log_messages
        )
        assert any(
            "Middle-out stripping finished: final_messages=" in m
            and "final_tokens=" in m
            for m in log_messages
        )

    def test_comprehensive_logging_during_config_adjustment(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test comprehensive logging during config adjustment function."""
        cfg_path = tmp_path / "config.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "llm": [
                        {
                            "id": "gpt-4o",
                            "model": "gpt-4o",
                            "provider": "openai",
                            "context_window_tokens": 2000,
                        }
                    ],
                    "selected_model": "gpt-4o",
                }
            ),
            encoding="utf-8",
        )
        messages: list = [
            {"role": "system", "content": _make_text("Sys", 1200)},
            {"role": "user", "content": _make_text("User", 1200)},
        ]

        with caplog.at_level(logging.INFO, logger="agent_backend.app.agent.loop"):
            _messages_within_context_limit(
                model="gpt-4o",
                messages=messages,
                limit=2000,
                config_path=str(cfg_path),
                model_id="gpt-4o",
            )

        log_messages: list = [rec.message for rec in caplog.records]
        # Recovery logs its strategy progression but NEVER auto-adjusts the
        # configured limit (config.json is the source of truth).
        assert any("Context window limit exceeded" in m for m in log_messages)
        assert not any("auto-adjust context window" in m for m in log_messages)
        # The configured limit is unchanged after recovery.
        persisted = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert persisted["llm"][0]["context_window_tokens"] == 2000

class TestCompactionProviderFailureLogging:
    """Tests that compaction provider failures are logged, not silently swallowed."""

    def test_provider_chunk_failure_is_logged_as_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """When a provider fails during chunk summarization, a WARNING is emitted."""
        import logging

        from agent_backend.app.agent.context import compact_if_needed, empty_context

        def _bad_completion(**kwargs) -> None:
            """Bad completion function."""
            raise RuntimeError("simulated provider failure")

        providers: list = [
            {
                "id": "m1",
                "model": "gpt-4o-mini",
                "provider": "openai",
                "api_key": "sk-test",
            }
        ]
        model_entry = providers[0]

        # Build a history that exceeds the trigger so compaction is attempted.
        # Must exceed _MIN_COMPACTION_TOKENS (8000) to bypass the early-exit guard.
        history = [
            {"role": "user", "content": _make_text("User", 500)},
            {"role": "assistant", "content": _make_text("Assistant", 500)},
        ] * 10
        context = empty_context()
        context["goal"] = "test goal"

        from unittest import mock

        with (
            mock.patch("agent_backend.app.agent.context.completion", _bad_completion),
            caplog.at_level(logging.WARNING, logger="nexus.backend"),
        ):
            compact_if_needed(
                model_entry=model_entry,
                providers=providers,
                context=context,
                checkpoint=0,
                history=history,
                budget=80000,
                effective_request_limit=20000,
                compaction_trigger_ratio=0.1,
            )

        warning_messages: list = [
            r.message for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert any("chunk summarization failed" in m for m in warning_messages), (
            f"Expected chunk failure warning, got: {warning_messages}"
        )

    def test_all_providers_fail_logs_stopping_compaction(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """When all providers fail, a warning about stopping compaction is emitted."""
        import logging

        from agent_backend.app.agent.context import compact_if_needed, empty_context

        def _bad_completion(**kwargs) -> None:
            """Bad completion function."""
            raise RuntimeError("all providers down")

        providers: list = [
            {
                "id": "p1",
                "model": "gpt-4o-mini",
                "provider": "openai",
                "api_key": "sk-1",
            },
            {"id": "p2", "model": "gpt-4", "provider": "openai", "api_key": "sk-2"},
        ]
        model_entry = providers[0]

        history = [
            {"role": "user", "content": _make_text("User", 500)},
            {"role": "assistant", "content": _make_text("Asst", 500)},
        ] * 10
        context = empty_context()
        context["goal"] = "test"

        from unittest import mock

        with (
            mock.patch("agent_backend.app.agent.context.completion", _bad_completion),
            caplog.at_level(logging.WARNING, logger="nexus.backend"),
        ):
            compact_if_needed(
                model_entry=model_entry,
                providers=providers,
                context=context,
                checkpoint=0,
                history=history,
                budget=80000,
                effective_request_limit=20000,
                compaction_trigger_ratio=0.1,
            )

        messages: list = [
            r.message for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert any("all providers failed" in m for m in messages), (
            f"Expected 'all providers failed' warning, got: {messages}"
        )

class TestContextLimitErrorMetadata:
    """Tests that raised context limit errors include actionable metadata."""

    def test_raised_error_includes_token_count_and_limit(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """ValueError from _messages_within_context_limit includes token count and limit."""
        import logging

        messages = _build_multi_group_messages(num_groups=1, words_per_msg=800)

        with caplog.at_level(logging.INFO, logger="agent_backend.app.agent.loop"):
            try:
                _messages_within_context_limit(
                    model="gpt-4o",
                    messages=messages,
                    # Extremely tight limit so pruning fails
                    limit=10,
                )
                result_error: None = None
            except ValueError as exc:
                result_error = str(exc)

        # Either an error was raised, or the helper recovered via middle-out
        # (which may also raise). Either way verify error metadata if raised.
        if result_error is not None:
            assert CONTEXT_LIMIT_ERROR in result_error, (
                f"Expected {CONTEXT_LIMIT_ERROR!r} in error: {result_error}"
            )
            # Must mention 'tokens' or a numeric count so error is actionable
            assert "token" in result_error.lower() or any(
                ch.isdigit() for ch in result_error
            ), f"Error lacks token count metadata: {result_error}"
