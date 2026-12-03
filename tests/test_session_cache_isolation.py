"""Session-scoped cache isolation and LRU bounding (P1-1)."""

from __future__ import annotations

import agent_backend.app.agent.loop as loop


def _reset() -> None:
    loop.reset_session_stability()


def test_stability_key_never_uses_shared_repository_path() -> None:
    """Two conversations in the same repository must not share a cache key."""
    _reset()
    shared_ws = "D:/nexus"
    key_a = loop._session_stability_key(
        {"job_id": "job-a", "workspace": shared_ws, "session_workspace": "D:/nexus/.nexus/sessions/a"}
    )
    key_b = loop._session_stability_key(
        {"job_id": "job-b", "workspace": shared_ws, "session_workspace": "D:/nexus/.nexus/sessions/b"}
    )
    assert key_a != key_b
    assert shared_ws not in key_a and shared_ws not in key_b
    assert key_a.startswith("job:")


def test_sticky_promotions_never_leak_between_sessions() -> None:
    _reset()
    sc_a = {"job_id": "a", "workspace": "D:/nexus"}
    sc_b = {"job_id": "b", "workspace": "D:/nexus"}
    key_a = loop._session_stability_key(sc_a)
    key_b = loop._session_stability_key(sc_b)
    loop._sticky_promote(key_a, {"git_manage"})
    assert "git_manage" in loop._sticky_promoted_for(key_a)
    assert loop._sticky_promoted_for(key_b) == frozenset()
    _reset()


def test_frozen_instructions_are_isolated() -> None:
    _reset()
    key_a = loop._session_stability_key({"job_id": "a"})
    key_b = loop._session_stability_key({"job_id": "b"})
    loop._freeze_instructions(key_a, "PROMPT-A")
    loop._freeze_instructions(key_b, "PROMPT-B")
    assert loop._frozen_instructions_for(key_a) == "PROMPT-A"
    assert loop._frozen_instructions_for(key_b) == "PROMPT-B"
    _reset()


def test_cache_evicts_oldest_entries_past_the_bound() -> None:
    _reset()
    for i in range(loop._STABILITY_CACHE_MAX + 20):
        loop._sticky_promote(f"job:{i}", {"git_manage"})
    # The bound holds: process-wide state cannot grow without limit.
    assert len(loop._STICKY_PROMOTED) <= loop._STABILITY_CACHE_MAX
    # The most recent key is still present.
    assert loop._sticky_promoted_for(
        f"job:{loop._STABILITY_CACHE_MAX + 19}"
    ) == frozenset({"git_manage"})
    _reset()


def test_empty_session_context_has_no_durable_identity(monkeypatch) -> None:
    import agent_backend.app.tools.lib.utils.support as support

    _reset()
    monkeypatch.setattr(support, "SESSION_ID", None)
    assert loop._session_stability_key(None) == ""
    assert loop._session_stability_key({}) == ""
