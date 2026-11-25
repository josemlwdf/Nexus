"""Standalone runner for system-prefix ordering regression tests."""

import os
import sys

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent_backend.app.agent import loop
from agent_backend.app.agent.loop import run_agent_loop

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
failures = []

# ---------------------------------------------------------------------------
# Test 1 – baseline ordering, no stale warning
# ---------------------------------------------------------------------------
def test_system_message_prefix_order_no_stale_warning() -> dict:
    """Test system message prefix order no stale warning function."""
    captured: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    original = loop.completion
    loop.completion = fake_completion
    try:
        agent_prompt: str = "ROLE\nYou are a helpful agent.\nCORE RULES\nBe safe."
        session_ctx: dict = {"project": "nexus", "language": "python"}
        task_ctx: dict = {"goal": "Write tests", "pending_work": ["add assertions"]}

        run_agent_loop(
            prompt="do work",
            history=[{"role": "user", "content": "do work"}],
            agent_prompt=agent_prompt,
            session_context=session_ctx,
            task_context=task_ctx,
            # provider returning True = warning already cleared → not shown
            stale_goal_warning_state_provider=lambda: True,
        )
    finally:
        loop.completion = original

    assert captured, "completion() was never called"
    messages = captured[0]["messages"]
    system_msgs: list = [m for m in messages if m.get("role") == "system"]

    assert len(system_msgs) >= 3, (
        f"Expected >=3 system messages, got {len(system_msgs)}: {[m['content'][:60] for m in system_msgs]}"
    )
    assert "ROLE" in system_msgs[0]["content"], (
        f"Expected ROLE at [0], got: {system_msgs[0]['content'][:80]}"
    )
    assert "Structured session context" in system_msgs[1]["content"], (
        f"Expected session ctx at [1], got: {system_msgs[1]['content'][:80]}"
    )
    assert "nexus" in system_msgs[1]["content"]
    assert "Structured task context" in system_msgs[2]["content"], (
        f"Expected task ctx at [2], got: {system_msgs[2]['content'][:80]}"
    )
    assert "Write tests" in system_msgs[2]["content"]

    all_content = " ".join(m["content"] for m in system_msgs)
    assert "goal may be stale" not in all_content, (
        "Stale warning should not appear when cleared=True"
    )

# ---------------------------------------------------------------------------
# Test 2 – stale warning appears last (index 3), after ROLE/session/task
# ---------------------------------------------------------------------------
def test_system_message_prefix_order_with_stale_warning() -> dict:
    """Test system message prefix order with stale warning function."""
    import agent_backend.app.agent.context as ctx_mod

    captured: list = []

    def fake_completion(**kwargs) -> dict:
        """Fake completion function."""
        captured.append(kwargs)
        return {"choices": [{"message": {"content": "done"}}]}

    # The loop does `from .context import is_goal_likely_stale` on each iteration,
    # so we must patch the name on the context module itself.
    original_completion = loop.completion
    original_stale = ctx_mod.is_goal_likely_stale
    loop.completion = fake_completion
    ctx_mod.is_goal_likely_stale = lambda *_a, **_kw: True  # always stale
    try:
        agent_prompt: str = "ROLE\nYou are a helpful agent.\nCORE RULES\nBe safe."
        session_ctx: dict = {"project": "nexus"}
        task_ctx: dict = {"goal": "Write tests"}

        run_agent_loop(
            prompt="do work",
            history=[{"role": "user", "content": "do work"}],
            agent_prompt=agent_prompt,
            session_context=session_ctx,
            task_context=task_ctx,
            # provider returning False = warning NOT cleared → will be shown
            stale_goal_warning_state_provider=lambda: False,
        )
    finally:
        loop.completion = original_completion
        ctx_mod.is_goal_likely_stale = original_stale

    assert captured, "completion() was never called"
    messages = captured[0]["messages"]
    system_msgs: list = [m for m in messages if m.get("role") == "system"]

    assert len(system_msgs) >= 4, (
        f"Expected >=4 system messages (ROLE+session+task+stale), got {len(system_msgs)}: "
        f"{[m['content'][:60] for m in system_msgs]}"
    )
    assert "ROLE" in system_msgs[0]["content"], (
        f"ROLE expected at [0]: {system_msgs[0]['content'][:80]}"
    )
    assert "Structured session context" in system_msgs[1]["content"], (
        f"session ctx expected at [1]: {system_msgs[1]['content'][:80]}"
    )
    assert "Structured task context" in system_msgs[2]["content"], (
        f"task ctx expected at [2]: {system_msgs[2]['content'][:80]}"
    )
    assert "goal may be stale" in system_msgs[3]["content"], (
        f"stale warning expected at [3]: {system_msgs[3]['content'][:80]}"
    )

# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
tests = [
    test_system_message_prefix_order_no_stale_warning,
    test_system_message_prefix_order_with_stale_warning,
]

for t in tests:
    try:
        t()
        print(f"{PASS} {t.__name__}")
    except Exception as e:
        print(f"{FAIL} {t.__name__}: {e}")
        failures.append(t.__name__)

print()
if failures:
    print(f"{len(failures)} test(s) FAILED: {failures}")
    sys.exit(1)
else:
    print(f"All {len(tests)} tests passed.")
    sys.exit(0)
