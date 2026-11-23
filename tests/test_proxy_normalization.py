"""Proxy tool results are normalized before the next provider request."""

from __future__ import annotations

import json

import pytest

from agent_backend.app.agent import loop


PROXIES = ("get_capabilities", "get_tool_details", "invoke_tool")


@pytest.mark.parametrize("proxy", PROXIES)
@pytest.mark.parametrize(
    ("raw_result", "expected"),
    [
        (
            {
                "content": [{"type": "text", "text": '{"ok":true}'}],
                "structuredContent": {"ok": True},
                "isError": False,
            },
            {"ok": True},
        ),
        ({"content": [{"type": "text", "text": "plain response"}]}, "plain response"),
        (
            {"content": [{"type": "text", "text": "{"}], "isError": False},
            "{",
        ),
        (
            {
                "content": [
                    {"type": "text", "text": "first"},
                    {"type": "text", "text": "second"},
                    {"type": "image", "data": "opaque"},
                ]
            },
            {
                "content": [
                    {"type": "text", "text": "first"},
                    {"type": "text", "text": "second"},
                    {"type": "image", "data": "opaque"},
                ]
            },
        ),
        (
            {"content": [{"type": "text", "text": '{"error":"denied"}'}], "isError": True},
            {"content": [{"type": "text", "text": '{"error":"denied"}'}], "isError": True},
        ),
    ],
)
def test_proxy_results_are_normalized_for_following_request(
    monkeypatch: pytest.MonkeyPatch, proxy: str, raw_result: dict, expected: object
) -> None:
    requests: list[list[dict]] = []

    def fake_completion(**kwargs):
        requests.append(kwargs["messages"])
        if len(requests) == 1:
            call_args = (
                json.dumps({"tool_name": "target_action", "arguments": {}})
                if proxy == "invoke_tool"
                else "{}"
            )
            return {
                "choices": [{"message": {"tool_calls": [{
                    "id": "proxy-call",
                    "type": "function",
                    "function": {"name": proxy, "arguments": call_args},
                }]}}]
            }
        return {"choices": [{"message": {"content": "complete"}}]}

    monkeypatch.setattr(loop, "completion", fake_completion)
    original = json.loads(json.dumps(raw_result))
    loop.run_agent_loop(
        prompt="use proxy",
        history=[{"role": "user", "content": "use proxy"}],
        mcp_tools=[proxy],
        tool_executor=lambda _name, _args: raw_result,
    )

    tool_message = next(message for message in requests[1] if message.get("role") == "tool")
    try:
        provider_result = json.loads(tool_message["content"])
    except json.JSONDecodeError:
        provider_result = tool_message["content"]
    assert provider_result == expected
    assert raw_result == original
