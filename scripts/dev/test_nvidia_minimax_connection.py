"""Keep probing the configured NVIDIA-hosted MiniMax model until it replies."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.json"
PROVIDER_ID = "nvidia-minimaxai"
RETRY_SECONDS = 30
REQUEST_TIMEOUT_SECONDS = 60


def _configured_provider() -> dict[str, Any]:
    try:
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read {CONFIG_PATH.name}: {type(exc).__name__}") from None

    entries = config.get("llm") if isinstance(config, dict) else None
    if not isinstance(entries, list):
        raise RuntimeError("config.json must contain an 'llm' array")
    entry = next(
        (item for item in entries if isinstance(item, dict) and item.get("id") == PROVIDER_ID),
        None,
    )
    if entry is None:
        raise RuntimeError(f"Provider entry {PROVIDER_ID!r} was not found in config.json")
    for field in ("provider", "model"):
        if not isinstance(entry.get(field), str) or not entry[field].strip():
            raise RuntimeError(f"Provider entry has no valid {field!r}")
    if not isinstance(entry.get("base_url"), str) or not entry["base_url"].strip():
        raise RuntimeError("Provider entry has no valid 'base_url'")

    key = entry.get("api_key")
    if not key and isinstance(entry.get("api_key_env"), str):
        key = os.getenv(entry["api_key_env"])
    if not isinstance(key, str) or not key.strip():
        raise RuntimeError("No API key is configured for the provider")

    return {**entry, "api_key": key}


def _reply_text(response: Any) -> str:
    if not isinstance(response, dict):
        return ""
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            part["text"].strip()
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"].strip()
        ).strip()
    return ""


def main() -> int:
    try:
        entry = _configured_provider()
    except Exception as exc:
        print(f"Connection check cannot start: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    model = entry["model"]
    endpoint = f"{entry['base_url'].rstrip('/')}/chat/completions"
    print(f"Checking {model} at {entry['base_url']} (Ctrl+C to stop).", flush=True)
    while True:
        try:
            body = json.dumps(
                {
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Connection check: reply with a brief greeting.",
                        }
                    ],
                    "max_tokens": 64,
                }
            ).encode("utf-8")
            request = Request(
                endpoint,
                data=body,
                headers={
                    "Authorization": f"Bearer {entry['api_key']}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                method="POST",
            )
            with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                payload = json.loads(response.read().decode("utf-8"))
            reply = _reply_text(payload)
            if reply:
                print("MiniMax replied:")
                print(reply)
                return 0
            print(f"Attempt returned an empty reply; retrying in {RETRY_SECONDS}s.", flush=True)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            # Avoid rendering provider exception text, which can contain request details.
            status = exc.code if isinstance(exc, HTTPError) else None
            suffix = f" (HTTP {status})" if isinstance(status, int) else ""
            print(
                f"Attempt failed ({type(exc).__name__}{suffix}); retrying in {RETRY_SECONDS}s.",
                flush=True,
            )
        time.sleep(RETRY_SECONDS)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nConnection check stopped.", flush=True)
        raise SystemExit(130)
