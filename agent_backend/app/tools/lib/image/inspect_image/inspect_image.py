"""Multimodal image inspection MCP tool."""

from __future__ import annotations

import base64
import mimetypes
import os
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from ...utils import support
from ...utils.support import describe, inside

_SUPPORTED_IMAGE_MEDIA_TYPES: frozenset[str] = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/webp",
        "image/bmp",
        "image/tiff",
    }
)
_IMAGE_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"RIFF", "image/webp"),
    (b"BM", "image/bmp"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
)
_IMAGE_MAX_BYTES: int = 20 * 1024 * 1024
_DEFAULT_MAX_TOKENS: int = 1024


def _detected_media_type(path: Path, content: bytes) -> str | None:
    """Infer an image media type from extension or file signature."""
    guessed, _encoding = mimetypes.guess_type(path.name)
    if isinstance(guessed, str) and guessed in _SUPPORTED_IMAGE_MEDIA_TYPES:
        return guessed
    for signature, media_type in _IMAGE_SIGNATURES:
        if content.startswith(signature):
            if media_type == "image/webp" and content[8:12] != b"WEBP":
                continue
            return media_type
    return None


def _load_nexus_model_entry() -> dict | None:
    """Return the selected model entry from config.json, or None if unavailable."""
    import json
    config_path = os.environ.get(
        "NEXUS_CONFIG_PATH", os.path.join(os.getcwd(), "config.json")
    )
    try:
        raw = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    selected_id = raw.get("selected_model")
    llm_list = raw.get("llm", [])
    if not isinstance(llm_list, list):
        return None
    if selected_id:
        entry = next(
            (e for e in llm_list if isinstance(e, dict) and e.get("id") == selected_id),
            None,
        )
        if entry:
            return entry
    return next((e for e in llm_list if isinstance(e, dict)), None)


def _call_vision_model(
    prompt: str, image_base64: str, media_type: str, output_mode: str
) -> tuple[str, str]:
    """Call the selected Nexus model via LiteLLM and return (model_id, result_text)."""
    try:
        from litellm import completion
    except ImportError as exc:
        raise ValueError("litellm is not installed") from exc

    from ....agent.loop import _resolve_litellm_model
    from ....llm import normalize_litellm_api_base
    from ....provider_logging import suppress_provider_output

    entry = _load_nexus_model_entry()
    if not entry or not (entry.get("model") or "").strip():
        raise ValueError(
            "No model configured in Nexus. Select a model in settings."
        )

    model_name = entry["model"].strip()
    provider = (entry.get("provider") or "").strip()
    base_url: str | None = (entry.get("base_url") or "").strip() or None
    api_key: str | None = (entry.get("api_key") or "").strip() or None
    key_env = entry.get("api_key_env") or ""
    if not api_key and key_env:
        api_key = os.environ.get(key_env, "").strip() or None

    litellm_model = _resolve_litellm_model(
        model=model_name, provider=provider, base_url=base_url
    )

    system = (
        "Answer the user's question directly in 1-3 sentences."
        if output_mode == "concise"
        else "You are a helpful image analyst. Answer clearly and completely."
    )

    # LiteLLM translates image_url data URIs to each provider's native format.
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{media_type};base64,{image_base64}"},
                },
            ],
        },
    ]

    kwargs: dict = {
        "model": litellm_model,
        "messages": messages,
        "max_tokens": _DEFAULT_MAX_TOKENS,
        "temperature": 0,
    }
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        normalized = normalize_litellm_api_base(provider=provider, base_url=base_url)
        # Puter's CustomLLM handler ignores api_base; skip it to avoid forwarding
        # a stale gateway URL (mirrors the same guard in the main agent loop).
        try:
            import agent_backend.app.puter_provider as _pp
            if _pp.is_puter_blocked_base_url(normalized):
                normalized = None
        except Exception:
            pass
        if normalized:
            kwargs["api_base"] = normalized

    try:
        with suppress_provider_output():
            response = completion(**kwargs)
    except Exception as exc:
        raise RuntimeError(str(exc)) from exc

    choices = (
        response.get("choices") if isinstance(response, dict)
        else getattr(response, "choices", None)
    ) or []
    first = choices[0] if choices else None
    msg = (
        (first.get("message") if isinstance(first, dict) else getattr(first, "message", None))
        if first is not None else None
    ) or {}
    text = (
        msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
    ) or ""
    if isinstance(text, list):
        text = " ".join(
            part.get("text", "") for part in text
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return litellm_model, str(text).strip()


def inspect_image(
    image_path: Annotated[
        str,
        Field(
            min_length=1,
            description="Workspace-relative image file path to inspect. (Required: True)",
        ),
    ],
    prompt: Annotated[
        str,
        Field(
            description="Question or instruction to answer about the image. (Required: True)"
        ),
    ],
    output_mode: Annotated[
        Literal["concise", "detailed"],
        Field(
            description=(
                "Output verbosity: concise returns a direct 1-3 sentence answer, "
                "detailed allows longer structured output. (Required: False)"
            )
        ),
    ] = "concise",
) -> dict:
    """Inspect an image by sending it to the selected Nexus vision-capable model."""
    prompt_text = prompt.strip()
    if not prompt_text:
        return {"error_code": "empty_prompt", "message": "prompt must not be empty."}

    mode = output_mode.strip().lower()
    if mode not in {"concise", "detailed"}:
        return {"error_code": "invalid_output_mode", "message": "output_mode must be concise or detailed."}

    try:
        path = inside(image_path, must_exist=True)
    except FileNotFoundError:
        return {"error_code": "not_found", "path": image_path, "message": f"File not found: {image_path}"}
    except ValueError:
        return {"error_code": "path_escape", "path": image_path, "message": support.path_escape_message(image_path)}
    except OSError as exc:
        return {"error_code": "io_error", "path": image_path, "message": f"{exc.strerror or 'Path error'}: {image_path}"}

    if not path.is_file():
        return {"error_code": "not_a_file", "path": image_path, "message": f"Not a file: {image_path}"}

    try:
        data = path.read_bytes()
    except OSError as exc:
        return {"error_code": "io_error", "path": image_path, "message": f"{exc.strerror or 'Read error'}: {image_path}"}

    if len(data) > _IMAGE_MAX_BYTES:
        return {
            "error_code": "file_too_large",
            "path": image_path,
            "message": f"Image exceeds {_IMAGE_MAX_BYTES // (1024 * 1024)} MiB limit: {image_path}",
        }

    media_type = _detected_media_type(path, data)
    if media_type is None:
        return {
            "error_code": "unsupported_image",
            "path": image_path,
            "message": "Unsupported image type. Supported: png, jpeg, gif, webp, bmp, tiff.",
        }

    relative_path = str(path.relative_to(support.get_root())).replace("\\", "/")
    image_base64 = base64.b64encode(data).decode("ascii")

    try:
        model_id, result = _call_vision_model(prompt_text, image_base64, media_type, mode)
    except ValueError as exc:
        return {"status": "unavailable", "path": relative_path, "message": str(exc)}
    except RuntimeError as exc:
        return {"error_code": "api_error", "path": relative_path, "message": str(exc)}

    return {
        "status": "completed",
        "model": model_id,
        "path": relative_path,
        "media_type": media_type,
        "output_mode": mode,
        "result": result,
    }


def register(mcp):
    """Register inspect_image on the FastMCP server."""
    return mcp.tool(
        description=describe(
            "Inspect an image by sending it to the selected Nexus model via LiteLLM. "
            "Accepts image_path (workspace-relative), prompt, and optional output_mode. "
            "Uses the same model, URL, and credentials as the main agent loop. "
            "Returns status='unavailable' when no model is configured."
        )
    )(inspect_image)
