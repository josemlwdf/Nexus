"""Backend HTTP client mixin for NexusTUI.

Contains all httpx-based communication: health checks, job CRUD,
model management, MCP info, and retry/backoff helpers.
"""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any

import httpx
from rich.text import Text
from ..ui.widgets import ConversationLog, styled

from ..shared import (
    ERROR_COLOR,
    HIGHLIGHT,
    MUTED_COLOR,
    STATUS_COLOR,
    JobState,
    format_model_display_name,
)

class NexusHttpMixin:
    """All backend HTTP calls, retry logic, and connection-state tracking.

    Designed to be mixed into NexusTUI via MRO. Assumes the following
    attributes exist on ``self`` (set in NexusTUI.__init__):

    - ``client``          : httpx.AsyncClient | None
    - ``settings``        : TUISettings
    - ``_is_connected``   : bool | None
    - ``_consecutive_request_failures`` : int
    - ``_selected_model_name`` : str | None
    - ``_model_button_map``    : dict[str, str]
    - ``_last_failed_prompt``  : str | None
    - ``_last_context_window_error_job_id`` : str | None
    - ``_pending_retry_prompt``: str | None
    - ``_model_update_in_progress`` : bool
    - ``_jobs_loaded``    : bool
    """

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    async def _check_health(self) -> None:
        """Try backend health check and update subtitle/log."""
        log = self.query_one("#log-output", ConversationLog)
        try:
            response = await self._request_with_backoff(
                "GET",
                "/health",
                max_retries=2,
                base_delay_seconds=0.2,
                max_delay_seconds=1.0,
                jitter_ratio=0.25,
            )
            response.raise_for_status()
            self._set_connection_status(
                f"Connected [{HIGHLIGHT}]●[/{HIGHLIGHT}]"
            )
            if self._is_connected is not True:
                log.write(
                    Text.assemble(
                        ("Connected", f"bold {HIGHLIGHT}"),
                        (f" to {self.api_base_url}", None),
                    ),
                    scroll_end=False,
                )
            self._is_connected = True
            self._note_request_success()
            if not self._jobs_loaded:
                await self._load_persisted_jobs()
        except Exception as exc:  # pragma: no cover - UI fallback path
            self._report_connection_issue("Backend unavailable", exc)
        finally:
            self._update_status_hints()

    # ------------------------------------------------------------------
    # Job API
    # ------------------------------------------------------------------

    def _start_progress_listener(self, job_id: str) -> None:
        """Listen for transient events for one job; durable history remains authoritative."""
        task = self._progress_tasks.get(job_id)
        if task and not task.done():
            return
        self._progress_tasks[job_id] = asyncio.create_task(
            self._listen_job_progress(job_id)
        )

    async def _listen_job_progress(self, job_id: str) -> None:
        """Listen job progress function."""
        if self.client is None:
            return
        try:
            async with self.client.stream(
                "GET", f"/jobs/{job_id}/progress", timeout=None
            ) as response:
                response.raise_for_status()
                data: str = ""
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]
                    elif not line and data:
                        try:
                            event = json.loads(data)
                        except ValueError:
                            event: dict = {}
                        data: str = ""
                        if not isinstance(event, dict):
                            continue
                        # Fetch the durable snapshot so the live transcript and reopened
                        # sessions use the same renderer and source of truth.
                        await self._fetch_and_store_job(job_id)
                        job = self.jobs.get(job_id)
                        if (
                            self.active_job_id == job_id
                            and job
                            and job.status not in {"queued", "running"}
                        ):
                            return
                    elif line == "event: done":
                        await self._fetch_and_store_job(job_id)
                        return
        except asyncio.CancelledError:
            raise
        except Exception:
            # Regular job polling remains available if the transient stream drops.
            return

    async def _create_job(self, prompt: str) -> str:
        """POST /jobs and return new job id."""
        assert self.client is not None
        response = await self.client.post(
            "/jobs",
            json={
                "prompt": prompt,
                "mode": getattr(self, "pending_mode", "agent"),
                "working_directory": getattr(
                    self, "startup_directory", str(Path.cwd())
                ),
            },
        )
        if response.status_code != 202:
            raise RuntimeError(
                f"create session failed ({response.status_code}): {response.text}"
            )
        data = response.json()
        return str(data["job_id"])

    async def doctor(self, prompt: str) -> dict[str, Any]:
        """POST /doctor and return its response payload."""
        assert self.client is not None
        response = await self.client.post("/doctor", json={"prompt": prompt})
        if response.status_code != 200:
            try:
                details = response.json().get("error", response.text)
            except (ValueError, AttributeError):
                details = response.text
            raise RuntimeError(f"doctor failed ({response.status_code}): {details}")
        return response.json()

    async def _respond_to_job(self, job_id: str, response_text: str) -> JobState:
        """POST /jobs/<id>/respond and return updated job."""
        assert self.client is not None
        response = await self.client.post(
            f"/jobs/{job_id}/respond", json={"response": response_text}
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"respond failed ({response.status_code}): {response.text}"
            )
        return self._to_job_state(response.json())

    async def _cancel_question(self, job_id: str) -> JobState:
        """Cancel the pending question and return the queued job."""
        assert self.client is not None
        response = await self.client.post(f"/jobs/{job_id}/cancel-question")
        if response.status_code != 200:
            raise RuntimeError(
                f"cancel question failed ({response.status_code}): {response.text}"
            )
        return self._to_job_state(response.json())

    async def _set_job_mode(self, job_id: str, mode: str) -> JobState:
        """Set job mode function."""
        assert self.client is not None
        response = await self.client.post(f"/jobs/{job_id}/mode", json={"mode": mode})
        if response.status_code != 200:
            raise RuntimeError(
                f"mode update failed ({response.status_code}): {response.text}"
            )
        return self._to_job_state(response.json())

    async def _get_job(self, job_id: str) -> JobState | None:
        """GET /jobs/<id>."""
        try:
            response = await self._request_with_backoff(
                "GET",
                f"/jobs/{job_id}",
                max_retries=2,
                base_delay_seconds=0.2,
                max_delay_seconds=1.0,
                jitter_ratio=0.25,
            )
            if response.status_code == 404:
                self._note_request_success()
                return None
            response.raise_for_status()
            self._note_request_success()
            return self._to_job_state(response.json())
        except httpx.RequestError as exc:
            self._report_connection_issue("Session request failed", exc)
            return None
        except httpx.HTTPStatusError as exc:
            self._report_connection_issue("Session request failed", exc)
            return None

    async def _load_persisted_jobs(self) -> bool:
        """Load previously stored jobs from the backend database."""
        try:
            response = await self._request_with_backoff(
                "GET",
                "/jobs",
                max_retries=2,
                base_delay_seconds=0.2,
                max_delay_seconds=1.0,
                jitter_ratio=0.25,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception:  # pragma: no cover - UI fallback path
            return False

        items = payload.get("jobs", []) if isinstance(payload, dict) else []
        for raw in reversed(items):
            if isinstance(raw, dict) and "id" in raw:
                self._upsert_job(self._to_job_state(raw))
        self._jobs_loaded = True
        return True

    # ------------------------------------------------------------------
    # Model API
    # ------------------------------------------------------------------

    async def _fetch_available_models(self) -> dict[str, Any]:
        """Fetch model options from backend."""
        assert self.client is not None
        response = await self.client.get("/llm/models")
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise TypeError("invalid /llm/models payload")
        return payload

    async def _set_model(self, model_id: str) -> None:
        """Persist selected model ID through backend and hide picker."""
        if self._model_update_in_progress:
            return
        self._model_update_in_progress = True
        try:
            log = self.query_one("#log-output", ConversationLog)
            try:
                assert self.client is not None
                response = await self.client.post("/llm/model", json={"id": model_id})
                error: None = None
                if response.is_error:
                    try:
                        payload = response.json()
                    except ValueError:
                        try:
                            payload = json.loads(response.content.decode("utf-8-sig"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            payload: dict = {}
                    error = payload.get("error") if isinstance(payload, dict) else None
                if error == "unknown model ID":
                    log.write(
                        Text(
                            "That model is no longer configured. "
                            "Refreshing model choices.",
                            style=STATUS_COLOR,
                        ),
                        scroll_end=False,
                    )
                    await self._show_available_models()
                    return
                if isinstance(error, str) and error:
                    raise RuntimeError(error)
                response.raise_for_status()
            except Exception as exc:
                log.write(
                    styled("Failed to update model: ", str(exc), ERROR_COLOR),
                    scroll_end=False,
                )
                return

            await self._hide_model_picker()
            try:
                payload = await self._fetch_available_models()
                self._selected_model_name = next(
                    (
                        format_model_display_name(
                            str(model.get("model")),
                            provider=str(model.get("provider", "")),
                        )
                        for model in payload.get("models", [])
                        if isinstance(model, dict) and model.get("id") == model_id
                    ),
                    format_model_display_name(model_id),
                )
                self._selected_model_context_window = next(
                    (
                        model.get("context_window_tokens")
                        for model in payload.get("models", [])
                        if isinstance(model, dict) and model.get("id") == model_id
                    ),
                    None,
                )
                from textual.widgets import Label

                label = self.query_one("#answer-model", Label)
                if self._selected_model_name:
                    label.update(
                        Text.assemble(
                            ("model: ", MUTED_COLOR),
                            (self._selected_model_name, HIGHLIGHT),
                        )
                    )
                else:
                    label.update(Text("model: —", style=MUTED_COLOR))
            except Exception:
                self._selected_model_name = format_model_display_name(model_id)
            log.write(
                Text.assemble(
                    ("Model selection updated: ", f"bold {HIGHLIGHT}"),
                    (model_id, None),
                ),
                scroll_end=False,
            )

            if self._last_context_window_error_job_id:
                retry_job_id = self._last_context_window_error_job_id
                self._last_context_window_error_job_id = None
                log.write(
                    Text(
                        "Retrying failed request with larger context window...",
                        style=STATUS_COLOR,
                    ),
                    scroll_end=False,
                )
                await self._retry_failed_job(retry_job_id)
            elif self._last_failed_prompt:
                self._pending_retry_prompt = self._last_failed_prompt
                from ..ui.screens import ModelSwitchRetryScreen

                self.push_screen(
                    ModelSwitchRetryScreen(self._selected_model_name or model_id),
                    callback=self._on_retry_last_prompt_decision,
                )
        finally:
            self._model_update_in_progress = False

    # ------------------------------------------------------------------
    # MCP info
    # ------------------------------------------------------------------

    async def _show_mcp_info(self) -> None:
        """Fetch and render configured MCP servers and tools."""
        try:
            assert self.client is not None
            active_job_id = getattr(self, "active_job_id", None)
            params = {"job_id": active_job_id} if active_job_id else None
            response = await self.client.get("/mcp", params=params)
            response.raise_for_status()
            payload = response.json()

            servers = payload.get("servers", []) or []
            message = Text("MCP Servers\n")
            if not servers:
                message.append("- none\n")
            else:
                for server in servers:
                    name = server.get("name", "unknown")
                    message.append(f"- {name}\n")

            message.append("\nAvailable Tools\n")
            native_tools = sorted(
                (str(tool) for tool in payload.get("native_tools", []) or []),
                key=str.casefold,
            )
            server_tools = sorted(
                (server for server in servers if isinstance(server, dict)),
                key=lambda server: str(server.get("name", "")).casefold(),
            )
            if not native_tools and not any(
                server.get("tools") for server in server_tools
            ):
                message.append("- none\n")
            for tool in native_tools:
                message.append(f"- {tool} (Nexus)\n")
            for server in server_tools:
                server_name = str(server.get("name", "unknown"))
                for tool in sorted(
                    (str(tool) for tool in server.get("tools", []) or []),
                    key=str.casefold,
                ):
                    access = (
                        "subagent-only"
                        if server_name.casefold() == "nexus"
                        and tool in {"invoke_tool", "get_tool_details"}
                        else f"MCP {server_name}"
                    )
                    message.append(f"- {tool} ({access})\n")
            self._write_system_message(message)
        except Exception as exc:  # pragma: no cover - UI fallback path
            self._write_system_message(Text(f"Failed to load MCP info: {exc}"))

    # ------------------------------------------------------------------
    # HTTP retry / backoff
    # ------------------------------------------------------------------

    async def _request_with_backoff(
        self,
        method: str,
        path: str,
        *,
        max_retries: int,
        base_delay_seconds: float,
        max_delay_seconds: float,
        jitter_ratio: float,
    ) -> httpx.Response:
        """Issue HTTP requests with jittered exponential backoff for transport errors."""
        assert self.client is not None

        for attempt in range(max_retries + 1):
            try:
                return await self.client.request(method, path)
            except httpx.RequestError:
                if attempt >= max_retries:
                    raise
                await asyncio.sleep(
                    self._jittered_backoff_delay(
                        attempt=attempt,
                        base_delay_seconds=base_delay_seconds,
                        max_delay_seconds=max_delay_seconds,
                        jitter_ratio=jitter_ratio,
                    )
                )

        raise RuntimeError("unreachable retry state")

    @staticmethod
    def _jittered_backoff_delay(
        *,
        attempt: int,
        base_delay_seconds: float,
        max_delay_seconds: float,
        jitter_ratio: float,
    ) -> float:
        """Compute capped exponential backoff with multiplicative jitter."""
        backoff = min(max_delay_seconds, base_delay_seconds * (2**attempt))
        jitter = backoff * random.uniform(1.0 - jitter_ratio, 1.0 + jitter_ratio)
        return max(0.01, jitter)

    # ------------------------------------------------------------------
    # Connection state helpers
    # ------------------------------------------------------------------

    def _note_request_success(self) -> None:
        """Reset transient failure counter after a successful request."""
        self._consecutive_request_failures = 0

    def _report_connection_issue(self, prefix: str, exc: Exception) -> None:
        """Log backend issues without crashing background polling.

        ``prefix`` is plain text; the log entry is colored here.
        """
        self._consecutive_request_failures += 1

        threshold = self.settings.max_consecutive_failures_before_disconnect
        if threshold is not None and self._consecutive_request_failures < threshold:
            self._set_connection_status(
                f"Reconnecting ({self._consecutive_request_failures}/{threshold})"
            )
            self._update_status_hints()
            return

        self._set_connection_status(
            f"Disconnected [{ERROR_COLOR}]●[/{ERROR_COLOR}]"
        )
        if self._is_connected is not False:
            log = self.query_one("#log-output", ConversationLog)
            log.write(
                styled(
                    f"{prefix}: ",
                    f"{exc} (consecutive failures: "
                    f"{self._consecutive_request_failures})",
                    ERROR_COLOR,
                ),
                scroll_end=False,
            )
        self._is_connected = False
        self._update_status_hints()

    def _set_connection_status(self, text: str) -> None:
        """Render the backend status line with Rich styling."""
        plain_text = text.split(" [", 1)[0]
        self.sub_title = plain_text
        state = (plain_text, text)
        if state == self._rendered_connection_status:
            return
        status_label = self._safe_query_one("#connection-status")
        if status_label is not None:
            self._rendered_connection_status = state
            status_label.update(text)

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------

    def _to_job_state(self, payload: dict[str, Any]) -> JobState:
        """Normalize API payload into JobState."""
        raw_goal = payload.get("goal")
        if isinstance(raw_goal, str):
            try:
                raw_goal = json.loads(raw_goal)
            except (TypeError, ValueError):
                raw_goal: dict = {}
        return JobState(
            id=str(payload["id"]),
            status=str(payload.get("status", "unknown")),
            prompt=str(payload.get("prompt", "")),
            history=list(payload.get("history", [])),
            output=payload.get("output"),
            error=payload.get("error"),
            created_at=payload.get("created_at"),
            updated_at=payload.get("updated_at"),
            pending_question=payload.get("pending_question"),
            latest_request_tokens=payload.get("latest_request_tokens"),
            latest_request_estimated=payload.get("latest_request_estimated"),
            total_tokens=payload.get("total_tokens"),
            input_tokens=payload.get("input_tokens"),
            usage_estimated=payload.get("usage_estimated"),
            mode=str(payload.get("mode", "agent")),
            goal=dict(raw_goal) if isinstance(raw_goal, dict) else {},
            working_directory=payload.get("working_directory"),
        )
