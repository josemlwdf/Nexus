"""Background worker manager for asynchronous job execution."""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import sys
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

from .agent.context import estimate_tokens
from .agent.mcp_client import MCPClientManager
from .agent.native_tool_client import NativeToolClient
from .database import (
    consume_steering_messages,
    finalize_job_or_continue,
    get_job,
    has_main_agent_model_request,
    record_active_task_result,
    record_model_request,
    stale_goal_warning_cleared,
    update_goal_contract,
    update_goal_contract_for_task,
    update_job,
    update_job_cancelled_direct,
    update_job_mode,
    update_model_request_usage,
    update_task_context,
)
from . import job_runtime
from .llm import (
    list_available_models,
    normalize_litellm_api_base,
    register_model_to_config,
    update_configured_model,
)
from .provider_logging import (
    provider_exception_chain,
    provider_request_context,
    sanitize_provider_error,
    suppress_provider_output,
)

BACKEND_LOG = logging.getLogger("nexus.backend")
MODEL_LOG = logging.getLogger("nexus.models")
_ACTION_VERBS = frozenset(
    {
        "commit",
        "push",
        "modify",
        "change",
        "update",
        "refactor",
        "implement",
        "fix",
        "investigate",
        "check",
        "run",
        "test",
        "revert",
        "delete",
        "remove",
        "add",
        "create",
        "move",
        "deploy",
        "perform",
        "execute",
        "build",
        "install",
        "configure",
        "setup",
    }
)

def _is_actionable_followup(text: str) -> bool:
    """True when the message looks like a concrete action goal, not a question."""
    tokens = set(re.findall(r"[a-z]+", text.casefold()))
    return bool(tokens & _ACTION_VERBS)

_PLAN_MODE_NATIVE_READ_ONLY = frozenset(
    {"get_capabilities", "get_tool_details", "read_files", "find_files", "list_dir", "search_text"}
)

def _deny_plan_mode_tool(_name: str, _arguments: dict[str, Any]) -> dict[str, str]:
    """Fail closed on write operations in Plan mode."""
    return {
        "error": "This operation is not allowed in Plan mode (read-only)",
        "error_code": "plan_mode_read_only",
    }

def _plan_mode_tool_executor(client: Any, name: str, arguments: dict[str, Any]) -> Any:
    """Allow only read-only native tool operations in Plan mode."""
    if name == "subagent_manage":
        return _deny_plan_mode_tool(name, arguments)
    if name not in _PLAN_MODE_NATIVE_READ_ONLY:
        return _deny_plan_mode_tool(name, arguments)
    return client.call_tool(name, arguments)


def configure_logging(config_path: str | None) -> None:
    """Write backend and model failures beside the active configuration."""
    directory = (
        Path(config_path).resolve().parent / "logs"
        if config_path
        else Path.cwd() / "logs"
    )
    directory.mkdir(parents=True, exist_ok=True)
    for logger, filename in ((BACKEND_LOG, "backend.log"), (MODEL_LOG, "models.log")):
        if not any(
            getattr(handler, "baseFilename", None)
            == str((directory / filename).resolve())
            for handler in logger.handlers
        ):
            handler = logging.FileHandler(directory / filename, encoding="utf-8")
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s %(message)s")
            )
            logger.addHandler(handler)
        logger.setLevel(logging.ERROR)

class JobWorkerManager:
    """Owns worker threads and a shared in-memory queue of job IDs."""

    def __init__(
        self,
        *,
        db_path: str,
        mcp_client: MCPClientManager,
        worker_count: int = 2,
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        llm_providers: list[dict[str, Any]] | None = None,
        selected_model: str | None = None,
        config_path: str | None = None,
        context_budget_tokens: int = 20000,
        model_request_budget_tokens: int | None = None,
        compaction_request_budget_tokens: int = 8000,
        task_context_budget_tokens: int = 4000,
        session_context_budget_tokens: int = 2000,
        tool_result_preview_chars: int = 8000,
        compaction_trigger_ratio: float = 0.8,
        overflow_compaction_retries: int = 1,
        agent_prompts: dict[str, str] | None = None,
        tool_instruction_modules: dict[str, str] | None = None,
    ) -> None:
        """Init function."""
        self.db_path = db_path
        self.mcp_client = mcp_client
        self.worker_count = max(1, worker_count)
        self.llm_model = llm_model
        self.llm_provider = llm_provider
        self.llm_providers = llm_providers or [
            {"provider": llm_provider, "model": llm_model}
        ]
        self.selected_model = selected_model
        self.config_path = config_path
        self.context_budget_tokens = context_budget_tokens
        self.model_request_budget_tokens = (
            model_request_budget_tokens or context_budget_tokens
        )
        self.compaction_request_budget_tokens = compaction_request_budget_tokens
        self.task_context_budget_tokens = task_context_budget_tokens
        self.session_context_budget_tokens = session_context_budget_tokens
        self.tool_result_preview_chars = tool_result_preview_chars
        self.compaction_trigger_ratio = compaction_trigger_ratio
        self.overflow_compaction_retries = overflow_compaction_retries
        if not agent_prompts and config_path is not None:
            # Keep the prompt source tied to the configured runtime even when
            # this manager is constructed outside the Flask app factory.
            from .prompts import load_agent_prompts, load_tool_instruction_modules

            agent_prompts = load_agent_prompts(config_path)
            if tool_instruction_modules is None:
                tool_instruction_modules = load_tool_instruction_modules(config_path)
        self.tool_instruction_modules = tool_instruction_modules or {}
        prompts: dict = {"agent": "", "plan": ""}
        if agent_prompts is not None:
            prompts.update(agent_prompts)
            legacy_main = agent_prompts.get("main_agent")
            if legacy_main and not prompts["agent"]:
                prompts["agent"] = legacy_main
        self.agent_prompts = prompts
        configure_logging(config_path)
        self._responsive: set[str] = set()
        self._autodiscovered: list[dict[str, Any]] = []
        self._autodiscovery_lock = threading.Lock()
        self._autodiscovery_started = False
        self._autodiscovery_start_lock = threading.Lock()
        self._progress_queues: dict[str, list[queue.Queue[dict[str, Any]]]] = {}
        self._progress_lock = threading.Lock()

        self._queue: queue.Queue[str] = queue.Queue()
        self._threads: list[threading.Thread] = []
        self._stop_event = threading.Event()

        self._scheduled: set[str] = set()
        self._scheduled_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._probe_start_lock = threading.Lock()
        self._probe_thread: threading.Thread | None = None
        self._cancel_events: dict[str, threading.Event] = {}
        self._conversation_mcp: dict[str, Any] = {}
        self._conversation_mcp_lock = threading.Lock()

    def close_conversation_mcp(self, job_id: str) -> None:
        """Close conversation mcp function."""
        with self._conversation_mcp_lock:
            client = self._conversation_mcp.pop(job_id, None)
        if client is not None and hasattr(client, "close"):
            client.close()

    def close_all_conversation_mcp(self) -> None:
        """Close all conversation mcp function."""
        with self._conversation_mcp_lock:
            job_ids = list(self._conversation_mcp)
        for job_id in job_ids:
            self.close_conversation_mcp(job_id)

    def _conversation_client(self, job: dict[str, Any]) -> Any:
        """Return a NativeToolClient for the job's workspace root."""
        with self._conversation_mcp_lock:
            client = self._conversation_mcp.get(job["id"])
            if client is None:
                client = NativeToolClient(
                    workspace_root=job.get("workspace_root") or ".",
                    session_id=job.get("id"),
                )
                self._conversation_mcp[job["id"]] = client
        return client

    def get_conversation_mcp(self, job_id: str) -> Any | None:
        """Get conversation mcp function."""
        with self._conversation_mcp_lock:
            return self._conversation_mcp.get(job_id)

    def cancel_job(self, job_id: str) -> bool:
        """Stop a job immediately: persist the stop, then kill its activity.

        The database row is written first with a direct connection so the
        caller observes ``cancelled`` as soon as this returns, regardless of
        what the single-writer queue is busy with. The cancel event is set and
        every registered process/handler for the job is torn down so an
        in-flight model call or tool subprocess cannot keep the session alive.
        """
        if not update_job_cancelled_direct(self.db_path, job_id):
            return False
        event = self._cancel_events.get(job_id)
        if event is not None:
            event.set()
        job_runtime.kill_job(job_id)
        self.publish_progress(
            job_id, {"type": "status", "status": "cancelled"}
        )
        self.close_conversation_mcp(job_id)
        return True

    def start(self) -> None:
        """Start worker threads for jobs submitted during this session."""
        if self._threads:
            return

        self._stop_event.clear()

        for index in range(self.worker_count):
            thread = threading.Thread(
                target=self._worker_loop,
                name=f"job-worker-{index + 1}",
                daemon=True,
            )
            thread.start()
            self._threads.append(thread)

    def ensure_model_probe_started(self) -> None:
        """Start provider health checks only when the model picker is used."""
        with self._probe_start_lock:
            if self._probe_thread and self._probe_thread.is_alive():
                return
            if self._stop_event.is_set():
                return
            self._probe_thread = threading.Thread(
                target=self._probe_loop, name="model-probe", daemon=True
            )
            self._probe_thread.start()
        self.start_autodiscovery()

    def start_autodiscovery(self) -> None:
        """Spawn one background thread per provider to discover models via /models endpoint."""
        with self._autodiscovery_start_lock:
            if self._autodiscovery_started:
                return
            if self._stop_event.is_set():
                return
            self._autodiscovery_started = True
            with self._model_lock:
                entries = list(self.llm_providers)

        for entry in entries:
            if not entry.get("base_url"):
                continue
            t = threading.Thread(
                target=self._discover_provider_models,
                args=(dict(entry),),
                name=f"autodiscovery-{entry.get('id', 'unknown')}",
                daemon=True,
            )
            t.start()

    def _discover_provider_models(self, entry: dict[str, Any]) -> None:
        """Fetch /models for one provider and add new models to _autodiscovered."""
        try:
            model_ids = list_available_models(
                base_url=entry["base_url"],
                api_key_env=entry.get("api_key_env", "OPENAI_API_KEY"),
                api_key=entry.get("api_key"),
                timeout_seconds=10.0,
            )
        except Exception:
            return

        with self._model_lock:
            configured_models = {e.get("model") for e in self.llm_providers}

        new_entries: list[dict[str, Any]] = []
        for model_id in model_ids:
            if model_id in configured_models:
                continue
            safe_model = (
                model_id.replace("/", "-").replace(":", "-").replace(".", "-")
            )
            ad_id = f"ad-{entry['id']}-{safe_model}"
            with self._autodiscovery_lock:
                if any(e["id"] == ad_id for e in self._autodiscovered):
                    continue
            new_entries.append(
                {
                    "id": ad_id,
                    "provider": entry["provider"],
                    "model": model_id,
                    "base_url": entry["base_url"],
                    "api_key": entry.get("api_key"),
                    "api_key_env": entry.get("api_key_env", "OPENAI_API_KEY"),
                    "autodiscovered": True,
                    "source_provider_id": entry["id"],
                    "label": f"{entry['provider']} / {model_id}",
                }
            )

        if new_entries:
            with self._autodiscovery_lock:
                self._autodiscovered.extend(new_entries)

    def get_autodiscovered_model(self, model_id: str) -> dict[str, Any] | None:
        """Return an autodiscovered entry by id, or None."""
        with self._autodiscovery_lock:
            return next(
                (e for e in self._autodiscovered if e["id"] == model_id), None
            )

    def is_autodiscovered(self, model_id: str) -> bool:
        """Return True if model_id refers to an in-memory autodiscovered model."""
        return self.get_autodiscovered_model(model_id) is not None

    def register_autodiscovered_model(self, model_id: str) -> bool:
        """Persist an autodiscovered model to config.json and promote it to configured."""
        with self._autodiscovery_lock:
            entry = next(
                (e for e in self._autodiscovered if e["id"] == model_id), None
            )
            if entry is None:
                return False
            self._autodiscovered = [
                e for e in self._autodiscovered if e["id"] != model_id
            ]
        # Config write and llm_providers update happen outside _autodiscovery_lock
        # to avoid holding it longer than needed.
        if self.config_path:
            register_model_to_config(config_path=self.config_path, entry=entry)
        with self._model_lock:
            if not any(e.get("id") == model_id for e in self.llm_providers):
                self.llm_providers.append(entry)
        return True

    def stop(self) -> None:
        """Stop worker threads cleanly."""
        self._stop_event.set()
        self.close_all_conversation_mcp()

        for _ in self._threads:
            self._queue.put("__STOP__")

        for thread in self._threads:
            thread.join(timeout=1)

        self._threads.clear()
        if self._probe_thread:
            self._probe_thread.join(timeout=1)
            self._probe_thread = None

    def enqueue(self, job_id: str) -> None:
        """Queue a job for asynchronous execution once."""
        with self._scheduled_lock:
            if job_id in self._scheduled:
                return
            self._scheduled.add(job_id)
        self._queue.put(job_id)

    def subscribe_progress(self, job_id: str) -> queue.Queue[dict[str, Any]]:
        """Subscribe progress function."""
        channel: queue.Queue[dict[str, Any]] = queue.Queue()
        with self._progress_lock:
            self._progress_queues.setdefault(job_id, []).append(channel)
        return channel

    def unsubscribe_progress(
        self, job_id: str, channel: queue.Queue[dict[str, Any]]
    ) -> None:
        """Unsubscribe progress function."""
        with self._progress_lock:
            channels = self._progress_queues.get(job_id, [])
            if channel in channels:
                channels.remove(channel)
            if not channels:
                self._progress_queues.pop(job_id, None)

    def publish_progress(self, job_id: str, event: dict[str, Any]) -> None:
        """Publish progress function."""
        with self._progress_lock:
            channels = list(self._progress_queues.get(job_id, []))
        for channel in channels:
            channel.put(event)

    def set_model_id(
        self, model_id: str, *, expected_current: str | None = None
    ) -> bool:
        """Update the configured entry used for future jobs.

        Accepts both configured and autodiscovered model IDs. Autodiscovered
        models are transiently added to llm_providers so the worker can use
        them without persisting to config — registration happens later when
        a job is actually submitted with this model.
        """
        # Resolve autodiscovered entry before acquiring _model_lock to avoid
        # a lock-order inversion with _autodiscovery_lock.
        ad_entry = self.get_autodiscovered_model(model_id)

        with self._model_lock:
            if expected_current is not None and self.selected_model != expected_current:
                return False
            selected = next(
                (item for item in self.llm_providers if item.get("id") == model_id),
                None,
            )
            if selected is None:
                if ad_entry is None:
                    raise ValueError("unknown model ID")
                # Transiently promote so the worker can build requests with it
                self.llm_providers.append(ad_entry)
                selected = ad_entry
            if self.config_path and not selected.get("autodiscovered"):
                update_configured_model(config_path=self.config_path, model_id=model_id)
            self.selected_model = model_id
            self.llm_model = selected["model"]
            self.llm_provider = selected["provider"]
            return True

    def get_model(self) -> str:
        """Read the active model while holding the configuration lock."""
        with self._model_lock:
            return self.llm_model

    def get_configured_models(self) -> tuple[list[dict[str, Any]], str | None]:
        """Read configured model choices and selected ID consistently.

        Availability probes are asynchronous and can be slow or transiently fail;
        they should not hide models that are present in the user's configuration.
        Returns configured models first (existing order), then autodiscovered models
        sorted by provider name then model name.
        """
        with self._model_lock:
            models: list = []
            for entry in self.llm_providers:
                item: dict = {
                    "id": entry["id"],
                    "provider": entry["provider"],
                    "model": entry["model"],
                    "label": f"{entry['provider']} / {entry['model']}",
                    "available": entry["id"] in self._responsive,
                }
                if "context_window_tokens" in entry:
                    item["context_window_tokens"] = entry["context_window_tokens"]
                models.append(item)
            selected = self.selected_model

        with self._autodiscovery_lock:
            ad_snapshot = list(self._autodiscovered)

        ad_sorted = sorted(
            ad_snapshot,
            key=lambda e: (e.get("provider", "").casefold(), e.get("model", "").casefold()),
        )
        for entry in ad_sorted:
            models.append(
                {
                    "id": entry["id"],
                    "provider": entry["provider"],
                    "model": entry["model"],
                    "label": entry.get("label", f"{entry['provider']} / {entry['model']}"),
                    "available": False,
                    "autodiscovered": True,
                }
            )

        return models, selected

    def is_model_responsive(self, model_id: str) -> bool:
        """Is model responsive function."""
        with self._model_lock:
            return model_id in self._responsive

    def _probe_model(self, entry: dict[str, Any]) -> bool:
        """Probe model function."""
        try:
            import litellm

            litellm.drop_params = True
            from litellm import completion

            # Ensure the Puter custom provider is registered before probing
            try:
                import agent_backend.app.puter_provider as _puter_prov
            except Exception:
                _puter_prov = None  # type: ignore[assignment]

            kwargs: dict[str, Any] = {
                "model": f"{entry['provider']}/{entry['model']}",
                "messages": [{"role": "user", "content": "Answer Literally with `OK`"}],
                "timeout": 10,
            }
            if entry.get("api_key") or entry.get("api_key_env"):
                kwargs["api_key"] = entry.get("api_key") or os.getenv(
                    entry["api_key_env"]
                )
            if entry.get("base_url"):
                # Skip forwarding the blocked Puter gateway URL — the custom
                # handler always uses /drivers/call and ignores api_base.
                _base = normalize_litellm_api_base(
                    provider=entry["provider"], base_url=entry["base_url"]
                )
                if not (
                    _puter_prov is not None
                    and _puter_prov.is_puter_blocked_base_url(_base)
                ):
                    kwargs["api_base"] = _base
            with suppress_provider_output():
                completion(**kwargs)
            return True
        except Exception as exc:
            key = entry.get("api_key") or (
                os.getenv(entry["api_key_env"]) if entry.get("api_key_env") else None
            )
            secrets = (key,) if key else ()
            MODEL_LOG.error(
                "model=%s provider=%s probe failed: %s: %s; request={%s}; exception_chain=%s",
                entry.get("id"),
                entry.get("provider"),
                type(exc).__name__,
                sanitize_provider_error(exc, secrets),
                provider_request_context(entry, 10, secrets),
                provider_exception_chain(exc, secrets),
            )
            return False

    def _probe_loop(self) -> None:
        """Probe every configured model and retry according to current availability."""
        while not self._stop_event.is_set():
            with self._model_lock:
                entries = deepcopy(self.llm_providers)
            for entry in entries:
                if self._stop_event.is_set():
                    return
                okay = self._probe_model(entry)
                with self._model_lock:
                    if okay:
                        self._responsive.add(entry["id"])
                    else:
                        self._responsive.discard(entry["id"])
            delay = 3600 if self._responsive else 180
            self._stop_event.wait(delay)

    def _worker_loop(self) -> None:
        """Worker loop function."""
        while not self._stop_event.is_set():
            job_id = self._queue.get()
            try:
                if job_id == "__STOP__":
                    return
                try:
                    self._run_job(job_id)
                except Exception:
                    BACKEND_LOG.exception(
                        "worker failed job_id=%s exception=%s",
                        job_id,
                        type(sys.exc_info()[1]).__name__,
                    )
                    job = get_job(self.db_path, job_id)
                    if job and job.get("status") == "running":
                        try:
                            update_job(
                                self.db_path,
                                job_id,
                                status="failed",
                                history=job["history"],
                                output=None,
                                error="backend_worker_error",
                            )
                        except Exception:
                            BACKEND_LOG.error(
                                "failed to record worker error job_id=%s", job_id
                            )
            finally:
                self._cancel_events.pop(job_id, None)
                with self._scheduled_lock:
                    self._scheduled.discard(job_id)
                if job_id != "__STOP__":
                    try:
                        job = get_job(self.db_path, job_id)
                        if job and job["status"] == "queued":
                            self.enqueue(job_id)
                    except Exception:
                        BACKEND_LOG.exception(
                            "failed to reschedule queued job_id=%s", job_id
                        )
                self._queue.task_done()

    def _run_job(self, job_id: str) -> None:
        """Run job function."""
        # LiteLLM is large and is only needed when a job actually runs.
        from .agent.loop import run_agent_loop

        cancel_event = threading.Event()
        self._cancel_events[job_id] = cancel_event
        job = get_job(self.db_path, job_id)
        if not job or job["status"] != "queued":
            return
        # Response ingress classifies every received turn before it is queued.
        # The worker always starts from the persisted active episode.
        if job.get("goal_contract", {}).get("status") == "blocked":
            resumed_contract = job["goal_contract"]
            resumed_contract.update(status="active", stop_reason=None, blockers=[])
            update_goal_contract(self.db_path, job_id, resumed_contract)
        update_job(
            self.db_path,
            job_id,
            status="running",
            history=job["history"],
            output="Job started.",
            error=None,
        )
        if (get_job(self.db_path, job_id) or {}).get("status") == "cancelled":
            # Stopped between the queue hand-off and this point; do not start.
            return
        conversation_mcp = self._conversation_client(job)

        history = job["history"]
        raw_task_context = job.get("task_context") or {}
        context_checkpoint = job.get("context_checkpoint", 0)
        active_task_id = (job.get("active_task") or {}).get("id")
        compiled_state = (job.get("active_task") or {}).get("compiled_state")
        from .agent.context import normalize_context

        task_context = normalize_context(raw_task_context)
        from .agent.task_intake import apply_spec_extras, is_greeting

        _conversational_start = (
            not (isinstance(compiled_state, dict) and compiled_state)
            and is_greeting(str(job.get("prompt") or ""))
        )
        # A freshly created job stores the canonical empty context (all fields
        # present but blank), so "no prior context" means every field is blank.
        _context_is_blank = not any(
            value for key, value in raw_task_context.items() if key != "workspace"
        )
        if not task_context["goal"] and _context_is_blank and not _conversational_start:
            # Only seed goal from prompt on brand-new tasks with no prior context.
            # If raw_task_context was non-empty, the model previously set (or cleared)
            # the goal and we must not overwrite it.  Greetings carry no task, so
            # they never seed a goal or write context.
            if isinstance(compiled_state, dict) and compiled_state:
                # The compiled (intent-rewritten) goal becomes the context goal so
                # the raw prompt is not re-sent as the goal on later turns.
                # Criteria stay in the compiled specification: seeding them here
                # would change when the evaluator short-circuits conversational turns.
                task_context["goal"] = str(
                    compiled_state.get("goal")
                    or compiled_state.get("objective")
                    or job.get("prompt", "")
                )
                apply_spec_extras(task_context, compiled_state)
            else:
                task_context["goal"] = job.get("prompt", "")
            update_task_context(
                self.db_path,
                job_id,
                task_context,
                context_checkpoint,
                expected_task_id=active_task_id,
            )

        def persist_context(value: dict[str, Any], checkpoint: int) -> None:
            """Persist context function."""
            nonlocal task_context, context_checkpoint, active_task_id
            update_task_context(
                self.db_path, job_id, value, checkpoint, expected_task_id=active_task_id
            )
            task_context, context_checkpoint = value, checkpoint

        def reload_task_context() -> tuple[dict[str, Any], int]:
            """Reload task context function."""
            nonlocal active_task_id, compiled_state
            fresh = get_job(self.db_path, job_id) or {}
            active_task_id = (fresh.get("active_task") or {}).get("id")
            compiled_state = (fresh.get("active_task") or {}).get("compiled_state")
            return (fresh.get("task_context") or {}, fresh.get("context_checkpoint", 0))

        def consume_and_classify(
            current_history: list[dict[str, Any]],
        ) -> list[dict[str, Any]]:
            """Consume queued steering and apply its compiled specifications."""
            return consume_steering_messages(self.db_path, job_id, current_history)

        # Per-task loop state for the zero-delta state-hash circuit breaker (Fix 3).
        last_evaluator_state_hash: str | None = None
        last_evaluated_task_id: str | None = None

        # Subagents launched by this job live in a job-scoped runtime state so
        # their task ids persist across turns and two concurrent jobs cannot
        # share a task manager. The sampling callback resolves the job's
        # current model lazily, so a mid-job model switch applies to new
        # subagents.
        from .agent.subagent_sampling import build_sampling_callback
        from .tools.lib.utils.subagents import runtime_scope

        def _job_sampling(system_prompt, messages, max_tokens):
            with self._model_lock:
                active = next(
                    (e for e in self.llm_providers if e.get("id") == self.selected_model),
                    None,
                ) or (self.llm_providers[0] if self.llm_providers else None)
            if active is None:
                raise RuntimeError("no_llm_provider_configured")
            return build_sampling_callback(active, cancel_event=cancel_event)(
                system_prompt, messages, max_tokens
            )

        def _task_state_provider() -> dict[str, Any] | None:
            fresh = get_job(self.db_path, job_id) or {}
            return (fresh.get("active_task") or {}).get("compiled_state")

        scope = runtime_scope(
            job_id=job_id,
            sampling_fn=_job_sampling,
            task_state_provider=_task_state_provider,
        )
        _subagent_state = scope.__enter__()
        job_runtime.register_job(job_id, cancel_event)
        job_runtime.register_cancel_handler(
            job_id, lambda: _subagent_state.cancel_all(reason="job_stopped")
        )
        job_token = job_runtime.set_job(job_id)

        try:
            while True:
                refreshed_job = get_job(self.db_path, job_id)
                if refreshed_job is not None:
                    job = refreshed_job
                    # A steering message may arrive after the prior loop has
                    # returned but before finalize_job_or_continue restarts it.
                    # Reload durable context at this boundary so the next model
                    # request cannot inherit the previous turn's local snapshot.
                    task_context = normalize_context(job.get("task_context") or {})
                    context_checkpoint = job.get("context_checkpoint", context_checkpoint)
                    active_task_id = (job.get("active_task") or {}).get("id")
                    compiled_state = (job.get("active_task") or {}).get("compiled_state")
                mode = job.get("mode", "agent")
                with self._model_lock:
                    model = self.llm_model
                    provider = self.llm_provider
                    providers = deepcopy(self.llm_providers)
                    selected_model = self.selected_model
                providers.sort(key=lambda item: item.get("id") != selected_model)
                turn_start_history_len = len(history)
                result: dict[str, Any] = run_agent_loop(
                    prompt=job["prompt"],
                    history=history,
                    model=model,
                    provider=provider,
                    llm_providers=providers,
                    mcp_tools=conversation_mcp.list_tools(history=history),
                    mcp_tool_schemas=conversation_mcp.tool_schemas(history=history),
                    tool_executor=(
                        lambda name, args: _plan_mode_tool_executor(
                            conversation_mcp, name, args
                        )
                    )
                    if mode == "plan"
                    else conversation_mcp.call_tool,
                    task_context=task_context,
                    compiled_state=compiled_state,
                    # job_id identifies the conversation for the session-scoped
                    # tool/instruction caches (never the shared repository path).
                    session_context={**(job.get("session_context") or {}), "job_id": job_id},
                    task_context_provider=reload_task_context,
                    context_checkpoint=context_checkpoint,
                    thinking_level=(
                        job.get("thinking_level")
                        if job.get("thinking_level_overridden")
                        else None
                    ),
                    first_main_request_pending=(
                        not has_main_agent_model_request(self.db_path, job_id)
                    ),
                    context_budget_tokens=self.context_budget_tokens,
                    model_request_budget_tokens=self.model_request_budget_tokens,
                    compaction_request_budget_tokens=self.compaction_request_budget_tokens,
                    compaction_trigger_ratio=self.compaction_trigger_ratio,
                    overflow_compaction_retries=self.overflow_compaction_retries,
                    task_context_budget_tokens=self.task_context_budget_tokens,
                    session_context_budget_tokens=self.session_context_budget_tokens,
                    tool_result_preview_chars=self.tool_result_preview_chars,
                    agent_prompt=self.agent_prompts.get(
                        job.get("mode", "agent"), self.agent_prompts["agent"]
                    ),
                    tool_instruction_modules=self.tool_instruction_modules,
                    mode=mode,
                    plan_path=str(
                        Path(job.get("workspace_root") or os.getcwd()) / "plan.md"
                    ),
                    plan_approval_callback=lambda selected_mode: update_job_mode(
                        self.db_path, job_id, selected_mode
                    ),
                    mode_provider=lambda: (get_job(self.db_path, job_id) or {}).get(
                        "mode", "agent"
                    ),
                    thinking_level_updater=(
                        lambda level: update_job(
                            self.db_path,
                            job_id,
                            status="running",
                            thinking_level=level,
                            update_thinking_level=True,
                            error=None,
                        )
                    ),
                    context_updater=persist_context,
                    cancellation_checker=cancel_event.is_set,
                    steering_message_consumer=consume_and_classify,
                    stale_goal_warning_state_provider=lambda: stale_goal_warning_cleared(
                        self.db_path, job_id
                    ),
                    model_request_recorder=lambda request: record_model_request(
                        self.db_path,
                        job_id,
                        request["model"],
                        {
                            key: value
                            for key, value in request.items()
                            if key != "request_type"
                        },
                        input_tokens=estimate_tokens(
                            request.get("messages", []),
                            model=request.get("model", "gpt-4o-mini"),
                            tools=request.get("tools") or None,
                        ),
                        request_type=request.get("request_type"),
                    ),
                    model_usage_recorder=lambda request_id, input_tokens, output_tokens, usage: (
                        update_model_request_usage(
                            self.db_path,
                            request_id,
                            input_tokens=input_tokens,
                            output_tokens=output_tokens,
                            usage=usage,
                        )
                    ),
                    history_updater=lambda current: update_job(
                        self.db_path, job_id, status="running", history=current, error=None
                    ),
                    progress_publisher=lambda event: self.publish_progress(job_id, event),
                    mcp_tool_schemas_provider=lambda msgs: conversation_mcp.tool_schemas(
                        history=msgs
                    ),
                )
                result_task_id = active_task_id

                successful_id = (
                    result.get("selected_model")
                    if result.get("status") == "completed"
                    and result.get("selected_model_fallback")
                    else None
                )
                if successful_id and successful_id != selected_model:
                    self.set_model_id(successful_id, expected_current=selected_model)

                status = result.get("status", "failed")
                if cancel_event.is_set():
                    # The user stopped this session. Skip mode changes, goal
                    # evaluation and any continuation: the run is over. If a new
                    # turn re-queued the job meanwhile, leave it to that run.
                    current = get_job(self.db_path, job_id) or {}
                    if current.get("status") not in {"queued", "completed", "failed"}:
                        finalize_job_or_continue(
                            self.db_path,
                            job_id,
                            status="cancelled",
                            history=result.get("history", history),
                            output="Stopped by user.",
                            error=None,
                            expected_task_id=result_task_id,
                        )
                    return
                if status == "mode_changed":
                    history = result.get("history", history)
                    update_job(
                        self.db_path, job_id, status="running", history=history, error=None
                    )
                    continue
                evaluation_job = get_job(self.db_path, job_id) or {}
                if (evaluation_job.get("active_task") or {}).get("id") != result_task_id:
                    # Steering started a new episode while this turn ran. The old
                    # episode was archived by start_task_episode, so its result
                    # must not be evaluated against the new specification.
                    history = evaluation_job.get("history", history)
                    continue
                contract = evaluation_job.get("goal_contract") or {}
                evaluation_task_id = result_task_id
                if status == "completed" and contract and mode == "agent":
                    from .agent.goals import (
                        compute_evaluator_state_hash,
                        configured_evaluation_entry,
                        evaluate_goal,
                    )

                    # Compute the number of tool calls this turn made.
                    turn_history = result.get("history", history)[turn_start_history_len:]
                    turn_tool_calls = sum(
                        len(msg.get("tool_calls") or [])
                        for msg in turn_history
                        if msg.get("role") == "assistant"
                    )
                    turn_output = result.get("output")
                    has_non_empty_output = isinstance(turn_output, str) and turn_output.strip()

                    # Reset circuit-breaker state when the active task changes.
                    if last_evaluated_task_id != evaluation_task_id:
                        last_evaluator_state_hash = None
                        last_evaluated_task_id = None

                    # Fix 1 — Orchestrator Short-Circuit for pure conversational / zero-tool turns.
                    # Conditions: 0 tool calls, non-empty text output, no pending work / blockers /
                    # acceptance_criteria / plan in task_context, no execution evidence, objective
                    # is not an actionable follow-up.
                    tc_for_check = evaluation_job.get("task_context") or {}
                    plan_value = tc_for_check.get("plan")
                    has_plan = bool(plan_value.strip() if isinstance(plan_value, str) else plan_value)
                    _is_conversational = (
                        turn_tool_calls == 0
                        and has_non_empty_output
                        and not has_plan
                        and not tc_for_check.get("acceptance_criteria")
                        and not tc_for_check.get("pending_work")
                        and not tc_for_check.get("blockers")
                        and not contract.get("pending_work")
                        and not contract.get("blockers")
                        and not _is_actionable_followup(contract.get("objective") or "")
                    )
                    if _is_conversational:
                        contract["status"] = "completed"
                        contract["stop_reason"] = None
                        contract["criteria"] = [
                            {**c, "status": "passed", "evidence": "Conversational short-circuit: assistant response delivered."}
                            for c in contract.get("criteria", [])
                        ]
                        if update_goal_contract_for_task(
                            self.db_path, job_id, evaluation_task_id, contract
                        ):
                            last_evaluator_state_hash = None
                            last_evaluated_task_id = None
                        # skip evaluate_goal entirely
                    else:
                        try:
                            # Fix 3 — Zero-Delta State-Hash Circuit Breaker.
                            current_state_hash = compute_evaluator_state_hash(
                                contract=contract,
                                task_context=evaluation_job.get("task_context"),
                                history=result.get("history", history)[
                                    (evaluation_job.get("active_task") or {}).get(
                                        "history_start_index", 0
                                    ):
                                ],
                            )
                            if (
                                last_evaluated_task_id == evaluation_task_id
                                and current_state_hash == last_evaluator_state_hash
                            ):
                                # State did not change since last evaluation — do not invoke LLM.
                                if turn_tool_calls == 0 and has_non_empty_output and not _is_actionable_followup(
                                    contract.get("objective") or ""
                                ):
                                    # Non-actionable, non-progressing: complete cleanly.
                                    contract["status"] = "completed"
                                    contract["stop_reason"] = None
                                    contract["criteria"] = [
                                        {**c, "status": "passed", "evidence": "Zero-delta short-circuit: assistant replied with no state change."}
                                        for c in contract.get("criteria", [])
                                    ]
                                    update_goal_contract_for_task(
                                        self.db_path, job_id, evaluation_task_id, contract
                                    )
                                else:
                                    # Stall: mark blocked to prevent an infinite loop.
                                    contract.update(
                                        status="blocked",
                                        stop_reason="evaluator_zero_delta_stall",
                                        blockers=["No state progress after goal evaluation retry."],
                                    )
                                    status = "blocked"
                                    update_goal_contract_for_task(
                                        self.db_path, job_id, evaluation_task_id, contract
                                    )
                            else:
                                record_active_task_result(
                                    self.db_path, job_id, evaluation_task_id, result.get("output")
                                )
                                evaluation_entry = configured_evaluation_entry(
                                    providers, result.get("selected_model")
                                )
                                evaluation_api_key = evaluation_entry.get("api_key")
                                if not evaluation_api_key and evaluation_entry.get("api_key_env"):
                                    evaluation_api_key = os.getenv(evaluation_entry["api_key_env"])
                                task_history_for_eval = result.get("history", history)[
                                    (evaluation_job.get("active_task") or {}).get(
                                        "history_start_index", 0
                                    ):
                                ]
                                evaluation = evaluate_goal(
                                    model=evaluation_entry["model"],
                                    provider=evaluation_entry["provider"],
                                    contract=contract,
                                    task_context=evaluation_job.get("task_context"),
                                    history=task_history_for_eval,
                                    turn_tool_call_count=turn_tool_calls,
                                    request_recorder=lambda request: record_model_request(
                                        self.db_path,
                                        job_id,
                                        request["model"],
                                        request,
                                        input_tokens=max(
                                            1,
                                            len(
                                                __import__("json").dumps(
                                                    request.get("messages", []), ensure_ascii=False
                                                )
                                            )
                                            // 4,
                                        ),
                                        request_type="goal_evaluator",
                                    ),
                                    usage_recorder=lambda request_id, input_tokens, output_tokens, usage: (
                                        update_model_request_usage(
                                            self.db_path,
                                            request_id,
                                            input_tokens=input_tokens,
                                            output_tokens=output_tokens,
                                            usage=usage,
                                        )
                                    ),
                                    api_key=evaluation_api_key,
                                    api_base=evaluation_entry.get("base_url"),
                                    cancellation_checker=cancel_event.is_set,
                                )
                                if evaluation.get("status") == "cancelled":
                                    finalize_job_or_continue(
                                        self.db_path,
                                        job_id,
                                        status="cancelled",
                                        history=result.get("history", history),
                                        output="Stopped by user.",
                                        error=None,
                                        expected_task_id=result_task_id,
                                    )
                                    return
                                # Update circuit-breaker state BEFORE mutating contract with eval
                                # results, so the next loop sees the same pre-eval contract hash.
                                last_evaluated_task_id = evaluation_task_id

                                latest_job = get_job(self.db_path, job_id) or {}
                                if (latest_job.get("active_task") or {}).get(
                                    "id"
                                ) != evaluation_task_id:
                                    history = latest_job.get("history", history)
                                    continue
                                contract["criteria"] = evaluation["criteria"]
                                contract["pending_work"] = evaluation["pending_work"]
                                contract["blockers"] = evaluation["blockers"]
                                # Store hash AFTER contract is mutated so next loop's pre-call
                                # hash (computed from the refreshed contract) matches it.
                                last_evaluator_state_hash = compute_evaluator_state_hash(
                                    contract=contract,
                                    task_context=evaluation_job.get("task_context"),
                                    history=task_history_for_eval,
                                )
                                if evaluation["complete"]:
                                    contract["status"] = "completed"
                                    contract["stop_reason"] = None
                                    if not update_goal_contract_for_task(
                                        self.db_path, job_id, evaluation_task_id, contract
                                    ):
                                        latest_job = get_job(self.db_path, job_id) or {}
                                        history = latest_job.get("history", history)
                                        continue
                                elif evaluation.get("awaiting_user_input"):
                                    # Fix 2 — awaiting_user_input: deliver the agent's question cleanly.
                                    contract["status"] = "completed"
                                    contract["stop_reason"] = "awaiting_user_input"
                                    if not update_goal_contract_for_task(
                                        self.db_path, job_id, evaluation_task_id, contract
                                    ):
                                        latest_job = get_job(self.db_path, job_id) or {}
                                        history = latest_job.get("history", history)
                                        continue
                                else:
                                    blockers = evaluation.get("blockers") or []
                                    if blockers:
                                        contract.update(
                                            status="blocked",
                                            stop_reason="evaluator_blocker",
                                            blockers=blockers,
                                        )
                                        status = "blocked"
                                        if not update_goal_contract_for_task(
                                            self.db_path, job_id, evaluation_task_id, contract
                                        ):
                                            latest_job = get_job(self.db_path, job_id) or {}
                                            history = latest_job.get("history", history)
                                            continue
                                    else:
                                        contract["status"] = "active"
                                        if not update_goal_contract_for_task(
                                            self.db_path, job_id, evaluation_task_id, contract
                                        ):
                                            latest_job = get_job(self.db_path, job_id) or {}
                                            history = latest_job.get("history", history)
                                            continue
                                        history = result.get("history", history)
                                        pending = "; ".join(
                                            str(item) for item in contract["pending_work"] if item
                                        )
                                        if not pending:
                                            pending: str = "The evidence does not yet establish that the request is complete. Continue working and verify the remaining criterion."
                                        history.append(
                                            {
                                                "role": "system",
                                                "content": f"Goal evaluation found unfinished work: {pending}. Continue the task, try a different approach or mark the issue as blocking, then provide a final response when evidence supports completion.",
                                            }
                                        )
                                        update_job(
                                            self.db_path,
                                            job_id,
                                            status="running",
                                            history=history,
                                            error=None,
                                        )
                                        continue
                        except Exception as exc:
                            latest_job = get_job(self.db_path, job_id) or {}
                            if (latest_job.get("active_task") or {}).get(
                                "id"
                            ) != evaluation_task_id:
                                history = latest_job.get("history", history)
                                continue
                            status: str = "failed"
                            result["output"] = None
                            result["error"] = f"goal_evaluation_failed:{type(exc).__name__}"
                            contract["stop_reason"] = "goal_evaluation_failed"
                            if not update_goal_contract_for_task(
                                self.db_path, job_id, evaluation_task_id, contract
                            ):
                                latest_job = get_job(self.db_path, job_id) or {}
                                history = latest_job.get("history", history)
                                continue
                elif status == "awaiting_input" and contract:
                    contract.update(
                        status="blocked",
                        stop_reason="awaiting_input",
                        blockers=[
                            (result.get("pending_question") or {}).get(
                                "question", "User input required"
                            )
                        ],
                    )
                    update_goal_contract_for_task(
                        self.db_path, job_id, evaluation_task_id, contract
                    )
                if status not in {"awaiting_input", "completed", "failed", "blocked", "cancelled"}:
                    status: str = "failed"

                if status == "completed":
                    fresh = get_job(self.db_path, job_id) or {}
                    if (
                        (fresh.get("active_task") or {}).get("id") != result_task_id
                    ):
                        # A new episode was started while this turn was in
                        # flight; the old episode's result is already archived
                        # by start_task_episode, so re-run against the new spec.
                        history = fresh.get("history", history)
                        continue
                should_continue, history = finalize_job_or_continue(
                    self.db_path,
                    job_id,
                    status=status,
                    history=result.get("history", history),
                    output=result.get("output"),
                    error=result.get("error"),
                    pending_question=result.get("pending_question"),
                    pending_tool_call_id=result.get("pending_tool_call_id"),
                    expected_task_id=result_task_id,
                )
                if should_continue:
                    continue

                with self._model_lock:
                    result_model = result.get("selected_model")
                    if status == "completed" and result_model:
                        self._responsive.add(result_model)
                    elif status == "failed":
                        for entry in providers:
                            model_id = entry.get("id")
                            if model_id:
                                self._responsive.discard(model_id)
                return
        finally:
            # Cancel any subagents still running and release the job scope.
            # Subagents never outlive the parent job, so none can keep
            # operating on the workspace after the job ends.
            _subagent_state.cancel_all(reason="parent_job_ended")
            scope.__exit__(None, None, None)
            job_runtime.reset_job(job_token)
            job_runtime.unregister_job(job_id)
