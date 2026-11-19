"""Entrypoint behavior when imported by multiprocessing spawn."""

from __future__ import annotations

import runpy
from pathlib import Path

import agent_backend.app


SERVICE_PATH = Path(__file__).resolve().parents[1] / "service.py"


def test_spawn_main_import_does_not_create_app(monkeypatch) -> None:
    created: list[object] = []
    monkeypatch.setattr(agent_backend.app, "create_app", lambda: created.append(object()))

    namespace = runpy.run_path(str(SERVICE_PATH), run_name="__mp_main__")

    assert "app" not in namespace
    assert created == []


def test_normal_service_entrypoint_creates_and_runs_app(monkeypatch) -> None:
    calls: list[str] = []

    class FakeApp:
        def run(self, **kwargs) -> None:
            calls.append("run")

    app = FakeApp()
    monkeypatch.setattr(agent_backend.app, "create_app", lambda: app)

    namespace = runpy.run_path(str(SERVICE_PATH), run_name="__main__")

    assert namespace["app"] is app
    assert calls == ["run"]
