from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from nexus_tui.app.app import NexusTUI


def _app() -> NexusTUI:
    return object.__new__(NexusTUI)


def _systemd_mocks(monkeypatch, tmp_path: Path, *, platform: str = "Linux"):
    unit = tmp_path / "user" / "nexus.service"
    service = tmp_path / "workspace" / "service.py"
    service.parent.mkdir()
    service.write_text("# backend")
    calls: list[list[str]] = []

    monkeypatch.setattr("nexus_tui.app.app.platform.system", lambda: platform)
    monkeypatch.setattr("nexus_tui.app.app.shutil.which", lambda _: "/usr/bin/systemctl")
    monkeypatch.setattr(NexusTUI, "_systemd_unit_path", staticmethod(lambda: unit))
    monkeypatch.setattr(NexusTUI, "_service_path", staticmethod(lambda: service))

    def run(args, **kwargs):
        calls.append(args[2:])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("nexus_tui.app.app.subprocess.run", run)
    return unit, calls


def test_service_install_start_restart_uninstall(monkeypatch, tmp_path):
    unit, calls = _systemd_mocks(monkeypatch, tmp_path)
    app = _app()

    assert "Installed and started" in app._manage_service("install")
    contents = unit.read_text()
    assert f"WorkingDirectory={tmp_path / 'workspace'}" in contents
    assert "ExecStart=" in contents and "service.py" in contents
    assert calls[-3:] == [
        ["daemon-reload"],
        ["enable", "--now", "nexus.service"],
        ["restart", "nexus.service"],
    ]

    app._manage_service("start")
    app._manage_service("restart")
    assert calls[-4:] == [
        ["show-environment"], ["start", "nexus.service"],
        ["show-environment"], ["restart", "nexus.service"],
    ]
    app._manage_service("uninstall")
    assert not unit.exists()
    assert calls[-3:] == [
        ["show-environment"],
        ["disable", "--now", "nexus.service"],
        ["daemon-reload"],
    ]


@pytest.mark.parametrize("platform", ["Windows", "Darwin"])
def test_unsupported_platform_does_not_change_unit(monkeypatch, tmp_path, platform):
    unit, calls = _systemd_mocks(monkeypatch, tmp_path, platform=platform)
    with pytest.raises(RuntimeError, match="require Linux with systemd"):
        _app()._manage_service("install")
    assert not unit.exists()
    assert calls == []


def test_systemctl_failure_does_not_write_unit(monkeypatch, tmp_path):
    unit, _ = _systemd_mocks(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "nexus_tui.app.app.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 1, "", "user manager unavailable"),
    )
    with pytest.raises(RuntimeError, match="user manager unavailable"):
        _app()._manage_service("install")
    assert not unit.exists()
