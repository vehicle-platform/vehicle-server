"""The defs version is a label: a slow git must not break what it labels."""

from __future__ import annotations

import subprocess

import pytest

import vehicle_server.defs as module


def test_a_git_timeout_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(cmd: list[str], **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd, 5)

    monkeypatch.setattr(subprocess, "run", slow)
    assert module.defs_version() == module._FALLBACK_VERSION_FILE.read_text().strip()
