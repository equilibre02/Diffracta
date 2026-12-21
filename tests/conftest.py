"""Общие фикстуры pytest для изоляции тестов Diffracta от рабочего workspace/."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_diffracta_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Перенаправляет UI-сессии (AppTest) в изолированный tmp_path вместо C:\\ritveld\\workspace."""
    ui_ws = tmp_path / "_diffracta_ui_workspace"
    ui_ws.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DIFFRACTA_WORKSPACE_DIR", str(ui_ws))
    return ui_ws
