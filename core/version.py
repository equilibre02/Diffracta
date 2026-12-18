"""Единый источник метаданных и версии приложения Diffracta."""

from __future__ import annotations

import os

APP_NAME: str = "Diffracta"
APP_TAGLINE: str = "Полнопрофильный анализ порошковых рентгенограмм (GSAS-II)"
APP_VERSION: str = "1.0.0"
ENV_SCHEMA_VERSION: int = 1
GITHUB_REPO: str = os.environ.get("DIFFRACTA_GITHUB_REPO", "equilibre02/Diffracta").strip()
