"""Фоновая проверка обновлений Diffracta через публичный GitHub Releases API.

Принципы:
- Только стандартная библиотека Python (0 сторонних зависимостей).
- 100% автономность: при пустом GITHUB_REPO или отсутствии сети приложение
  запускается мгновенно и работает без ошибок и задержек.
- Никогда не выбрасывает сетевые исключения наружу в UI.
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional

import core.version as version_mod

_SEMVER_RE: re.Pattern[str] = re.compile(
    r"^[vV]?(\d+)\.(\d+)(?:\.(\d+))?(?:[-+][A-Za-z0-9_.-]+)?$"
)
_REPO_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")

ALLOWED_GITHUB_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "api.github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "codeload.github.com",
    }
)
MAX_API_RESPONSE_BYTES: int = 2 * 1024 * 1024


def is_allowed_github_url(url: Optional[str]) -> bool:
    """Проверяет, что URL использует строго HTTPS и принадлежит allowlist-хостам GitHub."""
    if not isinstance(url, str):
        return False
    raw = url.strip()
    if not raw or any(ch.isspace() or ord(ch) < 32 for ch in raw):
        return False
    try:
        parsed = urllib.parse.urlparse(raw)
    except Exception:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_GITHUB_HOSTS:
        return False
    return True


def sanitize_github_url(url: Optional[str]) -> Optional[str]:
    """Возвращает очищенный URL, если он проходит is_allowed_github_url(), иначе None."""
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    return cleaned if is_allowed_github_url(cleaned) else None


@dataclass
class UpdateCheckResult:
    """Результат проверки наличия обновлений на GitHub Releases."""

    status: str  # "update_available" | "up_to_date" | "offline" | "unconfigured"
    current_version: str
    latest_version: Optional[str] = None
    release_url: Optional[str] = None
    release_notes: str = ""
    published_at: Optional[str] = None
    code_asset_url: Optional[str] = None
    portable_asset_url: Optional[str] = None
    checksums_url: Optional[str] = None
    error_message: str = ""


def parse_semver(tag: str) -> tuple[int, int, int]:
    """Разбирает строку версии (с опциональным префиксом 'v' и суффиксом '-rc1') в (major, minor, patch).

    Raises:
        ValueError: если строка не является корректным тегом SemVer.
    """
    if not isinstance(tag, str):
        raise ValueError(f"Некорректный тип версии: {type(tag).__name__}")
    raw = tag.strip()
    match = _SEMVER_RE.match(raw)
    if not match:
        raise ValueError(f"Некорректный формат версии: {tag!r}")
    major = int(match.group(1))
    minor = int(match.group(2))
    patch = int(match.group(3)) if match.group(3) is not None else 0
    return (major, minor, patch)


def is_newer_version(latest: str, current: str) -> bool:
    """Возвращает True, если версия `latest` строго новее `current` по SemVer."""
    try:
        return parse_semver(latest) > parse_semver(current)
    except ValueError:
        return False


def resolve_github_repo(repo: Optional[str] = None) -> str:
    """Возвращает корректный идентификатор репозитория `owner/repo` или пустую строку."""
    if repo is not None:
        candidate = str(repo).strip()
    else:
        env_val = os.environ.get("DIFFRACTA_GITHUB_REPO")
        candidate = env_val.strip() if env_val is not None else str(version_mod.GITHUB_REPO).strip()
    if not candidate or not _REPO_RE.match(candidate):
        return ""
    return candidate


def _extract_release_assets(payload: dict[str, Any]) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Извлекает проверенные HTTPS-ссылки на AppCode.zip, Portable.zip и SHA256SUMS.txt из JSON релиза GitHub.

    Fallback на произвольный zipball_url отключён в целях безопасности: для автообновления
    принимается только официальный ассет релиза `*AppCode*.zip`.
    """
    code_url: Optional[str] = None
    portable_url: Optional[str] = None
    checksums_url: Optional[str] = None

    assets = payload.get("assets")
    if isinstance(assets, list):
        for asset in assets:
            if not isinstance(asset, dict):
                continue
            name = str(asset.get("name") or "").strip()
            dl_url = sanitize_github_url(str(asset.get("browser_download_url") or ""))
            if not name or not dl_url:
                continue
            low = name.lower()
            if code_url is None and "appcode" in low and low.endswith(".zip"):
                code_url = dl_url
            elif portable_url is None and "portable" in low and low.endswith(".zip"):
                portable_url = dl_url
            elif checksums_url is None and low == "sha256sums.txt":
                checksums_url = dl_url

    return code_url, portable_url, checksums_url


def check_for_updates(
    repo: Optional[str] = None,
    current_version: Optional[str] = None,
    timeout: float = 2.5,
) -> UpdateCheckResult:
    """Синхронно проверяет последний релиз на GitHub Releases API (безопасно к офлайну)."""
    cur_ver = str(current_version or version_mod.APP_VERSION).strip()
    resolved_repo = resolve_github_repo(repo)
    if not resolved_repo:
        return UpdateCheckResult(
            status="unconfigured",
            current_version=cur_ver,
        )

    api_url = f"https://api.github.com/repos/{resolved_repo}/releases/latest"
    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"{version_mod.APP_NAME}/{cur_ver}",
        },
        method="GET",
    )

    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            geturl_fn = getattr(resp, "geturl", None)
            if callable(geturl_fn):
                final_url = geturl_fn()
                if isinstance(final_url, str) and final_url and not is_allowed_github_url(final_url):
                    return UpdateCheckResult(
                        status="offline",
                        current_version=cur_ver,
                        error_message=f"Небезопасный редирект GitHub API: {final_url!r}",
                    )
            try:
                raw_bytes = resp.read(MAX_API_RESPONSE_BYTES + 1)
            except TypeError:
                raw_bytes = resp.read()
            if len(raw_bytes) > MAX_API_RESPONSE_BYTES:
                return UpdateCheckResult(
                    status="offline",
                    current_version=cur_ver,
                    error_message="Превышен допустимый размер ответа GitHub API.",
                )
        payload = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(payload, dict):
            return UpdateCheckResult(
                status="offline",
                current_version=cur_ver,
                error_message="Неожиданный формат ответа GitHub API.",
            )
    except urllib.error.HTTPError as exc:
        return UpdateCheckResult(
            status="offline",
            current_version=cur_ver,
            error_message=f"HTTP {exc.code}: {exc.reason}",
        )
    except Exception as exc:
        return UpdateCheckResult(
            status="offline",
            current_version=cur_ver,
            error_message=str(exc),
        )

    tag_name = str(payload.get("tag_name") or "").strip()
    try:
        parsed_latest = parse_semver(tag_name)
    except ValueError as exc:
        return UpdateCheckResult(
            status="offline",
            current_version=cur_ver,
            error_message=str(exc),
        )

    latest_clean = f"{parsed_latest[0]}.{parsed_latest[1]}.{parsed_latest[2]}"
    code_url, portable_url, checksums_url = _extract_release_assets(payload)
    release_url = sanitize_github_url(str(payload.get("html_url") or "")) or (
        f"https://github.com/{resolved_repo}/releases/latest"
    )
    release_notes = str(payload.get("body") or "").strip()
    published_at_raw = str(payload.get("published_at") or "").strip()
    published_at = published_at_raw or None

    status = "update_available" if is_newer_version(tag_name, cur_ver) else "up_to_date"
    return UpdateCheckResult(
        status=status,
        current_version=cur_ver,
        latest_version=latest_clean,
        release_url=release_url,
        release_notes=release_notes,
        published_at=published_at,
        code_asset_url=code_url,
        portable_asset_url=portable_url,
        checksums_url=checksums_url,
    )


# ---------------------------------------------------------------------------
# Неблокирующий фоновый запуск (1 раз за запуск приложения)
# ---------------------------------------------------------------------------
_BG_LOCK = threading.Lock()
_BG_RESULT: Optional[UpdateCheckResult] = None
_BG_IN_FLIGHT: bool = False
_BG_REPO_CHECKED: Optional[str] = None


def get_cached_update_result() -> Optional[UpdateCheckResult]:
    """Потокобезопасно возвращает последний результат фоновой проверки обновлений."""
    with _BG_LOCK:
        return _BG_RESULT


def reset_background_update_cache() -> None:
    """Сбрасывает кэш фоновой проверки обновлений (для тестов и принудительной перепроверки)."""
    global _BG_RESULT, _BG_IN_FLIGHT, _BG_REPO_CHECKED
    with _BG_LOCK:
        _BG_RESULT = None
        _BG_IN_FLIGHT = False
        _BG_REPO_CHECKED = None


def start_background_update_check(
    repo: Optional[str] = None,
    current_version: Optional[str] = None,
    timeout: float = 2.5,
    force: bool = False,
) -> Optional[UpdateCheckResult]:
    """Запускает фоновую проверку обновлений в daemon-потоке без блокировки UI.

    При ненастроенном GITHUB_REPO мгновенно возвращает `status='unconfigured'`
    без создания потока и без сетевых обращений.
    """
    global _BG_RESULT, _BG_IN_FLIGHT, _BG_REPO_CHECKED
    cur_ver = str(current_version or version_mod.APP_VERSION).strip()
    resolved_repo = resolve_github_repo(repo)
    if not resolved_repo:
        res = UpdateCheckResult(status="unconfigured", current_version=cur_ver)
        with _BG_LOCK:
            _BG_RESULT = res
            _BG_REPO_CHECKED = ""
        return res

    with _BG_LOCK:
        if not force and _BG_REPO_CHECKED == resolved_repo:
            if _BG_RESULT is not None:
                return _BG_RESULT
            if _BG_IN_FLIGHT:
                return None
        _BG_IN_FLIGHT = True
        _BG_REPO_CHECKED = resolved_repo

    def _worker() -> None:
        global _BG_RESULT, _BG_IN_FLIGHT
        try:
            result = check_for_updates(
                repo=resolved_repo,
                current_version=cur_ver,
                timeout=timeout,
            )
        except Exception as exc:  # pragma: no cover - защитный барьер потока
            result = UpdateCheckResult(
                status="offline",
                current_version=cur_ver,
                error_message=str(exc),
            )
        with _BG_LOCK:
            _BG_RESULT = result
            _BG_IN_FLIGHT = False

    thread = threading.Thread(
        target=_worker,
        name="diffracta-update-check",
        daemon=True,
    )
    thread.start()
    return None
