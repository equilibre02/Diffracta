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
    r"^[vV]?(\d+)\.(\d+)(?:\.(\d+))?(?:-([A-Za-z0-9.-]+))?(?:\+[A-Za-z0-9.-]+)?$"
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
_ORIG_URLOPEN = urllib.request.urlopen


class _SafeGitHubRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Отклоняет любые HTTP-редиректы на не-HTTPS или неразрешённые хосты ДО отправки запроса."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Optional[urllib.request.Request]:
        resolved_url = urllib.parse.urljoin(req.full_url, str(newurl))
        if not is_allowed_github_url(resolved_url):
            raise urllib.error.URLError(
                f"Небезопасный редирект на неразрешённый адрес отклонён до перехода: {resolved_url!r}"
            )
        return super().redirect_request(req, fp, code, msg, headers, resolved_url)


def open_github_https_url(req: urllib.request.Request | str, timeout: float = 30.0) -> Any:
    """Открывает URL из allowlist GitHub с предварительной проверкой каждого HTTP-редиректа."""
    target_url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
    if not is_allowed_github_url(target_url):
        raise urllib.error.URLError(
            f"Недопустимый URL (разрешён только HTTPS с официальных хостов GitHub): {target_url!r}"
        )
    # Сохраняем совместимость с существующими тестами, подменяющими urllib.request.urlopen
    if urllib.request.urlopen is not _ORIG_URLOPEN:
        return urllib.request.urlopen(req, timeout=float(timeout))
    opener = urllib.request.build_opener(_SafeGitHubRedirectHandler())
    return opener.open(req, timeout=float(timeout))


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


def parse_semver_full(tag: str) -> tuple[int, int, int, tuple[str, ...]]:
    """Разбирает строку версии по SemVer 2.0.0 в `(major, minor, patch, prerelease_ids)`."""
    if not isinstance(tag, str):
        raise ValueError(f"Некорректный тип версии: {type(tag).__name__}")
    raw = tag.strip()
    match = _SEMVER_RE.match(raw)
    if not match:
        raise ValueError(f"Некорректный формат версии: {tag!r}")
    major = int(match.group(1))
    minor = int(match.group(2))
    patch = int(match.group(3)) if match.group(3) is not None else 0
    pre_raw = match.group(4)
    if pre_raw is not None:
        parts = pre_raw.split(".")
        if any(not p for p in parts):
            raise ValueError(f"Некорректный pre-release суффикс версии: {tag!r}")
        pre_ids = tuple(parts)
    else:
        pre_ids = ()
    return (major, minor, patch, pre_ids)


def parse_semver(tag: str) -> tuple[int, int, int]:
    """Разбирает строку версии (с опциональным префиксом 'v' и суффиксом '-rc1') в (major, minor, patch).

    Raises:
        ValueError: если строка не является корректным тегом SemVer.
    """
    major, minor, patch, _ = parse_semver_full(tag)
    return (major, minor, patch)


def _compare_prerelease(pre_a: tuple[str, ...], pre_b: tuple[str, ...]) -> int:
    """Сравнивает pre-release кортежи строго по SemVer 2.0.0 §11.4."""
    if not pre_a and not pre_b:
        return 0
    if not pre_a:
        return 1  # стабильный релиз > pre-release
    if not pre_b:
        return -1

    for a_tok, b_tok in zip(pre_a, pre_b):
        a_is_num = a_tok.isdigit()
        b_is_num = b_tok.isdigit()
        if a_is_num and b_is_num:
            ai, bi = int(a_tok), int(b_tok)
            if ai != bi:
                return 1 if ai > bi else -1
        elif a_is_num != b_is_num:
            # По SemVer 2.0.0 числовые идентификаторы имеют более низкий приоритет, чем алфавитно-цифровые
            return -1 if a_is_num else 1
        elif a_tok != b_tok:
            return 1 if a_tok > b_tok else -1

    if len(pre_a) != len(pre_b):
        return 1 if len(pre_a) > len(pre_b) else -1
    return 0


def compare_semver(ver_a: str, ver_b: str) -> int:
    """Сравнивает две версии SemVer 2.0.0: возвращает -1, 0 или +1."""
    a_maj, a_min, a_pat, a_pre = parse_semver_full(ver_a)
    b_maj, b_min, b_pat, b_pre = parse_semver_full(ver_b)
    if (a_maj, a_min, a_pat) != (b_maj, b_min, b_pat):
        return 1 if (a_maj, a_min, a_pat) > (b_maj, b_min, b_pat) else -1
    return _compare_prerelease(a_pre, b_pre)


def is_newer_version(latest: str, current: str, include_prerelease: bool = False) -> bool:
    """Возвращает True, если `latest` строго новее `current` по SemVer 2.0.0.

    Если `include_prerelease=False` (по умолчанию), стабильному пользователю
    (без pre-release в `current`) не предлагаются предварительные релизы (`1.1.0-alpha`, `1.1.0-rc1`).
    """
    try:
        _, _, _, lat_pre = parse_semver_full(latest)
        _, _, _, cur_pre = parse_semver_full(current)
        if not include_prerelease and lat_pre and not cur_pre:
            return False
        return compare_semver(latest, current) > 0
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
        with open_github_https_url(req, timeout=float(timeout)) as resp:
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
_BG_GENERATION: int = 0


def get_cached_update_result() -> Optional[UpdateCheckResult]:
    """Потокобезопасно возвращает последний результат фоновой проверки обновлений."""
    with _BG_LOCK:
        return _BG_RESULT


def reset_background_update_cache() -> None:
    """Сбрасывает кэш фоновой проверки обновлений (для тестов и принудительной перепроверки)."""
    global _BG_RESULT, _BG_IN_FLIGHT, _BG_REPO_CHECKED, _BG_GENERATION
    with _BG_LOCK:
        _BG_GENERATION += 1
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
    global _BG_RESULT, _BG_IN_FLIGHT, _BG_REPO_CHECKED, _BG_GENERATION
    cur_ver = str(current_version or version_mod.APP_VERSION).strip()
    resolved_repo = resolve_github_repo(repo)
    if not resolved_repo:
        res = UpdateCheckResult(status="unconfigured", current_version=cur_ver)
        with _BG_LOCK:
            _BG_GENERATION += 1
            _BG_RESULT = res
            _BG_IN_FLIGHT = False
            _BG_REPO_CHECKED = ""
        return res

    with _BG_LOCK:
        if not force and _BG_REPO_CHECKED == resolved_repo:
            if _BG_RESULT is not None:
                return _BG_RESULT
            if _BG_IN_FLIGHT:
                return None
        _BG_GENERATION += 1
        my_gen = _BG_GENERATION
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
            if _BG_GENERATION == my_gen:
                _BG_RESULT = result
                _BG_IN_FLIGHT = False

    thread = threading.Thread(
        target=_worker,
        name="diffracta-update-check",
        daemon=True,
    )
    thread.start()
    return None
