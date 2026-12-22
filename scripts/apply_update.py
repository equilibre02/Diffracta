"""Безопасный автономный CLI-апдейтер кода приложения Diffracta.

Принципы:
- Только стандартная библиотека Python (без сторонних зависимостей).
- Строгий белый список обновляемых путей (MANAGED_FILES / MANAGED_DIRS).
- Жёсткий запрет на изменение env/, workspace/, data/, .git/, .update_backup/.
- Проверка SHA256, проверка совместимости ENV_SCHEMA_VERSION без exec(),
  автоматический бэкап, self-check импорта в отдельном подпроцессе и
  автоматический откат при любой ошибке.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.updater import (
    UpdateCheckResult,
    check_for_updates,
    is_allowed_github_url,
    is_newer_version,
    open_github_https_url,
    resolve_github_repo,
)

MANAGED_FILES: tuple[str, ...] = (
    "app.py",
    "README.md",
    "CHANGELOG.md",
    "LICENSE",
    "NOTICE",
    "environment.yml",
    "run.bat",
    "update.bat",
    "install.bat",
)

MANAGED_DIRS: tuple[str, ...] = (
    "core",
    "ui",
    ".streamlit",
    "docs",
    "scripts",
)

PROTECTED_DIRS: frozenset[str] = frozenset(
    {
        "env",
        "workspace",
        "data",
        ".git",
        ".update_backup",
    }
)

BACKUP_DIR_NAME: str = ".update_backup"
MAX_BACKUPS: int = 3
REQUIRED_BACKUP_MARKERS: tuple[str, ...] = ("core", "ui", "app.py")

MAX_CODE_ARCHIVE_BYTES: int = 50 * 1024 * 1024  # 50 МБ
MAX_CHECKSUMS_BYTES: int = 1 * 1024 * 1024  # 1 МБ
MAX_ZIP_FILES: int = 2000
MAX_ZIP_UNCOMPRESSED_BYTES: int = 150 * 1024 * 1024  # 150 МБ

SELF_CHECK_MODULES: tuple[str, ...] = (
    "core.version",
    "core.dron_parser",
    "core.gsas_engine",
    "core.exporter",
    "ui.styles",
    "ui.components",
    "ui.sidebar",
    "app",
)


class UpdateError(RuntimeError):
    """Контролируемая ошибка процесса обновления."""


def _safe_tag_fragment(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
    return cleaned or "unknown"


def compute_sha256(file_path: Path) -> str:
    """Вычисляет SHA256 файла потоково (без загрузки всего файла в ОЗУ)."""
    h = hashlib.sha256()
    with Path(file_path).open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def parse_sha256sums(content: str) -> dict[str, str]:
    """Разбирает файл SHA256SUMS.txt в словарь {lowercase_basename: sha256_hex}."""
    result: dict[str, str] = {}
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^([A-Fa-f0-9]{64})\s+\*?(.+)$", line)
        if not match:
            continue
        digest = match.group(1).lower()
        name = Path(match.group(2).strip()).name.lower()
        if name:
            result[name] = digest
    return result


def verify_archive_checksum(
    archive_path: Path,
    checksums_text: str,
    expected_name: Optional[str] = None,
    require_entry: bool = False,
) -> Optional[bool]:
    """Проверяет SHA256 архива по содержимому SHA256SUMS.txt.

    Возвращает True при совпадении, None если имя архива отсутствует и require_entry=False.
    Выбрасывает UpdateError при несовпадении или отсутствии обязательной записи.
    """
    sums = parse_sha256sums(checksums_text)
    candidates = [archive_path.name.lower()]
    if expected_name:
        candidates.insert(0, Path(expected_name).name.lower())

    expected_hash: Optional[str] = None
    matched_name: Optional[str] = None
    for cand in candidates:
        if cand in sums:
            expected_hash = sums[cand]
            matched_name = cand
            break

    if expected_hash is None:
        if require_entry:
            raise UpdateError(
                f"Имя архива '{archive_path.name}' не найдено в SHA256SUMS.txt."
            )
        return None

    actual_hash = compute_sha256(archive_path)
    if actual_hash != expected_hash:
        raise UpdateError(
            f"Несовпадение контрольной суммы SHA256 для '{matched_name}': "
            f"ожидалось {expected_hash}, получено {actual_hash}."
        )
    return True


def read_version_metadata(root_dir: Path) -> tuple[str, int]:
    """Безопасно извлекает (APP_VERSION, ENV_SCHEMA_VERSION) через AST/JSON без exec()."""
    root = Path(root_dir)
    app_version: Optional[str] = None
    env_schema: Optional[int] = None

    version_py = root / "core" / "version.py"
    if version_py.exists():
        try:
            tree = ast.parse(version_py.read_text(encoding="utf-8"), filename=str(version_py))
            for node in tree.body:
                target_name: Optional[str] = None
                val_node: Optional[ast.AST] = None
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    target_name = node.target.id
                    val_node = node.value
                elif (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                ):
                    target_name = node.targets[0].id
                    val_node = node.value

                if target_name == "APP_VERSION" and isinstance(val_node, ast.Constant) and isinstance(val_node.value, str):
                    app_version = val_node.value.strip()
                elif target_name == "ENV_SCHEMA_VERSION" and isinstance(val_node, ast.Constant) and isinstance(val_node.value, int):
                    env_schema = int(val_node.value)
        except Exception as exc:
            raise UpdateError(f"Не удалось прочитать метаданные версии из {version_py}: {exc}") from exc

    manifest_path = root / "release_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(manifest, dict):
                if app_version is None and isinstance(manifest.get("app_version"), str):
                    app_version = manifest["app_version"].strip()
                if env_schema is None and isinstance(manifest.get("env_schema_version"), int):
                    env_schema = int(manifest["env_schema_version"])
        except Exception:
            pass

    if app_version is None:
        app_version = "0.0.0"
    if env_schema is None:
        env_schema = 1
    return app_version, env_schema


def _safe_extract_zip(
    archive_path: Path,
    extract_dir: Path,
    max_files: int = MAX_ZIP_FILES,
    max_uncompressed_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES,
) -> Path:
    """Распаковывает ZIP во временную папку с защитой от Zip-Slip, симлинков и zip-bomb."""
    extract_root = Path(extract_dir).resolve()
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > int(max_files):
                raise UpdateError(
                    f"Слишком много файлов в архиве ({len(infos)} > {int(max_files)}): "
                    "возможная zip-бомба."
                )

            declared_total = 0
            for member in infos:
                mode = (member.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    raise UpdateError(f"Символические ссылки в архиве запрещены: {member.filename!r}")
                member_path = (extract_root / member.filename).resolve()
                if extract_root != member_path and extract_root not in member_path.parents:
                    raise UpdateError(f"Небезопасный путь в архиве (Zip-Slip): {member.filename!r}")
                declared_total += max(0, int(member.file_size))
                if declared_total > int(max_uncompressed_bytes):
                    raise UpdateError(
                        f"Превышен допустимый распакованный размер архива "
                        f"({declared_total} > {int(max_uncompressed_bytes)} байт): возможная zip-бомба."
                    )

            actual_total = 0
            for member in infos:
                member_path = (extract_root / member.filename).resolve()
                if member.is_dir():
                    member_path.mkdir(parents=True, exist_ok=True)
                    continue
                member_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src_f, member_path.open("wb") as dst_f:
                    while True:
                        chunk = src_f.read(65536)
                        if not chunk:
                            break
                        actual_total += len(chunk)
                        if actual_total > int(max_uncompressed_bytes):
                            raise UpdateError(
                                f"Превышен фактический распакованный размер архива "
                                f"(> {int(max_uncompressed_bytes)} байт): возможная zip-бомба."
                            )
                        dst_f.write(chunk)
    except zipfile.BadZipFile as exc:
        raise UpdateError(f"Повреждённый ZIP-архив: {archive_path}") from exc

    # Плоская структура (AppCode.zip)
    if (extract_root / "app.py").exists() or (extract_root / "core" / "version.py").exists():
        return extract_root

    # Вложенная корневая папка (например, релизный архив с одним верхним каталогом)
    subdirs = [p for p in extract_root.iterdir() if p.is_dir() and not p.name.startswith("__MACOSX")]
    if len(subdirs) == 1:
        sub = subdirs[0]
        if (sub / "app.py").exists() or (sub / "core" / "version.py").exists():
            return sub

    raise UpdateError(
        "В архиве не найдена структура Diffracta (отсутствуют app.py и core/version.py)."
    )


def _ignore_pycache(_directory: str, entries: list[str]) -> set[str]:
    return {e for e in entries if e == "__pycache__" or e.endswith((".pyc", ".pyo"))}


_BACKUP_STAMP_RE: re.Pattern[str] = re.compile(r"_(\d{8}_\d{6}(?:_\d{6})?)$")


def _backup_sort_key(backup_dir: Path) -> tuple[float, float, str]:
    """Возвращает хронологический ключ сортировки резервной копии (старые -> новые)."""
    meta_ts: Optional[float] = None
    meta_path = backup_dir / "backup_meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            created_raw = meta.get("created_at") if isinstance(meta, dict) else None
            if isinstance(created_raw, str) and created_raw.strip():
                meta_ts = datetime.fromisoformat(created_raw.strip()).timestamp()
        except Exception:
            meta_ts = None

    name_ts: Optional[float] = None
    match = _BACKUP_STAMP_RE.search(backup_dir.name)
    if match:
        stamp_str = match.group(1)
        fmt = "%Y%m%d_%H%M%S_%f" if len(stamp_str) > 15 else "%Y%m%d_%H%M%S"
        try:
            name_ts = datetime.strptime(stamp_str, fmt).timestamp()
        except Exception:
            name_ts = None

    try:
        mtime = float(backup_dir.stat().st_mtime)
    except OSError:
        mtime = 0.0

    if meta_ts is not None and name_ts is not None:
        primary_ts = max(meta_ts, name_ts) if abs(meta_ts - name_ts) < 2.0 else meta_ts
    elif meta_ts is not None:
        primary_ts = meta_ts
    elif name_ts is not None:
        primary_ts = name_ts
    else:
        primary_ts = mtime

    secondary_ts = name_ts if name_ts is not None else mtime
    return (primary_ts, secondary_ts, backup_dir.name)


def _is_valid_backup_meta_quick(backup_dir: Path) -> bool:
    """Быстрая проверка структуры бэкапа для _list_backups() без чтения всех файлов."""
    if not backup_dir.is_dir() or backup_dir.name.startswith(".tmp_"):
        return False
    meta_path = backup_dir / "backup_meta.json"
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(meta, dict):
        return False
    file_hashes = meta.get("file_hashes")
    if not isinstance(file_hashes, dict) or not file_hashes:
        return False
    backed_files = meta.get("backed_files")
    backed_dirs = meta.get("backed_dirs")
    if not isinstance(backed_files, list) or not isinstance(backed_dirs, list):
        return False
    for marker in REQUIRED_BACKUP_MARKERS:
        if not (backup_dir / marker).exists():
            return False
    return True


def verify_backup_integrity(backup_dir: Path) -> dict[str, Any]:
    """Полностью проверяет целостность бэкапа (backup_meta.json, ключевые маркеры и SHA-256 всех файлов)."""
    bdir = Path(backup_dir).resolve()
    if not bdir.is_dir():
        raise UpdateError(f"Папка резервной копии не найдена: {bdir}")
    if bdir.name.startswith(".tmp_"):
        raise UpdateError(f"Резервная копия незавершена (временный каталог): {bdir.name}")

    meta_path = bdir / "backup_meta.json"
    if not meta_path.is_file():
        raise UpdateError(f"Резервная копия повреждена (отсутствует backup_meta.json): {bdir.name}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise UpdateError(f"Не удалось прочитать backup_meta.json в {bdir.name}: {exc}") from exc

    if not isinstance(meta, dict):
        raise UpdateError(f"Некорректный формат backup_meta.json в {bdir.name}.")

    backed_files = meta.get("backed_files")
    backed_dirs = meta.get("backed_dirs")
    file_hashes = meta.get("file_hashes")
    if not isinstance(backed_files, list) or not isinstance(backed_dirs, list):
        raise UpdateError(f"В backup_meta.json отсутствуют списки backed_files/backed_dirs ({bdir.name}).")
    if not isinstance(file_hashes, dict) or not file_hashes:
        raise UpdateError(f"В backup_meta.json отсутствуют контрольные суммы SHA-256 ({bdir.name}).")

    for marker in REQUIRED_BACKUP_MARKERS:
        marker_path = bdir / marker
        if not marker_path.exists():
            raise UpdateError(
                f"Резервная копия {bdir.name} неполна: отсутствует обязательный элемент '{marker}'."
            )

    for fname in backed_files:
        if not (bdir / str(fname)).is_file():
            raise UpdateError(f"В резервной копии {bdir.name} отсутствует заявленный файл '{fname}'.")
    for dname in backed_dirs:
        if not (bdir / str(dname)).is_dir():
            raise UpdateError(f"В резервной копии {bdir.name} отсутствует заявленный каталог '{dname}'.")

    for rel_str, expected_sha in file_hashes.items():
        if not isinstance(rel_str, str) or not isinstance(expected_sha, str):
            raise UpdateError(f"Некорректная запись хэша в backup_meta.json ({bdir.name}).")
        fpath = (bdir / rel_str).resolve()
        if bdir not in fpath.parents or not fpath.is_file():
            raise UpdateError(f"Файл '{rel_str}' из backup_meta.json отсутствует в {bdir.name}.")
        actual_sha = compute_sha256(fpath)
        if actual_sha != expected_sha.lower():
            raise UpdateError(
                f"Повреждён файл '{rel_str}' в резервной копии {bdir.name}: "
                f"ожидался SHA-256 {expected_sha}, получен {actual_sha}."
            )

    return meta


def _list_backups(target_dir: Path) -> list[Path]:
    backup_root = Path(target_dir) / BACKUP_DIR_NAME
    if not backup_root.exists():
        return []
    dirs = [p for p in backup_root.iterdir() if _is_valid_backup_meta_quick(p)]
    return sorted(dirs, key=_backup_sort_key)


def prune_old_backups(target_dir: Path, keep: int = MAX_BACKUPS) -> None:
    """Удаляет старые бэкапы, оставляя не более `keep` последних."""
    backups = _list_backups(target_dir)
    if len(backups) <= keep:
        return
    for stale in backups[:-keep]:
        shutil.rmtree(stale, ignore_errors=True)


def create_backup(target_dir: Path, old_version: str) -> Path:
    """Атомарно создаёт резервную копию MANAGED_FILES и MANAGED_DIRS с SHA-256 манифестом.

    Копирование выполняется во временную папку `.tmp_backup_<ts>_<pid>`, затем записывается
    `backup_meta.json` с SHA-256 всех файлов, и только после этого каталог атомарно переименовывается.
    """
    target = Path(target_dir).resolve()
    backup_root = target / BACKUP_DIR_NAME
    backup_root.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    tmp_dir = backup_root / f".tmp_backup_{stamp}_{os.getpid()}"
    final_dir = backup_root / f"v{_safe_tag_fragment(old_version)}_{stamp}"
    tmp_dir.mkdir(parents=True, exist_ok=False)

    try:
        backed_files: list[str] = []
        backed_dirs: list[str] = []

        for fname in MANAGED_FILES:
            if fname in PROTECTED_DIRS:
                continue
            src = target / fname
            if src.is_file():
                shutil.copy2(src, tmp_dir / fname)
                backed_files.append(fname)

        for dname in MANAGED_DIRS:
            if dname in PROTECTED_DIRS:
                continue
            src_dir = target / dname
            if src_dir.is_dir():
                shutil.copytree(src_dir, tmp_dir / dname, ignore=_ignore_pycache)
                backed_dirs.append(dname)

        file_hashes: dict[str, str] = {}
        for item in sorted(tmp_dir.rglob("*")):
            if item.is_file() and item.name != "backup_meta.json":
                rel = item.relative_to(tmp_dir).as_posix()
                file_hashes[rel] = compute_sha256(item)

        required_markers = [m for m in REQUIRED_BACKUP_MARKERS if (tmp_dir / m).exists()]
        meta = {
            "schema_version": 2,
            "old_version": old_version,
            "created_at": datetime.now().isoformat(timespec="microseconds"),
            "backed_files": backed_files,
            "backed_dirs": backed_dirs,
            "required_markers": required_markers,
            "file_hashes": file_hashes,
        }
        (tmp_dir / "backup_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Атомарная публикация завершённого бэкапа
        os.replace(tmp_dir, final_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    prune_old_backups(target, keep=MAX_BACKUPS)
    return final_dir


def _should_defer_update_bat(defer_self_bat: Optional[bool] = None) -> bool:
    if defer_self_bat is not None:
        return bool(defer_self_bat)
    return os.name == "nt" and os.environ.get("DIFFRACTA_RUNNING_IN_UPDATE_BAT") == "1"


def restore_backup(
    target_dir: Path,
    backup_dir: Path,
    defer_self_bat: Optional[bool] = None,
) -> str:
    """Восстанавливает MANAGED_FILES и MANAGED_DIRS из бэкапа после полной проверки SHA-256."""
    target = Path(target_dir).resolve()
    bdir = Path(backup_dir).resolve()

    # 1. Сначала полная верификация целостности бэкапа ДО любых изменений в target_dir!
    verify_backup_integrity(bdir)
    defer_bat = _should_defer_update_bat(defer_self_bat)

    # 2. Копируем управляемые файлы (атомарно / с отложенным update.bat.new при запуске из update.bat)
    for fname in MANAGED_FILES:
        if fname in PROTECTED_DIRS:
            continue
        dst = target / fname
        src = bdir / fname
        if src.is_file():
            if fname == "update.bat" and defer_bat:
                shutil.copy2(src, target / "update.bat.new")
            else:
                tmp_dst = target / f".tmp_restore_{fname}_{os.getpid()}"
                shutil.copy2(src, tmp_dst)
                os.replace(tmp_dst, dst)
        elif dst.is_file():
            if fname == "update.bat" and defer_bat:
                continue
            dst.unlink(missing_ok=True)

    # 3. Заменяем управляемые каталоги только после предварительной подготовки staging-копии
    for dname in MANAGED_DIRS:
        if dname in PROTECTED_DIRS:
            continue
        dst_dir = target / dname
        src_dir = bdir / dname
        if src_dir.is_dir():
            tmp_stage = target / f".tmp_restore_{dname}_{os.getpid()}"
            if tmp_stage.exists():
                shutil.rmtree(tmp_stage, ignore_errors=True)
            shutil.copytree(src_dir, tmp_stage, ignore=_ignore_pycache)
            old_dir = target / f".tmp_old_{dname}_{os.getpid()}"
            if old_dir.exists():
                shutil.rmtree(old_dir, ignore_errors=True)
            if dst_dir.exists():
                os.replace(dst_dir, old_dir)
            try:
                os.replace(tmp_stage, dst_dir)
            except BaseException:
                if old_dir.exists() and not dst_dir.exists():
                    os.replace(old_dir, dst_dir)
                shutil.rmtree(tmp_stage, ignore_errors=True)
                raise
            finally:
                if old_dir.exists():
                    shutil.rmtree(old_dir, ignore_errors=True)
        elif dst_dir.exists():
            shutil.rmtree(dst_dir)

    restored_ver, _ = read_version_metadata(target)
    return restored_ver


def check_target_not_locked(target_dir: Path) -> None:
    """Проверяет, что управляемые файлы Diffracta доступны на запись и не заблокированы запущенной программой."""
    target = Path(target_dir).resolve()
    probe_paths: list[Path] = []
    for rel in ("app.py", "core/version.py", "ui/styles.py", "scripts/apply_update.py"):
        p = target / rel
        if p.is_file():
            probe_paths.append(p)
    for p in probe_paths:
        try:
            with p.open("r+b"):
                pass
        except PermissionError as exc:
            raise UpdateError(
                f"Файл '{p.relative_to(target)}' заблокирован другим процессом. "
                "Пожалуйста, закройте запущенное окно Diffracta / Streamlit и повторите обновление."
            ) from exc
        except OSError as exc:
            raise UpdateError(
                f"Нет доступа на запись к '{p.relative_to(target)}' ({exc}). "
                "Закройте Diffracta / Streamlit и проверьте права доступа к папке установки."
            ) from exc

    # Дополнительная проверка на Windows: попытка переименовать каталог core в самого себя не пройдёт,
    # если файл внутри удерживается открытым дескриптором с запретом переименования.
    if os.name == "nt":
        for dname in ("core", "ui"):
            dpath = target / dname
            if not dpath.is_dir():
                continue
            probe_dir = target / f".tmp_lockcheck_{dname}_{os.getpid()}"
            try:
                os.replace(dpath, probe_dir)
                os.replace(probe_dir, dpath)
            except PermissionError as exc:
                if probe_dir.exists() and not dpath.exists():
                    os.replace(probe_dir, dpath)
                raise UpdateError(
                    f"Каталог '{dname}/' занят запущенным процессом Diffracta / Streamlit. "
                    "Закройте окно программы Diffracta перед запуском update.bat."
                ) from exc
            except OSError:
                if probe_dir.exists() and not dpath.exists():
                    os.replace(probe_dir, dpath)


def _apply_managed_paths(
    source_root: Path,
    target_dir: Path,
    defer_self_bat: Optional[bool] = None,
) -> tuple[list[str], list[str]]:
    """Копирует в target_dir строго белый список MANAGED_FILES и MANAGED_DIRS.

    Если `defer_self_bat=True` (запуск из `update.bat` в Windows), новый `update.bat`
    записывается в `update.bat.new` для безопасной финализации после выхода Python.
    """
    src_root = Path(source_root)
    target = Path(target_dir).resolve()
    defer_bat = _should_defer_update_bat(defer_self_bat)
    updated_files: list[str] = []
    updated_dirs: list[str] = []

    for fname in MANAGED_FILES:
        if fname in PROTECTED_DIRS:
            continue
        src = src_root / fname
        if src.is_file():
            if fname == "update.bat" and defer_bat:
                shutil.copy2(src, target / "update.bat.new")
                updated_files.append("update.bat.new")
            else:
                tmp_dst = target / f".tmp_upd_{fname}_{os.getpid()}"
                shutil.copy2(src, tmp_dst)
                os.replace(tmp_dst, target / fname)
                updated_files.append(fname)

    for dname in MANAGED_DIRS:
        if dname in PROTECTED_DIRS:
            continue
        src_dir = src_root / dname
        if src_dir.is_dir():
            dst_dir = target / dname
            tmp_stage = target / f".tmp_upd_{dname}_{os.getpid()}"
            if tmp_stage.exists():
                shutil.rmtree(tmp_stage, ignore_errors=True)
            shutil.copytree(src_dir, tmp_stage, ignore=_ignore_pycache)
            old_dir = target / f".tmp_old_{dname}_{os.getpid()}"
            if old_dir.exists():
                shutil.rmtree(old_dir, ignore_errors=True)
            if dst_dir.exists():
                os.replace(dst_dir, old_dir)
            try:
                os.replace(tmp_stage, dst_dir)
            except BaseException:
                if old_dir.exists() and not dst_dir.exists():
                    os.replace(old_dir, dst_dir)
                shutil.rmtree(tmp_stage, ignore_errors=True)
                raise
            finally:
                if old_dir.exists():
                    shutil.rmtree(old_dir, ignore_errors=True)
            updated_dirs.append(dname)

    return updated_files, updated_dirs


def run_self_check(target_dir: Path, python_exe: Path) -> tuple[bool, str]:
    """Выполняет проверку импорта обновлённых модулей (и PyArrow + GSAS-II для полной установки) в подпроцессе."""
    target = Path(target_dir).resolve()
    py = Path(python_exe)
    modules_to_check: list[str] = []
    for mod in SELF_CHECK_MODULES:
        rel_py = target / (mod.replace(".", "/") + ".py")
        rel_pkg = target / mod.replace(".", "/") / "__init__.py"
        if mod in ("core.version", "app") or rel_py.exists() or rel_pkg.exists():
            modules_to_check.append(mod)

    check_parts = ["import " + ", ".join(modules_to_check)]
    if (target / "core" / "gsas_engine.py").is_file():
        check_parts.append("import pyarrow")
        check_parts.append("from core.gsas_engine import load_gsasii_scriptable; load_gsasii_scriptable()")
    check_script = "; ".join(check_parts)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(target)
    env["PYTHONIOENCODING"] = "utf-8"
    if os.name == "nt":
        lib_bin = py.parent / "Library" / "bin"
        if lib_bin.exists():
            cur_path = env.get("PATH", "")
            if str(lib_bin) not in cur_path.split(os.pathsep):
                env["PATH"] = str(lib_bin) + os.pathsep + cur_path

    proc = subprocess.run(
        [str(py), "-c", check_script],
        cwd=str(target),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    if proc.returncode == 0:
        return True, ""
    output = (proc.stderr or proc.stdout or f"Код возврата {proc.returncode}").strip()
    return False, output


def _download_file(
    url: str,
    dest_path: Path,
    user_agent: str,
    timeout: float = 30.0,
    max_bytes: int = MAX_CODE_ARCHIVE_BYTES,
) -> Path:
    """Безопасно скачивает файл с проверкой HTTPS + allowlist хостов GitHub (до и после редиректов) и лимита размера."""
    if not is_allowed_github_url(url):
        raise UpdateError(
            f"Недопустимый URL загрузки (разрешён только HTTPS с официальных хостов GitHub): {url!r}"
        )

    req = urllib.request.Request(
        url,
        headers={"User-Agent": user_agent},
        method="GET",
    )
    dest = Path(dest_path)
    try:
        resp_cm = open_github_https_url(req, timeout=timeout)
    except urllib.error.URLError as exc:
        raise UpdateError(f"Ошибка загрузки {url!r}: {exc}") from exc
    with resp_cm as resp:
        geturl_fn = getattr(resp, "geturl", None)
        if callable(geturl_fn):
            final_url = geturl_fn()
            if isinstance(final_url, str) and final_url and not is_allowed_github_url(final_url):
                raise UpdateError(
                    f"Редирект при загрузке на неразрешённый адрес отклонён: {final_url!r}"
                )

        headers = getattr(resp, "headers", None)
        if headers is not None:
            cl_raw = headers.get("Content-Length") if hasattr(headers, "get") else None
            if cl_raw is not None:
                try:
                    if int(cl_raw) > int(max_bytes):
                        raise UpdateError(
                            f"Размер удалённого файла ({int(cl_raw)} байт) превышает лимит {int(max_bytes)} байт."
                        )
                except ValueError:
                    pass

        total_written = 0
        try:
            with dest.open("wb") as out_f:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > int(max_bytes):
                        raise UpdateError(
                            f"Превышен максимальный размер загрузки ({int(max_bytes)} байт) для {url!r}."
                        )
                    out_f.write(chunk)
        except BaseException:
            dest.unlink(missing_ok=True)
            raise
    return dest


def apply_update_from_archive(
    archive_path: Path,
    target_dir: Path,
    python_exe: Path,
    checksums_text: Optional[str] = None,
    expected_archive_name: Optional[str] = None,
    require_checksum_entry: bool = False,
    portable_url: Optional[str] = None,
    defer_self_bat: Optional[bool] = None,
) -> dict[str, Any]:
    """Выполняет полный безопасный цикл обновления из локального ZIP-архива.

    Включает проверку SHA256, ENV_SCHEMA_VERSION, проверку блокировки файлов,
    атомарный бэкап, замену MANAGED_PATHS (с отложенной заменой update.bat),
    self-check подпроцессом и автоматический откат при сбое.
    """
    archive = Path(archive_path)
    target = Path(target_dir).resolve()
    if not archive.is_file():
        raise UpdateError(f"Файл архива обновления не найден: {archive}")
    if not target.is_dir():
        raise UpdateError(f"Целевая директория не найдена: {target}")

    local_ver, local_schema = read_version_metadata(target)

    if checksums_text is not None:
        verify_archive_checksum(
            archive_path=archive,
            checksums_text=checksums_text,
            expected_name=expected_archive_name,
            require_entry=require_checksum_entry,
        )
    elif require_checksum_entry:
        raise UpdateError("Требуется обязательная проверка контрольной суммы SHA256SUMS.txt.")

    with tempfile.TemporaryDirectory(prefix="diffracta_upd_") as tmp_dir:
        extracted_root = _safe_extract_zip(archive, Path(tmp_dir))
        incoming_ver, incoming_schema = read_version_metadata(extracted_root)

        if incoming_schema > local_schema:
            portable_hint = portable_url or f"Diffracta-v{incoming_ver}-Windows-Portable.zip"
            raise UpdateError(
                f"Обновление v{incoming_ver} требует схему окружения ENV_SCHEMA_VERSION={incoming_schema} "
                f"(текущая: {local_schema}). Автообновление только кода невозможно — "
                f"скачайте полную портативную сборку: {portable_hint}"
            )

        check_target_not_locked(target)
        backup_dir = create_backup(target, old_version=local_ver)

        try:
            updated_files, updated_dirs = _apply_managed_paths(
                extracted_root,
                target,
                defer_self_bat=defer_self_bat,
            )
            ok, err_log = run_self_check(target, python_exe=python_exe)
            if not ok:
                restored_ver = restore_backup(target, backup_dir, defer_self_bat=defer_self_bat)
                raise UpdateError(
                    f"Проверка импорта (self-check) после обновления не пройдена — "
                    f"выполнен автоматический откат к v{restored_ver}.\nДетали:\n{err_log}"
                )
        except UpdateError:
            raise
        except BaseException as exc:
            restored_ver = restore_backup(target, backup_dir, defer_self_bat=defer_self_bat)
            if not isinstance(exc, Exception):
                raise
            raise UpdateError(
                f"Сбой при применении/проверке обновления (выполнен автоматический откат к v{restored_ver}): {exc}"
            ) from exc

    return {
        "old_version": local_ver,
        "new_version": incoming_ver,
        "backup_dir": backup_dir,
        "updated_files": updated_files,
        "updated_dirs": updated_dirs,
    }


def rollback_latest(target_dir: Path) -> tuple[str, Path]:
    """Выполняет ручной откат к последнему сохранённому бэкапу из .update_backup/."""
    backups = _list_backups(target_dir)
    if not backups:
        raise UpdateError(f"В {Path(target_dir) / BACKUP_DIR_NAME} нет сохранённых резервных копий.")
    latest = backups[-1]
    restored_ver = restore_backup(target_dir, latest)
    return restored_ver, latest


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Безопасное обновление кода Diffracta (с проверкой SHA256, бэкапом и автооткатом)."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--check-only", action="store_true", help="Только проверить наличие новой версии.")
    mode_group.add_argument("--zip", dest="zip_path", type=str, default=None, help="Путь к локальному архиву обновления (.zip).")
    mode_group.add_argument("--rollback", action="store_true", help="Откатить код к последнему сохранённому бэкапу.")
    parser.add_argument("--repo", type=str, default=None, help="Репозиторий GitHub в формате owner/repo.")
    parser.add_argument("--checksums", type=str, default=None, help="Путь к локальному файлу SHA256SUMS.txt.")
    parser.add_argument("--target-dir", type=str, default=str(PROJECT_ROOT), help="Целевая папка установки Diffracta.")
    parser.add_argument("--python", dest="python_exe", type=str, default=sys.executable, help="Интерпретатор Python для self-check.")
    parser.add_argument("--yes", action="store_true", help="Неинтерактивный режим без подтверждения.")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    args = _build_arg_parser().parse_args(argv)
    target_dir = Path(args.target_dir).resolve()
    python_exe = Path(args.python_exe)

    try:
        # 0. Режим --check-only обрабатывается ДО любых записей/бэкапов/распаковок
        if args.check_only:
            local_ver, _ = read_version_metadata(target_dir)
            resolved_repo = resolve_github_repo(args.repo)
            if not resolved_repo:
                print(
                    "[Diffracta] Репозиторий GitHub для автообновлений не настроен "
                    "(задайте --repo owner/repo или переменную DIFFRACTA_GITHUB_REPO)."
                )
                return 0
            info_chk: UpdateCheckResult = check_for_updates(
                repo=resolved_repo,
                current_version=local_ver,
                timeout=5.0,
            )
            if info_chk.status == "offline":
                print(f"[Diffracta] Не удалось связаться с GitHub Releases ({info_chk.error_message}).")
                return 1
            if info_chk.status == "up_to_date":
                print(f"[Diffracta] Установлена актуальная версия v{local_ver}.")
                return 0
            if info_chk.status == "update_available" and info_chk.latest_version:
                print(f"[Diffracta] Доступно обновление: v{local_ver} -> v{info_chk.latest_version}")
                if info_chk.release_url:
                    print(f"  Релиз: {info_chk.release_url}")
                return 0
            print(f"[Diffracta] Статус проверки обновлений: {info_chk.status}.")
            return 0

        # 1. Ручной откат к последнему бэкапу
        if args.rollback:
            restored_ver, backup_used = rollback_latest(target_dir)
            print(f"[Diffracta] Откат выполнен успешно: восстановлена v{restored_ver} (из {backup_used.name}).")
            return 0

        local_ver, _ = read_version_metadata(target_dir)

        # 2. Локальное обновление из --zip (офлайн-режим и автотесты)
        if args.zip_path:
            zip_file = Path(args.zip_path).resolve()
            checksums_text: Optional[str] = None
            require_entry = False
            if args.checksums:
                csum_path = Path(args.checksums).resolve()
                if not csum_path.is_file():
                    raise UpdateError(f"Файл контрольных сумм не найден: {csum_path}")
                checksums_text = csum_path.read_text(encoding="utf-8")
                require_entry = True

            if not args.yes:
                ans = input(f"Обновить Diffracta ({target_dir}) из {zip_file.name}? [y/N]: ").strip().lower()
                if ans not in ("y", "yes", "д", "да"):
                    print("[Diffracta] Обновление отменено пользователем.")
                    return 0

            res = apply_update_from_archive(
                archive_path=zip_file,
                target_dir=target_dir,
                python_exe=python_exe,
                checksums_text=checksums_text,
                expected_archive_name=zip_file.name,
                require_checksum_entry=require_entry,
            )
            print(
                f"[Diffracta] Обновлено: v{res['old_version']} -> v{res['new_version']} "
                f"(бэкап: {res['backup_dir'].name})."
            )
            return 0

        # 3. Проверка / обновление через GitHub Releases API
        resolved_repo = resolve_github_repo(args.repo)
        if not resolved_repo:
            print(
                "[Diffracta] Репозиторий GitHub для автообновлений не настроен "
                "(задайте --repo owner/repo или переменную DIFFRACTA_GITHUB_REPO)."
            )
            return 0 if args.check_only else 1

        info: UpdateCheckResult = check_for_updates(
            repo=resolved_repo,
            current_version=local_ver,
            timeout=5.0,
        )
        if info.status == "offline":
            print(f"[Diffracta] Не удалось связаться с GitHub Releases ({info.error_message}).")
            return 1
        if info.status == "up_to_date":
            print(f"[Diffracta] Установлена актуальная версия v{local_ver}.")
            return 0
        if info.status != "update_available" or not info.latest_version:
            print(f"[Diffracta] Статус проверки обновлений: {info.status}.")
            return 0

        print(f"[Diffracta] Доступно обновление: v{local_ver} -> v{info.latest_version}")
        if info.release_url:
            print(f"  Релиз: {info.release_url}")
        if args.check_only:
            return 0

        if not info.code_asset_url:
            raise UpdateError(
                "В релизе на GitHub отсутствует официальный архив кода (*AppCode*.zip) — "
                "автоматическое обновление отменено."
            )
        if not info.checksums_url:
            raise UpdateError(
                "В релизе на GitHub отсутствует файл контрольных сумм SHA256SUMS.txt — "
                "сетевое обновление без верификации SHA-256 запрещено."
            )

        if not args.yes:
            ans = input(
                f"Скачать и установить Diffracta v{info.latest_version} "
                "(env/, workspace/ и data/ не затрагиваются)? [y/N]: "
            ).strip().lower()
            if ans not in ("y", "yes", "д", "да"):
                print("[Diffracta] Обновление отменено пользователем.")
                return 0

        ua = f"Diffracta/{local_ver}"
        with tempfile.TemporaryDirectory(prefix="diffracta_dl_") as dl_dir:
            dl_root = Path(dl_dir)
            asset_name = Path(info.code_asset_url.split("?", 1)[0]).name or f"Diffracta-v{info.latest_version}-AppCode.zip"
            if not asset_name.lower().endswith(".zip"):
                asset_name += ".zip"
            archive_file = _download_file(
                info.code_asset_url,
                dl_root / asset_name,
                user_agent=ua,
                max_bytes=MAX_CODE_ARCHIVE_BYTES,
            )

            csum_file = _download_file(
                info.checksums_url,
                dl_root / "SHA256SUMS.txt",
                user_agent=ua,
                max_bytes=MAX_CHECKSUMS_BYTES,
            )
            csum_text = csum_file.read_text(encoding="utf-8", errors="replace")

            res = apply_update_from_archive(
                archive_path=archive_file,
                target_dir=target_dir,
                python_exe=python_exe,
                checksums_text=csum_text,
                expected_archive_name=asset_name,
                require_checksum_entry=True,
                portable_url=info.portable_asset_url or info.release_url,
            )

        print(
            f"[Diffracta] Обновлено: v{res['old_version']} -> v{res['new_version']} "
            f"(бэкап: {res['backup_dir'].name})."
        )
        return 0

    except UpdateError as exc:
        print(f"[ОШИБКА] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ОШИБКА] Неожиданный сбой обновления: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
