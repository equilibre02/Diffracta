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
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.updater import UpdateCheckResult, check_for_updates, is_newer_version, resolve_github_repo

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


def _safe_extract_zip(archive_path: Path, extract_dir: Path) -> Path:
    """Распаковывает ZIP во временную папку с защитой от Zip-Slip и находит корень кода."""
    extract_root = Path(extract_dir).resolve()
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                member_path = (extract_root / member.filename).resolve()
                if extract_root != member_path and extract_root not in member_path.parents:
                    raise UpdateError(f"Небезопасный путь в архиве (Zip-Slip): {member.filename!r}")
            zf.extractall(extract_root)
    except zipfile.BadZipFile as exc:
        raise UpdateError(f"Повреждённый ZIP-архив: {archive_path}") from exc

    # Плоская структура (AppCode.zip)
    if (extract_root / "app.py").exists() or (extract_root / "core" / "version.py").exists():
        return extract_root

    # Вложенная корневая папка (GitHub zipball_url: owner-Diffracta-sha/)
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


def _list_backups(target_dir: Path) -> list[Path]:
    backup_root = Path(target_dir) / BACKUP_DIR_NAME
    if not backup_root.exists():
        return []
    dirs = [p for p in backup_root.iterdir() if p.is_dir()]
    return sorted(dirs, key=_backup_sort_key)


def prune_old_backups(target_dir: Path, keep: int = MAX_BACKUPS) -> None:
    """Удаляет старые бэкапы, оставляя не более `keep` последних."""
    backups = _list_backups(target_dir)
    if len(backups) <= keep:
        return
    for stale in backups[:-keep]:
        shutil.rmtree(stale, ignore_errors=True)


def create_backup(target_dir: Path, old_version: str) -> Path:
    """Создаёт резервную копию всех текущих MANAGED_FILES и MANAGED_DIRS в .update_backup/."""
    target = Path(target_dir)
    backup_root = target / BACKUP_DIR_NAME
    backup_root.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_dir = backup_root / f"v{_safe_tag_fragment(old_version)}_{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=False)

    backed_files: list[str] = []
    backed_dirs: list[str] = []

    for fname in MANAGED_FILES:
        if fname in PROTECTED_DIRS:
            continue
        src = target / fname
        if src.is_file():
            shutil.copy2(src, backup_dir / fname)
            backed_files.append(fname)

    for dname in MANAGED_DIRS:
        if dname in PROTECTED_DIRS:
            continue
        src_dir = target / dname
        if src_dir.is_dir():
            shutil.copytree(src_dir, backup_dir / dname, ignore=_ignore_pycache)
            backed_dirs.append(dname)

    meta = {
        "old_version": old_version,
        "created_at": datetime.now().isoformat(timespec="microseconds"),
        "backed_files": backed_files,
        "backed_dirs": backed_dirs,
    }
    (backup_dir / "backup_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    prune_old_backups(target, keep=MAX_BACKUPS)
    return backup_dir


def restore_backup(target_dir: Path, backup_dir: Path) -> str:
    """Восстанавливает MANAGED_FILES и MANAGED_DIRS из указанного бэкапа, не трогая PROTECTED_DIRS."""
    target = Path(target_dir)
    bdir = Path(backup_dir)
    if not bdir.is_dir():
        raise UpdateError(f"Папка резервной копии не найдена: {bdir}")

    for fname in MANAGED_FILES:
        if fname in PROTECTED_DIRS:
            continue
        dst = target / fname
        src = bdir / fname
        if src.is_file():
            shutil.copy2(src, dst)
        elif dst.is_file():
            dst.unlink(missing_ok=True)

    for dname in MANAGED_DIRS:
        if dname in PROTECTED_DIRS:
            continue
        dst_dir = target / dname
        src_dir = bdir / dname
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        if src_dir.is_dir():
            shutil.copytree(src_dir, dst_dir, ignore=_ignore_pycache)

    restored_ver, _ = read_version_metadata(target)
    return restored_ver


def _apply_managed_paths(source_root: Path, target_dir: Path) -> tuple[list[str], list[str]]:
    """Копирует в target_dir строго белый список MANAGED_FILES и MANAGED_DIRS."""
    src_root = Path(source_root)
    target = Path(target_dir)
    updated_files: list[str] = []
    updated_dirs: list[str] = []

    for fname in MANAGED_FILES:
        if fname in PROTECTED_DIRS:
            continue
        src = src_root / fname
        if src.is_file():
            shutil.copy2(src, target / fname)
            updated_files.append(fname)

    for dname in MANAGED_DIRS:
        if dname in PROTECTED_DIRS:
            continue
        src_dir = src_root / dname
        if src_dir.is_dir():
            dst_dir = target / dname
            if dst_dir.exists():
                shutil.rmtree(dst_dir)
            shutil.copytree(src_dir, dst_dir, ignore=_ignore_pycache)
            updated_dirs.append(dname)

    return updated_files, updated_dirs


def run_self_check(target_dir: Path, python_exe: Path) -> tuple[bool, str]:
    """Выполняет проверку импорта обновлённых модулей в отдельном чистом подпроцессе."""
    target = Path(target_dir).resolve()
    py = Path(python_exe)
    modules_to_check: list[str] = []
    for mod in SELF_CHECK_MODULES:
        rel_py = target / (mod.replace(".", "/") + ".py")
        rel_pkg = target / mod.replace(".", "/") / "__init__.py"
        if mod in ("core.version", "app") or rel_py.exists() or rel_pkg.exists():
            modules_to_check.append(mod)

    import_stmt = "import " + ", ".join(modules_to_check)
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
        [str(py), "-c", import_stmt],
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


def _download_file(url: str, dest_path: Path, user_agent: str, timeout: float = 30.0) -> Path:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": user_agent},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        with Path(dest_path).open("wb") as out_f:
            shutil.copyfileobj(resp, out_f)
    return dest_path


def apply_update_from_archive(
    archive_path: Path,
    target_dir: Path,
    python_exe: Path,
    checksums_text: Optional[str] = None,
    expected_archive_name: Optional[str] = None,
    require_checksum_entry: bool = False,
    portable_url: Optional[str] = None,
) -> dict[str, Any]:
    """Выполняет полный безопасный цикл обновления из локального ZIP-архива.

    Включает проверку SHA256, ENV_SCHEMA_VERSION, бэкап, замену MANAGED_PATHS,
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

        backup_dir = create_backup(target, old_version=local_ver)

        try:
            updated_files, updated_dirs = _apply_managed_paths(extracted_root, target)
        except Exception as exc:
            restore_backup(target, backup_dir)
            raise UpdateError(f"Ошибка копирования файлов обновления (выполнен откат): {exc}") from exc

        ok, err_log = run_self_check(target, python_exe=python_exe)
        if not ok:
            restored_ver = restore_backup(target, backup_dir)
            raise UpdateError(
                f"Проверка импорта (self-check) после обновления не пройдена — "
                f"выполнен автоматический откат к v{restored_ver}.\nДетали:\n{err_log}"
            )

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
    parser.add_argument("--check-only", action="store_true", help="Только проверить наличие новой версии.")
    parser.add_argument("--repo", type=str, default=None, help="Репозиторий GitHub в формате owner/repo.")
    parser.add_argument("--zip", dest="zip_path", type=str, default=None, help="Путь к локальному архиву обновления (.zip).")
    parser.add_argument("--checksums", type=str, default=None, help="Путь к локальному файлу SHA256SUMS.txt.")
    parser.add_argument("--target-dir", type=str, default=str(PROJECT_ROOT), help="Целевая папка установки Diffracta.")
    parser.add_argument("--python", dest="python_exe", type=str, default=sys.executable, help="Интерпретатор Python для self-check.")
    parser.add_argument("--rollback", action="store_true", help="Откатить код к последнему сохранённому бэкапу.")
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
            raise UpdateError("В релизе на GitHub не найдена ссылка на архив кода.")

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
            archive_file = _download_file(info.code_asset_url, dl_root / asset_name, user_agent=ua)

            csum_text: Optional[str] = None
            if info.checksums_url:
                csum_file = _download_file(info.checksums_url, dl_root / "SHA256SUMS.txt", user_agent=ua)
                csum_text = csum_file.read_text(encoding="utf-8", errors="replace")

            res = apply_update_from_archive(
                archive_path=archive_file,
                target_dir=target_dir,
                python_exe=python_exe,
                checksums_text=csum_text,
                expected_archive_name=asset_name,
                require_checksum_entry=False,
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
