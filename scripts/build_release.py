"""Скрипт сборки релизных архивов Diffracta для GitHub Releases.

Собирает:
- Diffracta-v<VER>-AppCode.zip (лёгкий архив кода для update.bat)
- Diffracta-v<VER>-Windows-Portable.zip (опционально с --with-portable, полная сборка с env/)
- SHA256SUMS.txt (контрольные суммы всех собранных архивов)

Использует только стандартную библиотеку Python.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.version import APP_NAME, APP_VERSION, ENV_SCHEMA_VERSION
from scripts.apply_update import MANAGED_DIRS, MANAGED_FILES, compute_sha256

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".git",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".update_backup",
        "workspace",
        "dist",
    }
)
EXCLUDED_SUFFIXES: tuple[str, ...] = (".pyc", ".pyo")


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} МБ"
    return f"{num_bytes / 1024.0:.1f} КБ"


def _build_manifest_bytes() -> bytes:
    payload = {
        "app_name": APP_NAME,
        "app_version": APP_VERSION,
        "env_schema_version": ENV_SCHEMA_VERSION,
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _iter_managed_entries(project_root: Path) -> list[tuple[Path, str]]:
    """Возвращает упорядоченный список (абсолютный_путь, относительный_posix_путь) из белого списка."""
    entries: list[tuple[Path, str]] = []
    root = Path(project_root).resolve()

    for fname in MANAGED_FILES:
        src = root / fname
        if src.is_file():
            entries.append((src, fname))

    for dname in MANAGED_DIRS:
        src_dir = root / dname
        if not src_dir.is_dir():
            continue
        for item in sorted(src_dir.rglob("*")):
            if not item.is_file():
                continue
            rel_parts = item.relative_to(root).parts
            if any(part in EXCLUDED_DIR_NAMES for part in rel_parts):
                continue
            if item.suffix.lower() in EXCLUDED_SUFFIXES:
                continue
            entries.append((item, item.relative_to(root).as_posix()))

    return entries


def build_app_code_zip(project_root: Path, out_dir: Path) -> Path:
    """Собирает лёгкий архив Diffracta-v<VER>-AppCode.zip (плоская структура в корне)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_name = f"{APP_NAME}-v{APP_VERSION}-AppCode.zip"
    zip_path = out_dir / zip_name

    entries = _iter_managed_entries(project_root)
    manifest_bytes = _build_manifest_bytes()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src_path, arc_rel in entries:
            zf.write(src_path, arcname=arc_rel)
        zf.writestr("release_manifest.json", manifest_bytes)

    return zip_path


def _resolve_portable_env_dir(project_root: Path, explicit_env_dir: Optional[Path]) -> Path:
    if explicit_env_dir is not None:
        cand = Path(explicit_env_dir).resolve()
        if not (cand / "python.exe").is_file():
            raise FileNotFoundError(f"В указанной папке --env-dir не найден python.exe: {cand}")
        return cand

    candidates = [
        project_root / "dist" / f"{APP_NAME}_Portable" / "env",
        project_root / "dist" / "RietveldPilot_Portable" / "env",
        project_root / "env",
    ]
    for cand in candidates:
        if (cand / "python.exe").is_file():
            return cand.resolve()

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "Не найдена портативная папка env/ с python.exe для сборки Windows-Portable.zip. "
        f"Проверены: {searched}. Укажите путь явно через --env-dir."
    )


def build_portable_zip(project_root: Path, out_dir: Path, env_dir: Path) -> Path:
    """Собирает полную портативную Windows-сборку Diffracta-v<VER>-Windows-Portable.zip."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_name = f"{APP_NAME}-v{APP_VERSION}-Windows-Portable.zip"
    zip_path = out_dir / zip_name

    prefix = f"{APP_NAME}/"
    entries = _iter_managed_entries(project_root)
    manifest_bytes = _build_manifest_bytes()
    instruments_dir = project_root / "data" / "instruments"

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src_path, arc_rel in entries:
            zf.write(src_path, arcname=f"{prefix}{arc_rel}")
        zf.writestr(f"{prefix}release_manifest.json", manifest_bytes)

        if instruments_dir.is_dir():
            for item in sorted(instruments_dir.rglob("*")):
                if item.is_file():
                    rel = item.relative_to(project_root).as_posix()
                    zf.write(item, arcname=f"{prefix}{rel}")

        for item in sorted(env_dir.rglob("*")):
            if not item.is_file():
                continue
            rel_env = item.relative_to(env_dir)
            # Пропускаем маркер .unpacked, чтобы run.bat на целевом ПК запустил conda-unpack.exe
            if rel_env.as_posix() == ".unpacked":
                continue
            zf.write(item, arcname=f"{prefix}env/{rel_env.as_posix()}")

    return zip_path


def write_sha256sums(out_dir: Path, archive_paths: list[Path]) -> tuple[Path, list[tuple[Path, str]]]:
    """Записывает SHA256SUMS.txt в формате `<sha256_hex>  <filename>`."""
    records: list[tuple[Path, str]] = []
    lines: list[str] = []
    for path in archive_paths:
        digest = compute_sha256(path)
        records.append((path, digest))
        lines.append(f"{digest}  {path.name}")

    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums_path, records


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Сборка релизных архивов {APP_NAME} v{APP_VERSION}."
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(PROJECT_ROOT / "dist" / f"release_v{APP_VERSION}"),
        help="Каталог назначения для релизных архивов и SHA256SUMS.txt.",
    )
    parser.add_argument(
        "--code-only",
        action="store_true",
        help="Собрать только лёгкий архив кода AppCode.zip (режим по умолчанию).",
    )
    parser.add_argument(
        "--with-portable",
        action="store_true",
        help="Дополнительно собрать полный Windows-Portable.zip вместе с env/ и data/instruments/.",
    )
    parser.add_argument(
        "--env-dir",
        type=str,
        default=None,
        help="Путь к готовой портативной папке env/ для --with-portable.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    args = _build_arg_parser().parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    include_portable = bool(args.with_portable) and not bool(args.code_only)

    try:
        built_archives: list[Path] = []
        app_zip = build_app_code_zip(PROJECT_ROOT, out_dir)
        built_archives.append(app_zip)

        if include_portable:
            env_dir = _resolve_portable_env_dir(
                PROJECT_ROOT,
                Path(args.env_dir) if args.env_dir else None,
            )
            portable_zip = build_portable_zip(PROJECT_ROOT, out_dir, env_dir)
            built_archives.append(portable_zip)

        sums_path, records = write_sha256sums(out_dir, built_archives)

        print(f"[Diffracta] Релиз v{APP_VERSION} (ENV_SCHEMA_VERSION={ENV_SCHEMA_VERSION}) собран в: {out_dir}")
        for archive_path, digest in records:
            size_str = _format_size(archive_path.stat().st_size)
            print(f"  - {archive_path.name} ({size_str})")
            print(f"    SHA256: {digest}")
        print(f"  - {sums_path.name} ({_format_size(sums_path.stat().st_size)})")
        return 0
    except Exception as exc:
        print(f"[ОШИБКА] Сборка релиза не удалась: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
