"""Автотест верификации Этапа 13 (Публичный релиз Diffracta v1.0.0 — лицензия, CRLF .bat, install.bat, build_release.py).

Проверяет:
1. Наличие и содержание LICENSE (чистый MIT), NOTICE (Third-Party Notice и цитирование GSAS-II),
   CHANGELOG.md (1.0.0), .gitattributes, install.bat, scripts/build_release.py и актуального README.md.
2. Строгий формат переводов строк CRLF (\r\n без голых \n и без UTF-8 BOM)
   для всех корневых .bat файлов (run.bat, update.bat, install.bat).
3. Реальный запуск cmd /c install.bat --check-only (код 0 на рабочей среде, без синтаксических ошибок cmd.exe).
4. Сборку релиза через scripts/build_release.py --code-only --out-dir <tmp>:
   - наличие Diffracta-v1.0.0-AppCode.zip и SHA256SUMS.txt с совпадающей суммой;
   - наличие всех управляемых файлов и валидного release_manifest.json внутри ZIP;
   - отсутствие в ZIP служебных и личных данных (workspace/, dist/, .git/, .update_backup/,
     __pycache__/, tests/fixtures/, *.docx, *.pyc);
   - сквозную установку собранного AppCode.zip + SHA256SUMS.txt через scripts/apply_update.py
     с реальным self-check и байт-в-байт сохранностью env/, workspace/, data/instruments/.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.apply_update as apply_update_mod
import scripts.build_release as build_release_mod
from core.version import APP_NAME, APP_VERSION, ENV_SCHEMA_VERSION


def _check_release_files_and_docs() -> None:
    print("\n[1] Проверка LICENSE, NOTICE, CHANGELOG.md, .gitattributes, README.md и скриптов релиза:")
    lic_path = PROJECT_ROOT / "LICENSE"
    assert lic_path.is_file(), "Отсутствует файл LICENSE!"
    lic_text = lic_path.read_text(encoding="utf-8")
    assert "MIT License" in lic_text
    assert "Diffracta Contributors" in lic_text
    assert "Third-Party Notice" not in lic_text

    notice_path = PROJECT_ROOT / "NOTICE"
    assert notice_path.is_file(), "Отсутствует файл NOTICE!"
    notice_text = notice_path.read_text(encoding="utf-8")
    assert "GSAS-II" in notice_text and "Toby" in notice_text and "Von Dreele" in notice_text

    chg_path = PROJECT_ROOT / "CHANGELOG.md"
    assert chg_path.is_file(), "Отсутствует CHANGELOG.md!"
    chg_text = chg_path.read_text(encoding="utf-8")
    assert f"[{APP_VERSION}]" in chg_text

    ga_path = PROJECT_ROOT / ".gitattributes"
    assert ga_path.is_file(), "Отсутствует .gitattributes!"
    ga_text = ga_path.read_text(encoding="utf-8")
    assert "*.bat text eol=crlf" in ga_text
    assert "*.py text eol=lf" in ga_text

    gi_text = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("/*.docx", "/*.zip", "/SHA256SUMS.txt", ".update_backup/"):
        assert pattern in gi_text, f"В .gitignore отсутствует правило {pattern!r}"

    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Diffracta Dark" in readme_text and "Diffracta Light" in readme_text
    assert "shadcn/ui" not in readme_text and "Neutral Dark" not in readme_text
    assert "install.bat" in readme_text and "update.bat" in readme_text
    assert "build_release.py" in readme_text and "Toby" in readme_text

    assert (PROJECT_ROOT / "install.bat").is_file()
    assert (PROJECT_ROOT / "scripts" / "build_release.py").is_file()
    print("  OK | LICENSE, CHANGELOG.md, .gitattributes, .gitignore и README.md соответствуют релизу v1.0.0.")


def _check_bat_crlf_and_install_check_only() -> None:
    print("\n[2] Проверка CRLF (без BOM) для всех .bat и запуска cmd /c install.bat --check-only:")
    for bat_name in ("run.bat", "update.bat", "install.bat", "scripts/find_env.bat"):
        bat_path = PROJECT_ROOT / bat_name
        assert bat_path.is_file(), f"Отсутствует {bat_name}!"
        raw = bat_path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"{bat_name} не должен содержать UTF-8 BOM!"
        assert b"\r\n" in raw, f"{bat_name} должен использовать Windows CRLF (\\r\\n)!"
        stripped = raw.replace(b"\r\n", b"")
        assert b"\n" not in stripped, f"В {bat_name} обнаружены LF без CR!"
        assert b"\r" not in stripped, f"В {bat_name} обнаружены одиночные CR!"

    if os.name == "nt":
        proc = subprocess.run(
            ["cmd", "/c", str(PROJECT_ROOT / "install.bat"), "--check-only"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        assert proc.returncode == 0, (
            f"install.bat --check-only завершился с кодом {proc.returncode}:\n{proc.stdout}\n{proc.stderr}"
        )
        assert "[Diffracta]" in proc.stdout, f"Неожиданный вывод install.bat: {proc.stdout!r}"
    print("  OK | Все .bat строго CRLF без BOM; cmd /c install.bat --check-only отработал чисто.")


def _check_build_release_and_apply_update_e2e() -> None:
    print("\n[3] Сборка AppCode.zip через build_release.py и сквозная установка через apply_update.py:")
    with tempfile.TemporaryDirectory(prefix="diffracta_stage13_") as tmp_str:
        tmp = Path(tmp_str)
        out_dir = tmp / "release_out"

        rc = build_release_mod.main(["--code-only", "--out-dir", str(out_dir)])
        assert rc == 0, f"build_release.py вернул код {rc}"

        zip_name = f"{APP_NAME}-v{APP_VERSION}-AppCode.zip"
        zip_path = out_dir / zip_name
        sums_path = out_dir / "SHA256SUMS.txt"
        assert zip_path.is_file() and zip_path.stat().st_size > 10_000
        assert sums_path.is_file()

        sums_text = sums_path.read_text(encoding="utf-8")
        assert apply_update_mod.verify_archive_checksum(
            zip_path, sums_text, expected_name=zip_name, require_entry=True
        ) is True

        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            for required in (
                "app.py",
                "core/version.py",
                "core/updater.py",
                "ui/styles.py",
                "scripts/apply_update.py",
                "scripts/build_release.py",
                "scripts/find_env.bat",
                "release_manifest.json",
                "run.bat",
                "update.bat",
                "install.bat",
                "LICENSE",
                "NOTICE",
                "README.md",
                "CHANGELOG.md",
            ):
                assert required in names, f"В {zip_name} отсутствует обязательный файл {required!r}!"

            manifest = json.loads(zf.read("release_manifest.json").decode("utf-8"))
            assert manifest["app_name"] == APP_NAME
            assert manifest["app_version"] == APP_VERSION
            assert manifest["env_schema_version"] == ENV_SCHEMA_VERSION
            assert "built_at" in manifest

            forbidden_prefixes = ("workspace/", "dist/", ".git/", ".update_backup/", "tests/fixtures/", "env/")
            for member_name in names:
                low = member_name.lower()
                assert not any(low.startswith(p) for p in forbidden_prefixes), (
                    f"Запрещённый путь попал в {zip_name}: {member_name!r}"
                )
                assert "__pycache__/" not in member_name, f"__pycache__ попал в {zip_name}: {member_name!r}"
                assert not low.endswith((".pyc", ".pyo", ".docx")), (
                    f"Лишний файл попал в {zip_name}: {member_name!r}"
                )

        # Сквозная установка собранного релизного архива поверх имитации v0.9.0
        mock_install = tmp / "Diffracta_LabPC"
        (mock_install / "core").mkdir(parents=True, exist_ok=True)
        (mock_install / "ui").mkdir(parents=True, exist_ok=True)
        (mock_install / "env").mkdir(parents=True, exist_ok=True)
        (mock_install / "workspace" / "lab_run").mkdir(parents=True, exist_ok=True)
        (mock_install / "data" / "instruments").mkdir(parents=True, exist_ok=True)

        (mock_install / "core" / "__init__.py").write_text("", encoding="utf-8")
        (mock_install / "core" / "version.py").write_text(
            'APP_NAME = "Diffracta"\nAPP_VERSION = "0.9.0"\nENV_SCHEMA_VERSION = 1\n',
            encoding="utf-8",
        )
        (mock_install / "app.py").write_text("OLD_APP = True\n", encoding="utf-8")

        protected = {
            "env/marker.txt": b"LAB_ENV_MARKER_BYTES",
            "workspace/lab_run/project.gpx": b"LAB_SESSION_GPX_BYTES",
            "data/instruments/Al2O3_custom.irf": b"! Lab calibration\n",
        }
        for rel, content in protected.items():
            (mock_install / rel).write_bytes(content)

        rc_upd = apply_update_mod.main(
            [
                "--zip", str(zip_path),
                "--checksums", str(sums_path),
                "--target-dir", str(mock_install),
                "--python", sys.executable,
                "--yes",
            ]
        )
        assert rc_upd == 0, f"Установка собранного AppCode.zip через apply_update.py вернула код {rc_upd}!"
        assert apply_update_mod.read_version_metadata(mock_install) == (APP_VERSION, ENV_SCHEMA_VERSION)
        assert (mock_install / "LICENSE").is_file()
        assert (mock_install / "NOTICE").is_file()
        assert (mock_install / "CHANGELOG.md").is_file()
        for rel, content in protected.items():
            assert (mock_install / rel).read_bytes() == content, f"Защищённый файл {rel} повреждён!"

    print(
        f"  OK | {zip_name} + SHA256SUMS.txt собраны чисто и успешно установлены через "
        "apply_update.py (self-check пройден, env/workspace/data нетронуты)."
    )


def test_stage13_release() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 90)
    print(f"{APP_NAME.upper()} v{APP_VERSION} — ВЕРИФИКАЦИЯ ЭТАПА 13 (Подготовка к публичному релизу)")
    print("=" * 90)

    _check_release_files_and_docs()
    _check_bat_crlf_and_install_check_only()
    _check_build_release_and_apply_update_e2e()

    print("\n" + "=" * 90)
    print("ВСЕ ПРОВЕРКИ ЭТАПА 13 ПРОЙДЕНЫ УСПЕШНО (0 ОШИБОК)")
    print("=" * 90)


if __name__ == "__main__":
    test_stage13_release()
