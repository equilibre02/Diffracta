"""Автотест верификации Этапа 12 (Diffracta — фоновая проверка обновлений и безопасный CLI-апдейтер).

Проверяет:
1. parse_semver() и is_newer_version() (v-префикс, v1.10.0 > v1.2.0, суффиксы -rc1, невалидные теги).
2. check_for_updates() с моком urllib.request.urlopen:
   - unconfigured при пустом GITHUB_REPO (0 вызовов urlopen);
   - update_available с разбором AppCode.zip, Portable.zip, SHA256SUMS.txt, release_notes и fallback на zipball_url;
   - up_to_date при равной версии;
   - offline при URLError, TimeoutError, HTTP 404 (без исключений).
3. Сквозной файловый тест scripts/apply_update.py во временной папке:
   - успешное обновление из AppCode.zip + SHA256SUMS.txt с реальным self-check подпроцессом
     и проверкой байт-в-байт сохранности env/, workspace/, data/instruments/;
   - ручной откат --rollback к v1.0.0;
   - отказ при неверном SHA256 без изменения файлов;
   - отказ при несовместимом ENV_SCHEMA_VERSION=2 с упоминанием Portable-сборки;
   - автоматический откат к v1.0.0 при синтаксически сломанном app.py (провал self-check).
4. Сквозной AppTest UI: чистая шапка при unconfigured/offline и индикатор обновления
   в шапке при update_available (v1.1.0) в обеих темах (dark и light).
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if os.name == "nt":
    _lib_bin = Path(sys.prefix) / "Library" / "bin"
    if _lib_bin.exists():
        _cur_path = os.environ.get("PATH", "")
        if str(_lib_bin) not in _cur_path.split(os.pathsep):
            os.environ["PATH"] = str(_lib_bin) + os.pathsep + _cur_path

from streamlit.testing.v1 import AppTest

import core.updater as updater_mod
import scripts.apply_update as apply_update_mod
from core.updater import (
    UpdateCheckResult,
    check_for_updates,
    is_newer_version,
    parse_semver,
    reset_background_update_cache,
)


class _FakeHTTPResponse:
    def __init__(self, payload_bytes: bytes) -> None:
        self._buf = io.BytesIO(payload_bytes)

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def _check_semver() -> None:
    print("\n[1] Проверка parse_semver() и is_newer_version():")
    assert parse_semver("1.0.0") == (1, 0, 0)
    assert parse_semver("v1.10.0") == (1, 10, 0)
    assert parse_semver("V2.3.4-rc1") == (2, 3, 4)
    assert parse_semver("1.2.0+build42") == (1, 2, 0)

    assert is_newer_version("v1.10.0", "v1.2.0") is True
    assert is_newer_version("1.1.0", "1.0.0") is True
    assert is_newer_version("v1.0.0", "1.0.0") is False
    assert is_newer_version("v0.9.9", "1.0.0") is False
    assert is_newer_version("v1.0.0-rc1", "1.0.0") is False

    for bad in ("", "latest", "abc", "v1", "v1.2.x", "1..2"):
        try:
            parse_semver(bad)
            raise AssertionError(f"Ожидался ValueError для невалидной версии {bad!r}")
        except ValueError:
            pass
        assert is_newer_version(bad, "1.0.0") is False
    print("  OK | SemVer парсинг и сравнения (включая v1.10.0 > v1.2.0 и защиту от невалидных тегов) проверены.")


def _check_github_api_mocked() -> None:
    print("\n[2] Проверка check_for_updates() (unconfigured, update_available, up_to_date, offline):")

    # 2.1 unconfigured при пустом GITHUB_REPO — urlopen не вызывается ни разу!
    with patch.dict(os.environ, {"DIFFRACTA_GITHUB_REPO": ""}, clear=False):
        with patch.object(urllib.request, "urlopen") as mock_open:
            res_unconf = check_for_updates(repo="", current_version="1.0.0")
            assert res_unconf.status == "unconfigured"
            assert res_unconf.current_version == "1.0.0"
            assert mock_open.call_count == 0, "При unconfigured не должно быть сетевых запросов!"

            res_bad_repo = check_for_updates(repo="not-valid-repo", current_version="1.0.0")
            assert res_bad_repo.status == "unconfigured"
            assert mock_open.call_count == 0

    # 2.2 update_available с AppCode.zip, Portable.zip и SHA256SUMS.txt
    release_payload = {
        "tag_name": "v1.2.0",
        "html_url": "https://github.com/example/diffracta/releases/tag/v1.2.0",
        "body": "- Новые возможности\n- Улучшена скорость экспорта",
        "published_at": "2026-12-20T10:30:00Z",
        "zipball_url": "https://api.github.com/repos/example/diffracta/zipball/v1.2.0",
        "assets": [
            {
                "name": "Diffracta-v1.2.0-AppCode.zip",
                "browser_download_url": "https://github.com/example/diffracta/releases/download/v1.2.0/Diffracta-v1.2.0-AppCode.zip",
            },
            {
                "name": "Diffracta-v1.2.0-Windows-Portable.zip",
                "browser_download_url": "https://github.com/example/diffracta/releases/download/v1.2.0/Diffracta-v1.2.0-Windows-Portable.zip",
            },
            {
                "name": "SHA256SUMS.txt",
                "browser_download_url": "https://github.com/example/diffracta/releases/download/v1.2.0/SHA256SUMS.txt",
            },
        ],
    }
    raw_json = json.dumps(release_payload).encode("utf-8")

    with patch.object(urllib.request, "urlopen", return_value=_FakeHTTPResponse(raw_json)):
        res_upd = check_for_updates(repo="example/diffracta", current_version="1.0.0")
    assert res_upd.status == "update_available"
    assert res_upd.latest_version == "1.2.0"
    assert res_upd.code_asset_url and res_upd.code_asset_url.endswith("AppCode.zip")
    assert res_upd.portable_asset_url and res_upd.portable_asset_url.endswith("Portable.zip")
    assert res_upd.checksums_url and res_upd.checksums_url.endswith("SHA256SUMS.txt")
    assert "Улучшена скорость" in res_upd.release_notes

    # Fallback на zipball_url, если в релизе нет отдельного AppCode.zip
    no_assets_payload = dict(release_payload, assets=[])
    with patch.object(
        urllib.request,
        "urlopen",
        return_value=_FakeHTTPResponse(json.dumps(no_assets_payload).encode("utf-8")),
    ):
        res_fb = check_for_updates(repo="example/diffracta", current_version="1.0.0")
    assert res_fb.status == "update_available"
    assert res_fb.code_asset_url == release_payload["zipball_url"]

    # 2.3 up_to_date при равной версии
    same_payload = dict(release_payload, tag_name="v1.0.0")
    with patch.object(
        urllib.request,
        "urlopen",
        return_value=_FakeHTTPResponse(json.dumps(same_payload).encode("utf-8")),
    ):
        res_same = check_for_updates(repo="example/diffracta", current_version="1.0.0")
    assert res_same.status == "up_to_date"
    assert res_same.latest_version == "1.0.0"

    # 2.4 offline при URLError / TimeoutError / HTTP 404
    for err in (
        urllib.error.URLError("no network"),
        TimeoutError("timed out"),
        urllib.error.HTTPError(
            url="https://api.github.com/repos/example/diffracta/releases/latest",
            code=404,
            msg="Not Found",
            hdrs=None,
            fp=None,
        ),
    ):
        with patch.object(urllib.request, "urlopen", side_effect=err):
            res_off = check_for_updates(repo="example/diffracta", current_version="1.0.0")
            assert res_off.status == "offline"
            assert res_off.error_message != ""

    print("  OK | Все 4 статуса check_for_updates() и обработка сетевых/HTTP сбоев проверены.")


def _make_mock_install(install_dir: Path, version: str = "1.0.0", env_schema: int = 1) -> dict[str, bytes]:
    """Создаёт изолированную имитацию установленной папки Diffracta с защищёнными файлами."""
    (install_dir / "core").mkdir(parents=True, exist_ok=True)
    (install_dir / "ui").mkdir(parents=True, exist_ok=True)
    (install_dir / "env").mkdir(parents=True, exist_ok=True)
    (install_dir / "workspace" / "my_session").mkdir(parents=True, exist_ok=True)
    (install_dir / "data" / "instruments").mkdir(parents=True, exist_ok=True)

    (install_dir / "core" / "__init__.py").write_text("", encoding="utf-8")
    (install_dir / "core" / "version.py").write_text(
        f'APP_NAME: str = "Diffracta"\n'
        f'APP_VERSION: str = "{version}"\n'
        f"ENV_SCHEMA_VERSION: int = {env_schema}\n",
        encoding="utf-8",
    )
    (install_dir / "ui" / "__init__.py").write_text("", encoding="utf-8")
    (install_dir / "ui" / "styles.py").write_text(f'THEME_VER = "{version}"\n', encoding="utf-8")
    (install_dir / "app.py").write_text(
        'from core.version import APP_VERSION\nAPP_MARKER = f"ok-{APP_VERSION}"\n',
        encoding="utf-8",
    )

    protected_contents = {
        "env/marker.txt": b"PORTABLE_ENV_DO_NOT_TOUCH\x00\x01\x02",
        "workspace/my_session/project.gpx": b"USER_GPX_SESSION_BYTES_12345",
        "data/instruments/my_lab.irf": b"! User lab IRF calibration\nU 0.01\n",
    }
    for rel, content in protected_contents.items():
        (install_dir / rel).write_bytes(content)
    return protected_contents


def _build_update_zip(
    zip_path: Path,
    version: str,
    env_schema: int = 1,
    app_py_code: str | None = None,
    nested_prefix: str = "",
) -> Path:
    prefix = f"{nested_prefix.strip('/')}/" if nested_prefix else ""
    app_code = app_py_code if app_py_code is not None else (
        'from core.version import APP_VERSION\nAPP_MARKER = f"ok-{APP_VERSION}"\n'
    )
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{prefix}core/__init__.py", "")
        zf.writestr(
            f"{prefix}core/version.py",
            f'APP_NAME: str = "Diffracta"\n'
            f'APP_VERSION: str = "{version}"\n'
            f"ENV_SCHEMA_VERSION: int = {env_schema}\n",
        )
        zf.writestr(f"{prefix}ui/__init__.py", "")
        zf.writestr(f"{prefix}ui/styles.py", f'THEME_VER = "{version}"\n')
        zf.writestr(f"{prefix}app.py", app_code)
        # Специально подкладываем попытку перезаписать env/ — апдейтер обязан её проигнорировать!
        zf.writestr(f"{prefix}env/marker.txt", "MALICIOUS_OVERWRITE")
        zf.writestr(f"{prefix}workspace/my_session/project.gpx", "MALICIOUS_OVERWRITE")
        zf.writestr(f"{prefix}data/instruments/my_lab.irf", "MALICIOUS_OVERWRITE")
    return zip_path


def _assert_protected_untouched(install_dir: Path, expected: dict[str, bytes]) -> None:
    for rel, raw in expected.items():
        actual = (install_dir / rel).read_bytes()
        assert actual == raw, f"Защищённый файл {rel} был изменён!"


def _check_cli_updater_e2e() -> None:
    print("\n[3] Сквозной файловый тест scripts/apply_update.py (обновление, rollback, SHA256, schema, автооткат):")
    assert (PROJECT_ROOT / "update.bat").exists(), "Отсутствует update.bat в корне проекта!"
    gitignore_text = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".update_backup/" in gitignore_text, "В .gitignore отсутствует .update_backup/!"

    with tempfile.TemporaryDirectory(prefix="diffracta_stage12_") as tmp_str:
        tmp = Path(tmp_str)
        install_dir = tmp / "Diffracta_Install"
        protected = _make_mock_install(install_dir, version="1.0.0", env_schema=1)

        # 3.1 Успешное обновление из AppCode.zip (с вложенной папкой) + SHA256SUMS.txt
        zip_v110 = _build_update_zip(
            tmp / "Diffracta-v1.1.0-AppCode.zip",
            version="1.1.0",
            env_schema=1,
            nested_prefix="owner-Diffracta-abc123",
        )
        good_hash = apply_update_mod.compute_sha256(zip_v110)
        csum_ok = tmp / "SHA256SUMS.txt"
        csum_ok.write_text(f"{good_hash}  {zip_v110.name}\n", encoding="utf-8")

        rc = apply_update_mod.main(
            [
                "--zip", str(zip_v110),
                "--checksums", str(csum_ok),
                "--target-dir", str(install_dir),
                "--python", sys.executable,
                "--yes",
            ]
        )
        assert rc == 0, f"Успешное обновление вернуло код {rc}"
        assert apply_update_mod.read_version_metadata(install_dir) == ("1.1.0", 1)
        backups = list((install_dir / ".update_backup").iterdir())
        assert len(backups) == 1 and backups[0].name.startswith("v1.0.0_")
        _assert_protected_untouched(install_dir, protected)
        print("  OK | Обновление 1.0.0 -> 1.1.0 + SHA256 + self-check + сохранность env/workspace/data.")

        # 3.2 Ручной откат --rollback -> возврат к 1.0.0
        rc_rb = apply_update_mod.main(
            ["--rollback", "--target-dir", str(install_dir), "--python", sys.executable]
        )
        assert rc_rb == 0
        assert apply_update_mod.read_version_metadata(install_dir) == ("1.0.0", 1)
        _assert_protected_untouched(install_dir, protected)
        print("  OK | Ручной откат --rollback восстановил v1.0.0 без потери защищённых данных.")

        # 3.3 Неверный SHA256 -> отказ без изменения файлов
        csum_bad = tmp / "SHA256SUMS_bad.txt"
        csum_bad.write_text(f"{'0' * 64}  {zip_v110.name}\n", encoding="utf-8")
        rc_bad = apply_update_mod.main(
            [
                "--zip", str(zip_v110),
                "--checksums", str(csum_bad),
                "--target-dir", str(install_dir),
                "--python", sys.executable,
                "--yes",
            ]
        )
        assert rc_bad != 0
        assert apply_update_mod.read_version_metadata(install_dir) == ("1.0.0", 1)
        _assert_protected_untouched(install_dir, protected)
        print("  OK | Несовпадение SHA256 отклонило обновление до изменения файлов.")

        # 3.4 Несовместимый ENV_SCHEMA_VERSION = 2 -> отказ без изменения файлов
        zip_schema2 = _build_update_zip(
            tmp / "Diffracta-v2.0.0-AppCode.zip",
            version="2.0.0",
            env_schema=2,
        )
        try:
            apply_update_mod.apply_update_from_archive(
                archive_path=zip_schema2,
                target_dir=install_dir,
                python_exe=Path(sys.executable),
            )
            raise AssertionError("Ожидался отказ из-за ENV_SCHEMA_VERSION=2!")
        except apply_update_mod.UpdateError as exc:
            assert "ENV_SCHEMA_VERSION=2" in str(exc)
            assert "Portable.zip" in str(exc)
        assert apply_update_mod.read_version_metadata(install_dir) == ("1.0.0", 1)
        _assert_protected_untouched(install_dir, protected)
        print("  OK | Несовместимая схема ENV_SCHEMA_VERSION=2 отклонена с указанием Portable-сборки.")

        # 3.5 Сломанное обновление (синтаксическая ошибка в app.py) -> провал self-check и автооткат!
        zip_broken = _build_update_zip(
            tmp / "Diffracta-v1.1.1-broken.zip",
            version="1.1.1",
            env_schema=1,
            app_py_code="def broken_syntax(:\n    pass\n",
        )
        rc_broken = apply_update_mod.main(
            [
                "--zip", str(zip_broken),
                "--target-dir", str(install_dir),
                "--python", sys.executable,
                "--yes",
            ]
        )
        assert rc_broken != 0, "Сломанное обновление должно завершаться ненулевым кодом!"
        assert apply_update_mod.read_version_metadata(install_dir) == ("1.0.0", 1)
        assert "def broken_syntax" not in (install_dir / "app.py").read_text(encoding="utf-8")
        ok_after, err_after = apply_update_mod.run_self_check(install_dir, Path(sys.executable))
        assert ok_after, f"После автоотката self-check должен проходить: {err_after}"
        _assert_protected_untouched(install_dir, protected)
        print("  OK | При синтаксической ошибке в новом app.py выполнен автоматический откат к v1.0.0.")

        # 3.6 Хронологический порядок бэкапов и ротация MAX_BACKUPS=3 (1.0.0 -> 1.2.0 -> 1.10.0 -> 1.11.0)
        chrono_dir = tmp / "Diffracta_Chrono"
        chrono_protected = _make_mock_install(chrono_dir, version="1.0.0", env_schema=1)
        for next_ver in ("1.2.0", "1.10.0", "1.11.0", "1.12.0"):
            z_next = _build_update_zip(tmp / f"Diffracta-v{next_ver}-AppCode.zip", version=next_ver)
            time.sleep(0.02)
            rc_step = apply_update_mod.main(
                [
                    "--zip", str(z_next),
                    "--target-dir", str(chrono_dir),
                    "--python", sys.executable,
                    "--yes",
                ]
            )
            assert rc_step == 0
        assert apply_update_mod.read_version_metadata(chrono_dir) == ("1.12.0", 1)
        kept_backups = apply_update_mod._list_backups(chrono_dir)
        assert len(kept_backups) == apply_update_mod.MAX_BACKUPS, (
            f"Ожидалось {apply_update_mod.MAX_BACKUPS} бэкапов, получено {[p.name for p in kept_backups]}"
        )
        # Самый старый бэкап (v1.0.0) должен быть удалён ротацией, а самым новым должен быть v1.11.0
        assert not any(p.name.startswith("v1.0.0_") for p in kept_backups)
        assert kept_backups[0].name.startswith("v1.2.0_")
        assert kept_backups[-1].name.startswith("v1.11.0_")

        # Отдельный тест строго на переходе 1.0.0 -> 1.2.0 -> 1.10.0: --rollback обязан вернуть 1.2.0 (а не 1.0.0!)
        lex_dir = tmp / "Diffracta_LexOrder"
        _make_mock_install(lex_dir, version="1.0.0", env_schema=1)
        for next_ver in ("1.2.0", "1.10.0"):
            z_lex = _build_update_zip(tmp / f"Diffracta-lex-v{next_ver}.zip", version=next_ver)
            time.sleep(0.02)
            assert apply_update_mod.main(
                ["--zip", str(z_lex), "--target-dir", str(lex_dir), "--python", sys.executable, "--yes"]
            ) == 0
        assert apply_update_mod.read_version_metadata(lex_dir) == ("1.10.0", 1)
        assert apply_update_mod.main(
            ["--rollback", "--target-dir", str(lex_dir), "--python", sys.executable]
        ) == 0
        assert apply_update_mod.read_version_metadata(lex_dir) == ("1.2.0", 1), (
            "Откат после 1.0.0 -> 1.2.0 -> 1.10.0 должен вернуть именно 1.2.0!"
        )
        _assert_protected_untouched(chrono_dir, chrono_protected)
        print("  OK | Хронологическая сортировка бэкапов (1.0.0 -> 1.2.0 -> 1.10.0) и ротация MAX_BACKUPS=3 проверены.")

        # 3.7 Реальный запуск cmd /c update.bat --check-only (Windows)
        if os.name == "nt":
            env_bat = os.environ.copy()
            env_bat["DIFFRACTA_GITHUB_REPO"] = ""
            proc_bat = subprocess.run(
                ["cmd", "/c", str(PROJECT_ROOT / "update.bat"), "--check-only"],
                cwd=str(PROJECT_ROOT),
                env=env_bat,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            assert proc_bat.returncode == 0, f"update.bat --check-only завершился с {proc_bat.returncode}: {proc_bat.stdout}\n{proc_bat.stderr}"
            assert "[Diffracta]" in proc_bat.stdout
            print("  OK | Реальный запуск cmd /c update.bat --check-only отработал чисто (код 0).")


def _check_ui_update_indicator() -> None:
    print("\n[4] Проверка UI-индикатора обновлений в шапке (AppTest, Dark и Light):")
    reset_background_update_cache()
    with patch.dict(os.environ, {"DIFFRACTA_GITHUB_REPO": ""}, clear=False):
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
        at.run()
        assert not at.exception, f"Ошибка запуска app.py: {at.exception}"

        # При unconfigured шапка остаётся чистой (нет уведомления об обновлении)
        init_upd = at.session_state["rp_update_info"]
        assert isinstance(init_upd, UpdateCheckResult) and init_upd.status == "unconfigured"
        md_clean = "\n".join(m.value for m in at.markdown)
        assert "Доступна Diffracta" not in md_clean

        # Подкладываем статус update_available (v1.1.0) и проверяем рендер в dark и light
        fake_upd = UpdateCheckResult(
            status="update_available",
            current_version="1.0.0",
            latest_version="1.1.0",
            release_url="https://github.com/example/diffracta/releases/tag/v1.1.0",
            release_notes="- Улучшена диагностика фаз\n- Оптимизация экспорта",
            published_at="2026-12-20T09:00:00Z",
        )
        at.session_state["rp_update_info"] = fake_upd
        at.run()
        assert not at.exception, f"Ошибка рендера индикатора обновления в dark: {at.exception}"
        md_dark = "\n".join(m.value for m in at.markdown)
        assert "Доступна Diffracta v1.1.0" in md_dark
        assert "Улучшена диагностика фаз" in md_dark

        at.radio(key="rp_theme").set_value("light").run()
        assert not at.exception, f"Ошибка рендера индикатора обновления в light: {at.exception}"
        md_light = "\n".join(m.value for m in at.markdown)
        assert "Доступна Diffracta v1.1.0" in md_light
        assert "color-scheme: light;" in md_light

        # При offline шапка снова чистая
        at.session_state["rp_update_info"] = UpdateCheckResult(
            status="offline",
            current_version="1.0.0",
            error_message="offline",
        )
        at.run()
        assert not at.exception
        md_off = "\n".join(m.value for m in at.markdown)
        assert "Доступна Diffracta" not in md_off

    print("  OK | Индикатор обновления корректно отображается в Dark/Light и скрыт при unconfigured/offline.")


def test_stage12_updater() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 90)
    print("DIFFRACTA v1.0.0 — ВЕРИФИКАЦИЯ ЭТАПА 12 (Проверка обновлений и безопасный CLI-апдейтер)")
    print("=" * 90)

    _check_semver()
    _check_github_api_mocked()
    _check_cli_updater_e2e()
    _check_ui_update_indicator()

    print("\n" + "=" * 90)
    print("ВСЕ ПРОВЕРКИ ЭТАПА 12 ПРОЙДЕНЫ УСПЕШНО (0 ОШИБОК)")
    print("=" * 90)


if __name__ == "__main__":
    test_stage12_updater()
