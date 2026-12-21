"""Регрессионные тесты Этапа 16 (Волна 3: все 7 пунктов P2-01..P2-07 + подготовка v1.1.0).

Каждый тест работает строго в `tmp_path` (без записи в рабочий `workspace/`) и подтверждает:
- P2-01: ленивый HTML-отчёт во вкладке «Результаты и фазы» (`btn_gen_quick_report_html`),
  лёгкий `get_ui_flags_snapshot()` без `get_results()` и однократный расчёт таблиц в `build_export_bundle_artifacts()`;
- P2-02: автоматическая инвалидация кэша Шага 5 при смене DPI / стиля / диапазона / чекбоксов;
- P2-03: единый `_in_progress_backup.gpx` вместо накопления `pre_step_*.gpx`, очистка в `finally`
  и игнорирование `_in_progress_backup.gpx` при автовосстановлении;
- P2-04: декомпозиция `ui/sidebar.py` и `RietveldCritic.analyze()`, SVG `go.Scatter` для штрихов
  Брэгга и непокрытых пиков, удаление мёртвого CSS (`.rp-delta-good`/`.rp-delta-bad`) и `get_glossary_keys()`;
- P2-05: уточнение формул Hill–Howard / GSAS-II в `phase_fraction`, Levenberg–Marquardt в `damping`
  и Bérar–Lelann / 3√2·σ в `esd`;
- P2-06: единый `scripts/find_env.bat`, CRLF без BOM, без `EnableDelayedExpansion`, без `v1.0.0` и
  без `RietveldPilot` в `scripts/build_release.py` и старых тестах;
- P2-07 + v1.1.0: `APP_VERSION == "1.1.0"`, `ENV_SCHEMA_VERSION == 1`, `pytest.ini`, `tests/conftest.py`,
  `.github/workflows/ci.yml`, `tests/unit/test_core_unit.py` (работает без GSAS-II) и тестовая сборка
  `Diffracta-v1.1.0-AppCode.zip` с `scripts/find_env.bat`.
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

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

import core.exporter as exporter_mod
import core.glossary as glossary_mod
import scripts.build_release as build_release_mod
import ui.sidebar as sidebar_mod
from core.diagnostics import RietveldCritic
from core.dron_parser import DEFAULT_INSTRUMENTS_DIR, DEFAULT_SAMPLES_DIR
from core.gsas_engine import BraggReflection, RietveldSession
from core.version import APP_NAME, APP_VERSION, ENV_SCHEMA_VERSION
from ui.plots import build_diffraction_figure
from ui.styles import build_theme_css


def _prepare_session_with_fit(tmp_path: Path, name: str) -> tuple[RietveldSession, object]:
    sess = RietveldSession(name, workspace_root=tmp_path)
    sess.load_data(
        data_path=DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=5,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess.set_background(n_coeffs=8, refine=True)
    sess.set_scale_refinement(True)
    res = sess.run_refinement("Stage16 baseline", damping=0.1)
    return sess, res


# ---------------------------------------------------------------------------
# P2-01: Лёгкий get_ui_flags_snapshot(), ленивый HTML-отчёт и переиспользование таблиц
# ---------------------------------------------------------------------------
def test_p2_01_lightweight_ui_snapshot_lazy_html_and_exporter_reuse(tmp_path: Path) -> None:
    sess, res = _prepare_session_with_fit(tmp_path, "p2_01_perf")

    # 1. get_ui_flags_snapshot() возвращает флаги всех шагов БЕЗ вызова get_results()
    with patch.object(sess, "get_results", side_effect=AssertionError("get_results() не должен вызываться!")):
        snap = sess.get_ui_flags_snapshot()
    assert snap is not None
    assert "ZIF-8" in snap["phases"]
    assert snap["phases"]["ZIF-8"]["active"] is True
    assert snap["sample_displacement_key"] in ("Shift", "DisplaceX")
    assert isinstance(snap["zero"]["refined"], bool) and isinstance(snap["sh_l"]["refined"], bool)

    # 2. build_export_bundle_artifacts() не вызывает build_summary_rows() и build_atoms_rows() повторно
    sum_calls = 0
    atom_calls = 0
    orig_sum = exporter_mod.build_summary_rows
    orig_atoms = exporter_mod.build_atoms_rows

    def _cnt_sum(*args, **kwargs):
        nonlocal sum_calls
        sum_calls += 1
        return orig_sum(*args, **kwargs)

    def _cnt_atoms(*args, **kwargs):
        nonlocal atom_calls
        atom_calls += 1
        return orig_atoms(*args, **kwargs)

    with (
        patch.object(exporter_mod, "build_summary_rows", side_effect=_cnt_sum),
        patch.object(exporter_mod, "build_atoms_rows", side_effect=_cnt_atoms),
    ):
        arts = exporter_mod.build_export_bundle_artifacts(sess, res, dpi=300, style="iucr")
    assert sum_calls == 1, f"build_summary_rows должен вызываться 1 раз, вызвано {sum_calls}"
    assert atom_calls == 1, f"build_atoms_rows должен вызываться 1 раз, вызвано {atom_calls}"
    assert b"data:image/png;base64," in arts["report_html"]

    # 3. В AppTest HTML-отчёт не рендерится на каждый rerun до клика btn_gen_quick_report_html
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
    at.run()
    at.session_state["rp_session"] = sess
    at.session_state["rp_session_name"] = sess.session_name
    at.session_state["rp_result"] = res
    at.session_state["rp_prev_result"] = None
    at.session_state["rp_result_stale"] = False
    at.session_state["rp_issues"] = []
    at.session_state["rp_export_cache"] = None
    at.session_state["rp_quick_report_cache"] = None
    at.session_state["rp_state_version"] = int(at.session_state["rp_state_version"]) + 1

    with patch("core.exporter.export_analysis_report_html", side_effect=AssertionError("Eager HTML render!")):
        at.run()
    assert not at.exception
    assert any(b.key == "btn_gen_quick_report_html" for b in at.button)
    assert not any(d.key == "dl_quick_report_html" for d in at.download_button)

    # После явного клика HTML генерируется и кэшируется
    btn_gen = next(b for b in at.button if b.key == "btn_gen_quick_report_html")
    btn_gen.click().run()
    assert not at.exception
    assert any(d.key == "dl_quick_report_html" for d in at.download_button)
    assert at.session_state["rp_quick_report_cache"]["report_html"] is not None


# ---------------------------------------------------------------------------
# P2-02: Инвалидация кэша Шага 5 при изменении настроек экспорта
# ---------------------------------------------------------------------------
def test_p2_02_step5_export_cache_invalidation_on_settings_change(tmp_path: Path) -> None:
    sess, res = _prepare_session_with_fit(tmp_path, "p2_02_cache")

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
    at.run()
    at.session_state["rp_session"] = sess
    at.session_state["rp_session_name"] = sess.session_name
    at.session_state["rp_result"] = res
    at.session_state["rp_result_stale"] = False
    at.session_state["rp_issues"] = []
    at.session_state["rp_export_cache"] = None
    at.session_state["rp_state_version"] = int(at.session_state["rp_state_version"]) + 1
    at.run()

    step_radio = next(r for r in at.sidebar.radio if r.key == "wizard_step")
    step_radio.set_value("5. Экспорт для статьи").run()
    assert not at.exception

    btn_prep = next(b for b in at.sidebar.button if b.key == "btn_prepare_export")
    btn_prep.click().run()
    assert not at.exception
    assert at.session_state["rp_export_cache"] is not None
    assert "settings_key" in at.session_state["rp_export_cache"]
    assert any(d.key == "dl_sb_report_html" for d in at.sidebar.download_button)

    # Меняем DPI с 300 на 600 -> старые кнопки скачивания скрыты, показано уведомление
    dpi_sel = next(s for s in at.sidebar.selectbox if s.key == "exp_dpi")
    dpi_sel.set_value(600).run()
    assert not at.exception
    assert not any(d.key == "dl_sb_report_html" for d in at.sidebar.download_button)
    assert any("Настройки экспорта изменены" in info.value for info in at.sidebar.info)


# ---------------------------------------------------------------------------
# P2-03: Единый _in_progress_backup.gpx и отсутствие накопления pre_step_*.gpx
# ---------------------------------------------------------------------------
def test_p2_03_single_in_progress_backup_lifecycle(tmp_path: Path) -> None:
    sess, _ = _prepare_session_with_fit(tmp_path, "p2_03_backup")
    sess.set_cell_refinement(True)
    sess.run_refinement("Step 2", damping=0.1)

    # Ни одного pre_step_*.gpx и ни одного висячего _in_progress_backup.gpx
    assert list(sess.history_dir.glob("pre_step_*.gpx")) == []
    in_prog = sess.history_dir / "_in_progress_backup.gpx"
    assert not in_prog.exists()

    # Даже если _in_progress_backup.gpx остался после аварийного падения, автовосстановление игнорирует его
    in_prog.write_bytes(b"CORRUPT_IN_PROGRESS_BACKUP")
    # Проверяем восстановление при повреждённом основном project.gpx
    sess.gpx_path.write_bytes(b"CORRUPT_MAIN")
    sess.gpx.data.pop("Controls", None)
    sess._ensure_project_healthy()
    assert sess.gpx is not None and "Controls" in sess.gpx.data

    # Откат rollback() подчищает _in_progress_backup.gpx и старые pre_step_*.gpx
    stale_pre = sess.history_dir / "pre_step_001.gpx"
    stale_pre.write_bytes(b"LEGACY_PRE_STEP")
    in_prog.write_bytes(b"TEMP_BACKUP")
    sess.rollback(1)
    assert not in_prog.exists()
    assert not stale_pre.exists()


# ---------------------------------------------------------------------------
# P2-04 & P2-05: Декомпозиция, SVG-штрихи, мёртвый код и научные формулы глоссария
# ---------------------------------------------------------------------------
def test_p2_04_and_p2_05_architecture_svg_and_glossary(tmp_path: Path) -> None:
    # 1. Декомпозиция render_sidebar() и RietveldCritic.analyze()
    for fn_name in (
        "_render_project_controls",
        "_render_step1_data_and_bg",
        "_render_step2_phases_and_cell",
        "_render_step3_profile",
        "_render_step4_structure_and_texture",
        "_render_step5_export",
        "_render_run_controls",
    ):
        assert callable(getattr(sidebar_mod, fn_name, None)), f"Отсутствует helper {fn_name} в ui/sidebar.py"

    sidebar_len = len(inspect.getsource(sidebar_mod.render_sidebar).splitlines())
    assert sidebar_len <= 80, f"render_sidebar() слишком длинная ({sidebar_len} строк)"

    for method_name in (
        "_check_non_finite",
        "_check_non_poisson",
        "_check_rwp_delta",
        "_check_profile_and_phases",
        "_check_global_geometry",
        "_check_texture",
        "_check_atoms_and_texture",
        "_check_correlations",
        "_check_convergence",
        "_check_qpa_and_structure",
    ):
        assert callable(getattr(RietveldCritic, method_name, None)), f"Отсутствует {method_name} в RietveldCritic"

    analyze_len = len(inspect.getsource(RietveldCritic.analyze).splitlines())
    assert analyze_len <= 60, f"RietveldCritic.analyze() слишком длинный ({analyze_len} строк)"

    # 2. Удалённый мёртвый код (CSS и get_glossary_keys)
    assert not hasattr(glossary_mod, "get_glossary_keys")
    for theme_key in ("dark", "light"):
        css = build_theme_css(theme_key)
        assert ".rp-delta-good" not in css and ".rp-delta-bad" not in css

    # 3. SVG go.Scatter для штрихов Брэгга
    sess, res = _prepare_session_with_fit(tmp_path, "p2_04_svg")
    fig = build_diffraction_figure(res, theme="dark")
    bragg_traces = [tr for tr in fig.data if tr.name and tr.name.startswith("hkl:")]
    assert bragg_traces and all(tr.type == "scatter" for tr in bragg_traces)

    # 4. P2-05: формулы глоссария
    pf = glossary_mod.get_glossary_entry("phase_fraction")
    assert "V_p" in pf.physics and "HAP Scale" in pf.physics
    dmp = glossary_mod.get_glossary_entry("damping")
    assert "Марквардт" in dmp.physics and "4·Damping" in dmp.physics
    esd = glossary_mod.get_glossary_entry("esd")
    assert "√2·σ" in esd.when_to_refine and "Bérar" in esd.risks_and_correlations

    # 5. diagnostics.py остаётся универсальным (без ZIF-8 / MOF)
    diag_src = (PROJECT_ROOT / "core" / "diagnostics.py").read_text(encoding="utf-8")
    assert "ZIF-8" not in diag_src and "MOF" not in diag_src


# ---------------------------------------------------------------------------
# P2-06: Единый scripts/find_env.bat, CRLF без BOM, без RietveldPilot и v1.0.0
# ---------------------------------------------------------------------------
def test_p2_06_bat_unification_and_brand_cleanup() -> None:
    bat_paths = [
        PROJECT_ROOT / "scripts" / "find_env.bat",
        PROJECT_ROOT / "run.bat",
        PROJECT_ROOT / "update.bat",
        PROJECT_ROOT / "install.bat",
    ]
    for bp in bat_paths:
        assert bp.is_file(), f"Отсутствует {bp}"
        raw = bp.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM запрещён в {bp.name}"
        assert b"\r\n" in raw, f"Ожидается CRLF в {bp.name}"
        assert b"\n" not in raw.replace(b"\r\n", b""), f"Голый LF в {bp.name}"
        text = raw.decode("utf-8")
        assert "EnableDelayedExpansion" not in text, f"Уберите EnableDelayedExpansion из {bp.name}"
        assert "v1.0.0" not in text, f"Жёстко зашитая версия v1.0.0 в {bp.name}"

    for caller in ("run.bat", "update.bat", "install.bat"):
        text = (PROJECT_ROOT / caller).read_text(encoding="utf-8")
        assert r"scripts\find_env.bat" in text, f"{caller} должен вызывать scripts\\find_env.bat"

    # build_release.py больше не содержит RietveldPilot_Portable
    br_src = (PROJECT_ROOT / "scripts" / "build_release.py").read_text(encoding="utf-8")
    assert "RietveldPilot" not in br_src

    # Старые тесты Этапов 1–9 очищены от RietveldPilot в заголовках/баннерах
    for name in (
        "test_stage1.py",
        "test_stage2.py",
        "test_stage3.py",
        "test_stage4.py",
        "test_stage5.py",
        "test_stage6_validation.py",
        "test_stage7.py",
        "test_stage8_dat_and_reports.py",
        "test_stage9_phase_and_texture.py",
    ):
        src = (PROJECT_ROOT / "tests" / name).read_text(encoding="utf-8")
        assert "RietveldPilot" not in src and "RIETVELDPILOT" not in src, f"Остался бренд в {name}"

    if os.name == "nt":
        for bat_cmd in ("install.bat", "update.bat"):
            proc = subprocess.run(
                ["cmd", "/c", str(PROJECT_ROOT / bat_cmd), "--check-only"],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            assert proc.returncode == 0, f"{bat_cmd} --check-only код {proc.returncode}:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# P2-07 & v1.1.0 prep: версия, ENV_SCHEMA_VERSION=1, CI, unit-набор и сборка AppCode.zip
# ---------------------------------------------------------------------------
def test_p2_07_and_v1_1_0_release_readiness(tmp_path: Path) -> None:
    assert APP_NAME == "Diffracta"
    assert APP_VERSION == "1.1.0"
    assert ENV_SCHEMA_VERSION == 1

    assert (PROJECT_ROOT / "pytest.ini").is_file()
    assert (PROJECT_ROOT / "tests" / "conftest.py").is_file()
    assert (PROJECT_ROOT / "tests" / "unit" / "test_core_unit.py").is_file()
    ci_path = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    ci_text = ci_path.read_text(encoding="utf-8")
    assert "pytest tests/unit -v" in ci_text

    chg_text = (PROJECT_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [1.1.0]" in chg_text
    plan_text = (PROJECT_ROOT / "docs" / "PLAN.md").read_text(encoding="utf-8")
    assert "Этап 16" in plan_text

    # Тестовая сборка Diffracta-v1.1.0-AppCode.zip в tmp_path
    out_dir = tmp_path / "release_v1_1_0"
    rc = build_release_mod.main(["--code-only", "--out-dir", str(out_dir)])
    assert rc == 0
    zip_path = out_dir / "Diffracta-v1.1.0-AppCode.zip"
    sums_path = out_dir / "SHA256SUMS.txt"
    assert zip_path.is_file() and sums_path.is_file()

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "scripts/find_env.bat" in names
        manifest = json.loads(zf.read("release_manifest.json").decode("utf-8"))
        assert manifest["app_version"] == "1.1.0"
        assert manifest["env_schema_version"] == 1
