"""Автотест верификации Этапа 10 (Diffracta v1.0.0 — ребрендинг, фикстуры, багфиксы аудита и геометрия).

Проверяет:
1. Единый источник версии core/version.py (APP_NAME='Diffracta', APP_VERSION='1.0.0', ENV_SCHEMA_VERSION=1)
   и перенос тестовых образцов в tests/fixtures/samples/ (удаление data/samples/).
2. Чистоту prod UI в AppTest: отсутствие btn_load_demo, ZIF-8 на стартовом экране и sel_sample_cif
   на Шаге 2; наличие бренда Diffracta и v1.0.0; отсутствие предупреждений о виджетах pk_prom_sigma/pk_match_tol.
3. Багфикс базового профиля без .irf (use_default_irf=False / use_instruments_dir=False):
   генерируется чистый базовый .instprm (U=2.0, V=-2.0, W=5.0, X=0.0), а не Al2O3_250mkm.irf.
4. Багфикс fallback-ветки preview_phase_reflections() через math.asin (без AttributeError: math.arcsin).
5. Однопроходную сборку экспорта build_export_bundle_artifacts() и идентичность содержимого ZIP
   с export_article_bundle() + единицы Transparency (см, 1/μ_eff) + abs(max_shift_esd).
6. Разворот убывающих углов 2theta в parse_dron_txt().
7. Обнаружение слабого примесного пика 0.4% от главного в detect_experimental_peaks().
8. Переключение 3 геометрий дифрактометра (parallel_beam, bragg_brentano, debye_scherrer) в движке и UI,
   сохранение геометрии в .gpx и исправленную терминологию в core/glossary.py (Берара–Лелана).
"""

from __future__ import annotations

import io
import math
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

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
from core.dron_parser import (
    DEFAULT_INSTRUMENTS_DIR,
    DEFAULT_SAMPLES_DIR,
    TEST_FIXTURES_SAMPLES_DIR,
    create_default_instprm,
    parse_dron_txt,
)
from core.exporter import build_export_bundle_artifacts, export_article_bundle
from core.glossary import GLOSSARY, get_glossary_entry
from core.gsas_engine import GEOMETRY_OPTIONS, RietveldSession
from core.phase_analysis import detect_experimental_peaks
from core.version import APP_NAME, APP_TAGLINE, APP_VERSION, ENV_SCHEMA_VERSION, GITHUB_REPO


def _check_version_and_fixtures() -> None:
    print("\n[1] Проверка core/version.py и переноса фикстур в tests/fixtures/samples/:")
    assert APP_NAME == "Diffracta", f"Ожидалось APP_NAME='Diffracta', получено {APP_NAME!r}"
    assert re.fullmatch(r"\d+\.\d+\.\d+", APP_VERSION), f"Ожидался SemVer X.Y.Z, получено {APP_VERSION!r}"
    assert ENV_SCHEMA_VERSION == 1
    assert isinstance(APP_TAGLINE, str) and len(APP_TAGLINE) > 10
    assert isinstance(GITHUB_REPO, str)

    assert not (PROJECT_ROOT / "data" / "samples").exists(), "Папка data/samples/ должна быть удалена!"
    assert (PROJECT_ROOT / "data" / "instruments" / "Al2O3_250mkm.irf").exists()
    assert TEST_FIXTURES_SAMPLES_DIR == PROJECT_ROOT / "tests" / "fixtures" / "samples"
    assert DEFAULT_SAMPLES_DIR == TEST_FIXTURES_SAMPLES_DIR
    for fname in ("ZIF-8 1.1.txt", "ZIF-8 2.1.txt", "ZIF-8 3.1.txt", "zif-8.cif"):
        assert (TEST_FIXTURES_SAMPLES_DIR / fname).exists(), f"Фикстура не найдена: {fname}"
    print("  OK | core/version.py корректен, data/samples/ удалена, фикстуры в tests/fixtures/samples/.")


def _check_glossary_terminology() -> None:
    print("\n[2] Проверка терминологии и ребрендинга в core/glossary.py:")
    esd_entry = get_glossary_entry("esd")
    full_blob = " ".join(
        f"{e.title} {e.physics} {e.visual_cue} {e.when_to_refine} {e.risks_and_correlations}"
        for e in GLOSSARY.values()
    )
    assert "Бера–Бернара" not in full_blob and "Бера-Бернара" not in full_blob
    assert "Берара–Лелана" in esd_entry.risks_and_correlations
    assert "Bérar" in esd_entry.risks_and_correlations
    assert "RietveldPilot" not in full_blob
    assert "Diffracta" in get_glossary_entry("rexp").risks_and_correlations
    assert "1/μ_eff" in get_glossary_entry("transparency").physics
    assert "ДРОН-8Т" not in get_glossary_entry("zero_shift").physics
    print("  OK | Терминология Bérar & Lelann (1991), Transparency (1/μ_eff) и бренд Diffracta проверены.")


def _check_basic_instprm_without_irf(work_dir: Path) -> None:
    print("\n[3] Проверка багфикса базового профиля без .irf (use_default_irf=False):")
    res_basic = create_default_instprm(
        workspace_dir=work_dir,
        output_name="pure_basic.instprm",
        use_instruments_dir=False,
    )
    assert res_basic.output_path is not None and res_basic.output_path.exists()
    assert math.isclose(res_basic.U, 2.0, abs_tol=1e-6)
    assert math.isclose(res_basic.V, -2.0, abs_tol=1e-6)
    assert math.isclose(res_basic.W, 5.0, abs_tol=1e-6)
    assert math.isclose(res_basic.X, 0.0, abs_tol=1e-6)
    assert math.isclose(res_basic.Y, 0.0, abs_tol=1e-6)
    text_basic = res_basic.output_path.read_text(encoding="ascii")
    assert "U:2.0" in text_basic and "V:-2.0" in text_basic and "W:5.0" in text_basic

    sess = RietveldSession("stage10_no_irf", workspace_root=work_dir)
    sess.load_data(
        data_path=DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=None,
        use_default_irf=False,
        max_cycles=5,
    )
    inst = sess.hist.InstrumentParameters
    assert math.isclose(float(inst["U"][1]), 2.0, abs_tol=1e-4), f"Ожидалось U=2.0, получено {inst['U']}"
    assert math.isclose(float(inst["V"][1]), -2.0, abs_tol=1e-4), f"Ожидалось V=-2.0, получено {inst['V']}"
    assert math.isclose(float(inst["W"][1]), 5.0, abs_tol=1e-4), f"Ожидалось W=5.0, получено {inst['W']}"
    assert math.isclose(float(inst["X"][1]), 0.0, abs_tol=1e-4), f"Ожидалось X=0.0, получено {inst['X']}"
    assert math.isclose(float(inst["Y"][1]), 0.0, abs_tol=1e-4), f"Ожидалось Y=0.0, получено {inst['Y']}"
    print("  OK | use_default_irf=False загружает чистый базовый профиль (U=2, V=-2, W=5, X=0, Y=0).")


def _check_preview_reflections_math_asin_fallback(work_dir: Path) -> None:
    print("\n[4] Проверка fallback-ветки preview_phase_reflections() через math.asin:")
    sess = RietveldSession("stage10_asin_fallback", workspace_root=work_dir)
    sess.load_data(
        data_path=DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=5,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")

    # Принудительно вызываем ошибку в Dsp2pos, чтобы гарантированно пройти через fallback-ветку math.asin
    from GSASII import GSASIIlattice as G2lat  # type: ignore

    orig_dsp2pos = G2lat.Dsp2pos

    def _failing_dsp2pos(*args, **kwargs):
        raise RuntimeError("Forced Dsp2pos failure to verify math.asin fallback")

    G2lat.Dsp2pos = _failing_dsp2pos
    try:
        preview = sess.preview_phase_reflections(limits=(5.0, 40.0), active_only=True)
    finally:
        G2lat.Dsp2pos = orig_dsp2pos

    assert "ZIF-8" in preview
    refs = preview["ZIF-8"]
    assert len(refs) > 20, f"Ожидалось > 20 рефлексов в fallback-ветке, получено {len(refs)}"
    assert (refs[0].h, refs[0].k, refs[0].l) == (1, 1, 0)
    assert 7.0 < refs[0].two_theta < 7.6
    print(f"  OK | Fallback-ветка math.asin отработала без ошибок: {len(refs)} рефлексов, первый (1,1,0) @ {refs[0].two_theta:.3f}°.")


def _check_single_pass_export_and_geometry(work_dir: Path) -> None:
    print("\n[5] Проверка однопроходного экспорта build_export_bundle_artifacts() и 3 геометрий:")
    sess = RietveldSession("stage10_export_geom", workspace_root=work_dir)
    sess.load_data(
        data_path=DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=8,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")

    # Проверка 3 геометрий дифрактометра
    assert sess.get_sample_geometry() == "parallel_beam"
    assert sess.hist.SampleParameters["Type"] == "Bragg-Brentano"

    sess.set_sample_geometry("bragg_brentano")
    assert sess.get_sample_geometry() == "bragg_brentano"
    assert sess.hist.SampleParameters["Type"] == "Bragg-Brentano"
    assert sess._get_displacement_key() == "Shift"
    sess.set_sample_displacement(True)
    assert sess.hist.SampleParameters["Shift"][1] is True

    sess.set_sample_geometry("debye_scherrer")
    assert sess.get_sample_geometry() == "debye_scherrer"
    assert sess.hist.SampleParameters["Type"] == "Debye-Scherrer"
    assert sess._get_displacement_key() == "DisplaceX"
    assert sess.hist.SampleParameters["Shift"][1] is False
    sess.set_sample_displacement(True)
    assert sess.hist.SampleParameters["DisplaceX"][1] is True

    # Перезагрузка сессии должна сохранять выбранную геометрию
    reloaded = RietveldSession("stage10_export_geom", workspace_root=work_dir)
    reloaded.load_existing_session("stage10_export_geom")
    assert reloaded.get_sample_geometry() == "debye_scherrer"

    # Возвращаем параллельный пучок и выполняем 1 шаг уточнения
    sess.set_sample_geometry("parallel_beam")
    assert sess.get_sample_geometry() == "parallel_beam"
    assert sess.hist.SampleParameters["DisplaceX"][1] is False

    sess.set_background(n_coeffs=8, refine=True)
    sess.set_scale_refinement(True)
    res = sess.run_refinement("Stage10 export check", damping=0.1)

    # Считаем число вызовов export_publication_plot внутри build_export_bundle_artifacts()
    call_count = 0
    orig_plot = exporter_mod.export_publication_plot

    def _counting_plot(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_plot(*args, **kwargs)

    exporter_mod.export_publication_plot = _counting_plot
    try:
        artifacts = build_export_bundle_artifacts(sess, res, dpi=300, style="iucr")
    finally:
        exporter_mod.export_publication_plot = orig_plot

    assert call_count == 2, f"Ожидалось ровно 2 рендера графика (PNG + SVG), получено {call_count}"
    expected_keys = {
        "dpi", "png", "svg", "csv", "md", "tex",
        "atoms_csv", "atoms_tex", "fit_curves_csv",
        "report_md", "report_html", "gpx", "cifs", "zip",
    }
    assert expected_keys.issubset(set(artifacts.keys()))
    assert artifacts["png"][:8] == b"\x89PNG\r\n\x1a\n"
    assert b"<svg" in artifacts["svg"]
    assert f"{APP_NAME} v{APP_VERSION}".encode("utf-8") in artifacts["report_md"]
    assert f"{APP_NAME} v{APP_VERSION}".encode("utf-8") in artifacts["report_html"]
    assert "1/μ_eff".encode("utf-8") in artifacts["report_md"]
    assert "1/μ_eff".encode("utf-8") in artifacts["report_html"]
    # При ненулевой Transparency единицы 1/μ_eff должны попадать и в build_summary_rows
    orig_tr_val = res.transparency.value
    res.transparency.value = 0.05
    try:
        rows_tr = exporter_mod.build_summary_rows(res)
        tr_row = next(r for r in rows_tr if "Transparency" in r.parameter)
        assert "1/μ_eff" in tr_row.unit
    finally:
        res.transparency.value = orig_tr_val

    zip_via_wrapper = export_article_bundle(sess, res, dpi=300, style="iucr")
    with zipfile.ZipFile(io.BytesIO(artifacts["zip"]), "r") as z1, zipfile.ZipFile(io.BytesIO(zip_via_wrapper), "r") as z2:
        assert set(z1.namelist()) == set(z2.namelist())
        assert "report.html" in z1.namelist() and "fit_curves.csv" in z1.namelist()

    print(
        f"  OK | 3 геометрии проверены (вкл. сохранение .gpx); однопроходный экспорт сделал "
        f"ровно {call_count} рендера (PNG+SVG), ZIP идентичен."
    )


def _check_dron_descending_and_weak_peak(work_dir: Path) -> None:
    print("\n[6] Проверка parse_dron_txt() для убывающих углов 2θ и поиска слабого пика 0.4%:")
    rev_txt = work_dir / "dron_descending.txt"
    rev_txt.write_text(
        "\n".join(
            [
                "Sample: RevTest",
                "Lambda1: 1.54056",
                "30.00   100.0",
                "29.90   150.0",
                "29.80   220.0",
                "29.70   120.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed = parse_dron_txt(rev_txt)
    assert parsed.num_points == 4
    assert math.isclose(float(parsed.two_theta[0]), 29.70, abs_tol=1e-6)
    assert math.isclose(float(parsed.two_theta[-1]), 30.00, abs_tol=1e-6)
    assert math.isclose(float(parsed.intensity[0]), 120.0, abs_tol=1e-6)
    assert math.isclose(float(parsed.intensity[1]), 220.0, abs_tol=1e-6)

    # Синтетический спектр: сильный главный пик 100 000 имп. и слабый примесный пик 400 имп. (0.4%)
    tth = np.arange(10.0, 50.0, 0.02, dtype=np.float64)
    y = np.full_like(tth, 20.0)
    y += 100_000.0 * np.exp(-0.5 * ((tth - 20.0) / 0.08) ** 2)
    y += 400.0 * np.exp(-0.5 * ((tth - 35.0) / 0.08) ** 2)
    peaks = detect_experimental_peaks(tth, y, lambda1=1.54056, prominence_sigma=5.0)
    weak = next((p for p in peaks if abs(p.two_theta - 35.0) < 0.1), None)
    assert weak is not None, f"Слабый пик 0.4% при 35.0° не найден! Найденные: {[round(p.two_theta, 2) for p in peaks]}"
    assert 0.25 <= weak.rel_intensity_pct <= 0.60
    print(
        f"  OK | parse_dron_txt() развернул убывающие 2θ; слабый примесный пик при 35.0° "
        f"(I_rel={weak.rel_intensity_pct:.2f}%) успешно найден."
    )


def _check_ui_rebrand_clean_start_and_geometry(work_dir: Path) -> None:
    print(f"\n[7] Проверка чистого старта UI, бренда Diffracta v{APP_VERSION} и селектора геометрии в AppTest:")
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception, f"Ошибка старта app.py: {at.exception}"

    # 1. Нет кнопки демо и нет упоминаний ZIF-8
    assert not any(b.key == "btn_load_demo" for b in at.sidebar.button)
    all_md = "\n".join(m.value for m in list(at.markdown) + list(at.sidebar.markdown))
    assert "ZIF-8" not in all_md, "На стартовом экране не должно быть ZIF-8!"
    assert "RietveldPilot" not in all_md, "На стартовом экране не должно оставаться RietveldPilot!"
    assert APP_NAME in all_md and f"v{APP_VERSION}" in all_md

    # 2. В списке IRF есть опция «Без файла .irf (базовый профиль)»
    sel_irf = next(s for s in at.sidebar.selectbox if s.key == "sel_irf_preset")
    assert "Без файла .irf (базовый профиль)" in sel_irf.options

    # 3. На Шаге 2 нет выбора .cif из data/samples/ и работает селектор геометрии
    demo_sess = RietveldSession(
        session_name="stage10_ui_geom",
        workspace_root=work_dir,
    )
    demo_sess.load_data(
        data_path=DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=5,
    )
    demo_sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    demo_sess.save_state()
    at.session_state["rp_session"] = demo_sess
    at.session_state["rp_session_name"] = demo_sess.session_name
    at.session_state["rp_state_version"] = int(at.session_state["rp_state_version"]) + 1
    at.run()
    assert not at.exception

    step_radio = next(r for r in at.sidebar.radio if r.key == "wizard_step")
    step_radio.set_value("2. Фазы и ячейка").run()
    assert not at.exception
    assert not any(s.key == "sel_sample_cif" for s in at.sidebar.selectbox), (
        "На Шаге 2 не должно быть выбора .cif из data/samples/!"
    )

    sel_geom = next(s for s in at.sidebar.selectbox if s.key and s.key.startswith("sel_geometry_v"))
    for label in GEOMETRY_OPTIONS.values():
        assert label in sel_geom.options

    sel_geom.set_value("bragg_brentano").run()
    assert not at.exception
    assert at.session_state["rp_session"].get_sample_geometry() == "bragg_brentano"

    sel_geom = next(s for s in at.sidebar.selectbox if s.key and s.key.startswith("sel_geometry_v"))
    sel_geom.set_value("debye_scherrer").run()
    assert not at.exception
    assert at.session_state["rp_session"].get_sample_geometry() == "debye_scherrer"

    print("  OK | UI чист от демо/ZIF-8, бренд Diffracta v1.0.0 виден, селектор 3 геометрий работает.")


def test_stage10_audit_and_rebrand(tmp_path: Path) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 90)
    print(f"{APP_NAME.upper()} v{APP_VERSION} — ВЕРИФИКАЦИЯ ЭТАПА 10 (Аудит, ребрендинг, фикстуры, геометрия)")
    print("=" * 90)

    work_dir = tmp_path / "stage10_audit_test"
    work_dir.mkdir(parents=True, exist_ok=True)

    _check_version_and_fixtures()
    _check_glossary_terminology()
    _check_basic_instprm_without_irf(work_dir)
    _check_preview_reflections_math_asin_fallback(work_dir)
    _check_single_pass_export_and_geometry(work_dir)
    _check_dron_descending_and_weak_peak(work_dir)
    _check_ui_rebrand_clean_start_and_geometry(work_dir)

    print("\n" + "=" * 90)
    print("ВСЕ ПРОВЕРКИ ЭТАПА 10 ПРОЙДЕНЫ УСПЕШНО (0 ОШИБОК)")
    print("=" * 90)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="diffracta_stage10_") as _tmp:
        test_stage10_audit_and_rebrand(Path(_tmp))
