"""Автотест верификации Этапа 9 (Diffracta — пики эксперимента, предпросмотр штрихов, текстура Fo2/Fc2).

Проверяет:
1. Поиск пиков эксперимента (detect_experimental_peaks) на реальном ZIF-8 3.1.txt и на
   синтетическом спектре с высоким флуоресцентным фоном (~25 000 имп.) + выявление
   неиндексированного пика примеси и экспорт peaks.csv.
2. Предпросмотр штрихов Брэгга .cif ДО запуска уточнения (preview_phase_reflections)
   на реальном GSASIIscriptable без мутации истории Undo, с реакцией на активность фаз
   и отображением на build_raw_diffraction_figure().
3. Извлечение реальных Fo^2 и Fc^2 из RefList после уточнения, диагностику текстуры
   analyze_reflection_texture() и информационную подсказку TEXTURE_DETECTED_HINT в Критике
   (при сохранении STEP_CLEAN для чистого синтетического случая без рефлексов).
4. Сквозной сценарий UI в Streamlit AppTest (штрихи до уточнения, чекбокс «Непокрытые пики»,
   вкладка фазового скрининга, peaks.csv и быстрое применение оси [h k l] для March-Dollase).
"""

from __future__ import annotations

import csv
import io
import math
import os
import shutil
import sys
import tempfile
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

from core.diagnostics import DiagnosticSeverity, analyze_refinement
from core.dron_parser import (
    DEFAULT_INSTRUMENTS_DIR,
    DEFAULT_SAMPLES_DIR,
    parse_dron_txt,
)
from core.gsas_engine import (
    EIGHT_PI_SQ,
    AtomInfo,
    BraggReflection,
    CellParameters,
    FitMetrics,
    ParamValue,
    PhaseResults,
    RefinementResult,
    RietveldSession,
)
from core.phase_analysis import (
    analyze_reflection_texture,
    detect_experimental_peaks,
    export_peaks_csv,
)
from ui.plots import build_diffraction_figure, build_raw_diffraction_figure


def _make_synthetic_result_with_reflections(
    reflections: list[BraggReflection],
    md_value: float = 1.0,
    md_refined: bool = False,
) -> RefinementResult:
    """Создает локальный чистый RefinementResult для юнит-проверки Критика по текстуре."""
    x = np.linspace(5.0, 80.0, 100)
    y = np.full_like(x, 100.0)
    cell = CellParameters(
        a=ParamValue(10.0, 0.001, True),
        b=ParamValue(10.0, 0.001, True),
        c=ParamValue(10.0, 0.001, True),
        alpha=ParamValue(90.0, 0.0, False),
        beta=ParamValue(90.0, 0.0, False),
        gamma=ParamValue(90.0, 0.0, False),
        volume=ParamValue(1000.0, 0.5, True),
        space_group="P m -3 m",
        crystal_system="m-3m",
    )
    atoms = [
        AtomInfo("M1", "Ti", 0.0, 0.0, 0.0, 1.0, "I", 0.02, EIGHT_PI_SQ * 0.02, None, 1, ""),
    ]
    phase = PhaseResults(
        name="TestPhase",
        phase_id=0,
        space_group="P m -3 m",
        active=True,
        lebail=False,
        cell=cell,
        weight_fraction_pct=100.0,
        weight_fraction_esd_pct=0.0,
        hap_scale=ParamValue(1.0, None, False, "0:0:Scale"),
        size=ParamValue(0.05, 0.002, True, "0:0:Size;i"),
        mustrain=ParamValue(200.0, 30.0, False, "0:0:Mustrain;i"),
        march_dollase=ParamValue(md_value, 0.01 if md_refined else None, md_refined, "0:0:MD"),
        march_dollase_hkl=(0, 0, 1),
        atoms=atoms,
        reflections=reflections,
    )
    return RefinementResult(
        step_id=1,
        description="Synthetic texture check",
        mode="rietveld",
        metrics=FitMetrics(rwp=7.0, rp=5.0, rexp=4.5, gof=1.55, chi2=2.4, n_obs=3000, n_vars=6, converged=True),
        two_theta=x,
        y_obs=y,
        y_calc=y,
        y_bkg=y,
        y_diff=np.zeros_like(x),
        limits=(5.0, 80.0),
        zero=ParamValue(-0.01, 0.001, True, ":0:Zero"),
        sample_displacement=ParamValue(0.0, None, False, ":0:Shift"),
        sample_displacement_key="Shift",
        sh_l=ParamValue(0.002, None, False, ":0:SH/L"),
        histogram_scale=ParamValue(1.0, 0.01, True, ":0:Scale"),
        phases={"TestPhase": phase},
        high_correlations=[],
        all_refined_params={},
    )


def _check_experimental_peak_detection(work_dir: Path) -> None:
    print("\n[1] Проверка поиска пиков эксперимента (ZIF-8 3.1 и высокий флуоресцентный фон ~25 000):")

    # 1.1 Реальный образец ZIF-8 3.1.txt
    zif_data = parse_dron_txt(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt")
    lam1 = float(zif_data.radiation.lambda1 or 1.54060)
    real_peaks = detect_experimental_peaks(
        zif_data.two_theta,
        zif_data.intensity,
        lambda1=lam1,
        limits=(5.0, 60.0),
    )
    assert len(real_peaks) >= 10, f"Ожидалось >= 10 пиков на ZIF-8 3.1, получено {len(real_peaks)}"
    first_strong = next((p for p in real_peaks if 7.0 <= p.two_theta <= 7.6), None)
    assert first_strong is not None, "Не найден главный рефлекс (110) ZIF-8 в районе 7.3°!"
    assert math.isclose(first_strong.d_spacing, 12.0, abs_tol=0.6)
    assert first_strong.rel_intensity_pct >= 80.0

    # 1.2 Синтетический спектр с высоким флуоресцентным фоном (~25 000 имп.) и 1 примесным пиком
    rng = np.random.default_rng(42)
    tth = np.arange(10.0, 60.0, 0.02, dtype=np.float64)
    bkg = 25000.0 + 40.0 * (tth - 10.0)
    peak_defs = [
        (15.20, 3200.0, 0.09),
        (26.80, 4800.0, 0.10),
        (34.10, 2900.0, 0.10),
        (44.50, 4100.0, 0.10),  # Примесный пик (без фазы)
    ]
    signal_y = bkg.copy()
    for pos, amp, sig in peak_defs:
        signal_y += amp * np.exp(-0.5 * ((tth - pos) / sig) ** 2)
    noisy_y = rng.poisson(signal_y).astype(np.float64)

    phase_a_refs = [
        BraggReflection(1, 0, 0, 6, lam1 / (2.0 * math.sin(math.radians(15.20 / 2.0))), 15.20),
        BraggReflection(1, 1, 0, 12, lam1 / (2.0 * math.sin(math.radians(26.80 / 2.0))), 26.80),
        BraggReflection(1, 1, 1, 8, lam1 / (2.0 * math.sin(math.radians(34.10 / 2.0))), 34.10),
    ]
    syn_peaks = detect_experimental_peaks(
        tth,
        noisy_y,
        lambda1=lam1,
        prominence_sigma=5.0,
        phase_reflections={"PhaseA": phase_a_refs},
        match_tol_deg=0.25,
    )
    assert len(syn_peaks) == 4, f"Ожидалось ровно 4 пика на высоком фоне, получено {len(syn_peaks)}: {[round(p.two_theta, 2) for p in syn_peaks]}"

    unidx_peaks = [p for p in syn_peaks if p.unindexed]
    idx_peaks = [p for p in syn_peaks if not p.unindexed]
    assert len(idx_peaks) == 3 and all(p.matched_phases == ["PhaseA"] for p in idx_peaks)
    assert len(unidx_peaks) == 1 and abs(unidx_peaks[0].two_theta - 44.50) <= 0.1

    csv_bytes = export_peaks_csv(syn_peaks, output_path=work_dir / "peaks.csv")
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    parsed = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
    assert parsed[0] == ["2theta (deg)", "d (A)", "I_obs", "I_net", "I_rel (%)", "Фазы", "Статус"]
    assert len(parsed) == 5
    assert any("Не индексирован" in row[-1] for row in parsed[1:])

    print(
        f"  OK | ZIF-8: {len(real_peaks)} пиков (главный 2θ={first_strong.two_theta:.2f}°, d={first_strong.d_spacing:.2f} Å); "
        "фон 25 000 имп.: 4/4 пиков, примесный 44.50° помечен unindexed."
    )


def _check_preview_phase_reflections_before_refinement(work_dir: Path) -> None:
    print("\n[2] Проверка предпросмотра штрихов Брэгга .cif ДО запуска уточнения:")
    sess = RietveldSession("stage9_preview", workspace_root=work_dir)
    data = sess.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=5,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    assert len(sess.get_history()) == 1

    preview = sess.preview_phase_reflections()
    assert "ZIF-8" in preview
    zif_refs = preview["ZIF-8"]
    assert len(zif_refs) > 100, f"Ожидалось > 100 рефлексов ZIF-8, получено {len(zif_refs)}"
    assert (zif_refs[0].h, zif_refs[0].k, zif_refs[0].l) == (1, 1, 0)
    assert 7.0 < zif_refs[0].two_theta < 7.6
    assert 11.5 < zif_refs[0].d_spacing < 12.6
    assert zif_refs[0].mult == 12
    assert len(sess.get_history()) == 1, "Предпросмотр не должен создавать шаги истории Undo!"

    # Проверка реакции на выключение/включение активности фазы
    sess.set_phase_active("ZIF-8", False)
    assert sess.preview_phase_reflections(active_only=True) == {}
    sess.set_phase_active("ZIF-8", True)
    assert len(sess.preview_phase_reflections(active_only=True)["ZIF-8"]) == len(zif_refs)

    # Проверка графика до уточнения с штрихами и непокрытыми пиками
    peaks = detect_experimental_peaks(
        data.two_theta,
        data.intensity,
        lambda1=float(data.radiation.lambda1 or 1.54060),
        phase_reflections=preview,
    )
    fake_unidx = [peaks[0]] if peaks else None
    fig_raw = build_raw_diffraction_figure(
        data,
        limits=(5.0, 75.0),
        intensity_scale="linear",
        theme="dark",
        phase_reflections=preview,
        unindexed_peaks=fake_unidx,
    )
    trace_names = {tr.name for tr in fig_raw.data}
    assert "hkl: ZIF-8" in trace_names
    assert "Непокрытые пики" in trace_names

    print(
        f"  OK | Предпросмотр до МНК: {len(zif_refs)} штрихов ZIF-8 "
        f"(первый {zif_refs[0].h, zif_refs[0].k, zif_refs[0].l} при 2θ={zif_refs[0].two_theta:.3f}°), "
        "история Undo не изменена."
    )


def _check_reflist_fo2_fc2_texture_and_critic(work_dir: Path) -> None:
    print("\n[3] Проверка извлечения Fo²/Fc² из RefList, анализа текстуры и Критика:")
    sess = RietveldSession("stage9_texture_real", workspace_root=work_dir)
    sess.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=10,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess.set_background(n_coeffs=8, refine=True)
    sess.set_scale_refinement(True)
    sess.run_refinement("Фон + Scale", damping=0.1)
    sess.set_cell_refinement(True)
    sess.set_zero_shift(True)
    res = sess.run_refinement("+ Ячейка + Zero", damping=0.1)

    zif_refs = res.phases["ZIF-8"].reflections
    assert len(zif_refs) > 50
    with_fo_fc = [
        r for r in zif_refs if r.f_obs_sq is not None and r.f_obs_sq > 0 and r.f_calc_sq is not None and r.f_calc_sq > 0
    ]
    assert len(with_fo_fc) > 20, "В RefList после уточнения должны присутствовать непустые Fo² и Fc²!"

    tex = analyze_reflection_texture(zif_refs, top_n=15)
    assert len(tex.strongest_reflections) == 15
    assert len(tex.candidate_axes) >= 1
    assert tex.median_ratio > 0.0 and tex.spread_factor >= 1.0

    # Проверка unindexed_peaks на графике уточнения
    fig_fit = build_diffraction_figure(res, unindexed_peaks=None)
    assert len(fig_fit.data) == 5

    # Проверка Критика:
    # 3.1 Чистый синтетический кейс без рефлексов остается строго STEP_CLEAN
    clean_syn = _make_synthetic_result_with_reflections(reflections=[], md_value=1.0, md_refined=False)
    issues_clean = analyze_refinement(clean_syn)
    assert len(issues_clean) == 1 and issues_clean[0].code == "STEP_CLEAN"

    # 3.2 Выраженный March-Dollase (refined=True, MD=0.72) -> TEXTURE_DETECTED_HINT
    md_syn = _make_synthetic_result_with_reflections(reflections=[], md_value=0.72, md_refined=True)
    issues_md = analyze_refinement(md_syn)
    assert any(
        i.code == "TEXTURE_DETECTED_HINT" and i.severity == DiagnosticSeverity.INFO
        for i in issues_md
    ), f"Ожидалась подсказка TEXTURE_DETECTED_HINT при MD=0.72: {issues_md}"

    # 3.3 Разброс Fo²/Fc² (> 2.5x) без March-Dollase -> TEXTURE_DETECTED_HINT
    spread_refs = [
        BraggReflection(0, 0, 2, 2, 5.0, 17.7, f_obs_sq=3000.0, f_calc_sq=1000.0),
        BraggReflection(1, 1, 0, 12, 4.0, 22.2, f_obs_sq=500.0, f_calc_sq=1000.0),
        BraggReflection(1, 0, 1, 12, 3.5, 25.4, f_obs_sq=1000.0, f_calc_sq=1000.0),
        BraggReflection(2, 0, 0, 6, 3.0, 29.7, f_obs_sq=950.0, f_calc_sq=1000.0),
        BraggReflection(2, 1, 1, 24, 2.5, 35.9, f_obs_sq=1050.0, f_calc_sq=1000.0),
    ]
    spread_syn = _make_synthetic_result_with_reflections(reflections=spread_refs, md_value=1.0, md_refined=False)
    issues_spread = analyze_refinement(spread_syn)
    tex_hints = [i for i in issues_spread if i.code == "TEXTURE_DETECTED_HINT" and i.severity == DiagnosticSeverity.INFO]
    assert tex_hints, f"Ожидалась подсказка TEXTURE_DETECTED_HINT при разбросе Fo²/Fc²=6x: {issues_spread}"
    assert "(0, 0, 1)" in tex_hints[0].recommendation

    print(
        f"  OK | Извлечено {len(with_fo_fc)} рефлексов с Fo²/Fc², разброс={tex.spread_factor:.2f}×, "
        f"ось-кандидат[0]={tex.candidate_axes[0]}; TEXTURE_DETECTED_HINT и STEP_CLEAN проверены."
    )


def _check_ui_apptest_preview_and_texture(work_dir: Path) -> None:
    print("\n[4] Сквозной UI-тест (AppTest): штрихи до уточнения, непокрытые пики и ось March–Dollase:")
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception

    # Программно загружаем тестовую фикстуру ZIF-8 3.1 (до запуска уточнения)
    assert not any(b.key == "btn_load_demo" for b in at.sidebar.button)
    demo_sess = RietveldSession(
        session_name=at.session_state["rp_session_name"],
        workspace_root=work_dir,
    )
    demo_sess.load_data(
        data_path=DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=5,
    )
    demo_sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    demo_sess.set_background(n_coeffs=8, refine=True)
    demo_sess.save_state()
    at.session_state["rp_session"] = demo_sess
    at.session_state["rp_result"] = None
    at.session_state["rp_prev_result"] = None
    at.session_state["rp_issues"] = []
    at.session_state["rp_last_error"] = None
    at.session_state["rp_export_cache"] = None
    at.session_state["rp_quick_report_cache"] = None
    at.session_state["rp_peaks_cache"] = None
    at.session_state["rp_state_version"] = int(at.session_state["rp_state_version"]) + 1
    at.run()
    assert not at.exception

    # История не должна увеличиться из-за preview_phase_reflections
    assert len(at.session_state["rp_session"].get_history()) == 1
    assert at.session_state["rp_peaks_cache"] is not None
    assert len(at.session_state["rp_peaks_cache"]["peaks"]) >= 5

    # Чекбокс «Непокрытые пики» и кнопка download peaks.csv
    chk_unidx = next(c for c in at.checkbox if c.key == "plot_show_unindexed")
    assert any(d.key == "dl_peaks_csv" for d in at.download_button)
    chk_unidx.set_value(True).run()
    assert not at.exception
    chk_unidx = next(c for c in at.checkbox if c.key == "plot_show_unindexed")
    chk_unidx.set_value(False).run()
    assert not at.exception

    # Запускаем 1 шаг уточнения и применяем рекомендованную ось для March-Dollase
    btn_run = next(b for b in at.sidebar.button if b.key == "btn_run_refinement")
    btn_run.click().run()
    assert not at.exception and at.session_state["rp_result"] is not None

    btn_apply_md = next(
        b for b in at.button if b.key and b.key.startswith("btn_apply_md_axis_ZIF-8_")
    )
    btn_apply_md.click().run()
    assert not at.exception

    snap = at.session_state["rp_session"].get_results(step_id=1, description="After MD axis apply")
    assert snap.phases["ZIF-8"].march_dollase.refined is True
    assert any(snap.phases["ZIF-8"].march_dollase_hkl)

    print(
        f"  OK | В UI проверены штрихи до МНК, непокрытые пики, peaks.csv и применение оси "
        f"{snap.phases['ZIF-8'].march_dollase_hkl} для March–Dollase."
    )


def test_stage9_phase_and_texture(tmp_path: Path) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 90)
    print("DIFFRACTA — ВЕРИФИКАЦИЯ ЭТАПА 9 (Поиск пиков, предпросмотр штрихов, текстура Fo²/Fc²)")
    print("=" * 90)

    work_dir = tmp_path / "stage9_phase_texture_test"
    work_dir.mkdir(parents=True, exist_ok=True)

    _check_experimental_peak_detection(work_dir)
    _check_preview_phase_reflections_before_refinement(work_dir)
    _check_reflist_fo2_fc2_texture_and_critic(work_dir)
    _check_ui_apptest_preview_and_texture(work_dir)

    print("\n" + "=" * 90)
    print("ВСЕ ПРОВЕРКИ ЭТАПА 9 ПРОЙДЕНЫ УСПЕШНО (0 ОШИБОК)")
    print("=" * 90)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="diffracta_stage9_") as _tmp:
        test_stage9_phase_and_texture(Path(_tmp))
