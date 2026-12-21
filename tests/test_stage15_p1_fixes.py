r"""Регрессионные тесты Этапа 15 (Волна 2 стабилизации перед v1.1.0: все 22 пункта P1).

Каждый тест работает исключительно в `tmp_path` (без записи в рабочий `workspace/`) и покрывает:
- P1-01: оценка σ²/I методом вторых разностей без модификации I_obs + NON_POISSON_COUNTS;
- P1-03: NON_FINITE_VALUES, RWP_INCOMPARABLE_STEPS, PROFILE_DEGENERACY, NEGATIVE_TRANSPARENCY, NOT_CONVERGED при max_shift_esd=None;
- P1-04 & P1-05: перевод A->I в set_atom_refinement и строгое s.u.(U_eq) = sqrt(J C J^T) по полной ковариации;
- P1-06: выборочный сброс Equiv только при отключении атома из ограничения;
- P1-07: согласованное R_exp = R_wp / GOF для одиночной гистограммы;
- P1-08: обнуление неактивных Shift/DisplaceX/Transparency при смене геометрии;
- P1-09: исключение excluded_regions до оценки фона/шума, учёт Kα2 и фильтрация слабых F_c² в detect_experimental_peaks;
- P1-10: защита анализа текстуры от одного выброса, порог 3σ для March–Dollase и отключение подсказки при расходимости/ошибках;
- P1-11: CTHM=0 -> Polariz=1.0, запрет отрицательных CTHM/S_L/D_L и 2-строчных .irf, предупреждения NPROF=5/λ/THRG;
- P1-12: Fortran D/d, якорь Result vector, запрет смешанных 2/3 колонок, комментарии излучения в .xy, обрыв GSAS/INS=0, точность .xye;
- P1-13: атомарный history_meta.json и откат при сбое get_results/_record_checkpoint;
- P1-14: персистентность _refine_scale (DiffractaRefineScale) и сохранение расчёта при rollback(0) загруженного .gpx;
- P1-15: export_gpx_path(save=False) без тихой перезаписи .gpx;
- P1-16: изоляция фаз активной гистограммы в многогистограммном .gpx и сброс Le Bail (newLeBail) при смене режима/расширении limits;
- P1-17: _GSAS_LOCK (RLock) и откат .gpx при ошибке add_phase;
- P1-18: однопроходный _escape_latex (math mode для chi^2, R_F^2, R_wp, 10^-6, без \textbackslash\{\}) и экранирование | в Markdown;
- P1-19: учёт excluded_regions в build_publication_figure (ylim/разрыв/штриховка) и столбцы used_in_fit/sigma/weight в fit_curves.csv;
- P1-20: уникальные регистронезависимые имена CIF/atoms в ZIP, TemporaryDirectory, пометка quickmode, format_val_esd (prec_exp>0 и NaN/<0), симметрийные углы refined=False;
- P1-21: откат при исключении в run_self_check, взаимоисключающие CLI-флаги (--check-only --zip), SemVer 2.0.0 pre-release, защита гонки потоков, update.bat EXIT_CODE==0;
- P1-22: pyarrow>=15,<23 в environment.yml, self-check (pyarrow + GSAS-II), экран ошибки EngineError в app.py, конечность coupled U_iso + damping=0.4;
- P1-23: динамический floor для log-шкалы Plotly и определение is_cubic строго по crystal_system.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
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

import core.updater as updater_mod
import scripts.apply_update as apply_update_mod
from core.diagnostics import DiagnosticSeverity, analyze_refinement
from core.dron_parser import (
    DEFAULT_INSTRUMENTS_DIR,
    DEFAULT_SAMPLES_DIR,
    DiffractionData,
    RadiationMetadata,
    convert_cthm_to_gsas_polariz,
    convert_irf_to_instprm,
    estimate_noise_variance_ratio,
    parse_dat,
    parse_dron_txt,
    parse_fullprof_irf,
    parse_xy_xye,
    save_as_xye,
)
from core.exporter import (
    SummaryRow,
    _escape_latex,
    build_export_bundle_artifacts,
    build_publication_figure,
    export_atoms_markdown,
    export_fit_curves_csv,
    export_phase_cifs,
    export_summary_latex,
    export_summary_markdown,
    format_val_esd,
)
from core.gsas_engine import (
    _GSAS_LOCK,
    AtomInfo,
    BraggReflection,
    CellParameters,
    EngineError,
    FitMetrics,
    ParamValue,
    PhaseResults,
    RefinementError,
    RefinementResult,
    RietveldSession,
    compute_ueq_esd_from_covariance,
)
from core.phase_analysis import analyze_reflection_texture, detect_experimental_peaks
from core.updater import (
    UpdateCheckResult,
    get_cached_update_result,
    is_newer_version,
    reset_background_update_cache,
    start_background_update_check,
)
from core.version import APP_VERSION, ENV_SCHEMA_VERSION
from ui.components import render_kpi_row
from ui.plots import _transform_intensity

ANISO_CIF = """data_aniso_test
_chemical_formula_sum            'Si'
_space_group_name_H-M_alt        'P 1'
_space_group_IT_number           1
_cell_length_a                   5.4310
_cell_length_b                   5.4310
_cell_length_c                   5.4310
_cell_angle_alpha                90.0
_cell_angle_beta                 90.0
_cell_angle_gamma                90.0
_cell_volume                     160.19
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_adp_type
_atom_site_U_iso_or_equiv
Si1 Si 0.0 0.0 0.0 1.0 Uani 0.012
loop_
_atom_site_aniso_label
_atom_site_aniso_U_11
_atom_site_aniso_U_22
_atom_site_aniso_U_33
_atom_site_aniso_U_12
_atom_site_aniso_U_13
_atom_site_aniso_U_23
Si1 0.010 0.012 0.014 0.001 0.000 0.000
"""

SI_CIF = """data_Si_stage15
_chemical_formula_sum            'Si'
_space_group_name_H-M_alt        'F d -3 m'
_space_group_IT_number           227
_cell_length_a                   5.4310
_cell_length_b                   5.4310
_cell_length_c                   5.4310
_cell_angle_alpha                90.0
_cell_angle_beta                 90.0
_cell_angle_gamma                90.0
_cell_volume                     160.19
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Si1 Si 0.125 0.125 0.125 1.0 0.006
"""


def _make_dummy_result(
    *,
    step_id: int = 1,
    mode: str = "rietveld",
    rwp: float = 8.0,
    gof: float = 1.4,
    converged: bool = True,
    max_shift_esd: float | None = 0.02,
    limits: tuple[float, float] = (5.0, 60.0),
    excluded_regions: list[tuple[float, float]] | None = None,
    zero_val: float = 0.01,
    zero_ref: bool = True,
    transparency_val: float = 0.0,
    transparency_ref: bool = False,
    inst_flags: dict[str, bool] | None = None,
    size_ref: bool = False,
    mustrain_ref: bool = False,
    md_val: float = 1.0,
    md_esd: float | None = None,
    md_ref: bool = False,
    reflections: list[BraggReflection] | None = None,
    phase_name: str = "PhaseA",
    crystal_system: str = "m3m",
    is_fractional_counts: bool = False,
    noise_variance_ratio: float | None = None,
    has_explicit_esd: bool = False,
    y_obs: np.ndarray | None = None,
    y_calc: np.ndarray | None = None,
    y_weight: np.ndarray | None = None,
) -> RefinementResult:
    tth = np.linspace(limits[0], limits[1], 100)
    yo = np.full_like(tth, 100.0) if y_obs is None else np.asarray(y_obs, dtype=np.float64)
    yc = np.full_like(tth, 100.0) if y_calc is None else np.asarray(y_calc, dtype=np.float64)
    yb = np.full_like(tth, 20.0)
    cell = CellParameters(
        a=ParamValue(5.431, 0.0002, True),
        b=ParamValue(5.431, 0.0002, True),
        c=ParamValue(5.431, 0.0002, True),
        alpha=ParamValue(90.0, None, False),
        beta=ParamValue(90.0, None, False),
        gamma=ParamValue(90.0, None, False),
        volume=ParamValue(160.19, 0.02, True),
        space_group="F d -3 m",
        crystal_system=crystal_system,
        is_refined=True,
    )
    ph = PhaseResults(
        name=phase_name,
        phase_id=0,
        space_group="F d -3 m",
        active=True,
        lebail=(mode == "lebail"),
        cell=cell,
        weight_fraction_pct=100.0 if mode == "rietveld" else None,
        weight_fraction_esd_pct=0.0 if mode == "rietveld" else None,
        hap_scale=ParamValue(1.0, None, False),
        size=ParamValue(0.1, 0.01 if size_ref else None, size_ref),
        mustrain=ParamValue(500.0, 20.0 if mustrain_ref else None, mustrain_ref),
        march_dollase=ParamValue(md_val, md_esd, md_ref),
        march_dollase_hkl=(0, 0, 1),
        atoms=[],
        reflections=list(reflections or []),
    )
    return RefinementResult(
        step_id=step_id,
        description=f"Step {step_id}",
        mode=mode,
        metrics=FitMetrics(
            rwp=rwp,
            rp=rwp * 0.8 if math.isfinite(rwp) else rwp,
            rexp=(rwp / gof) if (math.isfinite(rwp) and math.isfinite(gof) and gof > 0) else None,
            gof=gof,
            chi2=gof * gof if math.isfinite(gof) else gof,
            n_obs=tth.size,
            n_vars=8,
            converged=converged,
            max_shift_esd=max_shift_esd,
        ),
        two_theta=tth,
        y_obs=yo,
        y_calc=yc,
        y_bkg=yb,
        y_diff=yo - yc,
        limits=limits,
        zero=ParamValue(zero_val, 0.002 if zero_ref else None, zero_ref),
        sample_displacement=ParamValue(0.0, None, False),
        sample_displacement_key="Shift",
        sh_l=ParamValue(0.01, None, False),
        histogram_scale=ParamValue(1.0, 0.01, True),
        phases={phase_name: ph},
        excluded_regions=list(excluded_regions or []),
        transparency=ParamValue(transparency_val, 0.005 if transparency_ref else None, transparency_ref),
        instrument_profile_flags=dict(inst_flags or {}),
        y_weight=y_weight,
        is_fractional_counts=is_fractional_counts,
        noise_variance_ratio=noise_variance_ratio,
        has_explicit_esd=has_explicit_esd,
    )


# ---------------------------------------------------------------------------
# P1-01: Непуассоновский шум (дробные отсчёты / cps) без модификации данных
# ---------------------------------------------------------------------------
def test_p1_01_non_poisson_variance_ratio_and_warning() -> None:
    rng = np.random.default_rng(42)
    tth = np.linspace(5.0, 80.0, 2000)
    raw_counts = rng.poisson(300.0, size=tth.size).astype(np.float64)
    scaled_cps = raw_counts * 0.45  # дисперсия σ²/I ≈ 0.45
    before_copy = scaled_cps.copy()

    ratio, is_frac = estimate_noise_variance_ratio(tth, scaled_cps)
    assert np.array_equal(scaled_cps, before_copy), "estimate_noise_variance_ratio не должна менять массив интенсивностей!"
    assert is_frac is True
    assert ratio is not None and 0.30 < ratio < 0.65

    # Проверка на реальном ZIF-8 3.1.txt
    zif_data = parse_dron_txt(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt")
    assert zif_data.is_fractional_counts is True
    assert zif_data.noise_variance_ratio is not None and zif_data.noise_variance_ratio < 0.7

    # Критик выдаёт WARNING NON_POISSON_COUNTS без явного ESD, и НЕ выдаёт при has_explicit_esd=True
    res_warn = _make_dummy_result(is_fractional_counts=True, noise_variance_ratio=0.42, has_explicit_esd=False)
    codes_warn = {i.code for i in analyze_refinement(res_warn)}
    assert "NON_POISSON_COUNTS" in codes_warn

    res_explicit = _make_dummy_result(is_fractional_counts=True, noise_variance_ratio=0.42, has_explicit_esd=True)
    codes_explicit = {i.code for i in analyze_refinement(res_explicit)}
    assert "NON_POISSON_COUNTS" not in codes_explicit


# ---------------------------------------------------------------------------
# P1-03: Неконечные значения, несопоставимые шаги R_wp, вырождение профиля, Transparency < 0, NOT_CONVERGED
# ---------------------------------------------------------------------------
def test_p1_03_diagnostics_scientific_guards() -> None:
    # 1. NON_FINITE_VALUES
    res_nan = _make_dummy_result(rwp=float("nan"), y_calc=np.full(100, np.nan))
    issues_nan = analyze_refinement(res_nan)
    assert any(i.code == "NON_FINITE_VALUES" and i.severity == DiagnosticSeverity.ERROR for i in issues_nan)

    # 2. Несопоставимые шаги (смена пределов / режима / исключённых областей) -> INFO вместо ERROR RWP_DEGRADED
    prev = _make_dummy_result(step_id=1, rwp=8.0, limits=(5.0, 60.0))
    curr_lim = _make_dummy_result(step_id=2, rwp=12.0, limits=(10.0, 60.0))
    issues_incomp = analyze_refinement(curr_lim, previous=prev)
    codes_incomp = {i.code for i in issues_incomp}
    assert "RWP_INCOMPARABLE_STEPS" in codes_incomp
    assert "RWP_DEGRADED" not in codes_incomp

    # Сопоставимые шаги с ростом R_wp по-прежнему дают ERROR RWP_DEGRADED
    curr_comp = _make_dummy_result(step_id=2, rwp=12.0, limits=(5.0, 60.0))
    assert any(i.code == "RWP_DEGRADED" for i in analyze_refinement(curr_comp, previous=prev))

    # 3. PROFILE_DEGENERACY (одновременно U/V/W/X/Y + Size/Mustrain)
    res_deg = _make_dummy_result(inst_flags={"U": True, "W": False}, size_ref=True)
    assert any(i.code == "PROFILE_DEGENERACY" and i.severity == DiagnosticSeverity.WARNING for i in analyze_refinement(res_deg))

    # 4. NEGATIVE_TRANSPARENCY
    res_tr = _make_dummy_result(transparency_val=-0.05, transparency_ref=True)
    assert any(i.code == "NEGATIVE_TRANSPARENCY" and i.severity == DiagnosticSeverity.WARNING for i in analyze_refinement(res_tr))

    # 5. converged=False при max_shift_esd=None -> NOT_CONVERGED, НЕ STEP_CLEAN
    res_unconv = _make_dummy_result(converged=False, max_shift_esd=None)
    codes_unconv = {i.code for i in analyze_refinement(res_unconv)}
    assert "NOT_CONVERGED" in codes_unconv
    assert "STEP_CLEAN" not in codes_unconv


# ---------------------------------------------------------------------------
# P1-04 & P1-05: Анизотропные ADP (A -> I и ковариация J C J^T для U_eq)
# ---------------------------------------------------------------------------
def test_p1_04_p1_05_aniso_atom_a_to_i_and_ueq_covariance(tmp_path: Path) -> None:
    # 1. Точное распространение ковариации σ²(U_eq) = J C J^T (включая корреляции!)
    ortho_cell = {"length_a": 10.0, "length_b": 10.0, "length_c": 10.0, "angle_alpha": 90.0, "angle_beta": 90.0, "angle_gamma": 90.0}
    u_names = ["0::AU11:0", "0::AU22:0", "0::AU33:0", "0::AU12:0", "0::AU13:0", "0::AU23:0"]
    # Полностью скоррелированные U11=U22=U33 с sigma=0.003: истинная sigma(Ueq)=0.003,
    # тогда как наивная sqrt(3*0.003^2)/3 дала бы 0.00173!
    sigma = 0.003
    cov_corr = np.full((3, 3), sigma * sigma, dtype=np.float64)
    esd_corr = compute_ueq_esd_from_covariance(ortho_cell, u_names, u_names[:3], cov_corr)
    assert esd_corr is not None and math.isclose(esd_corr, sigma, rel_tol=1e-9)

    # При отсутствии ковариационной матрицы или наличии зависимых компонент без ковариации -> None
    assert compute_ueq_esd_from_covariance(ortho_cell, u_names, u_names[:3], None) is None
    assert compute_ueq_esd_from_covariance(
        ortho_cell, u_names, ["0::AU11:0"], np.array([[sigma * sigma]]), dep_var_names={"0::AU22:0", "0::AU33:0"}
    ) is None

    # Неортогональная (моноклинная) ячейка с вкладом U13
    mono_cell = {"length_a": 8.0, "length_b": 9.0, "length_c": 10.0, "angle_alpha": 90.0, "angle_beta": 110.0, "angle_gamma": 90.0}
    cov_6 = np.diag([1e-6, 1e-6, 1e-6, 0.0, 4e-6, 0.0])
    esd_mono = compute_ueq_esd_from_covariance(mono_cell, u_names, u_names, cov_6)
    assert esd_mono is not None and esd_mono > math.sqrt(3e-6) / 3.0

    # 2. Реальный GSAS-II: перевод A -> I при set_atom_refinement(..., refine_u=True)
    aniso_cif = tmp_path / "aniso.cif"
    aniso_cif.write_text(ANISO_CIF, encoding="utf-8")
    sess = RietveldSession("p1_04_aniso", workspace_root=tmp_path)
    sess.load_data(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt", irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf")
    sess.add_phase(aniso_cif, name="AnisoSi")

    atoms_before = sess.get_atoms("AnisoSi")
    assert atoms_before[0].adp_type == "A"
    ueq_before = atoms_before[0].u_iso

    sess.set_atom_refinement("AnisoSi", "Si1", refine_u=True)
    atoms_after = sess.get_atoms("AnisoSi")
    assert atoms_after[0].adp_type == "I"
    assert math.isclose(atoms_after[0].u_iso, ueq_before, rel_tol=1e-4)
    assert "U" in atoms_after[0].refine_flags.upper()


# ---------------------------------------------------------------------------
# P1-06: Выборочный сброс Equiv только для атомов внутри ограничения
# ---------------------------------------------------------------------------
def test_p1_06_selective_equiv_constraint_clearing(tmp_path: Path) -> None:
    sess = RietveldSession("p1_06_equiv", workspace_root=tmp_path)
    sess.load_data(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt", irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf")
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")

    # Связываем только атомы C (в ZIF-8 их >= 2) в Equiv; Zn и N не входят в Equiv
    n_coupled = sess.set_group_uiso_refinement("ZIF-8", refine_u=True, elements=["C"], coupled=True)
    assert n_coupled >= 2
    assert sess.has_coupled_uiso_constraint("ZIF-8") is True

    atoms = sess.get_atoms("ZIF-8")
    zn_atom = next(a for a in atoms if a.element.upper().startswith("ZN"))
    c_atom = next(a for a in atoms if a.element.upper().startswith("C"))

    # Отключение U у несвязанного атома Zn НЕ должно ломать Equiv углеродов!
    sess.set_atom_refinement("ZIF-8", zn_atom.label, refine_xyz=False, refine_u=False, refine_frac=False)
    assert sess.has_coupled_uiso_constraint("ZIF-8") is True

    # Отключение U у атома C внутри Equiv ДОЛЖНО очистить Equiv!
    sess.set_atom_refinement("ZIF-8", c_atom.label, refine_xyz=False, refine_u=False, refine_frac=False)
    assert sess.has_coupled_uiso_constraint("ZIF-8") is False


# ---------------------------------------------------------------------------
# P1-07: R_exp = R_wp / GOF для одиночной гистограммы
# ---------------------------------------------------------------------------
def test_p1_07_rexp_consistent_with_rwp_over_gof(tmp_path: Path) -> None:
    sess = RietveldSession("p1_07_rexp", workspace_root=tmp_path)
    sess.load_data(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt", irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf")
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess.set_background(n_coeffs=6, refine=True)
    sess.set_scale_refinement(True)
    res = sess.run_refinement("P1-07 Rexp check", max_cycles=5)

    assert res.metrics.rwp is not None and res.metrics.rexp is not None and res.metrics.gof is not None
    assert math.isclose(res.metrics.rwp / res.metrics.rexp, res.metrics.gof, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# P1-08: Обнуление неактивных поправок при смене геометрии
# ---------------------------------------------------------------------------
def test_p1_08_geometry_switch_resets_inactive_values(tmp_path: Path) -> None:
    sess = RietveldSession("p1_08_geom", workspace_root=tmp_path)
    sess.load_data(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt", irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf")

    sess.set_sample_geometry("bragg_brentano")
    sess.set_sample_displacement(True, value=55.0)
    sess.set_transparency(True, value=0.04)
    assert math.isclose(float(sess.hist.SampleParameters["Shift"][0]), 55.0)
    assert math.isclose(float(sess.hist.SampleParameters["Transparency"][0]), 0.04)

    # Переключение на parallel_beam обязано обнулить Shift и Transparency
    sess.set_sample_geometry("parallel_beam")
    assert float(sess.hist.SampleParameters["Shift"][0]) == 0.0
    assert bool(sess.hist.SampleParameters["Shift"][1]) is False
    assert float(sess.hist.SampleParameters["Transparency"][0]) == 0.0
    assert bool(sess.hist.SampleParameters["Transparency"][1]) is False

    # Переключение Debye-Scherrer -> Bragg-Brentano обнуляет DisplaceX
    sess.set_sample_geometry("debye_scherrer")
    sess.set_sample_displacement(True, value=30.0)
    assert math.isclose(float(sess.hist.SampleParameters["DisplaceX"][0]), 30.0)
    sess.set_sample_geometry("bragg_brentano")
    assert float(sess.hist.SampleParameters["DisplaceX"][0]) == 0.0
    assert bool(sess.hist.SampleParameters["DisplaceX"][1]) is False


# ---------------------------------------------------------------------------
# P1-09: Поиск пиков: excluded_regions до оценки фона/шума, Kα2, фильтр слабых F_c²
# ---------------------------------------------------------------------------
def test_p1_09_peaks_excluded_regions_ka2_and_weak_reflections() -> None:
    tth = np.linspace(10.0, 70.0, 3001)
    y = np.full_like(tth, 50.0)
    # Реальный образец: пик на 25° (I=500), дублет Kα1+Kα2 на 60° (λ1=1.5406, λ2=1.5444 -> 60.165°)
    lam1, lam2 = 1.54060, 1.54440
    tth_ka1 = 60.0
    sin_th2 = (lam2 / lam1) * math.sin(math.radians(tth_ka1 / 2.0))
    tth_ka2 = 2.0 * math.degrees(math.asin(sin_th2))

    y += 500.0 * np.exp(-0.5 * ((tth - 25.0) / 0.08) ** 2)
    y += 1200.0 * np.exp(-0.5 * ((tth - tth_ka1) / 0.04) ** 2)
    y += 600.0 * np.exp(-0.5 * ((tth - tth_ka2) / 0.04) ** 2)
    # Гигантский паразитный пик держателя в исключённой области [42, 46]
    y += 80000.0 * np.exp(-0.5 * ((tth - 44.0) / 0.15) ** 2)

    refls = {
        "MainPhase": [
            # Пренебрежимо слабый рефлекс (F_c² = 0.001 против 10000) на 25° — не должен покрывать пик!
            BraggReflection(1, 0, 0, 2, 3.56, 25.0, f_obs_sq=50.0, f_calc_sq=0.001),
            # Сильный рефлекс на 60° — должен покрыть и Kα1, и Kα2!
            BraggReflection(2, 2, 0, 12, 1.54, tth_ka1, f_obs_sq=10000.0, f_calc_sq=10000.0),
        ]
    }

    peaks = detect_experimental_peaks(
        two_theta=tth,
        intensity=y,
        lambda1=lam1,
        lambda2=lam2,
        wavelength_ratio=0.5,
        limits=(10.0, 70.0),
        excluded_regions=[(42.0, 46.0)],
        prominence_sigma=5.0,
        phase_reflections=refls,
        match_tol_deg=0.08,
    )
    # Паразитный пик 44° исключён и не задавил обнаружение пика на 25°
    assert not any(42.0 <= p.two_theta <= 46.0 for p in peaks)
    p25 = [p for p in peaks if abs(p.two_theta - 25.0) < 0.2]
    assert len(p25) == 1
    assert p25[0].unindexed is True, "Сверхслабый рефлекс F_c² < 0.5% не должен маскировать примесный пик!"

    # Kα2 плечо на ~60.165° покрыто фазой, а не помечено как непокрытая примесь
    p_ka2 = [p for p in peaks if abs(p.two_theta - tth_ka2) < 0.08]
    assert len(p_ka2) == 1 and p_ka2[0].unindexed is False


# ---------------------------------------------------------------------------
# P1-10: Защита текстуры от одного выброса, 3σ для March–Dollase, гварды Критика
# ---------------------------------------------------------------------------
def test_p1_10_texture_single_outlier_md_3sigma_and_diagnostic_guards() -> None:
    # 1. Один выброс среди 10 рефлексов не должен давать texture_suspected=True
    refls_single = [
        BraggReflection(1, 0, i + 1, 6, 3.0 - 0.1 * i, 20.0 + 3.0 * i, f_obs_sq=100.0, f_calc_sq=100.0)
        for i in range(9)
    ] + [BraggReflection(0, 0, 2, 2, 2.5, 55.0, f_obs_sq=450.0, f_calc_sq=100.0)]
    tex_single = analyze_reflection_texture(refls_single)
    assert tex_single.spread_factor > 2.5
    assert tex_single.texture_suspected is False

    # 2. Два и более отклоняющихся рефлекса -> texture_suspected=True
    refls_multi = list(refls_single) + [
        BraggReflection(0, 0, 4, 2, 1.8, 60.0, f_obs_sq=35.0, f_calc_sq=100.0)
    ]
    tex_multi = analyze_reflection_texture(refls_multi)
    assert tex_multi.texture_suspected is True

    # 3. March–Dollase в пределах 3σ не заявляет о значимой текстуре
    res_md_insig = _make_dummy_result(md_val=1.09, md_esd=0.05, md_ref=True)
    assert not any(i.code == "TEXTURE_DETECTED_HINT" for i in analyze_refinement(res_md_insig))
    res_md_sig = _make_dummy_result(md_val=1.22, md_esd=0.02, md_ref=True)
    assert any(i.code == "TEXTURE_DETECTED_HINT" for i in analyze_refinement(res_md_sig))

    # 4. Подсказка по текстуре отключена при несходимости или ошибке Zero-shift
    res_unconv = _make_dummy_result(converged=False, reflections=refls_multi)
    assert "TEXTURE_DETECTED_HINT" not in {i.code for i in analyze_refinement(res_unconv)}
    res_bad_zero = _make_dummy_result(zero_val=0.40, zero_ref=True, reflections=refls_multi)
    assert "TEXTURE_DETECTED_HINT" not in {i.code for i in analyze_refinement(res_bad_zero)}


# ---------------------------------------------------------------------------
# P1-11: CTHM=0 -> Polariz=1.0, валидация .irf, предупреждения NPROF=5/λ/THRG
# ---------------------------------------------------------------------------
def test_p1_11_irf_warnings_cthm_zero_negative_sl_dl_and_multiline_reject(tmp_path: Path) -> None:
    assert math.isclose(convert_cthm_to_gsas_polariz(0.0), 1.0, abs_tol=1e-12)
    with pytest.raises(ValueError):
        convert_cthm_to_gsas_polariz(-0.1)

    # Отрицательные S_L / D_L отвергаются
    bad_asymm = tmp_path / "bad_asymm.irf"
    bad_asymm.write_text(
        "Title\n! TCH\nJOBT 1\nWAVE 1.54056 1.54439 0.5\nPROF 7 0.0\n"
        "0.01 -0.005 0.004 0.01 0.02 0.0\n"
        "ASYM -0.02 0.01\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        parse_fullprof_irf(bad_asymm)

    # 2-строчный .irf отвергается
    two_line_irf = tmp_path / "twoline.irf"
    two_line_irf.write_text(
        "Title\nJOBT 1\nWAVE 1.54056 1.54439 0.5\nPROF 7 0.0\n"
        "0.01 -0.005 0.004\n"
        "0.01 0.02 0.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        parse_fullprof_irf(two_line_irf)

    # NPROF=5 + CTHM=0 + расхождение λ + THRG выход за диапазон -> warnings заполнены
    nprof5_irf = tmp_path / "nprof5_warn.irf"
    nprof5_irf.write_text(
        "Title NPROF5\nJOBT 1\nWAVE 1.78897 1.79285 0.5\nCTHM 0.0\n"
        "THRG 10.0 0.02 60.0\nPROF 5 0.0\n"
        "0.02 -0.01 0.008 0.35 0.002 0.0\n",
        encoding="utf-8",
    )
    conv = convert_irf_to_instprm(
        irf_path=nprof5_irf,
        workspace_dir=tmp_path / "out_irf",
        radiation_override=RadiationMetadata(lambda1=1.54060, lambda2=1.54440, ratio=0.5),
        data_two_theta_range=(5.0, 90.0),
    )
    joined_w = "\n".join(conv.warnings)
    assert "NPROF=5" in joined_w and "max|ΔH|" in joined_w
    assert "CTHM=0" in joined_w
    assert "THRG" in joined_w
    assert "Несовпадение длины волны" in joined_w


# ---------------------------------------------------------------------------
# P1-12: Парсеры (Fortran D/d, Result vector, смешанные колонки, комментарии .xy, обрыв, точность)
# ---------------------------------------------------------------------------
def test_p1_12_parser_edge_cases_and_precision(tmp_path: Path) -> None:
    # 1. Fortran D + Result vector после числовых строк метаданных
    dron_txt = tmp_path / "fortran_dron.txt"
    dron_txt.write_text(
        "Sample: TestFortran\n"
        "Lambda1 = 1.54056D+00\n"
        "Lambda2 = 1.54439d+00\n"
        "R = 5.0D-01\n"
        "100 200\n"
        "300 400\n"
        "Result vector:\n"
        "10.000 120.5\n"
        "10.020 130.5\n"
        "10.040 140.5\n"
        "10.060 150.5\n"
        "10.080 160.5\n",
        encoding="utf-8",
    )
    parsed_txt = parse_dron_txt(dron_txt)
    assert math.isclose(parsed_txt.radiation.lambda1 or 0.0, 1.54056, abs_tol=1e-6)
    assert parsed_txt.num_points == 5 and math.isclose(parsed_txt.two_theta_min, 10.0)

    # 2. Смешанные 2/3-колоночные строки отвергаются
    mixed_xy = tmp_path / "mixed.xy"
    mixed_xy.write_text("10.0 100\n10.1 120 11\n10.2 130\n10.3 140\n10.4 150\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_xy_xye(mixed_xy)

    # 3. Извлечение излучения из комментариев .xy
    rad_xy = tmp_path / "with_rad.xy"
    rad_xy.write_text(
        "# Lambda1 = 1.78897\n# Lambda2 = 1.79285\n# R = 0.5\n"
        "10.0 100\n10.1 120\n10.2 130\n10.3 140\n10.4 150\n",
        encoding="utf-8",
    )
    parsed_xy = parse_xy_xye(rad_xy)
    assert parsed_xy.radiation.lambda1 is not None and math.isclose(parsed_xy.radiation.lambda1, 1.78897, abs_tol=1e-5)

    # 4. Обрыв GSAS BANK и 2-строчного INS=0
    trunc_gsas = tmp_path / "trunc_gsas.dat"
    trunc_gsas.write_text(
        "Truncated GSAS\n"
        "BANK 1 50 10 CONST 1000.0 2.0 0 0 ESD\n"
        "100 10 120 11 130 12\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        parse_dat(trunc_gsas)

    trunc_ins0 = tmp_path / "trunc_ins0.dat"
    trunc_ins0.write_text(
        "Title\n10.0 0.02 60.0\n100 110 120\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        parse_dat(trunc_ins0)

    # 5. Высокая точность координат в save_as_xye
    hi_prec = DiffractionData(
        source_path=tmp_path / "hi.xy",
        source_format="xy",
        encoding="utf-8",
        two_theta=np.array([20.000123456, 20.000223456, 20.000323456, 20.000423456, 20.000523456]),
        intensity=np.array([100.123456, 110.0, 120.0, 130.0, 140.0]),
    )
    out_xye = save_as_xye(hi_prec, tmp_path / "hi_out.xye")
    first_data_line = [ln for ln in out_xye.read_text(encoding="ascii").splitlines() if ln and not ln.startswith("#")][0]
    assert "20.000123456" in first_data_line


# ---------------------------------------------------------------------------
# P1-13: Атомарная запись history_meta.json и откат при сбое после do_refinements
# ---------------------------------------------------------------------------
def test_p1_13_atomic_history_meta_and_post_refinement_failure_rollback(tmp_path: Path) -> None:
    sess = RietveldSession("p1_13_rollback", workspace_root=tmp_path)
    sess.load_data(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt", irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf")
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess.set_background(n_coeffs=6, refine=True)
    sess.set_scale_refinement(True)

    hist_before = list(sess.get_history())
    step_before = sess._step_counter
    meta_before = json.loads(sess.history_meta_path.read_text(encoding="utf-8"))

    # Имитируем OSError при записи чекпоинта ПОСЛЕ завершения do_refinements
    with patch.object(sess, "_record_checkpoint", side_effect=OSError("disk full simulated")):
        with pytest.raises(RefinementError):
            sess.run_refinement("Simulated checkpoint crash", max_cycles=3)

    assert len(sess.get_history()) == len(hist_before)
    assert sess._step_counter == step_before
    assert not (sess.history_dir / f"step_{step_before:03d}.gpx").exists()
    assert not (sess.history_dir / "history_meta.tmp.json").exists()
    meta_after = json.loads(sess.history_meta_path.read_text(encoding="utf-8"))
    assert len(meta_after["records"]) == len(meta_before["records"])


# ---------------------------------------------------------------------------
# P1-14: Персистентность _refine_scale и сохранение результатов при rollback(0) загруженного .gpx
# ---------------------------------------------------------------------------
def test_p1_14_refine_scale_persistence_and_rollback_step0_loaded_gpx(tmp_path: Path) -> None:
    sess = RietveldSession("p1_14_scale", workspace_root=tmp_path)
    sess.load_data(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt", irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf")
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess.set_background(n_coeffs=6, refine=True)
    sess.set_scale_refinement(True)
    sess.run_refinement("Step 1", max_cycles=4)

    # Выключаем Scale, сохраняем и убеждаемся, что после reload флаг _refine_scale == False
    sess.set_scale_refinement(False)
    sess.save_state()

    sess2 = RietveldSession("p1_14_loaded", workspace_root=tmp_path)
    loaded_res = sess2.load_gpx(sess.gpx_path, copy_into_session=True)
    assert loaded_res is not None
    assert sess2._refine_scale is False
    assert sess2.has_calculated_results() is True

    # Делаем шаг 1 и откатываем к шагу 0 загруженного .gpx -> has_calculated_results() остаётся True!
    sess2.run_refinement("Step 1 after load", max_cycles=2)
    restored0 = sess2.rollback(0)
    assert sess2.has_calculated_results() is True
    assert restored0.metrics.rwp is not None


# ---------------------------------------------------------------------------
# P1-15: export_gpx_path(save=False) без тихой перезаписи
# ---------------------------------------------------------------------------
def test_p1_15_export_gpx_path_no_silent_overwrite(tmp_path: Path) -> None:
    sess = RietveldSession("p1_15_gpx", workspace_root=tmp_path)
    sess.load_data(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt", irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf")
    before_bytes = sess.gpx_path.read_bytes()

    # Мутация в памяти без save_state: export_gpx_path(save=False) НЕ переписывает диск
    sess.set_background(n_coeffs=10, refine=True)
    p = sess.export_gpx_path(save=False)
    assert p == sess.gpx_path
    assert sess.gpx_path.read_bytes() == before_bytes

    # Явный save=True записывает новое состояние
    sess.export_gpx_path(save=True)
    assert sess.gpx_path.read_bytes() != before_bytes


# ---------------------------------------------------------------------------
# P1-16: Изоляция фаз в многогистограммном .gpx и сброс Le Bail при смене режима / limits
# ---------------------------------------------------------------------------
def test_p1_16_multihistogram_isolation_and_lebail_reset(tmp_path: Path) -> None:
    sess = RietveldSession("p1_16_multi", workspace_root=tmp_path)
    sess.load_data(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt", irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf")
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")

    # Добавляем вторую гистограмму и вторую фазу, привязанную ТОЛЬКО ко второй гистограмме
    si_cif = tmp_path / "si_only_h2.cif"
    si_cif.write_text(SI_CIF, encoding="utf-8")
    hist2 = sess.gpx.add_powder_histogram(
        datafile=str(sess.diffraction_data.converted_path),
        iparams=str(sess.instprm_path),
    )
    sess.gpx.add_phase(phasefile=str(si_cif), phasename="Si_H2_Only", histograms=[hist2], fmthint="CIF")
    sess.save_state()

    sess_re = RietveldSession("p1_16_reloaded", workspace_root=tmp_path)
    sess_re.load_gpx(sess.gpx_path, copy_into_session=True)
    assert sess_re.multi_histogram_warning is not None
    assert sess_re.get_phase_names() == ["ZIF-8"]
    snap = sess_re.get_results()
    assert list(snap.phases.keys()) == ["ZIF-8"]

    # Сброс Le Bail при переключении rietveld -> lebail даже при непустом RefList
    sess_lb = RietveldSession("p1_16_lb", workspace_root=tmp_path)
    sess_lb.load_data(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt", irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf")
    sess_lb.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess_lb.set_background(n_coeffs=6, refine=True)
    sess_lb.run_refinement("Rietveld first", max_cycles=3)
    assert sess_lb._needs_lebail_init() is False

    sess_lb.set_mode("lebail")
    assert sess_lb._needs_lebail_init() is True

    # После запуска Le Bail флаг сбрасывается, а расширение Limits снова включает сброс
    sess_lb.set_limits(10.0, 40.0)
    sess_lb.run_refinement("LeBail init", max_cycles=2, lebail_init_cycles=5)
    assert sess_lb._needs_lebail_init() is False
    sess_lb.set_limits(5.0, 50.0)
    assert sess_lb._needs_lebail_init() is True


# ---------------------------------------------------------------------------
# P1-17: _GSAS_LOCK (RLock) и откат при ошибке add_phase
# ---------------------------------------------------------------------------
def test_p1_17_gsas_lock_and_add_phase_failure_rollback(tmp_path: Path) -> None:
    # Реентерабельная блокировка _GSAS_LOCK
    with _GSAS_LOCK:
        with _GSAS_LOCK:
            assert isinstance(_GSAS_LOCK, type(threading.RLock()))

    sess = RietveldSession("p1_17_addfail", workspace_root=tmp_path)
    sess.load_data(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt", irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf")
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")

    bad_cif = tmp_path / "broken.cif"
    bad_cif.write_text("NOT A VALID CIF AT ALL ###\n", encoding="utf-8")
    with pytest.raises(Exception):
        sess.add_phase(bad_cif, name="BrokenPhase")

    # Исходная фаза ZIF-8 и проект остались полностью целы
    assert sess.get_phase_names() == ["ZIF-8"]
    assert sess.gpx_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# P1-18: Однопроходный LaTeX escaper + экранирование | в Markdown
# ---------------------------------------------------------------------------
def test_p1_18_latex_single_pass_escape_and_markdown_pipe_escape() -> None:
    escaped = _escape_latex(r"a\b^c~d{e}_f%g$h#i&j")
    assert r"\textbackslash{}" in escaped
    assert r"\textbackslash\{\}" not in escaped
    assert r"\textasciicircum{}" in escaped
    assert r"\textasciitilde{}" in escaped
    assert r"\{e\}" in escaped
    assert r"\_f\%g\$h\#i\&j" in escaped

    rows = [
        SummaryRow("Фаза|1\nНовая", "chi^2", "1.234", ""),
        SummaryRow("Фаза|1\nНовая", "R_F^2 (Брэгга)", "5.67", "%"),
        SummaryRow("Фаза|1\nНовая", "R_wp", "8.90", "%"),
        SummaryRow("Фаза|1\nНовая", "Микродеформации", "120(15)", "10^-6"),
    ]
    tex = export_summary_latex(rows)
    assert r"$\chi^{2}$" in tex
    assert r"$R_{F}^{2}$" in tex
    assert r"$R_{\mathrm{wp}}$" in tex
    assert r"$10^{-6}$" in tex
    assert "chi^2" not in tex
    assert r"R\_F^2" not in tex

    md = export_summary_markdown(rows)
    assert r"Фаза\|1 Новая" in md
    for data_line in md.splitlines()[2:]:
        # Ровно 5 неэкранированных '|' на строку из 4 столбцов
        unescaped_pipes = [i for i, ch in enumerate(data_line) if ch == "|" and (i == 0 or data_line[i - 1] != "\\")]
        assert len(unescaped_pipes) == 5

    atom_md = export_atoms_markdown([])
    assert atom_md.startswith("| Фаза |")


# ---------------------------------------------------------------------------
# P1-19: Исключённые области в build_publication_figure и used_in_fit/sigma/weight в fit_curves.csv
# ---------------------------------------------------------------------------
def test_p1_19_excluded_regions_publication_plot_and_fit_curves_csv() -> None:
    tth = np.linspace(10.0, 60.0, 501)
    y_obs = np.full_like(tth, 100.0)
    y_calc = np.full_like(tth, 100.0)
    excl_mask = (tth >= 42.0) & (tth <= 46.0)
    y_obs[excl_mask] = 50000.0
    y_weight = np.where(excl_mask, 0.0, 1.0 / np.maximum(y_obs, 1.0))

    res = _make_dummy_result(
        limits=(10.0, 60.0),
        excluded_regions=[(42.0, 46.0)],
        y_obs=y_obs,
        y_calc=y_calc,
        y_weight=y_weight,
    )
    res.two_theta = tth
    res.y_bkg = np.full_like(tth, 20.0)
    res.y_diff = y_obs - y_calc

    fig = build_publication_figure(res)
    try:
        ax = fig.axes[0]
        ylim_lo, ylim_hi = ax.get_ylim()
        assert ylim_hi < 1000.0 and ylim_lo > -1000.0, f"Исключённый пик раздул ось Y: ({ylim_lo}, {ylim_hi})"
        # Проверяем, что добавлен patch с штриховкой для исключённой области
        assert any(getattr(p, "get_hatch", lambda: None)() == "///" for p in ax.patches)
    finally:
        plt.close(fig)

    csv_bytes = export_fit_curves_csv(res)
    parsed = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
    assert parsed[0] == ["two_theta", "y_obs", "y_calc", "y_bkg", "y_diff", "used_in_fit", "sigma", "weight"]
    excluded_rows = [r for r in parsed[1:] if 42.0 <= float(r[0]) <= 46.0]
    included_rows = [r for r in parsed[1:] if not (42.0 <= float(r[0]) <= 46.0)]
    assert len(excluded_rows) > 0 and all(r[5] == "0" and float(r[7]) == 0.0 for r in excluded_rows)
    assert len(included_rows) > 0 and all(r[5] == "1" and float(r[7]) > 0.0 and float(r[6]) > 0.0 for r in included_rows)


# ---------------------------------------------------------------------------
# P1-20: Коллизия имён фаз в CIF/ZIP, format_val_esd (prec_exp>0, NaN/<0), симметрийные углы
# ---------------------------------------------------------------------------
def test_p1_20_phase_filename_collision_format_val_esd_and_symmetry_fixed_angles(tmp_path: Path) -> None:
    assert format_val_esd(123.4, 19.6) == "1.2(2) × 10²"
    assert format_val_esd(12345.0, 145.0) == "1.235(15) × 10⁴"
    assert format_val_esd(10.0, float("nan")) == "—"
    assert format_val_esd(10.0, -0.05) == "—"

    si_cif = tmp_path / "si.cif"
    si_cif.write_text(SI_CIF, encoding="utf-8")
    sess = RietveldSession("p1_20_coll", workspace_root=tmp_path)
    sess.load_data(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt", irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf")
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="A B")
    sess.add_phase(si_cif, name="A_B")
    sess.set_background(n_coeffs=6, refine=True)
    sess.set_cell_refinement(True, phase_name="A B")
    res = sess.run_refinement("P1-20 collision", max_cycles=3)

    # У кубической фазы после Cell=True углы alpha/beta/gamma имеют refined=False и esd=None
    ph_ab = res.phases["A B"]
    assert ph_ab.cell.is_refined is True
    assert ph_ab.cell.a.refined is True and ph_ab.cell.a.esd is not None and ph_ab.cell.a.esd > 0
    assert ph_ab.cell.alpha.refined is False and ph_ab.cell.alpha.esd is None
    assert ph_ab.cell.beta.refined is False and ph_ab.cell.beta.esd is None
    assert ph_ab.cell.gamma.refined is False and ph_ab.cell.gamma.esd is None

    # Две фазы "A B" и "A_B" дают два различных CIF-файла и нет _bundle_tmp
    cifs = export_phase_cifs(sess, tmp_path / "cifs", active_only=True)
    cif_names_lower = {p.name.lower() for p in cifs.values()}
    assert len(cif_names_lower) == 2

    bundle = build_export_bundle_artifacts(sess, res, dpi=300, style="iucr")
    assert not (sess.session_dir / "_bundle_tmp").exists()
    with zipfile.ZipFile(io.BytesIO(bundle["zip"]), "r") as zf:
        znames = zf.namelist()
        cif_in_zip = [n for n in znames if n.endswith(".cif")]
        assert len(cif_in_zip) == 2 and len({n.lower() for n in cif_in_zip}) == 2
        atoms_csv_in_zip = [n for n in znames if n.startswith("atoms_") and n.endswith(".csv")]
        assert len(atoms_csv_in_zip) == 2 and len({n.lower() for n in atoms_csv_in_zip}) == 2
    assert "quickmode" in bundle["report_md"].decode("utf-8")
    assert "quickmode" in bundle["report_html"].decode("utf-8")


# ---------------------------------------------------------------------------
# P1-21: self-check rollback, CLI mutex (--check-only --zip), SemVer 2.0.0, гонка потоков, update.bat
# ---------------------------------------------------------------------------
def test_p1_21_updater_self_check_rollback_cli_mutex_semver_and_bg_race(tmp_path: Path) -> None:
    # 1. SemVer 2.0.0 pre-release
    assert is_newer_version("1.0.0", "1.0.0-rc1") is True
    assert is_newer_version("v1.0.0-rc1", "1.0.0") is False
    assert is_newer_version("1.1.0-alpha", "1.0.0") is False
    assert is_newer_version("1.1.0-alpha", "1.0.0", include_prerelease=True) is True
    assert is_newer_version("1.0.0-rc2", "1.0.0-rc1") is True
    assert is_newer_version("1.0.0-alpha.10", "1.0.0-alpha.2") is True

    # 2. Гонка фоновых потоков start_background_update_check(force=True)
    reset_background_update_cache()
    slow_started = threading.Event()
    release_slow = threading.Event()
    call_counter = {"n": 0}

    def fake_check(repo: str | None = None, current_version: str | None = None, timeout: float = 2.5) -> UpdateCheckResult:
        call_counter["n"] += 1
        idx = call_counter["n"]
        if idx == 1:
            slow_started.set()
            release_slow.wait(timeout=3.0)
            return UpdateCheckResult(status="update_available", current_version="1.0.0", latest_version="1.1.0")
        return UpdateCheckResult(status="up_to_date", current_version="1.0.0", latest_version="1.0.0")

    with patch.object(updater_mod, "check_for_updates", side_effect=fake_check):
        start_background_update_check(repo="owner/repo", current_version="1.0.0", force=True)
        assert slow_started.wait(timeout=2.0)
        start_background_update_check(repo="owner/repo", current_version="1.0.0", force=True)
        deadline = time.time() + 2.0
        while get_cached_update_result() is None and time.time() < deadline:
            time.sleep(0.02)
        assert get_cached_update_result() is not None
        assert get_cached_update_result().status == "up_to_date"
        release_slow.set()
        time.sleep(0.15)
        # Устаревший первый поток НЕ перетёр результат второго!
        assert get_cached_update_result().status == "up_to_date"
    reset_background_update_cache()

    # 3. Откат при TimeoutExpired в run_self_check + отказ CLI на --check-only --zip
    inst = tmp_path / "install"
    (inst / "core").mkdir(parents=True)
    (inst / "ui").mkdir(parents=True)
    (inst / "core" / "__init__.py").write_text("", encoding="utf-8")
    (inst / "core" / "version.py").write_text('APP_NAME="Diffracta"\nAPP_VERSION="1.0.0"\nENV_SCHEMA_VERSION=1\n', encoding="utf-8")
    (inst / "ui" / "__init__.py").write_text("", encoding="utf-8")
    (inst / "app.py").write_text("from core.version import APP_VERSION\n", encoding="utf-8")

    upd_zip = tmp_path / "Diffracta-v1.1.0-AppCode.zip"
    with zipfile.ZipFile(upd_zip, "w") as zf:
        zf.writestr("core/__init__.py", "")
        zf.writestr("core/version.py", 'APP_NAME="Diffracta"\nAPP_VERSION="1.1.0"\nENV_SCHEMA_VERSION=1\n')
        zf.writestr("ui/__init__.py", "")
        zf.writestr("app.py", "from core.version import APP_VERSION\n")

    # --check-only --zip должен отвергаться взаимоисключающей группой argparse без записи
    with pytest.raises(SystemExit) as exc_info:
        apply_update_mod.main(["--check-only", "--zip", str(upd_zip), "--yes", "--target-dir", str(inst)])
    assert exc_info.value.code == 2
    assert apply_update_mod.read_version_metadata(inst)[0] == "1.0.0"

    # TimeoutExpired в run_self_check вызывает автоматический откат к v1.0.0
    with patch.object(apply_update_mod, "run_self_check", side_effect=subprocess.TimeoutExpired(cmd="py", timeout=90)):
        with pytest.raises(apply_update_mod.UpdateError):
            apply_update_mod.apply_update_from_archive(upd_zip, inst, Path(sys.executable))
    assert apply_update_mod.read_version_metadata(inst)[0] == "1.0.0"

    # update.bat проверяет EXIT_CODE==0 перед move /y и чистит update.bat.new при сбое
    bat_raw = (PROJECT_ROOT / "update.bat").read_bytes()
    assert not bat_raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" in bat_raw and b"\n" not in bat_raw.replace(b"\r\n", b"")
    bat_text = bat_raw.decode("utf-8")
    assert 'if "%EXIT_CODE%"=="0"' in bat_text
    assert 'del /f /q "%APP_DIR%update.bat.new"' in bat_text


# ---------------------------------------------------------------------------
# P1-22: environment.yml (pyarrow<23), self-check (pyarrow+GSAS-II), экран EngineError, coupled U_iso finite
# ---------------------------------------------------------------------------
def test_p1_22_stack_self_check_app_guard_and_coupled_uiso_finite(tmp_path: Path) -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", APP_VERSION)
    assert ENV_SCHEMA_VERSION == 1

    env_yml = (PROJECT_ROOT / "environment.yml").read_text(encoding="utf-8")
    assert "numpy=1.26.*" in env_yml
    assert "pyarrow>=15,<23" in env_yml

    # Реальный self-check полной установки проверяет и pyarrow, и load_gsasii_scriptable()
    ok, err_log = apply_update_mod.run_self_check(PROJECT_ROOT, Path(sys.executable))
    assert ok is True, f"Self-check реальной установки провалился: {err_log}"

    # app.py дружелюбно перехватывает EngineError при отсутствии GSAS-II
    with patch("ui.sidebar.init_state", side_effect=EngineError("GSAS-II DLL missing")):
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        at.run()
        assert not at.exception
        assert len(at.error) >= 1
        assert "GSAS-II" in at.error[0].value

    # Регрессионный контроль конечности кривых и ковариации в сценарии coupled U_iso + damping=0.4
    sess = RietveldSession("p1_22_coupled", workspace_root=tmp_path)
    sess.load_data(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt", irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf")
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess.set_background(n_coeffs=8, refine=True)
    sess.set_scale_refinement(True)
    sess.set_cell_refinement(True)
    sess.set_zero_shift(True)
    sess.run_refinement("Pre-step", max_cycles=5)

    sess.set_group_uiso_refinement("ZIF-8", refine_u=True, coupled=True)
    res = sess.run_refinement("Coupled U_iso + damping 0.4", max_cycles=5, damping=0.4)
    assert np.all(np.isfinite(res.y_obs))
    assert np.all(np.isfinite(res.y_calc))
    assert np.all(np.isfinite(res.y_bkg))
    assert np.all(np.isfinite(res.y_diff))
    assert res.metrics.rwp is not None and math.isfinite(res.metrics.rwp)
    assert res.metrics.gof is not None and math.isfinite(res.metrics.gof)


# ---------------------------------------------------------------------------
# P1-23: Log-шкала Plotly на нормированном спектре [0..1] и is_cubic строго по crystal_system
# ---------------------------------------------------------------------------
def test_p1_23_log_scale_normalized_spectrum_and_is_cubic_crystal_system() -> None:
    norm_arr = np.array([0.0, 0.05, 0.1, 0.5, 1.0], dtype=np.float64)
    log_arr = _transform_intensity(norm_arr, "log")
    assert np.all(log_arr > 0.0)
    assert log_arr[1] < log_arr[2] < log_arr[3] < log_arr[4]
    assert math.isclose(log_arr[1], 0.05) and math.isclose(log_arr[4], 1.0)

    # Псевдокубический тетрагональный перовскит (a≈b≈c, 4/mmm) не классифицируется как кубический
    pseudo_res = _make_dummy_result(phase_name="Perovskite", crystal_system="4/mmm")
    ph = pseudo_res.phases["Perovskite"]
    ph.cell.a = ParamValue(3.9050, 0.0001, True)
    ph.cell.b = ParamValue(3.9050, 0.0001, True)
    ph.cell.c = ParamValue(3.9055, 0.0001, True)
    ph.space_group = "P 4 m m"

    captured_html: list[str] = []

    class _FakeCol:
        def __enter__(self) -> "_FakeCol":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    with patch("ui.components.st.columns", return_value=[_FakeCol(), _FakeCol(), _FakeCol(), _FakeCol()]), patch(
        "ui.components.st.markdown", side_effect=lambda body, **_kw: captured_html.append(str(body))
    ):
        render_kpi_row(current=pseudo_res, previous=None, issues=[])

    joined_cards = "\n".join(captured_html)
    assert "Объём <i>V</i>" in joined_cards
    assert "Ячейка <i>a</i>" not in joined_cards
