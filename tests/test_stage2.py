"""Автотест верификации Этапа 2 (Diffracta — core/gsas_engine.py).

Проверяет на реальных данных (ZIF-8 3.1.txt, zif-8.cif, Al2O3_250mkm.irf):
1. Прогон Le Bail (Фон + Ячейка + Zero, а также + Size) -> a ± esd, Rwp, GOF.
2. Пошаговый Ритвельд:
   - Шаг 1: Фон + Scale
   - Шаг 2: + Ячейка + Zero
   - Шаг 3: + Size + Mustrain
   С выводом Rwp, GOF, a ± esd, Zero ± esd, Size, Mustrain, числа штрихов Брэгга (h,k,l)
   и списка максимальных корреляций на каждом шаге.
3. Проверку вспомогательного API (BackPeak, March-Dollase, Atoms/Biso, Limits, Sample displacement).
4. Проверку Undo / Rollback (откат с Шага 3 на Шаг 2 с точным восстановлением Rwp и a).
5. Проверку многофазности (2 фазы: автоматическое переключение Histogram Scale <-> HAP Scale,
   реальный прогон без вырождения матрицы, QPA wt.% ± ESD, отключение и удаление фазы).
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.dron_parser import DEFAULT_INSTRUMENTS_DIR, DEFAULT_SAMPLES_DIR
from core.gsas_engine import EIGHT_PI_SQ, RefinementResult, RietveldEngine

# Минимальный валидный CIF кристаллического кремния (Fd-3m, a = 5.431 A) для проверки 2-фазного QPA
SI_REFERENCE_CIF = """data_Si_ref
_chemical_name_common            'Silicon'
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


def _fmt_pm(val: float, esd: float | None, digits: int = 5) -> str:
    if esd is None:
        return f"{val:.{digits}f} (fix)"
    return f"{val:.{digits}f} ± {esd:.{digits}f}"


def _print_step_summary(res: RefinementResult, phase_name: str = "ZIF-8") -> None:
    m = res.metrics
    ph = res.phases[phase_name]
    print(f"\n  --- Шаг {res.step_id}: {res.description} [{res.mode.upper()}] ---")
    print(
        f"  Метрики:   Rwp={m.rwp:.2f}% | Rp={m.rp:.2f}% | Rexp={m.rexp:.2f}% | "
        f"GOF={m.gof:.3f} | chi2={m.chi2:.3f} | Nvars={m.n_vars} | Nobs={m.n_obs}"
    )
    print(f"  Ячейка:    a = {_fmt_pm(ph.cell.a.value, ph.cell.a.esd, 5)} Å (SG: {ph.space_group})")
    print(f"  Сдвиг:     Zero = {_fmt_pm(res.zero.value, res.zero.esd, 5)}°")
    print(
        f"  Профиль:   Size = {_fmt_pm(ph.size.value, ph.size.esd, 4)} мкм "
        f"({ph.size.value * 1000.0:.1f} нм) | "
        f"Mustrain = {_fmt_pm(ph.mustrain.value, ph.mustrain.esd, 1)} (x10^-6)"
    )
    sample_hkl = ", ".join(
        f"({r.h}{r.k}{r.l})@{r.two_theta:.2f}°" for r in ph.reflections[:4]
    )
    print(f"  Рефлексы:  {len(ph.reflections)} штрихов Брэгга (первые: {sample_hkl})")
    if res.high_correlations:
        top_corr = ", ".join(
            f"{c.var1}<->{c.var2} ({c.correlation:+.3f})" for c in res.high_correlations[:5]
        )
        print(f"  Корреляции (|r|>0.85): {top_corr}")
    else:
        print("  Корреляции (|r|>0.85): нет")


def test_stage2(tmp_path: Path) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    data_txt = DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt"
    cif_path = DEFAULT_SAMPLES_DIR / "zif-8.cif"
    irf_path = DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf"

    assert data_txt.exists(), f"Не найден {data_txt}"
    assert cif_path.exists(), f"Не найден {cif_path}"
    assert irf_path.exists(), f"Не найден {irf_path}"

    print("=" * 84)
    print("DIFFRACTA — ВЕРИФИКАЦИЯ ЭТАПА 2 (core/gsas_engine.py)")
    print("=" * 84)

    # =========================================================================
    # 1. ПРОГОН LE BAIL (Фон + Ячейка + Zero, а также уточнение профиля Size)
    # =========================================================================
    print("\n[1] Прогон LE BAIL на реальных данных ZIF-8 3.1.txt:")
    lb_engine = RietveldEngine("stage2_lebail", workspace_root=tmp_path)
    lb_engine.load_data(data_txt, irf_path=irf_path, max_cycles=15)
    lb_phase = lb_engine.add_phase(cif_path, name="ZIF-8")
    assert lb_phase == "ZIF-8"

    lb_engine.set_mode("lebail")
    lb_flags = lb_engine.get_scale_flags()
    assert lb_flags["histogram_scale_refine"] is False
    assert lb_flags["hap_scale_refine"]["ZIF-8"] is False

    lb_engine.set_background(n_coeffs=8, refine=True)
    lb_engine.set_cell_refinement(True)
    lb_engine.set_zero_shift(True)

    lb_res1 = lb_engine.run_refinement("Le Bail: Фон + Ячейка + Zero")
    _print_step_summary(lb_res1)
    assert lb_res1.metrics.rwp is not None and lb_res1.metrics.gof is not None
    assert lb_res1.phases["ZIF-8"].cell.a.esd is not None and lb_res1.phases["ZIF-8"].cell.a.esd > 0
    assert 16.8 < lb_res1.phases["ZIF-8"].cell.a.value < 17.2

    # Дополнительно проверяем уширение ОКР в Le Bail (оценка физичного предела профиля)
    lb_engine.set_profile_refinement(refine_size=True, size_value=0.1)
    lb_res2 = lb_engine.run_refinement("Le Bail: Фон + Ячейка + Zero + Size")
    _print_step_summary(lb_res2)
    assert lb_res2.metrics.rwp is not None and lb_res2.metrics.rwp < lb_res1.metrics.rwp

    # =========================================================================
    # 2. ПОШАГОВЫЙ РИТВЕЛЬД (Шаг 1 -> Шаг 2 -> Шаг 3)
    # =========================================================================
    print("\n[2] Пошаговое уточнение РИТВЕЛЬДА на реальных данных ZIF-8 3.1.txt:")
    rt_engine = RietveldEngine("stage2_rietveld", workspace_root=tmp_path)
    rt_engine.load_data(data_txt, irf_path=irf_path, max_cycles=15)
    rt_engine.add_phase(cif_path, name="ZIF-8")

    # Проверяем политику 1 фазы: Histogram Scale = True, HAP Scale = False
    flags_1ph = rt_engine.get_scale_flags()
    assert flags_1ph["histogram_scale_refine"] is True
    assert flags_1ph["hap_scale_refine"]["ZIF-8"] is False
    print(f"  OK | Политика 1 фазы: {flags_1ph}")

    # Шаг 1: Фон + Scale
    rt_engine.set_background(n_coeffs=8, refine=True)
    rt_engine.set_scale_refinement(True)
    step1 = rt_engine.run_refinement("Ритвельд Шаг 1: Фон + Scale")
    _print_step_summary(step1)
    assert step1.metrics.rwp is not None
    assert len(step1.two_theta) == 5195
    assert np.allclose(step1.y_diff, step1.y_obs - step1.y_calc)
    assert len(step1.phases["ZIF-8"].reflections) > 100

    # Шаг 2: + Ячейка + Zero
    rt_engine.set_cell_refinement(True)
    rt_engine.set_zero_shift(True)
    step2 = rt_engine.run_refinement("Ритвельд Шаг 2: + Ячейка + Zero")
    _print_step_summary(step2)
    assert step2.metrics.rwp is not None and step2.metrics.rwp < step1.metrics.rwp
    assert step2.phases["ZIF-8"].cell.a.esd is not None and step2.phases["ZIF-8"].cell.a.esd > 0
    assert step2.zero.esd is not None and step2.zero.esd > 0

    # Шаг 3: + Size + Mustrain (задаем физичное начальное приближение Size=0.1 мкм для субмикронного MOF)
    rt_engine.set_profile_refinement(
        refine_size=True,
        size_value=0.1,
        refine_mustrain=True,
        mustrain_value=1000.0,
    )
    step3 = rt_engine.run_refinement("Ритвельд Шаг 3: + Size + Mustrain")
    _print_step_summary(step3)
    assert step3.metrics.rwp is not None and step3.metrics.rwp < step2.metrics.rwp
    assert step3.phases["ZIF-8"].size.value > 0.0
    assert step3.phases["ZIF-8"].size.esd is not None
    assert step3.phases["ZIF-8"].mustrain.esd is not None

    # =========================================================================
    # 3. ПРОВЕРКА UNDO / ROLLBACK (Откат с Шага 3 на Шаг 2)
    # =========================================================================
    print("\n[3] Проверка Undo / Rollback (откат с Шага 3 на Шаг 2):")
    hist_before = rt_engine.get_history()
    assert len(hist_before) == 4  # step 0 (init), 1, 2, 3
    for rec in hist_before:
        assert rec.gpx_backup_path.exists(), f"Отсутствует бэкап {rec.gpx_backup_path}"

    rolled = rt_engine.rollback(step2.step_id)
    a_step2 = step2.phases["ZIF-8"].cell.a.value
    a_step3 = step3.phases["ZIF-8"].cell.a.value
    a_rolled = rolled.phases["ZIF-8"].cell.a.value

    print(
        f"  Шаг 2:   Rwp={step2.metrics.rwp:.4f}%, a={a_step2:.6f} Å\n"
        f"  Шаг 3:   Rwp={step3.metrics.rwp:.4f}%, a={a_step3:.6f} Å\n"
        f"  Откат:   Rwp={rolled.metrics.rwp:.4f}%, a={a_rolled:.6f} Å"
    )
    assert math.isclose(rolled.metrics.rwp, step2.metrics.rwp, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(rolled.metrics.gof, step2.metrics.gof, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(a_rolled, a_step2, rel_tol=1e-9, abs_tol=1e-9)
    assert not math.isclose(a_rolled, a_step3, rel_tol=1e-6, abs_tol=1e-6)
    print("  OK | Откат полностью восстановил Rwp, GOF и параметр решетки a Шага 2.")

    # =========================================================================
    # 4. ПРОВЕРКА ВСПОМОГАТЕЛЬНОГО API (BackPeak, Atoms/Biso, MD, Limits, Disp)
    # =========================================================================
    print("\n[4] Проверка API (BackPeak, Atoms/Biso, March-Dollase, Limits, Sample displacement):")
    # Таблица атомов и проверка Biso = 8*pi^2*Uiso
    atoms = rt_engine.get_atoms("ZIF-8")
    assert len(atoms) >= 5
    for atom in atoms:
        assert math.isclose(atom.b_iso, EIGHT_PI_SQ * atom.u_iso, rel_tol=1e-12)
    rt_engine.set_atom_refinement("ZIF-8", atoms[0].label, refine_xyz=False, refine_u=True, refine_frac=False)
    atoms_updated = rt_engine.get_atoms("ZIF-8")
    assert atoms_updated[0].refine_flags == "U"
    rt_engine.set_atom_refinement("ZIF-8", atoms[0].label, refine_xyz=False, refine_u=False, refine_frac=False)
    print(f"  OK | Таблица атомов: {len(atoms)} позиций ({atoms[0].label}: U={atoms[0].u_iso:.4f}, B={atoms[0].b_iso:.2f} Å^2)")

    # Фоновые пики (BackPeak)
    pk_idx = rt_engine.add_background_peak(pos=20.0, intensity=3000.0, sigma=6000.0, refine_int=True)
    rt_engine.set_background_peak_flags(pk_idx, refine_pos=False, refine_int=True, refine_sig=True, refine_gam=False)
    bpeaks = rt_engine.get_background_peaks()
    assert len(bpeaks) == 1 and bpeaks[0].refine_int is True and bpeaks[0].refine_sig is True
    rt_engine.remove_background_peak(pk_idx)
    assert len(rt_engine.get_background_peaks()) == 0
    print("  OK | BackPeak (добавление, флаги pos/int/sig/gam, удаление) работает.")

    # March-Dollase + Limits + Sample displacement
    rt_engine.set_preferred_orientation("ZIF-8", refine=True, hkl=(1, 1, 0), value=1.0)
    res_md = rt_engine.get_results()
    assert res_md.phases["ZIF-8"].march_dollase.refined is True
    assert res_md.phases["ZIF-8"].march_dollase_hkl == (1, 1, 0)
    rt_engine.set_preferred_orientation("ZIF-8", refine=False)

    rt_engine.set_limits(6.0, 60.0)
    res_lim = rt_engine.get_results()
    assert res_lim.limits == (6.0, 60.0)
    assert float(res_lim.two_theta[0]) >= 6.0 and float(res_lim.two_theta[-1]) <= 60.0

    assert res_lim.sample_displacement.refined is False
    rt_engine.set_sample_displacement(True)
    assert rt_engine.get_results().sample_displacement.refined is True
    rt_engine.set_sample_displacement(False)
    print("  OK | March-Dollase, Limits и Sample displacement проверены.")

    # =========================================================================
    # 5. ПРОВЕРКА МНОГОФАЗНОСТИ (2 фазы: Scale vs HAP Scale без вырождения!)
    # =========================================================================
    print("\n[5] Проверка многофазности (2 фазы: ZIF-8 + Si, QPA без вырождения матрицы):")
    mp_engine = RietveldEngine("stage2_multiphase", workspace_root=tmp_path)
    mp_engine.load_data(data_txt, irf_path=irf_path, max_cycles=10)

    si_cif_path = mp_engine.session_dir / "Si_ref.cif"
    si_cif_path.write_text(SI_REFERENCE_CIF, encoding="ascii")

    mp_engine.add_phase(cif_path, name="ZIF-8")
    flags_before = mp_engine.get_scale_flags()
    assert flags_before["histogram_scale_refine"] is True
    assert flags_before["hap_scale_refine"] == {"ZIF-8": False}

    mp_engine.add_phase(si_cif_path, name="Si")
    flags_2ph = mp_engine.get_scale_flags()
    assert flags_2ph["histogram_scale_refine"] is False, "Histogram Scale ДОЛЖЕН быть зафиксирован при >= 2 фазах!"
    assert flags_2ph["hap_scale_refine"] == {"ZIF-8": True, "Si": True}
    print(f"  OK | Автопереключение при 2 фазах: {flags_2ph}")

    # Выполняем реальное 2-фазное уточнение (фон + HAP Scale обеих фаз) без вырождения матрицы
    mp_engine.set_background(n_coeffs=6, refine=True)
    mp_res = mp_engine.run_refinement("2-фазный тест QPA: ZIF-8 + Si")
    assert mp_res.metrics.rwp is not None
    assert ":0:Scale" not in mp_res.all_refined_params
    assert "0:0:Scale" in mp_res.all_refined_params and "1:0:Scale" in mp_res.all_refined_params

    wt_zif = mp_res.phases["ZIF-8"].weight_fraction_pct
    wt_zif_esd = mp_res.phases["ZIF-8"].weight_fraction_esd_pct
    wt_si = mp_res.phases["Si"].weight_fraction_pct
    wt_si_esd = mp_res.phases["Si"].weight_fraction_esd_pct
    assert wt_zif is not None and wt_si is not None
    assert math.isclose(wt_zif + wt_si, 100.0, abs_tol=1e-3)
    print(
        f"  OK | 2-фазный прогон без SVD-ошибок: Rwp={mp_res.metrics.rwp:.2f}%, GOF={mp_res.metrics.gof:.3f}\n"
        f"       QPA: ZIF-8 = {wt_zif:.2f} ± {wt_zif_esd:.2f} wt.% | Si = {wt_si:.2f} ± {wt_si_esd:.2f} wt.%"
    )

    # Проверяем переключение активности и удаление второй фазы
    mp_engine.set_phase_active("Si", False)
    flags_disabled = mp_engine.get_scale_flags()
    assert flags_disabled["histogram_scale_refine"] is True
    assert flags_disabled["hap_scale_refine"] == {"ZIF-8": False, "Si": False}

    mp_engine.remove_phase("Si")
    assert mp_engine.get_phase_names() == ["ZIF-8"]
    flags_after_del = mp_engine.get_scale_flags()
    assert flags_after_del["histogram_scale_refine"] is True
    assert flags_after_del["hap_scale_refine"] == {"ZIF-8": False}
    print(f"  OK | Отключение и удаление фазы восстановили политику 1 фазы: {flags_after_del}")

    print("\n" + "=" * 84)
    print("ВСЕ ПРОВЕРКИ ЭТАПА 2 ПРОЙДЕНЫ УСПЕШНО (0 ОШИБОК)")
    print("=" * 84)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="diffracta_stage2_") as _tmp:
        test_stage2(Path(_tmp))
