"""Автотест верификации Этапа 3 (Diffracta — core/glossary.py и core/diagnostics.py).

Проверяет:
1. Полноту научного справочника core/glossary.py (все 21 обязательный ключ и все поля).
2. Аудит реальных шагов уточнения ZIF-8 3.1.txt через RietveldSession + analyze_refinement():
   - Шаг 2: обнаружение и русскоязычная расшифровка корреляции 0::A0 <-> :0:Zero;
   - Шаг 3: обнаружение ERROR (Mustrain < 0) и WARNING (|Zero| > 0.15°);
   - Демонстрация исправления по рекомендации Критика (только Size без Mustrain).
3. Юнит-тесты на синтетические кейсы: рост Rwp, отрицательный Uiso, нефизичная frac,
   экстремальный March-Dollase, Zero + Sample displacement, Size < 2 нм, |r| > 0.92,
   предохранитель XYZ для легких атомов (C/N/H vs Zn), чистый шаг OK.
"""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.diagnostics import (
    DiagnosticSeverity,
    analyze_refinement,
    check_light_atom_xyz_risk,
    format_diagnostics_report,
    humanize_gsas_param,
)
from core.dron_parser import DEFAULT_INSTRUMENTS_DIR, DEFAULT_SAMPLES_DIR
from core.glossary import (
    GLOSSARY,
    REQUIRED_GLOSSARY_KEYS,
    get_glossary_by_stage,
    get_glossary_entry,
)
from core.gsas_engine import (
    EIGHT_PI_SQ,
    AtomInfo,
    CellParameters,
    CorrelationPair,
    FitMetrics,
    ParamValue,
    PhaseResults,
    RefinementResult,
    RietveldSession,
)


def _make_clean_synthetic_result() -> RefinementResult:
    """Создает эталонный физически чистый RefinementResult для юнит-тестов."""
    x = np.linspace(5.0, 80.0, 100)
    y = np.full_like(x, 100.0)
    cell = CellParameters(
        a=ParamValue(17.0, 0.001, True),
        b=ParamValue(17.0, 0.001, True),
        c=ParamValue(17.0, 0.001, True),
        alpha=ParamValue(90.0, 0.0, False),
        beta=ParamValue(90.0, 0.0, False),
        gamma=ParamValue(90.0, 0.0, False),
        volume=ParamValue(4913.0, 0.8, True),
        space_group="I -4 3 m",
        crystal_system="m-3m",
    )
    atoms = [
        AtomInfo("Zn1", "Zn", 0.0, 0.25, 0.5, 1.0, "I", 0.025, EIGHT_PI_SQ * 0.025, None, 12, ""),
        AtomInfo("N1", "N", 0.03, 0.32, 0.59, 1.0, "I", 0.04, EIGHT_PI_SQ * 0.04, None, 48, ""),
        AtomInfo("C1", "C", 0.10, 0.31, 0.63, 1.0, "I", 0.05, EIGHT_PI_SQ * 0.05, None, 48, ""),
    ]
    phase = PhaseResults(
        name="ZIF-8",
        phase_id=0,
        space_group="I -4 3 m",
        active=True,
        lebail=False,
        cell=cell,
        weight_fraction_pct=100.0,
        weight_fraction_esd_pct=0.0,
        hap_scale=ParamValue(1.0, None, False, "0:0:Scale"),
        size=ParamValue(0.05, 0.002, True, "0:0:Size;i"),
        mustrain=ParamValue(500.0, 50.0, False, "0:0:Mustrain;i"),
        march_dollase=ParamValue(1.0, None, False, "0:0:MD"),
        march_dollase_hkl=(1, 1, 0),
        atoms=atoms,
        reflections=[],
    )
    return RefinementResult(
        step_id=1,
        description="Synthetic clean step",
        mode="rietveld",
        metrics=FitMetrics(rwp=8.5, rp=6.2, rexp=5.0, gof=1.7, chi2=2.89, n_obs=5000, n_vars=10, converged=True),
        two_theta=x,
        y_obs=y,
        y_calc=y,
        y_bkg=y,
        y_diff=np.zeros_like(x),
        limits=(5.0, 80.0),
        zero=ParamValue(-0.02, 0.001, True, ":0:Zero"),
        sample_displacement=ParamValue(0.0, None, False, ":0:Shift"),
        sample_displacement_key="Shift",
        sh_l=ParamValue(0.002, None, False, ":0:SH/L"),
        histogram_scale=ParamValue(1.5, 0.02, True, ":0:Scale"),
        phases={"ZIF-8": phase},
        high_correlations=[],
        all_refined_params={},
    )


def _check_glossary_completeness() -> None:
    print("\n[1] Проверка полноты научного справочника core/glossary.py:")
    missing = [k for k in REQUIRED_GLOSSARY_KEYS if k not in GLOSSARY]
    assert not missing, f"Отсутствуют обязательные ключи в GLOSSARY: {missing}"

    for key in REQUIRED_GLOSSARY_KEYS:
        entry = get_glossary_entry(key)
        assert entry.title.strip(), f"Пустой title для {key}"
        assert entry.symbol.strip(), f"Пустой symbol для {key}"
        assert entry.stage.strip(), f"Пустой stage для {key}"
        for field_name in ("physics", "visual_cue", "when_to_refine", "risks_and_correlations"):
            val = getattr(entry, field_name)
            assert isinstance(val, str) and len(val.strip()) >= 40, (
                f"Слишком короткое или пустое поле {field_name} для ключа {key}"
            )

    # Проверяем универсальность текстов (отсутствие узкой привязки к ZIF-8 / MOF)
    for key, entry in GLOSSARY.items():
        combined = " ".join(
            [entry.title, entry.physics, entry.visual_cue, entry.when_to_refine, entry.risks_and_correlations]
        )
        assert "ZIF-8" not in combined and "MOF" not in combined, (
            f"В карточке справочника {key!r} найдена узкая привязка к ZIF-8/MOF!"
        )

    # Проверяем фильтрацию по шагам и обработку неизвестного ключа
    metrics_entries = get_glossary_by_stage("Метрики")
    assert set(metrics_entries.keys()) == {"rwp", "rp", "rexp", "gof_chi2", "esd"}
    for new_key in ("excluded_regions", "instrument_uvwxy", "transparency", "damping", "max_shift_esd"):
        assert new_key in GLOSSARY, f"Отсутствует новая карточка справочника: {new_key}"
    try:
        get_glossary_entry("nonexistent_key")
        raise AssertionError("Ожидалось исключение KeyError для неизвестного ключа")
    except KeyError:
        pass

    print(f"  OK | Все {len(REQUIRED_GLOSSARY_KEYS)} обязательных универсальных карточек присутствуют и заполнены.")


def _check_real_zif8_critic(work_dir: Path) -> None:
    print("\n[2] Аудит реальных шагов уточнения ZIF-8 3.1.txt через RietveldSession + Критик:")
    data_txt = DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt"
    cif_path = DEFAULT_SAMPLES_DIR / "zif-8.cif"
    irf_path = DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf"

    sess = RietveldSession("stage3_critic_zif8", workspace_root=work_dir)
    sess.load_data(data_txt, irf_path=irf_path, max_cycles=15)
    sess.add_phase(cif_path, name="ZIF-8")

    # Шаг 1: Фон + Scale
    sess.set_background(n_coeffs=8, refine=True)
    sess.set_scale_refinement(True)
    step1 = sess.run_refinement("Шаг 1: Фон + Scale")
    issues1 = analyze_refinement(step1, previous=None)
    print(f"\n  === Аудит Шага 1 (Rwp={step1.metrics.rwp:.2f}%, GOF={step1.metrics.gof:.3f}) ===")
    print(format_diagnostics_report(issues1))
    assert any(i.code == "HIGH_RWP_STRUCTURAL_HINT" and i.severity == DiagnosticSeverity.INFO for i in issues1)

    # Шаг 2: + Ячейка + Zero -> должен поймать корреляцию 0::A0 <-> :0:Zero с русским переводом
    sess.set_cell_refinement(True)
    sess.set_zero_shift(True)
    step2 = sess.run_refinement("Шаг 2: + Ячейка + Zero")
    issues2 = analyze_refinement(step2, previous=step1)
    print(f"\n  === Аудит Шага 2 (Rwp={step2.metrics.rwp:.2f}%, GOF={step2.metrics.gof:.3f}, a={step2.phases['ZIF-8'].cell.a.value:.5f} Å, Zero={step2.zero.value:+.4f}°) ===")
    print(format_diagnostics_report(issues2))

    corr_issues2 = [i for i in issues2 if i.code in ("HIGH_CORRELATION", "SEVERE_CORRELATION")]
    assert corr_issues2, "На Шаге 2 Критик обязан обнаружить сильную корреляцию 0::A0 <-> :0:Zero!"
    assert any("Параметр ячейки" in i.title and "Сдвиг нуля" in i.title for i in corr_issues2), (
        f"Ожидался перевод корреляции на русский, получено: {[i.title for i in corr_issues2]}"
    )

    # Шаг 3: + Size + Mustrain -> должен поймать ERROR: Mustrain < 0 и WARNING: |Zero| > 0.15°
    sess.set_profile_refinement(
        refine_size=True,
        size_value=0.1,
        refine_mustrain=True,
        mustrain_value=1000.0,
    )
    step3 = sess.run_refinement("Шаг 3: + Size + Mustrain")
    issues3 = analyze_refinement(step3, previous=step2)
    print(
        f"\n  === Аудит Шага 3 (Rwp={step3.metrics.rwp:.2f}%, GOF={step3.metrics.gof:.3f}, "
        f"Size={step3.phases['ZIF-8'].size.value:.4f} мкм, Mustrain={step3.phases['ZIF-8'].mustrain.value:.1f}, "
        f"Zero={step3.zero.value:+.4f}°) ==="
    )
    print(format_diagnostics_report(issues3))

    assert any(i.code == "NEGATIVE_MUSTRAIN" and i.severity == DiagnosticSeverity.ERROR for i in issues3), (
        "На Шаге 3 Критик обязан поймать ERROR: NEGATIVE_MUSTRAIN!"
    )
    assert any(i.code == "ZERO_SHIFT_HIGH" and i.severity == DiagnosticSeverity.WARNING for i in issues3), (
        "На Шаге 3 Критик обязан поймать WARNING: ZERO_SHIFT_HIGH (|Zero| > 0.15°)!"
    )

    # Реакция на рекомендацию Критика: откатываемся к Шагу 2 и уточняем только Size (без Mustrain)
    sess.rollback(step2.step_id)
    sess.set_profile_refinement(refine_size=True, size_value=0.1, refine_mustrain=False, mustrain_value=0.0)
    step3_fixed = sess.run_refinement("Шаг 3 (исправлено): только Size (без Mustrain)")
    issues3_fixed = analyze_refinement(step3_fixed, previous=step2)
    print(
        f"\n  === Аудит Шага 3 после выполнения рекомендации Критика "
        f"(Rwp={step3_fixed.metrics.rwp:.2f}%, GOF={step3_fixed.metrics.gof:.3f}, "
        f"a={step3_fixed.phases['ZIF-8'].cell.a.value:.5f} Å, "
        f"Size={step3_fixed.phases['ZIF-8'].size.value:.4f} мкм = {step3_fixed.phases['ZIF-8'].size.value * 1000:.1f} нм) ==="
    )
    print(format_diagnostics_report(issues3_fixed))
    assert not any(i.severity == DiagnosticSeverity.ERROR for i in issues3_fixed), (
        f"После отключения Mustrain не должно быть ERROR: {issues3_fixed}"
    )
    assert not any(i.code == "HIGH_UISO" for i in issues3_fixed), (
        "Для H00A/H00B/H00C (U=0.18 <= 0.25) не должно выдаваться предупреждение HIGH_UISO!"
    )


def _check_synthetic_edge_cases() -> None:
    print("\n[3] Юнит-тесты синтетических кейсов диагностики:")

    # 3.1 Чистый шаг -> OK
    clean = _make_clean_synthetic_result()
    clean_issues = analyze_refinement(clean)
    assert len(clean_issues) == 1 and clean_issues[0].severity == DiagnosticSeverity.OK
    print("  OK | Чистый шаг возвращает статус OK (STEP_CLEAN).")

    # 3.2 Рост Rwp -> ERROR
    prev = _make_clean_synthetic_result()
    worse = copy.deepcopy(prev)
    worse.metrics.rwp = prev.metrics.rwp + 0.85
    issues = analyze_refinement(worse, previous=prev)
    assert any(i.code == "RWP_DEGRADED" and i.severity == DiagnosticSeverity.ERROR for i in issues)
    print("  OK | Рост Rwp > 0.05% ловится как ERROR (RWP_DEGRADED).")

    # 3.3 Отрицательный U_iso -> ERROR, высокий U_iso (>0.15 для не-H, >0.25 для H/D) -> WARNING, плохая frac -> ERROR
    bad_atoms = _make_clean_synthetic_result()
    bad_atoms.phases["ZIF-8"].atoms[0].u_iso = -0.015
    bad_atoms.phases["ZIF-8"].atoms[0].b_iso = EIGHT_PI_SQ * (-0.015)
    bad_atoms.phases["ZIF-8"].atoms[1].u_iso = 0.22  # N: > 0.15 -> WARNING
    bad_atoms.phases["ZIF-8"].atoms[1].b_iso = EIGHT_PI_SQ * 0.22
    bad_atoms.phases["ZIF-8"].atoms[2].frac = 1.25
    # H с U=0.18 (<= 0.25) не должен триггерить HIGH_UISO
    h_normal = AtomInfo("H_me", "H", 0.1, 0.2, 0.3, 0.5, "I", 0.18, EIGHT_PI_SQ * 0.18, None, 48, "")
    bad_atoms.phases["ZIF-8"].atoms.append(h_normal)
    issues_atoms = analyze_refinement(bad_atoms)
    assert any(i.code == "NEGATIVE_UISO" and i.severity == DiagnosticSeverity.ERROR for i in issues_atoms)
    high_u_issues = [i for i in issues_atoms if i.code == "HIGH_UISO" and i.severity == DiagnosticSeverity.WARNING]
    assert len(high_u_issues) == 1
    assert "N1" in high_u_issues[0].explanation and "H_me" not in high_u_issues[0].explanation
    assert any(i.code == "INVALID_OCCUPANCY" and i.severity == DiagnosticSeverity.ERROR for i in issues_atoms)

    # H с U=0.30 (> 0.25) должен триггерить HIGH_UISO
    bad_h = _make_clean_synthetic_result()
    bad_h.phases["ZIF-8"].atoms.append(
        AtomInfo("H_hot", "H", 0.1, 0.2, 0.3, 0.5, "I", 0.30, EIGHT_PI_SQ * 0.30, None, 48, "")
    )
    issues_h = analyze_refinement(bad_h)
    assert any(
        i.code == "HIGH_UISO" and i.severity == DiagnosticSeverity.WARNING and "H_hot" in i.explanation
        for i in issues_h
    )
    print("  OK | Атомные аномалии (Uiso < 0, пороги 0.15/0.25 для H, frac > 1.05) корректно классифицированы.")

    # 3.4 Предохранитель для легких атомов (XYZ)
    c_atom = AtomInfo("C003", "C", 0.1, 0.2, 0.3, 1.0, "I", 0.05, 3.9, None, 24, "X")
    n_atom = AtomInfo("N002", "N", 0.1, 0.2, 0.3, 1.0, "I", 0.05, 3.9, None, 48, "X")
    h_atom = AtomInfo("H004", "H", 0.1, 0.2, 0.3, 1.0, "I", 0.08, 6.3, None, 48, "X")
    zn_atom = AtomInfo("Zn01", "Zn", 0.0, 0.25, 0.5, 1.0, "I", 0.03, 2.4, None, 12, "X")

    warn_light = check_light_atom_xyz_risk([c_atom, n_atom, h_atom])
    assert warn_light is not None and warn_light.severity == DiagnosticSeverity.WARNING
    assert warn_light.code == "LIGHT_ATOM_XYZ_RISK"
    assert "C003" in warn_light.explanation and "N002" in warn_light.explanation and "H004" in warn_light.explanation

    warn_heavy = check_light_atom_xyz_risk([zn_atom])
    assert warn_heavy is None, "Для тяжелого атома Zn не должно быть предупреждения о легких атомах!"
    print("  OK | Предохранитель check_light_atom_xyz_risk: WARNING для C/N/H, None для Zn.")

    # 3.5 Профиль (Size < 2 нм, SH/L > 0.1), Extreme Zero (> 0.25°), Zero+Displacement, MD, |r| > 0.92
    extreme = _make_clean_synthetic_result()
    extreme.phases["ZIF-8"].size.value = 0.0012  # 1.2 нм
    extreme.sh_l.value = 0.15
    extreme.zero.value = 0.31
    extreme.zero.refined = True
    extreme.sample_displacement.refined = True
    extreme.phases["ZIF-8"].march_dollase.value = 3.5
    extreme.high_correlations = [CorrelationPair("0::A0", ":0:Zero", -0.96)]
    issues_ext = analyze_refinement(extreme)

    codes_sev = {(i.code, i.severity) for i in issues_ext}
    assert ("TINY_CRYSTALLITE_SIZE", DiagnosticSeverity.WARNING) in codes_sev
    assert ("UNPHYSICAL_SHL", DiagnosticSeverity.WARNING) in codes_sev
    assert ("ZERO_SHIFT_EXTREME", DiagnosticSeverity.ERROR) in codes_sev
    assert ("ZERO_DISPLACEMENT_CONFLICT", DiagnosticSeverity.WARNING) in codes_sev
    assert ("EXTREME_MARCH_DOLLASE", DiagnosticSeverity.WARNING) in codes_sev
    assert ("SEVERE_CORRELATION", DiagnosticSeverity.ERROR) in codes_sev

    # 3.6 Проверка хелпера humanize_gsas_param и универсальности diagnostics.py
    assert "Параметр ячейки" in humanize_gsas_param("0::A0")
    assert "Сдвиг нуля (Zero)" == humanize_gsas_param(":0:Zero")
    assert "Размер ОКР" in humanize_gsas_param("0:0:Size;i")
    assert "Фон Чебышева" in humanize_gsas_param(":0:Back;2")
    assert "Прозрачность" in humanize_gsas_param(":0:Transparency")
    diag_src = (PROJECT_ROOT / "core" / "diagnostics.py").read_text(encoding="utf-8")
    assert "ZIF-8" not in diag_src and "MOF" not in diag_src, (
        "В core/diagnostics.py осталась узкая привязка к ZIF-8/MOF!"
    )
    print("  OK | Все синтетические пороговые правила, универсальность и humanize_gsas_param работают точно.")


def test_stage3(tmp_path: Path) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 84)
    print("DIFFRACTA — ВЕРИФИКАЦИЯ ЭТАПА 3 (core/glossary.py и core/diagnostics.py)")
    print("=" * 84)

    _check_glossary_completeness()
    _check_real_zif8_critic(tmp_path)
    _check_synthetic_edge_cases()

    print("\n" + "=" * 84)
    print("ВСЕ ПРОВЕРКИ ЭТАПА 3 ПРОЙДЕНЫ УСПЕШНО (0 ОШИБОК)")
    print("=" * 84)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="diffracta_stage3_") as _tmp:
        test_stage3(Path(_tmp))
