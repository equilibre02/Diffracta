"""Финальная научная валидация Этапа 6 (Diffracta).

Проверяет:
1. Стресс-тест всех экспериментальных образцов ДРОН-8Т из data/samples/
   (ZIF-8 1.1.txt, ZIF-8 2.1.txt, ZIF-8 3.1.txt) с zif-8.cif и Al2O3_250mkm.irf:
   последовательная схема Фон+Scale -> Ячейка+Zero -> Size + аудит Критика
   + сводная таблица (a, V, Size, Zero, Rwp, GOF).
2. Тест математической эквивалентности .gpx: открытие сгенерированного проекта
   напрямую в «голом» GSASIIscriptable.G2Project(gpxfile=...) (в обход
   RietveldSession), прогон 1 цикла do_refinements([{}]) и сверка Rwp и a
   (допуск < 0.05% по Rwp и < 0.001 Å по a).
3. Контрольный эталонный фит PbSO4 из набора тестов установленного GSAS-II
   (если тестовые файлы PBSO4.XRA / INST_XRY.PRM / PbSO4-Wyckoff.cif присутствуют).
"""

from __future__ import annotations

import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Optional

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

from core.diagnostics import DiagnosticSeverity, analyze_refinement
from core.dron_parser import DEFAULT_INSTRUMENTS_DIR, DEFAULT_SAMPLES_DIR
from core.exporter import format_val_esd
from core.gsas_engine import RefinementResult, RietveldSession, load_gsasii_scriptable


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    print(sep)
    print("| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |")
    print(sep)
    for row in rows:
        print("| " + " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) + " |")
    print(sep)


def _check_all_samples_stress(work_dir: Path) -> tuple[RietveldSession, RefinementResult]:
    print("\n[1] Стресс-тест всех .txt образцов из data/samples/ (Фон+Scale -> Ячейка+Zero -> Size):")
    txt_files = sorted(DEFAULT_SAMPLES_DIR.glob("*.txt"))
    assert len(txt_files) >= 3, f"Ожидалось >= 3 файлов .txt в {DEFAULT_SAMPLES_DIR}, найдено {len(txt_files)}"

    cif_path = DEFAULT_SAMPLES_DIR / "zif-8.cif"
    irf_path = DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf"
    assert cif_path.exists(), f"Не найден {cif_path}"
    assert irf_path.exists(), f"Не найден {irf_path}"

    table_rows: list[list[str]] = []
    zif8_31_pair: Optional[tuple[RietveldSession, RefinementResult]] = None

    for txt_path in txt_files:
        safe_stem = re.sub(r"[^A-Za-z0-9_]+", "_", txt_path.stem).strip("_")
        sess = RietveldSession(f"stage6_val_{safe_stem}", workspace_root=work_dir)
        sess.load_data(txt_path, irf_path=irf_path, max_cycles=15)
        sess.add_phase(cif_path, name="ZIF-8")

        # Шаг 1: Фон + Scale
        sess.set_background(n_coeffs=8, refine=True)
        sess.set_scale_refinement(True)
        r1 = sess.run_refinement("Шаг 1: Фон + Scale")

        # Шаг 2: + Ячейка + Zero
        sess.set_cell_refinement(True)
        sess.set_zero_shift(True)
        r2 = sess.run_refinement("Шаг 2: + Ячейка + Zero")

        # Шаг 3: + Size (без Mustrain)
        sess.set_profile_refinement(refine_size=True, size_value=0.1, refine_mustrain=False)
        r3 = sess.run_refinement("Шаг 3: + Size")

        assert r1.metrics.rwp is not None and r2.metrics.rwp is not None and r3.metrics.rwp is not None
        assert r3.metrics.rwp < r2.metrics.rwp < r1.metrics.rwp, (
            f"Нарушена монотонная сходимость Rwp для {txt_path.name}: "
            f"{r1.metrics.rwp:.2f} -> {r2.metrics.rwp:.2f} -> {r3.metrics.rwp:.2f}"
        )

        ph = r3.phases["ZIF-8"]
        assert 16.8 < ph.cell.a.value < 17.2, f"Нефизичный параметр a={ph.cell.a.value} для {txt_path.name}"
        assert ph.cell.a.esd is not None and ph.cell.a.esd > 0
        assert ph.size.value > 0.005, f"Нефизичный Size={ph.size.value} мкм для {txt_path.name}"
        assert ph.size.esd is not None and ph.size.esd > 0
        assert r3.metrics.gof is not None and r3.metrics.gof > 0

        issues = analyze_refinement(r3, previous=r2)
        physical_errors = [
            i for i in issues
            if i.severity == DiagnosticSeverity.ERROR and i.code != "SEVERE_CORRELATION"
        ]
        assert not physical_errors, f"Критик выявил физическую ERROR для {txt_path.name}: {physical_errors}"
        corr_errs = [i for i in issues if i.code == "SEVERE_CORRELATION"]
        if corr_errs:
            print(f"  INFO | {txt_path.name}: ожидаемое предупреждение Критика ({corr_errs[0].title}).")

        a_str = format_val_esd(ph.cell.a.value, ph.cell.a.esd)
        v_str = format_val_esd(ph.cell.volume.value, ph.cell.volume.esd, fixed_decimals=2)
        size_nm = ph.size.value * 1000.0
        size_esd_nm = ph.size.esd * 1000.0 if ph.size.esd else None
        size_str = format_val_esd(size_nm, size_esd_nm, fixed_decimals=1)
        zero_str = format_val_esd(r3.zero.value, r3.zero.esd)

        table_rows.append(
            [
                txt_path.name,
                a_str,
                v_str,
                size_str,
                zero_str,
                f"{r3.metrics.rwp:.2f}",
                f"{r3.metrics.gof:.3f}",
            ]
        )

        if "3.1" in txt_path.name:
            zif8_31_pair = (sess, r3)

    print()
    _print_table(
        ["Образец", "a (ESD), Å", "V (ESD), Å³", "Size (ESD), нм", "Zero (ESD), °", "Rwp, %", "GOF"],
        table_rows,
    )
    assert zif8_31_pair is not None, "Среди образцов не найден ZIF-8 3.1.txt!"
    print("  OK | Все образцы из data/samples/ успешно сошлись без ошибок Критика.")
    return zif8_31_pair


def _check_bare_gsas_equivalence(work_dir: Path, sess: RietveldSession, wrapped_res: RefinementResult) -> None:
    print("\n[2] Тест математической эквивалентности .gpx в «голом» GSASIIscriptable:")
    equiv_dir = work_dir / "stage6_equiv"
    equiv_dir.mkdir(parents=True, exist_ok=True)
    copy_gpx = equiv_dir / "direct_check.gpx"
    shutil.copy2(sess.gpx_path, copy_gpx)

    G2sc, _ = load_gsasii_scriptable()
    gpx = G2sc.G2Project(gpxfile=str(copy_gpx))
    gpx.set_Controls("cycles", 1)
    gpx.do_refinements([{}])

    rwp_bare = float(gpx.histogram(0).residuals["wR"])
    a_bare = float(gpx.phase("ZIF-8").get_cell()["length_a"])

    rwp_wrap = float(wrapped_res.metrics.rwp)
    a_wrap = float(wrapped_res.phases["ZIF-8"].cell.a.value)

    delta_rwp = abs(rwp_bare - rwp_wrap)
    delta_a = abs(a_bare - a_wrap)

    print(f"  RietveldSession:       Rwp = {rwp_wrap:.5f}% | a = {a_wrap:.6f} Å")
    print(f"  Голый GSASIIscriptable: Rwp = {rwp_bare:.5f}% | a = {a_bare:.6f} Å")
    print(f"  Расхождение:           ΔRwp = {delta_rwp:.6f}% (< 0.05%) | Δa = {delta_a:.7f} Å (< 0.001 Å)")

    assert delta_rwp < 0.05, f"Расхождение Rwp превышает 0.05%: {delta_rwp}"
    assert delta_a < 0.001, f"Расхождение параметра a превышает 0.001 Å: {delta_a}"
    print("  OK | Полная математическая эквивалентность .gpx подтверждена.")


def _check_gsas_pbso4_reference(work_dir: Path) -> None:
    print("\n[3] Проверка контрольного эталона GSAS-II (PbSO4):")
    testinp_dir = Path(sys.prefix) / "GSAS-II" / "tests" / "testinp"
    raw_file = testinp_dir / "PBSO4.XRA"
    prm_file = testinp_dir / "INST_XRY.PRM"
    cif_file = testinp_dir / "PbSO4-Wyckoff.cif"

    if not (raw_file.exists() and prm_file.exists() and cif_file.exists()):
        pytest.skip(f"Эталонные файлы GSAS-II (PbSO4) не найдены в {testinp_dir}")

    ref_dir = work_dir / "stage6_pbso4_ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_gpx = ref_dir / "pbso4_ref.gpx"

    G2sc, _ = load_gsasii_scriptable()
    gpx = G2sc.G2Project(newgpx=str(ref_gpx))
    h1 = gpx.add_powder_histogram(str(raw_file), str(prm_file), fmthint="GSAS powder")
    phase0 = gpx.add_phase(str(cif_file), phasename="PbSO4", histograms=[h1])

    h1.set_refinements({"Limits": [16.0, 110.0]})
    gpx.set_Controls("cycles", 5)

    # Шаг 1: Фон + Scale
    h1.set_refinements({"Background": {"no. coeffs": 6, "refine": True}})
    gpx.do_refinements([{}])

    # Шаг 2: Ячейка + Sample Shift
    phase0.set_refinements({"Cell": True})
    h1.set_refinements({"Sample Parameters": {"Shift": True}})
    gpx.do_refinements([{}])

    # Шаг 3: Mustrain + Атомы (X, U)
    phase0.set_HAP_refinements({"Mustrain": {"refine": True}}, [h1])
    phase0.set_refinements({"Atoms": {"all": "XU"}})
    gpx.do_refinements([{}])

    cell = phase0.get_cell()
    a_val = float(cell["length_a"])
    b_val = float(cell["length_b"])
    c_val = float(cell["length_c"])
    vol_val = float(cell["volume"])
    rwp = float(h1.residuals["wR"])
    rvals = gpx.data.get("Covariance", {}).get("data", {}).get("Rvals", {})
    gof = float(rvals.get("GOF", rwp / float(h1.residuals.get("wRmin", rwp))))

    print(
        f"  OK | Эталон PbSO4 (X-ray, Pnma): a={a_val:.5f} Å, b={b_val:.5f} Å, "
        f"c={c_val:.5f} Å, V={vol_val:.2f} Å³ | Rwp={rwp:.2f}%, GOF={gof:.3f}"
    )

    assert 8.45 < a_val < 8.51, f"Неожиданное значение a для PbSO4: {a_val}"
    assert 5.37 < b_val < 5.42, f"Неожиданное значение b для PbSO4: {b_val}"
    assert 6.93 < c_val < 6.99, f"Неожиданное значение c для PbSO4: {c_val}"
    assert math.isfinite(rwp) and rwp < 16.0, f"Неожиданный Rwp для эталона PbSO4: {rwp}"


def test_stage6_validation(tmp_path: Path) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 88)
    print("DIFFRACTA — ФИНАЛЬНАЯ НАУЧНАЯ ВАЛИДАЦИЯ ЭТАПА 6")
    print("=" * 88)

    sess_31, res_31 = _check_all_samples_stress(tmp_path)
    _check_bare_gsas_equivalence(tmp_path, sess_31, res_31)

    print("\n" + "=" * 88)
    print("ВСЕ ПРОВЕРКИ ЭТАПА 6 ПРОЙДЕНЫ УСПЕШНО (0 ОШИБОК)")
    print("=" * 88)


def test_stage6_pbso4_reference(tmp_path: Path) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    _check_gsas_pbso4_reference(tmp_path)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="diffracta_stage6_") as _tmp:
        _tmp_path = Path(_tmp)
        test_stage6_validation(_tmp_path)
        test_stage6_pbso4_reference(_tmp_path)
