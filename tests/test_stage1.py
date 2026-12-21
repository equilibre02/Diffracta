"""Автотест верификации Этапа 1 (Diffracta).

Проверяет:
1. Поиск реальных файлов .txt в data/samples/ и .irf в data/instruments/.
2. Парсинг ДРОН-8Т .txt (включая файлы с точкой и с запятой, UTF-8 / cp1251) и .xy/.xye
   с сохранением сконвертированных файлов в workspace/.
3. Математическую точность конвертации FullProf .irf -> GSAS-II .instprm
   (U, V, W, X, Y, Z, SH/L, Polariz., приоритет длин волн из .txt)
   и вывод таблицы 'было в .irf -> стало в .instprm' в консоль.
4. Создание реального проекта .gpx через GSASIIscriptable, загрузку гистограммы
   с новым .instprm и проверку числа точек, диапазона 2theta, считанных параметров
   прибора и отсутствия ошибок GSAS-II.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

# Обеспечиваем импорт модулей проекта при прямом запуске `python tests/test_stage1.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.dron_parser import (
    DEFAULT_INSTRUMENTS_DIR,
    DEFAULT_MIN_SHL,
    DEFAULT_SAMPLES_DIR,
    GAUSS_FP_TO_GSAS,
    LORENTZ_FP_TO_GSAS,
    convert_cthm_to_gsas_polariz,
    convert_irf_to_instprm,
    format_conversion_table,
    load_and_convert_diffraction_data,
)


def import_gsasii_scriptable():
    """Портативно подключает GSASIIscriptable и нативные DLL из текущей conda-среды."""
    prefix = Path(sys.prefix)
    gsas_root = prefix / "GSAS-II"

    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        candidate_dll_dirs = [
            prefix / "Library" / "bin",
            prefix / "Library" / "ucrt64" / "bin",
            prefix / "Library" / "mingw-w64" / "bin",
        ]
        bin_root = gsas_root / "GSASII-bin"
        if bin_root.exists():
            candidate_dll_dirs.extend(p for p in bin_root.iterdir() if p.is_dir())
        for dll_dir in candidate_dll_dirs:
            if dll_dir.exists():
                os.add_dll_directory(str(dll_dir))

    if gsas_root.exists() and str(gsas_root) not in sys.path:
        sys.path.insert(0, str(gsas_root))

    from GSASII import GSASIIscriptable as G2sc

    # Проверяем, что бинарные модули GSAS-II реально загрузились (никаких тихих деградаций)
    import pypowder  # noqa: F401
    import pyspg  # noqa: F401

    return G2sc


def test_stage1(tmp_path: Path) -> None:
    # Настраиваем UTF-8 вывод в Windows-консоли
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 80)
    print("DIFFRACTA — ВЕРИФИКАЦИЯ ЭТАПА 1")
    print("=" * 80)

    # 1. Поиск реальных файлов в data/samples/ и data/instruments/
    txt_files = sorted(DEFAULT_SAMPLES_DIR.glob("*.txt"))
    irf_files = sorted(DEFAULT_INSTRUMENTS_DIR.glob("*.irf"))

    assert txt_files, f"Не найдено ни одного .txt файла в {DEFAULT_SAMPLES_DIR}"
    assert irf_files, f"Не найдено ни одного .irf файла в {DEFAULT_INSTRUMENTS_DIR}"

    # Выбираем ZIF-8 3.1.txt как основной, если он есть, иначе первый найденный
    primary_txt = next((p for p in txt_files if "3.1" in p.name), txt_files[0])
    primary_irf = irf_files[0]

    print(f"\n[1] Найденные файлы:")
    print(f"    Основной образец (.txt): {primary_txt.relative_to(PROJECT_ROOT)}")
    print(f"    Всего .txt в data/samples/: {len(txt_files)} ({', '.join(p.name for p in txt_files)})")
    print(f"    Приборный файл (.irf):   {primary_irf.relative_to(PROJECT_ROOT)}")

    stage1_workspace = tmp_path / "stage1_test"
    stage1_workspace.mkdir(parents=True, exist_ok=True)

    # 2. Парсинг всех реальных .txt (включая файлы с запятой и точкой)
    print("\n[2] Парсинг и конвертация экспериментальных файлов ДРОН-8Т (.txt -> workspace/*.xye):")
    primary_data = None
    for txt_path in txt_files:
        data = load_and_convert_diffraction_data(txt_path, workspace_dir=stage1_workspace)
        assert data.converted_path is not None and data.converted_path.exists()
        assert data.num_points > 100
        assert data.radiation.lambda1 is not None
        assert data.radiation.lambda2 is not None
        assert data.radiation.ratio is not None
        print(
            f"    OK | {txt_path.name:<15} | enc={data.encoding:<9} | "
            f"sample={data.sample_name!r:<12} | N={data.num_points} | "
            f"2th=[{data.two_theta_min:.4f}, {data.two_theta_max:.4f}] deg | "
            f"Lam1={data.radiation.lambda1:.5f}, Lam2={data.radiation.lambda2:.5f}, R={data.radiation.ratio:.3f}"
        )
        if txt_path == primary_txt:
            primary_data = data

    assert primary_data is not None and primary_data.converted_path is not None

    # Дополнительная проверка парсинга стандартных .xy и .xye (round-trip)
    xy_sample_path = stage1_workspace / "synthetic_check.xy"
    xy_sample_path.write_text("# test xy\n10.0 100.0\n10.1 120.5\n10.2 95.0\n", encoding="utf-8")
    xy_data = load_and_convert_diffraction_data(
        xy_sample_path, workspace_dir=stage1_workspace, output_name="synthetic_check_out.xye"
    )
    assert xy_data.source_format == "xy" and xy_data.num_points == 3
    assert xy_data.esd is None and xy_data.converted_path is not None and xy_data.converted_path.exists()

    xye_sample_path = stage1_workspace / "synthetic_check_3col.xye"
    xye_sample_path.write_text("! test xye\n10.0 100.0 10.0\n10.1 120.5 11.0\n10.2 95.0 9.7\n", encoding="utf-8")
    xye_data = load_and_convert_diffraction_data(
        xye_sample_path, workspace_dir=stage1_workspace, output_name="synthetic_check_3col_out.xye"
    )
    assert xye_data.source_format == "xye" and xye_data.num_points == 3 and xye_data.esd is not None
    print("    OK | Проверка форматов .xy (2 столбца) и .xye (3 столбца) пройдена.")

    # 3. Конвертация FullProf .irf -> GSAS-II .instprm и строгая математическая проверка
    print("\n[3] Конвертация FullProf .irf -> GSAS-II .instprm:")
    conv = convert_irf_to_instprm(
        irf_path=primary_irf,
        workspace_dir=stage1_workspace,
        radiation_override=primary_data.radiation,
    )

    print(format_conversion_table(conv))

    irf = conv.irf
    prm = conv.instprm

    # Строгая проверка всех формул пересчета
    expected_factor = 10000.0 / (8.0 * math.log(2.0))
    assert math.isclose(GAUSS_FP_TO_GSAS, expected_factor, rel_tol=1e-12)
    assert math.isclose(prm.U, irf.u_ins * expected_factor, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(prm.V, irf.v_ins * expected_factor, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(prm.W, irf.w_ins * expected_factor, rel_tol=1e-12, abs_tol=1e-12)

    # КРИТИЧЕСКАЯ ПРОВЕРКА: X и Y поменяны местами!
    assert math.isclose(prm.X, 100.0 * irf.y_ins, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(prm.Y, 100.0 * irf.x_ins, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(prm.Z, 100.0 * irf.z_ins, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(LORENTZ_FP_TO_GSAS, 100.0, rel_tol=1e-12)

    # Асимметрия SH/L
    expected_shl = (irf.s_l + irf.d_l) if (irf.s_l + irf.d_l) > 0.0 else DEFAULT_MIN_SHL
    assert math.isclose(prm.sh_l, expected_shl, rel_tol=1e-12, abs_tol=1e-12)

    # Поляризация: при CTHM = 1 -> Polariz. = 0.5 (не 1.0!)
    assert math.isclose(convert_cthm_to_gsas_polariz(1.0), 0.5, rel_tol=1e-12)
    expected_pol = 1.0 / (1.0 + irf.cthm) if irf.cthm > 0.0 else 0.5
    assert math.isclose(prm.polariz, expected_pol, rel_tol=1e-12, abs_tol=1e-12)

    # Приоритет длин волн из экспериментального .txt
    assert prm.wavelength_source == "experiment"
    assert math.isclose(prm.lam1, primary_data.radiation.lambda1, rel_tol=1e-12)
    assert math.isclose(prm.lam2, primary_data.radiation.lambda2, rel_tol=1e-12)
    assert math.isclose(prm.ratio, primary_data.radiation.ratio, rel_tol=1e-12)

    print(f"    OK | Все формулы пересчета проверены с точностью < 1e-12.")
    print(f"    OK | Файл .instprm сохранен: {conv.output_path}")

    # 4. Создание реального проекта .gpx через GSASIIscriptable и загрузка гистограммы
    print("\n[4] Проверка загрузки в реальный проект GSAS-II (.gpx) через GSASIIscriptable:")
    G2sc = import_gsasii_scriptable()

    gpx_path = stage1_workspace / "stage1_verification.gpx"
    if gpx_path.exists():
        gpx_path.unlink()

    gpx = G2sc.G2Project(newgpx=str(gpx_path))
    hist = gpx.add_powder_histogram(
        datafile=str(primary_data.converted_path),
        iparams=str(conv.output_path),
    )
    gpx.save()

    assert gpx_path.exists(), "Файл .gpx не был создан на диске"

    # Считываем данные обратно из GSAS-II
    tth_gsas = hist.getdata("X")
    yobs_gsas = hist.getdata("Yobs")
    inst_params = hist.getHistEntryValue(["Instrument Parameters"])[0]

    assert len(tth_gsas) == primary_data.num_points, (
        f"Несовпадение числа точек: GSAS-II={len(tth_gsas)} != parsed={primary_data.num_points}"
    )
    assert len(yobs_gsas) == primary_data.num_points
    assert math.isclose(float(tth_gsas[0]), primary_data.two_theta_min, abs_tol=1e-5)
    assert math.isclose(float(tth_gsas[-1]), primary_data.two_theta_max, abs_tol=1e-5)

    # Проверяем, что GSAS-II корректно прочитал все параметры из .instprm
    checks = {
        "Lam1": prm.lam1,
        "Lam2": prm.lam2,
        "I(L2)/I(L1)": prm.ratio,
        "Polariz.": prm.polariz,
        "U": prm.U,
        "V": prm.V,
        "W": prm.W,
        "X": prm.X,
        "Y": prm.Y,
        "Z": prm.Z,
        "SH/L": prm.sh_l,
    }
    for key, expected_val in checks.items():
        gsas_val = float(inst_params[key][1])
        assert math.isclose(gsas_val, expected_val, rel_tol=1e-7, abs_tol=1e-7), (
            f"Расхождение параметра {key} в GSAS-II: {gsas_val} != {expected_val}"
        )

    print(f"    OK | Проект .gpx создан:    {gpx_path}")
    print(f"    OK | Гистограмма в GSAS-II: {hist.name}")
    print(f"    OK | Число точек:           {len(tth_gsas)} (совпадает с исходным .txt)")
    print(f"    OK | Диапазон 2theta:       {float(tth_gsas[0]):.4f}° — {float(tth_gsas[-1]):.4f}°")
    print(
        f"    OK | Прочитано из GSAS-II:  "
        f"Lam1={inst_params['Lam1'][1]:.5f}, Lam2={inst_params['Lam2'][1]:.5f}, "
        f"I2/I1={inst_params['I(L2)/I(L1)'][1]:.3f}, Polariz.={inst_params['Polariz.'][1]:.3f}"
    )
    print(
        f"    OK | Профиль в GSAS-II:     "
        f"U={inst_params['U'][1]:.4f}, V={inst_params['V'][1]:.4f}, W={inst_params['W'][1]:.4f}, "
        f"X={inst_params['X'][1]:.4f}, Y={inst_params['Y'][1]:.4f}, SH/L={inst_params['SH/L'][1]:.4f}"
    )

    print("\n" + "=" * 80)
    print("ВСЕ ПРОВЕРКИ ЭТАПА 1 ПРОЙДЕНЫ УСПЕШНО (0 ОШИБОК)")
    print("=" * 80)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="diffracta_stage1_") as _tmp:
        test_stage1(Path(_tmp))
