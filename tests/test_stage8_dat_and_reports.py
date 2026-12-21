"""Автотест верификации Этапа 8 (Diffracta — .dat диалекты, выбор излучения, сводные отчеты).

Проверяет:
1. Все 4 диалекта .dat (2-кол., 3-кол. dat_xye, FullProf INS=0 1-кол./10-кол./I-esd,
   ДРОН-8Т .dat, GSAS BANK CONST STD/ESD и FXYE), округленный шаг в стиле
   Li3V2(PO4)3.dat (9004 точки, 10..140.0033), кириллические имена файлов без коллизий,
   обратный порядок углов, фортрановскую D-экспоненту и защиту от бинарных файлов.
2. Сквозную математическую эквивалентность на реальном GSASIIscriptable:
   ZIF-8 3.1.txt vs dat_xy vs dat_fullprof_step (R_wp < 0.05%, a < 0.001 A).
3. Переопределение излучения (Co K-alpha и ручное монохроматическое Mo K-alpha1) поверх .irf.
4. Расширенный экспорт: export_fit_curves_csv, export_analysis_report_markdown,
   export_analysis_report_html (встроенный base64 PNG, 0 CDN) и ZIP-пакет статьи.
5. Сквозную проверку UI через streamlit.testing.v1.AppTest (.dat в загрузчике,
   выбор излучения, быстрая выгрузка во вкладке результатов и отчеты на Шаге 5).
"""

from __future__ import annotations

import csv
import io
import math
import os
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

from core.diagnostics import analyze_refinement
from core.dron_parser import (
    DEFAULT_INSTRUMENTS_DIR,
    DEFAULT_SAMPLES_DIR,
    RADIATION_PRESET_LABELS,
    RADIATION_PRESETS,
    RadiationMetadata,
    load_and_convert_diffraction_data,
    parse_dat,
    parse_dron_txt,
)
from core.exporter import (
    export_analysis_report_html,
    export_analysis_report_markdown,
    export_article_bundle,
    export_fit_curves_csv,
)
from core.gsas_engine import RietveldSession


def _check_dat_dialects_and_edge_cases(work_dir: Path) -> None:
    print("\n[1] Проверка всех 4 диалектов .dat, кириллицы, шага Li3V2(PO4)3 и краевых случаев:")

    # 1.1 Диалект 4: 2-колоночный .dat с фортрановской D-экспонентой и WAVE
    p_xy = work_dir / "two_col_fortran.dat"
    p_xy.write_text(
        "\n".join(
            [
                "! 2-column FullProf / Origin test",
                "! WAVE 1.54060 1.54439 0.500",
                "10.00   1.25D+02",
                "10.05   1,35d+02",
                "10.10   1.40e+02",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    d_xy = parse_dat(p_xy)
    assert d_xy.source_format == "dat_xy"
    assert d_xy.num_points == 3
    assert math.isclose(float(d_xy.intensity[0]), 125.0, abs_tol=1e-9)
    assert math.isclose(float(d_xy.intensity[1]), 135.0, abs_tol=1e-9)
    assert d_xy.radiation.lambda1 is not None and math.isclose(d_xy.radiation.lambda1, 1.54060, abs_tol=1e-6)

    # 1.2 Диалект 4: 3-колоночный dat_xye с I_0 < 2.0 (проверка защиты от ложного INS=0)
    p_xye = work_dir / "three_col_small_i0.dat"
    p_xye.write_text(
        "\n".join(
            [
                "# 2theta I esd (normalized)",
                "10.00  0.50  12.0",
                "10.05  0.65  13.0",
                "10.10  0.80  14.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    d_xye = parse_dat(p_xye)
    assert d_xye.source_format == "dat_xye", f"Ожидался dat_xye, получено {d_xye.source_format}"
    assert d_xye.num_points == 3 and d_xye.esd is not None and math.isclose(float(d_xye.esd[1]), 13.0)

    # 1.3 Диалект 3: FullProf INS=0 (1 число в строке с хвостовыми табами + запятая)
    p_step1 = work_dir / "fp_step_1col.dat"
    p_step1.write_text(
        "\n".join(
            [
                "! FullProf INS=0 single column",
                "10.00  0.0200  10.0800",
                "120.5\t\t",
                "125,0\t\t",
                "140.0\t\t",
                "130.0\t\t",
                "110.0\t\t",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    d_step1 = parse_dat(p_step1)
    assert d_step1.source_format == "dat_fullprof_step"
    assert d_step1.num_points == 5
    assert math.isclose(float(d_step1.intensity[1]), 125.0)
    assert math.isclose(d_step1.two_theta_max, 10.08, abs_tol=1e-7)

    # 1.4 Диалект 3: FullProf INS=0 (10 чисел в строке)
    p_step10 = work_dir / "fp_step_10col.dat"
    row_vals_a = " ".join(f"{100 + i:.1f}" for i in range(10))
    row_vals_b = " ".join(f"{110 + i:.1f}" for i in range(10))
    p_step10.write_text(
        f"TITLE Multicolumn INS=0\n10.00 0.02 10.38\n{row_vals_a}\n{row_vals_b}\n",
        encoding="utf-8",
    )
    d_step10 = parse_dat(p_step10)
    assert d_step10.source_format == "dat_fullprof_step"
    assert d_step10.num_points == 20
    assert math.isclose(d_step10.two_theta_max, 10.38, abs_tol=1e-7)

    # 1.5 Диалект 3: неоднозначный 2-значный step-scan (FullProf INS=1 vs (I, esd)) честно отклоняется (P0-07)
    p_step_esd = work_dir / "fp_step_iesd.dat"
    p_step_esd.write_text(
        "10.00 0.02 10.08\n100 10  120 11  140 12  130 11.4  110 10.5\n",
        encoding="utf-8",
    )
    try:
        parse_dat(p_step_esd)
        raise AssertionError("Ожидался ValueError для неоднозначного 2-значного step-scan (INS=1 vs I/sigma)")
    except ValueError as exc:
        assert "INS=1" in str(exc)

    # 1.6 Округленный шаг в стиле Li3V2(PO4)3.dat: 10  0.0144  140.0033 (9004 точек)
    p_lvp = work_dir / "Li3V2_PO4_3_sim.dat"
    n_lvp = 9004
    lvp_lines = ["10  0.0144  140.0033"] + [f"{200.0 + (i % 50):.2f}\t\t" for i in range(n_lvp)]
    p_lvp.write_text("\n".join(lvp_lines) + "\n", encoding="utf-8")
    d_lvp = parse_dat(p_lvp)
    assert d_lvp.source_format == "dat_fullprof_step"
    assert d_lvp.num_points == 9004
    assert math.isclose(d_lvp.two_theta_min, 10.0, abs_tol=1e-9)
    assert math.isclose(d_lvp.two_theta_max, 140.0033, abs_tol=1e-6), (
        f"Ожидалось 140.0033, получено {d_lvp.two_theta_max}"
    )
    assert math.isclose(d_lvp.step_mean, 0.014440, abs_tol=1e-5), (
        f"Ожидался реальный шаг 0.014440, получено {d_lvp.step_mean}"
    )

    # Несогласованный t_end в INS=0 -> откат к шагу step_hdr
    p_inconsistent = work_dir / "fp_inconsistent_end.dat"
    inc_lines = ["10.00  0.02  50.00"] + ["150.0" for _ in range(100)]
    p_inconsistent.write_text("\n".join(inc_lines) + "\n", encoding="utf-8")
    d_inc = parse_dat(p_inconsistent)
    assert d_inc.source_format == "dat_fullprof_step" and d_inc.num_points == 100
    assert math.isclose(d_inc.two_theta_max, 10.0 + 99 * 0.02, abs_tol=1e-7)

    # 1.7 Диалект 1: ДРОН-8Т с расширением .dat
    src_zif = DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt"
    p_dron_dat = work_dir / "ZIF8_dron_copy.dat"
    p_dron_dat.write_bytes(src_zif.read_bytes())
    d_dron_dat = parse_dat(p_dron_dat)
    assert d_dron_dat.source_format == "dron8t_dat"
    assert d_dron_dat.num_points == 5195
    assert d_dron_dat.radiation.lambda1 is not None

    # 1.8 Диалект 2: GSAS BANK CONST (STD — 8-символьные поля I2+I6, ESD) и FXYE
    p_gsas_std = work_dir / "gsas_const_std.dat"
    p_gsas_std.write_text(
        "  10.000  0.020  10.080  Test GSAS STD\n"
        "BANK 1  5  1 CONST 1000 2.0 0 0 STD\n"
        "     100     120     140     130     110\n",
        encoding="utf-8",
    )
    d_gstd = parse_dat(p_gsas_std)
    assert d_gstd.source_format == "dat_gsas_bank"
    assert d_gstd.num_points == 5 and d_gstd.esd is None
    assert math.isclose(d_gstd.two_theta_min, 10.0, abs_tol=1e-7)
    assert math.isclose(d_gstd.two_theta_max, 10.08, abs_tol=1e-7)

    p_gsas_esd = work_dir / "gsas_const_esd.dat"
    p_gsas_esd.write_text(
        "BANK 1  4  1 CONST 1500 5.0 0 0 ESD\n"
        "  100 10  200 14  150 12  90 9\n",
        encoding="utf-8",
    )
    d_gesd = parse_dat(p_gsas_esd)
    assert d_gesd.source_format == "dat_gsas_bank" and d_gesd.num_points == 4
    assert d_gesd.esd is not None and math.isclose(float(d_gesd.esd[1]), 14.0)
    assert math.isclose(d_gesd.two_theta_min, 15.0, abs_tol=1e-7)

    p_gsas_fxye = work_dir / "gsas_fxye.dat"
    p_gsas_fxye.write_text(
        "BANK 1  3  3 FXYE\n"
        "2000.0  500.0  22.0\n"
        "2005.0  520.0  23.0\n"
        "2010.0  510.0  22.5\n",
        encoding="utf-8",
    )
    d_fxye = parse_dat(p_gsas_fxye)
    assert d_fxye.source_format == "dat_gsas_bank" and d_fxye.num_points == 3
    assert math.isclose(d_fxye.two_theta_min, 20.0, abs_tol=1e-7)
    assert math.isclose(d_fxye.two_theta_max, 20.10, abs_tol=1e-7)

    # 1.9 Кириллические имена файлов без коллизий .xye в workspace
    cyr_out_paths: set[Path] = set()
    for cyr_stem in ("Пигмент", "Оксид железа", "МНЧ-ПАК"):
        cp = work_dir / f"{cyr_stem}.dat"
        cp.write_text("10.0 100.0\n10.1 120.0\n10.2 110.0\n", encoding="utf-8")
        cd = load_and_convert_diffraction_data(cp, workspace_dir=work_dir / "cyr_conv")
        assert cd.sample_name == cyr_stem, f"Ожидалось sample_name={cyr_stem!r}, получено {cd.sample_name!r}"
        assert cd.converted_path is not None and cd.converted_path.exists()
        assert cd.converted_path.name.startswith("spectrum_") and cd.converted_path.suffix == ".xye"
        cyr_out_paths.add(cd.converted_path.resolve())
    assert len(cyr_out_paths) == 3, f"Коллизия путей .xye для кириллических файлов: {cyr_out_paths}"

    # 1.10 Обратный порядок углов -> автоматический разворот
    p_rev = work_dir / "reversed_angles.dat"
    p_rev.write_text("30.0 100.0 10.0\n29.9 120.0 11.0\n29.8 140.0 12.0\n", encoding="utf-8")
    d_rev = parse_dat(p_rev)
    assert math.isclose(d_rev.two_theta_min, 29.8) and math.isclose(d_rev.two_theta_max, 30.0)
    assert math.isclose(float(d_rev.intensity[0]), 140.0) and math.isclose(float(d_rev.esd[0]), 12.0)

    # 1.11 Бинарный .dat -> понятный ValueError
    p_bin_nul = work_dir / "binary_nul.dat"
    p_bin_nul.write_bytes(b"RIETVELD_BIN\x00\x01\x02\x03\xfe\xff" * 20)
    try:
        parse_dat(p_bin_nul)
        raise AssertionError("Для бинарного .dat (с NUL) ожидалось ValueError!")
    except ValueError as exc:
        assert "бинарн" in str(exc).lower()

    p_bin_ctrl = work_dir / "binary_ctrl.dat"
    p_bin_ctrl.write_bytes(bytes(range(1, 32)) * 20)
    try:
        parse_dat(p_bin_ctrl)
        raise AssertionError("Для бинарного .dat (управляющие байты) ожидалось ValueError!")
    except ValueError as exc:
        assert "бинарн" in str(exc).lower()

    print(
        "  OK | Все 4 диалекта .dat, Li3V2(PO4)3-шаг, кириллица (3 уникальных .xye), "
        "разворот 2θ и бинарная защита работают."
    )


def _check_dat_real_gsas_equivalence(work_dir: Path):
    print("\n[2] Сквозная эквивалентность ZIF-8 3.1.txt vs dat_xy vs dat_fullprof_step в GSAS-II:")
    src_txt = DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt"
    irf_path = DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf"
    cif_path = DEFAULT_SAMPLES_DIR / "zif-8.cif"

    raw_data = parse_dron_txt(src_txt)

    dat_xy_path = work_dir / "zif8_2col.dat"
    xy_lines = [f"{tth:.6f} {inten:.4f}" for tth, inten in zip(raw_data.two_theta, raw_data.intensity)]
    dat_xy_path.write_text("\n".join(xy_lines) + "\n", encoding="utf-8")

    dat_step_path = work_dir / "zif8_step1col.dat"
    t0 = float(raw_data.two_theta[0])
    t1 = float(raw_data.two_theta[-1])
    step_hdr = (t1 - t0) / (raw_data.num_points - 1)
    step_lines = [f"{t0:.6f} {step_hdr:.6f} {t1:.6f}"] + [
        f"{inten:.4f}\t\t" for inten in raw_data.intensity
    ]
    dat_step_path.write_text("\n".join(step_lines) + "\n", encoding="utf-8")

    def _fit_session(name: str, data_file: Path, rad_ovr: RadiationMetadata | None = None):
        sess = RietveldSession(name, workspace_root=work_dir)
        sess.load_data(data_file, irf_path=irf_path, max_cycles=12, radiation_override=rad_ovr)
        sess.add_phase(cif_path, name="ZIF-8")
        sess.set_background(n_coeffs=8, refine=True)
        sess.set_scale_refinement(True)
        sess.run_refinement("Фон + Scale", damping=0.1)
        sess.set_cell_refinement(True)
        sess.set_zero_shift(True)
        res = sess.run_refinement("+ Ячейка + Zero", damping=0.1)
        return sess, res

    sess_txt, res_txt = _fit_session("eq_txt", src_txt)
    sess_xy, res_xy = _fit_session("eq_dat_xy", dat_xy_path, rad_ovr=raw_data.radiation)
    sess_step, res_step = _fit_session("eq_dat_step", dat_step_path, rad_ovr=raw_data.radiation)

    assert sess_xy.diffraction_data is not None and sess_xy.diffraction_data.source_format == "dat_xy"
    assert sess_step.diffraction_data is not None and sess_step.diffraction_data.source_format == "dat_fullprof_step"

    a_txt = res_txt.phases["ZIF-8"].cell.a.value
    for label, res_other in (("dat_xy", res_xy), ("dat_fullprof_step", res_step)):
        rwp_diff = abs(float(res_other.metrics.rwp) - float(res_txt.metrics.rwp))
        a_diff = abs(res_other.phases["ZIF-8"].cell.a.value - a_txt)
        assert rwp_diff < 0.05, f"Расхождение R_wp ({label}): {rwp_diff:.4f}%"
        assert a_diff < 0.001, f"Расхождение ячейки a ({label}): {a_diff:.6f} A"
        print(
            f"  OK | {label:<18}: Rwp={res_other.metrics.rwp:.2f}% (Δ={rwp_diff:.4f}%), "
            f"a={res_other.phases['ZIF-8'].cell.a.value:.5f} Å (Δ={a_diff:.6f} Å)"
        )

    return sess_txt, res_txt


def _check_radiation_override_on_dat(work_dir: Path) -> None:
    print("\n[3] Проверка переопределения рентгеновского излучения на .dat:")
    dat_xy_path = work_dir / "zif8_2col.dat"
    irf_path = DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf"

    # 3.1 Пресет Co K-alpha
    sess_co = RietveldSession("rad_co_ka", workspace_root=work_dir)
    sess_co.load_data(
        dat_xy_path,
        irf_path=irf_path,
        max_cycles=5,
        radiation_override=RADIATION_PRESETS["co_ka"],
    )
    ri_co = sess_co.get_radiation_info()
    assert math.isclose(float(ri_co["lambda1"]), 1.78897, abs_tol=1e-5)
    assert math.isclose(float(ri_co["lambda2"]), 1.79285, abs_tol=1e-5)
    assert math.isclose(float(ri_co["ratio"]), 0.5, abs_tol=1e-4)
    assert sess_co.diffraction_data is not None
    assert math.isclose(float(sess_co.diffraction_data.radiation.lambda1), 1.78897, abs_tol=1e-5)

    # 3.2 Ручное монохроматическое излучение (Mo Ka1) поверх Cu Ka .irf:
    # не должна подмешиваться чужая Cu Ka2!
    sess_mo = RietveldSession("rad_mo_mono", workspace_root=work_dir)
    sess_mo.load_data(
        dat_xy_path,
        irf_path=irf_path,
        max_cycles=5,
        radiation_override=RadiationMetadata(lambda1=0.70930, lambda2=None, ratio=None),
    )
    ri_mo = sess_mo.get_radiation_info()
    assert math.isclose(float(ri_mo["lambda1"]), 0.70930, abs_tol=1e-5)
    assert ri_mo["lambda2"] is None, f"Чужая lambda2 не должна наследоваться: {ri_mo}"

    print(
        f"  OK | Пресет Co Kα (λ₁={ri_co['lambda1']:.5f}) и монохром Mo Kα1 "
        f"(λ₁={ri_mo['lambda1']:.5f}, λ₂=None) применены точно."
    )


def _check_extended_reports_and_bundle(work_dir: Path, sess: RietveldSession, res) -> None:
    print("\n[4] Проверка export_fit_curves_csv, report.md, report.html и ZIP-пакета:")
    issues = analyze_refinement(current=res)
    out_dir = work_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 4.1 Кривые профиля CSV
    fit_csv = export_fit_curves_csv(res, output_path=out_dir / "fit_curves.csv")
    assert fit_csv.startswith(b"\xef\xbb\xbf")
    parsed_curves = list(csv.reader(io.StringIO(fit_csv.decode("utf-8-sig"))))
    assert parsed_curves[0] == ["two_theta", "y_obs", "y_calc", "y_bkg", "y_diff", "used_in_fit", "sigma", "weight"]
    assert len(parsed_curves) == len(res.two_theta) + 1

    # 4.2 Сводный отчёт Markdown
    rep_md = export_analysis_report_markdown(
        sess, res, issues=issues, output_path=out_dir / "report.md"
    )
    for token in (
        "## 1. Метаданные эксперимента",
        "## 2. Метрики качества подгонки",
        "## 3. Сводная таблица активных фаз",
        "## 4. Кристаллографическая таблица атомных параметров",
        "## 5. Диагностика «Научного критика»",
        "## 6. Журнал истории шагов",
        "ZIF-8",
        "Zn01",
    ):
        assert token in rep_md, f"В report.md отсутствует секция/токен: {token!r}"

    # 4.3 Самодостаточный печатный HTML со встроенным base64 PNG и 0 внешними URL
    rep_html_bytes = export_analysis_report_html(
        sess, res, issues=issues, dpi=300, style="iucr", output_path=out_dir / "report.html"
    )
    rep_html = rep_html_bytes.decode("utf-8")
    assert "<!DOCTYPE html>" in rep_html
    assert "data:image/png;base64," in rep_html
    assert "http://" not in rep_html and "https://" not in rep_html
    for token in ("ZIF-8", "Zn01", "Диагностика", "Журнал истории шагов"):
        assert token in rep_html, f"В report.html отсутствует: {token!r}"

    # 4.4 Полный ZIP-пакет статьи
    zip_bytes = export_article_bundle(sess, res, dpi=300, style="iucr", issues=issues)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        for expected in (
            "plot_300dpi.png",
            "plot.svg",
            "summary.csv",
            "summary.md",
            "summary.tex",
            "fit_curves.csv",
            "report.md",
            "report.html",
            "atoms_ZIF-8.csv",
            "refined_ZIF-8.cif",
            "project.gpx",
        ):
            assert expected in names, f"В ZIP отсутствует {expected!r}"
            assert zf.getinfo(expected).file_size > 0, f"Файл {expected!r} в ZIP пустой"

    print(
        f"  OK | fit_curves.csv ({len(parsed_curves) - 1} точек), report.md, "
        f"report.html ({len(rep_html_bytes)} Б) и ZIP проверены."
    )


def _check_ui_apptest_dat_and_reports(work_dir: Path) -> None:
    print("\n[5] Сквозной UI-тест (AppTest): .dat загрузчик, пресеты излучения и кнопки отчетов:")
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception, f"Ошибка старта app.py: {at.exception}"

    # Проверяем наличие .dat в загрузчике Шага 1 и пресетов излучения
    up_data = next(u for u in at.sidebar.file_uploader if u.key and u.key.startswith("up_data_"))
    allowed = {ext.lstrip(".").lower() for ext in up_data.allowed_type}
    assert {"txt", "dat", "xy", "xye"}.issubset(allowed), f"Неполный список расширений: {allowed}"

    sel_rad = next(s for s in at.sidebar.selectbox if s.key == "sel_radiation_preset")
    assert RADIATION_PRESET_LABELS["co_ka"] in sel_rad.options
    assert RADIATION_PRESET_LABELS["manual"] in sel_rad.options
    sel_rad.set_value("manual").run()
    assert not at.exception
    sb_num_keys = {n.key for n in at.sidebar.number_input if n.key}
    assert {"num_rad_lam1", "num_rad_lam2", "num_rad_ratio"}.issubset(sb_num_keys)
    sel_rad = next(s for s in at.sidebar.selectbox if s.key == "sel_radiation_preset")
    sel_rad.set_value("auto").run()
    assert not at.exception

    # Программно загружаем тестовую фикстуру ZIF-8 3.1 и запускаем 1 шаг уточнения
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
    btn_run = next(b for b in at.sidebar.button if b.key == "btn_run_refinement")
    btn_run.click().run()
    assert not at.exception and at.session_state["rp_result"] is not None

    # Панель быстрого скачивания во вкладке «Результаты и фазы» (HTML-отчёт генерируется лениво по клику, P2-01)
    all_dl_keys = {d.key for d in at.download_button if d.key}
    for qkey in ("dl_quick_summary_csv", "dl_quick_fit_curves_csv"):
        assert qkey in all_dl_keys, f"Отсутствует кнопка быстрой выгрузки {qkey}: {all_dl_keys}"
    assert "dl_quick_report_html" not in all_dl_keys, "HTML-отчёт не должен рендериться eager до клика!"
    btn_gen_html = next(b for b in at.button if b.key == "btn_gen_quick_report_html")
    btn_gen_html.click().run()
    assert not at.exception
    all_dl_keys_after = {d.key for d in at.download_button if d.key}
    assert "dl_quick_report_html" in all_dl_keys_after, (
        f"После нажатия btn_gen_quick_report_html не появилась dl_quick_report_html: {all_dl_keys_after}"
    )

    # Переходим на Шаг 5 и подготавливаем полный пакет экспорта
    step_radio = next(r for r in at.sidebar.radio if r.key == "wizard_step")
    step_radio.set_value("5. Экспорт для статьи").run()
    assert not at.exception

    btn_prep = next(b for b in at.sidebar.button if b.key == "btn_prepare_export")
    btn_prep.click().run()
    assert not at.exception

    cache = at.session_state["rp_export_cache"]
    assert cache is not None
    assert cache["fit_curves_csv"].startswith(b"\xef\xbb\xbf")
    assert b"ZIF-8" in cache["report_md"]
    assert b"data:image/png;base64," in cache["report_html"]

    sb_dl_keys = {d.key for d in at.sidebar.download_button if d.key}
    for sb_key in ("dl_sb_report_html", "dl_sb_report_md", "dl_sb_fit_curves_csv"):
        assert sb_key in sb_dl_keys, f"В сайдбаре отсутствует кнопка {sb_key}: {sb_dl_keys}"

    print("  OK | В AppTest подтверждены .dat в загрузчике, выбор λ и выгрузка HTML/MD/CSV отчетов.")


def test_stage8_dat_and_reports(tmp_path: Path) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 90)
    print("DIFFRACTA — ВЕРИФИКАЦИЯ ЭТАПА 8 (Форматы .dat, выбор излучения, сводные отчеты)")
    print("=" * 90)

    work_dir = tmp_path / "stage8_dat_test"
    work_dir.mkdir(parents=True, exist_ok=True)

    _check_dat_dialects_and_edge_cases(work_dir)
    sess_txt, res_txt = _check_dat_real_gsas_equivalence(work_dir)
    _check_radiation_override_on_dat(work_dir)
    _check_extended_reports_and_bundle(work_dir, sess_txt, res_txt)
    _check_ui_apptest_dat_and_reports(work_dir)

    print("\n" + "=" * 90)
    print("ВСЕ ПРОВЕРКИ ЭТАПА 8 ПРОЙДЕНЫ УСПЕШНО (0 ОШИБОК)")
    print("=" * 90)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="diffracta_stage8_") as _tmp:
        test_stage8_dat_and_reports(Path(_tmp))
