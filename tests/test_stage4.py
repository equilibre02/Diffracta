"""Автотест верификации Этапа 4 (Diffracta — core/exporter.py).

Проверяет:
1. Кристаллографическое форматирование `format_val_esd()` по правилу IUCr (Rule of 19)
   на всех граничных случаях (19 vs 20, переносы разрядов, малые числа без 1e-05,
   отрицательный ноль, целые с большой ошибкой, фиксированные параметры).
2. Реальный прогон Ритвельда на ZIF-8 3.1.txt (Фон + Scale -> + Ячейка + Zero -> + Size)
   и генерацию в workspace/stage4_test/:
   - zif8_fit_300dpi.png (и проверка 600 DPI / стилей acs, elsevier / зум-диапазона);
   - zif8_fit.svg;
   - summary.csv (UTF-8-BOM), summary.md, summary.tex (LaTeX booktabs);
   - project.gpx и refined_ZIF-8.cif (проверка через CifFile.ReadCif);
   - zif8_article_bundle.zip (полный пакет для статьи).
"""

from __future__ import annotations

import csv
import io
import math
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import CifFile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.dron_parser import DEFAULT_INSTRUMENTS_DIR, DEFAULT_SAMPLES_DIR
from core.exporter import (
    build_summary_rows,
    export_article_bundle,
    export_gpx_copy,
    export_phase_cifs,
    export_publication_plot,
    export_summary_csv,
    export_summary_latex,
    export_summary_markdown,
    format_val_esd,
)
from core.gsas_engine import RietveldSession


def _check_format_val_esd_iucr() -> None:
    print("\n[1] Юнит-тесты format_val_esd() по правилу IUCr (Rule of 19):")
    cases = [
        (16.99934, 0.00145, "16.9993(15)"),
        (16.99934, 0.00194, "16.9993(19)"),
        (16.99934, 0.00196, "16.999(2)"),
        (16.99934, 0.0024, "16.999(2)"),
        (9.9999, 0.0002, "9.9999(2)"),
        (9.99996, 0.0002, "10.0000(2)"),
        (1.2345, 0.0096, "1.235(10)"),
        (0.000012, 0.0000015, "0.0000120(15)"),
        (4912.42, 1.45, "4912.4(15)"),
        (4912.42, 2.4, "4912(2)"),
        (12345.0, 145.0, "1.235(15) × 10⁴"),
        (-0.00002, 0.0002, "0.0000(2)"),
    ]
    for val, esd, expected in cases:
        got = format_val_esd(val, esd)
        assert got == expected, f"Для ({val}, {esd}) ожидалось {expected!r}, получено {got!r}"
        print(f"  OK | {val} ± {esd} -> {got}")

    assert format_val_esd(90.0, None, fixed_suffix=True, fixed_decimals=3) == "90.000 (fix)"
    assert format_val_esd(90.0, 0.0, fixed_suffix=False, fixed_decimals=2) == "90.00"
    assert format_val_esd(-0.0, None, fixed_suffix=False, fixed_decimals=4) == "0.0000"
    print("  OK | Фиксированные параметры и краевые случаи без научной нотации проверены.")


def _check_real_zif8_export(work_dir: Path) -> None:
    print("\n[2] Реальный фит ZIF-8 3.1.txt и публикационный экспорт в tmp_path/stage4_test/:")
    out_dir = work_dir / "stage4_test"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_txt = DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt"
    cif_path = DEFAULT_SAMPLES_DIR / "zif-8.cif"
    irf_path = DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf"

    sess = RietveldSession("stage4_zif8_session", workspace_root=work_dir)
    sess.load_data(data_txt, irf_path=irf_path, max_cycles=15)
    sess.add_phase(cif_path, name="ZIF-8")

    # Шаг 1: Фон + Scale
    sess.set_background(n_coeffs=8, refine=True)
    sess.set_scale_refinement(True)
    sess.run_refinement("Шаг 1: Фон + Scale")

    # Шаг 2: + Ячейка + Zero
    sess.set_cell_refinement(True)
    sess.set_zero_shift(True)
    sess.run_refinement("Шаг 2: + Ячейка + Zero")

    # Шаг 3: + Size (физически корректный профиль для ZIF-8)
    sess.set_profile_refinement(refine_size=True, size_value=0.1, refine_mustrain=False, mustrain_value=0.0)
    res = sess.run_refinement("Шаг 3: + Size (ОКР)")

    ph = res.phases["ZIF-8"]
    expected_a_str = format_val_esd(ph.cell.a.value, ph.cell.a.esd)
    print(f"  Итог фита: Rwp={res.metrics.rwp:.2f}%, GOF={res.metrics.gof:.3f}, a={expected_a_str} Å")

    # 2.1 Графики Matplotlib (300 DPI PNG, 600 DPI PNG, SVG, стили и зум)
    png_path = out_dir / "zif8_fit_300dpi.png"
    png_300 = export_publication_plot(res, fmt="png", dpi=300, style="iucr", output_path=png_path)
    assert png_path.exists() and len(png_300) > 10_000
    assert png_300[:8] == b"\x89PNG\r\n\x1a\n", "Файл не является валидным PNG!"

    png_600 = export_publication_plot(res, fmt="png", dpi=600, style="acs", two_theta_range=(6.0, 25.0))
    assert png_600[:8] == b"\x89PNG\r\n\x1a\n" and len(png_600) > 10_000

    svg_path = out_dir / "zif8_fit.svg"
    svg_bytes = export_publication_plot(res, fmt="svg", style="elsevier", output_path=svg_path)
    svg_text = svg_bytes.decode("utf-8")
    assert svg_path.exists() and len(svg_bytes) > 5_000 and "<svg" in svg_text
    print(f"  OK | Графики: {png_path.name} ({len(png_300)} Б), {svg_path.name} ({len(svg_bytes)} Б), 600 DPI PNG ({len(png_600)} Б).")

    # 2.2 Сводные таблицы (CSV, Markdown, LaTeX booktabs)
    rows = build_summary_rows(
        res,
        sample_name=sess.diffraction_data.sample_name if sess.diffraction_data else "ZIF-8 3",
        radiation=sess.diffraction_data.radiation if sess.diffraction_data else None,
    )
    csv_path = out_dir / "summary.csv"
    csv_bytes = export_summary_csv(rows, output_path=csv_path)
    assert csv_path.exists() and csv_bytes.startswith(b"\xef\xbb\xbf")
    parsed_csv = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
    assert len(parsed_csv) == len(rows) + 1

    md_path = out_dir / "summary.md"
    md_text = export_summary_markdown(rows, output_path=md_path)
    assert md_path.exists() and expected_a_str in md_text

    tex_path = out_dir / "summary.tex"
    tex_text = export_summary_latex(rows, output_path=tex_path)
    assert tex_path.exists()
    for token in (r"\toprule", r"\midrule", r"\bottomrule", expected_a_str):
        assert token in tex_text, f"В summary.tex не найден обязательный элемент: {token!r}"

    print("\n  --- Сгенерированная таблица summary.md (val(esd) по правилу IUCr) ---")
    for line in md_text.splitlines():
        print("  " + line)

    # 2.3 Экспорт .gpx и уточненного .cif через GSASIIscriptable
    gpx_copy = export_gpx_copy(sess, out_dir / "project.gpx")
    assert gpx_copy.exists() and gpx_copy.stat().st_size > 10_000

    cifs = export_phase_cifs(sess, out_dir, active_only=True)
    assert "ZIF-8" in cifs
    cif_out = cifs["ZIF-8"]
    assert cif_out.exists() and cif_out.name == "refined_ZIF-8.cif" and cif_out.stat().st_size > 500

    cf = CifFile.ReadCif(str(cif_out))
    block = cf[list(cf.keys())[0]]
    cif_a_raw = str(block["_cell_length_a"]).split("(")[0]
    cif_a = float(cif_a_raw)
    assert math.isclose(cif_a, ph.cell.a.value, abs_tol=1e-3), (
        f"Параметр ячейки a в CIF ({cif_a}) не совпадает с результатом ({ph.cell.a.value})"
    )
    print(f"  OK | Кристаллографический экспорт: {gpx_copy.name}, {cif_out.name} (a_cif = {cif_a:.4f} Å).")

    # 2.4 Сборка единого ZIP-архива «Пакет для статьи»
    zip_path = out_dir / "zif8_article_bundle.zip"
    zip_bytes = export_article_bundle(sess, res, output_zip_path=zip_path, dpi=300, style="iucr")
    assert zip_path.exists() and len(zip_bytes) > 20_000

    expected_members = {
        "plot_300dpi.png",
        "plot.svg",
        "summary.csv",
        "summary.md",
        "summary.tex",
        "project.gpx",
        "refined_ZIF-8.cif",
    }
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert expected_members.issubset(names), f"В ZIP не хватает файлов: {expected_members - names}"
        for member in expected_members:
            info = zf.getinfo(member)
            assert info.file_size > 0, f"Файл {member} в ZIP пустой!"

    print(f"  OK | ZIP-пакет {zip_path.name} ({len(zip_bytes)} Б) содержит: {sorted(expected_members)}")


def test_stage4(tmp_path: Path) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 84)
    print("DIFFRACTA — ВЕРИФИКАЦИЯ ЭТАПА 4 (core/exporter.py)")
    print("=" * 84)

    _check_format_val_esd_iucr()
    _check_real_zif8_export(tmp_path)

    print("\n" + "=" * 84)
    print("ВСЕ ПРОВЕРКИ ЭТАПА 4 ПРОЙДЕНЫ УСПЕШНО (0 ОШИБОК)")
    print("=" * 84)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="diffracta_stage4_") as _tmp:
        test_stage4(Path(_tmp))
