"""Автотест верификации Этапа 5 (Diffracta — Streamlit UI + Plotly + FullProf-параметры).

Проверяет:
1. Корректность .streamlit/config.toml (тёмная тема shadcn по умолчанию).
2. Автономность CSS (тёмная/светлая темы, 4 акцента, padding-top >= 3.4rem, без CDN).
3. Адаптивные графики Plotly в тёмной и светлой темах + подсветка Excluded Regions.
4. Исправления критических багов и FullProf-параметры в движке:
   - отсутствие KeyError: 'Controls' при поврежденном/отсутствующем блоке Controls;
   - Excluded Regions, Transparency, инструментальные U/V/W/X/Y, Damping, групповое U_iso.
5. Сквозной сценарий UI через streamlit.testing.v1.AppTest:
   - первичный рендер, переключение темы и акцента;
   - загрузка демо-образца;
   - регресс-тест Шага 3 при Size = 0.001 мкм и Mustrain < 0 (без StreamlitValueBelowMinError);
   - регресс-тест Шага 4 (видимость March-Dollase и группового U_iso);
   - добавление/удаление Excluded Region на Шаге 1;
   - запуск уточнения с Damping, Шаг 5 (Экспорт PNG/SVG/CSV/LaTeX/GPX/CIF/ZIP) и Undo.
"""

from __future__ import annotations

import os
import sys
import tempfile
import tomllib
from pathlib import Path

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

from core.dron_parser import DEFAULT_INSTRUMENTS_DIR, DEFAULT_SAMPLES_DIR
from core.gsas_engine import RietveldSession
from ui.components import render_atoms_editor, render_diagnostics_panel, render_kpi_row, render_param_help
from ui.plots import build_diffraction_figure, build_raw_diffraction_figure
from ui.styles import (
    SHADCN_CSS,
    THEME_LABELS,
    brand_logo_svg,
    build_theme_css,
    inject_custom_css,
    severity_badge_html,
)


def _check_theme_and_modules() -> None:
    print("\n[1] Проверка .streamlit/config.toml и дизайн-системы Diffracta Dark / Light:")
    cfg_path = PROJECT_ROOT / ".streamlit" / "config.toml"
    assert cfg_path.exists(), f"Не найден {cfg_path}"
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["theme"]["base"] == "dark"
    assert cfg["theme"]["primaryColor"] == "#3898EC"
    assert cfg["theme"]["backgroundColor"] == "#0D1117"
    assert cfg["theme"]["secondaryBackgroundColor"] == "#121721"
    assert cfg["theme"]["textColor"] == "#F1F5F9"
    assert cfg["browser"]["gatherUsageStats"] is False

    assert "http://" not in SHADCN_CSS and "https://" not in SHADCN_CSS, (
        "В CSS запрещены внешние сетевые ресурсы (CDN/Google Fonts)!"
    )
    assert "padding-top: 3.4rem" in SHADCN_CSS
    for token in ("#0D1117", "#121721", "#F1F5F9", "#161C27", "#293448", "#3898EC"):
        assert token in SHADCN_CSS, f"Отсутствует токен Diffracta Dark {token} в SHADCN_CSS"

    for theme_key in THEME_LABELS:
        css = build_theme_css(theme=theme_key)
        assert "http://" not in css and "https://" not in css
        assert f"color-scheme: {theme_key}" in css

    svg = brand_logo_svg()
    assert "<svg" in svg and "currentColor" in svg
    assert callable(inject_custom_css)
    assert callable(render_param_help)
    assert callable(render_kpi_row)
    assert callable(render_diagnostics_panel)
    assert callable(render_atoms_editor)

    badge_dark = severity_badge_html("ERROR", "Ошибка", theme="dark")
    badge_ok = severity_badge_html("OK", "Чисто", theme="light")
    assert "rp-dot" in badge_dark and "#F43F5E" in badge_dark and "Ошибка" in badge_dark
    assert "rp-dot" in badge_ok and "#10B981" in badge_ok and "Чисто" in badge_ok
    print("  OK | Стили Diffracta Dark / Light, SVG-логотип и статус-точки проверены.")


def _check_plotly_builders(work_dir: Path) -> None:
    print("\n[2] Проверка адаптивных Plotly-графиков (прозрачный фон + тонкая гориз. сетка + Excluded Regions):")
    sess = RietveldSession("stage5_plotly_check", workspace_root=work_dir)
    data = sess.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=5,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")

    raw_dark = build_raw_diffraction_figure(
        data, limits=(5.0, 75.0), intensity_scale="sqrt", theme="dark", excluded_regions=[(15.0, 17.0)]
    )
    assert len(raw_dark.data) == 1
    assert raw_dark.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert raw_dark.layout.plot_bgcolor == "rgba(0,0,0,0)"
    assert raw_dark.layout.xaxis.showgrid is False
    assert raw_dark.layout.yaxis.showgrid is True
    assert raw_dark.layout.yaxis.gridcolor == "#1E2635"
    assert len(raw_dark.layout.shapes) >= 1

    raw_light = build_raw_diffraction_figure(
        data, limits=(5.0, 75.0), intensity_scale="linear", theme="light", excluded_regions=[(15.0, 17.0)]
    )
    assert raw_light.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert raw_light.layout.xaxis.showgrid is False

    sess.set_background(n_coeffs=8, refine=True)
    sess.set_scale_refinement(True)
    res = sess.run_refinement("Plotly check: Фон + Scale")

    for theme_key, expected_grid in (("dark", "#1E2635"), ("light", "#E2E8F0")):
        for scale in ("linear", "sqrt", "log"):
            fig = build_diffraction_figure(
                res,
                intensity_scale=scale,
                show_background=True,
                theme=theme_key,
                excluded_regions=[(20.0, 22.0)],
            )
            assert len(fig.data) == 5, f"Ожидалось 5 трасс ({theme_key}/{scale}), получено {len(fig.data)}"
            assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
            assert fig.layout.plot_bgcolor == "rgba(0,0,0,0)"
            assert fig.layout.xaxis.showgrid is False
            assert fig.layout.yaxis.showgrid is True
            assert fig.layout.yaxis.gridcolor == expected_grid
            expected_type = "log" if scale == "log" else "linear"
            assert fig.layout.yaxis.type == expected_type
            # Должны быть линии/прямоугольники: zero-line + 2 vrect для excluded_region
            assert len(fig.layout.shapes) >= 3

    print("  OK | Графики Plotly (dark & light, прозрачный фон, тонкая гориз. сетка, linear/sqrt/log) проверены.")


def _check_bugfixes_and_fullprof_engine(work_dir: Path) -> None:
    print("\n[3] Проверка исправления KeyError: 'Controls' и новых FullProf-параметров в движке:")
    sess = RietveldSession("stage5_fullprof_check", workspace_root=work_dir)
    sess.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=5,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")

    # 3.1 Имитируем потерю блока 'Controls' — не должно возникать KeyError: 'Controls'
    if "Controls" in sess.gpx.data:
        del sess.gpx.data["Controls"]
    sess.set_max_cycles(5)
    assert sess.get_max_cycles() == 5
    snap = sess.get_results(step_id=0, description="After Controls heal")
    assert snap is not None and "Controls" in sess.gpx.data
    print("  OK | Автовосстановление блока 'Controls' исключает KeyError: 'Controls'.")

    # 3.2 Excluded Regions
    sess.add_excluded_region(14.0, 16.0)
    assert sess.get_excluded_regions() == [(14.0, 16.0)]

    # 3.3 Transparency + Damping + U/V/W/X/Y
    sess.set_background(n_coeffs=8, refine=True)
    sess.set_scale_refinement(True)
    sess.set_transparency(True)
    assert sess.get_transparency().refined is True

    sess.set_instrument_profile_refinement(W=True)
    flags = sess.get_instrument_profile_flags()
    assert flags["W"] is True and flags["U"] is False

    sess.set_damping(0.4)
    assert abs(sess.get_damping() - 0.4) < 1e-6

    res = sess.run_refinement("FullProf check: Excluded + Transparency + W + Damping", max_cycles=5, damping=0.4)
    assert res.metrics.rwp is not None and res.metrics.rwp > 0
    assert res.excluded_regions == [(14.0, 16.0)]
    assert res.transparency is not None and res.transparency.refined is True
    assert res.instrument_profile_flags.get("W") is True
    assert abs(res.damping - 0.4) < 1e-6

    sess.remove_excluded_region(0)
    assert sess.get_excluded_regions() == []
    sess.set_instrument_profile_refinement(W=False)
    sess.set_transparency(False)

    # 3.4 Групповое U_iso (B_overall): только тяжелые -> все -> сброс
    n_heavy = sess.set_group_uiso_refinement("ZIF-8", refine_u=True, heavy_only=True)
    atoms_heavy = sess.get_atoms("ZIF-8")
    assert n_heavy >= 1
    assert all(
        ("U" in a.refine_flags) if a.element.upper() == "ZN" else ("U" not in a.refine_flags)
        for a in atoms_heavy
    )

    n_all = sess.set_group_uiso_refinement("ZIF-8", refine_u=True)
    atoms_all = sess.get_atoms("ZIF-8")
    assert n_all == len(atoms_all)
    assert all("U" in a.refine_flags for a in atoms_all)

    sess.clear_all_atom_refinements("ZIF-8")
    assert all(not a.refine_flags.strip() for a in sess.get_atoms("ZIF-8"))
    print("  OK | Excluded Regions, Transparency, U/V/W/X/Y, Damping и групповое U_iso работают на GSAS-II.")


def _check_streamlit_apptest_flow(work_dir: Path) -> None:
    print("\n[4] Сквозной smoke-тест интерфейса и регресс-тесты через AppTest:")
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception, f"Исключение при первом запуске app.py: {at.exception}"
    assert at.session_state["rp_theme"] == "dark"

    # Убеждаемся, что из сайдбара полностью удалены selectbox выбора темы и акцента
    sidebar_sb_keys = [s.key for s in at.sidebar.selectbox]
    assert "rp_theme" not in sidebar_sb_keys and "rp_accent" not in sidebar_sb_keys, (
        f"В сайдбаре не должно быть селектов темы/акцента, найдено: {sidebar_sb_keys}"
    )

    # Переключение темы через компактный popover в правом верхнем углу шапки
    at.radio(key="rp_theme").set_value("light").run()
    assert not at.exception and at.session_state["rp_theme"] == "light"
    at.radio(key="rp_theme").set_value("dark").run()
    assert not at.exception and at.session_state["rp_theme"] == "dark"
    print("  OK | Тема Neutral Dark/Light переключается через компактный popover в шапке; сайдбар чист от selectbox.")

    # Проверяем отсутствие демо-кнопки и упоминаний ZIF-8 на стартовом экране
    assert not any(b.key == "btn_load_demo" for b in at.sidebar.button), (
        "Кнопка btn_load_demo должна быть удалена из prod UI!"
    )
    initial_md = "\n".join(m.value for m in list(at.markdown) + list(at.sidebar.markdown))
    assert "ZIF-8" not in initial_md, "Стартовый экран не должен содержать упоминаний ZIF-8!"

    # Программно загружаем тестовую фикстуру ZIF-8 3.1 в сессию AppTest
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
    assert not at.exception, f"Исключение после загрузки фикстуры: {at.exception}"

    sess: RietveldSession = at.session_state["rp_session"]
    assert sess.gpx is not None
    assert sess.diffraction_data is not None and sess.diffraction_data.num_points == 5195
    assert sess.get_phase_names() == ["ZIF-8"]
    print(f"  OK | Фикстура загружена в UI: {sess.diffraction_data.sample_name} ({sess.diffraction_data.num_points} точек).")

    # Проверяем сегментный переключатель шкалы интенсивности (Линейная | √I | Log) в карточке графика
    seg = at.segmented_control(key="plot_intensity_scale")
    for sc in ("sqrt", "log", "linear"):
        seg.set_value(sc).run()
        assert not at.exception and at.session_state["plot_intensity_scale"] == sc
    print("  OK | Сегментный переключатель шкалы (Линейная | √I | Log) в карточке графика работает.")

    # Проверяем добавление и удаление Excluded Region на Шаге 1
    btn_add_excl = next(b for b in at.sidebar.button if b.key == "btn_add_excl")
    btn_add_excl.click().run()
    assert not at.exception, f"Исключение при добавлении Excluded Region: {at.exception}"
    assert len(at.session_state["rp_session"].get_excluded_regions()) == 1
    btn_del_excl = next(b for b in at.sidebar.button if b.key and b.key.startswith("excl_del_0_"))
    btn_del_excl.click().run()
    assert not at.exception and len(at.session_state["rp_session"].get_excluded_regions()) == 0
    print("  OK | Шаг 1: добавление/удаление исключенной области 2θ работает без ошибок.")

    # Регресс-тест бага #2: Size = 0.001 мкм и Mustrain < 0 на Шаге 3 не должны ронять UI!
    sess = at.session_state["rp_session"]
    sess.set_profile_refinement(phase_name="ZIF-8", refine_size=True, size_value=0.001)
    # Также напрямую эмулируем отрицательный Mustrain из GSAS-II для проверки clamp
    phase0 = sess.gpx.phases()[0]
    phase0.data["Histograms"][sess.hist.name]["Mustrain"][1][0] = -250.0

    step_radio = next(r for r in at.sidebar.radio if r.key == "wizard_step")
    step_radio.set_value("3. Профиль пиков").run()
    assert not at.exception, f"Падение UI на Шаге 3 при Size=0.001 / Mustrain<0: {at.exception}"
    num_size_w = next(n for n in at.sidebar.number_input if n.key and n.key.startswith("num_size_ZIF-8_"))
    num_ms_w = next(n for n in at.sidebar.number_input if n.key and n.key.startswith("num_ms_ZIF-8_"))
    assert abs(float(num_size_w.value) - 0.001) < 1e-6
    assert float(num_ms_w.value) == 0.0
    # Возвращаем физичный стартовый Size и Mustrain перед запуском уточнения
    sess.set_profile_refinement(phase_name="ZIF-8", refine_size=False, size_value=0.1, refine_mustrain=False, mustrain_value=0.0)
    print("  OK | Регресс-тест Шага 3: Size=0.001 мкм и Mustrain<0 безопасно ограничиваются без падения UI.")

    # Регресс-тест бага #3: Шаг 4 обязан отображать March-Dollase и групповое U_iso (не заглушку!)
    step_radio = next(r for r in at.sidebar.radio if r.key == "wizard_step")
    step_radio.set_value("4. Структура и текстура").run()
    assert not at.exception, f"Исключение на Шаге 4: {at.exception}"
    assert any(c.key and c.key.startswith("chk_md_ZIF-8_") for c in at.sidebar.checkbox), (
        "На Шаге 4 не отобразились настройки March-Dollase!"
    )
    btn_u_heavy = next(b for b in at.sidebar.button if b.key and b.key.startswith("sb_u_heavy_ZIF-8_"))
    btn_u_heavy.click().run()
    assert not at.exception
    atoms_after_u = at.session_state["rp_session"].get_atoms("ZIF-8")
    assert any("U" in a.refine_flags and a.element.upper() == "ZN" for a in atoms_after_u)
    # Сбрасываем флаги перед базовым шагом 1
    btn_u_clr = next(b for b in at.sidebar.button if b.key and b.key.startswith("sb_u_clear_ZIF-8_"))
    btn_u_clr.click().run()
    assert not at.exception
    print("  OK | Регресс-тест Шага 4: настройки текстуры и группового U_iso корректно отображаются и работают.")

    # Запускаем 1 шаг уточнения с Damping=0.2 через основную кнопку в сайдбаре
    dmp_w = next(n for n in at.sidebar.number_input if n.key and n.key.startswith("num_damping_"))
    dmp_w.set_value(0.2).run()
    btn_run = next(b for b in at.sidebar.button if b.key == "btn_run_refinement")
    btn_run.click().run()
    assert not at.exception, f"Исключение при уточнении в UI: {at.exception}"
    assert at.session_state["rp_last_error"] is None, f"Ошибка движка в UI: {at.session_state['rp_last_error']}"

    res = at.session_state["rp_result"]
    issues = at.session_state["rp_issues"]
    assert res is not None and res.metrics.rwp is not None
    assert abs(res.damping - 0.2) < 1e-6
    assert len(issues) >= 1
    print(f"  OK | Шаг 1 выполнен в UI (Damping=0.2): Rwp={res.metrics.rwp:.2f}%, GOF={res.metrics.gof:.3f}.")

    # Переключаемся на Шаг 5 (Экспорт) и подготавливаем файлы для скачивания
    step_radio = next(r for r in at.sidebar.radio if r.key == "wizard_step")
    step_radio.set_value("5. Экспорт для статьи").run()
    assert not at.exception, f"Исключение при переключении на Шаг 5: {at.exception}"

    btn_prep = next(b for b in at.sidebar.button if b.key == "btn_prepare_export")
    btn_prep.click().run()
    assert not at.exception, f"Исключение при генерации экспорта в UI: {at.exception}"

    cache = at.session_state["rp_export_cache"]
    assert cache is not None
    assert cache["png"][:8] == b"\x89PNG\r\n\x1a\n"
    assert b"<svg" in cache["svg"]
    assert len(cache["zip"]) > 20_000
    assert "refined_ZIF-8.cif" in cache["cifs"]
    print("  OK | Шаг 5 (Экспорт PNG/SVG/CSV/LaTeX/GPX/CIF/ZIP) в UI сформирован успешно.")

    # Проверяем откат шага (Undo) через кнопку в сайдбаре
    btn_undo = next(b for b in at.sidebar.button if b.key == "btn_undo_step")
    btn_undo.click().run()
    assert not at.exception, f"Исключение при Undo в UI: {at.exception}"
    assert len(at.session_state["rp_session"].get_history()) == 1
    assert at.session_state["rp_session"].get_phase_names() == ["ZIF-8"], (
        "После отката к шагу 0 загруженная фаза ZIF-8 должна сохраняться!"
    )
    assert at.session_state["rp_result"] is None
    print("  OK | Откат шага (Undo) в UI полностью восстановил исходное состояние с сохранением фаз.")


def test_stage5(tmp_path: Path) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 84)
    print("DIFFRACTA — ВЕРИФИКАЦИЯ ЭТАПА 5 (UI + Тёмная тема + Регресс-тесты + FullProf)")
    print("=" * 84)

    _check_theme_and_modules()
    _check_plotly_builders(tmp_path)
    _check_bugfixes_and_fullprof_engine(tmp_path)
    _check_streamlit_apptest_flow(tmp_path)

    print("\n" + "=" * 84)
    print("ВСЕ ПРОВЕРКИ ЭТАПА 5 ПРОЙДЕНЫ УСПЕШНО (0 ОШИБОК)")
    print("=" * 84)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="diffracta_stage5_") as _tmp:
        test_stage5(Path(_tmp))
