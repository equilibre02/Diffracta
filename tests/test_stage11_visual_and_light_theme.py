"""Автотест верификации Этапа 11 (Diffracta Dark / Light, нативные таблицы, типографика и онбординг).

Проверяет:
1. Обе темы (dark и light) в ui/styles.py и .streamlit/config.toml:
   - полная автономность (0 внешних URL http:// / https://);
   - корректный color-scheme: dark / light;
   - CSS-покрытие всех системных виджетов Streamlit (stAlert, stFileUploaderDropzone,
     stCodeBlock, stSlider, stDataEditor, [data-baseweb="tag"], stSidebarCollapseButton, .rp-table);
   - адаптация stDataEditor для светлой темы (инверсия тёмного canvas только в light).
2. Отсутствие цветных эмодзи-кнопок в app.py, ui/sidebar.py и ui/components.py.
3. Нативный HTML-компонент таблиц build_styled_table_html / render_styled_table:
   - строгое HTML-экранирование пользовательских данных в ячейках;
   - сохранение научных индексов (<sub>, <sup>, <i>) в заголовках и tabular-nums.
4. Сквозной AppTest:
   - стартовый экран (онбординг Diffracta без ZIF-8) в обеих темах;
   - загрузка фикстуры, 1 шаг реального уточнения GSAS-II, переключение dark <-> light,
     проверка 5 вкладок, научных индексов R_wp/R_F/U_iso, нативных таблиц .rp-table
     и структурированного Шага 5 без единого исключения.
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
from core.exporter import format_scientific_html as exporter_format_scientific_html
from core.gsas_engine import RietveldSession
from core.version import APP_NAME, APP_VERSION
from ui.components import build_styled_table_html, format_scientific_html, render_styled_table
from ui.plots import PLOT_PALETTES
from ui.styles import THEME_LABELS, THEME_TOKENS, brand_logo_svg, build_theme_css

FORBIDDEN_COLOR_EMOJIS: tuple[str, ...] = (
    "⚡",
    "📥",
    "📂",
    "🖼",
    "🗜",
    "🗑",
    "💎",
    "🔬",
    "📦",
    "📐",
    "📊",
    "📄",
    "🧬",
    "📑",
    "📝",
    "📈",
    "💾",
    "➕",
    "▶",
)


def _check_themes_and_css_coverage() -> None:
    print("\n[1] Проверка палитр Diffracta Dark / Light, config.toml и 100% CSS-покрытия виджетов:")
    cfg = tomllib.loads((PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["theme"]["base"] == "dark"
    assert cfg["theme"]["primaryColor"] == "#3898EC"
    assert cfg["theme"]["backgroundColor"] == "#0D1117"
    assert cfg["theme"]["secondaryBackgroundColor"] == "#121721"
    assert cfg["theme"]["textColor"] == "#F1F5F9"

    assert THEME_LABELS["dark"] == "Тёмная (Diffracta)"
    assert THEME_LABELS["light"] == "Светлая (Diffracta)"
    assert THEME_TOKENS["dark"]["bg"] == "#0D1117"
    assert THEME_TOKENS["dark"]["accent"] == "#3898EC"
    assert THEME_TOKENS["light"]["bg"] == "#F4F6FA"
    assert THEME_TOKENS["light"]["sidebar"] == "#EBF0F6"
    assert THEME_TOKENS["light"]["accent"] == "#1D78D1"

    css_dark = build_theme_css("dark")
    css_light = build_theme_css("light")

    for name, css in (("dark", css_dark), ("light", css_light)):
        assert "http://" not in css and "https://" not in css, f"Внешние URL запрещены в теме {name}!"
        assert f"color-scheme: {name};" in css, f"Отсутствует color-scheme: {name}!"
        for selector in (
            '[data-testid="stAlert"]',
            '[data-testid="stAlert"] code',
            '[data-testid="stFileUploaderDropzone"]',
            '[data-testid="stFileUploaderFile"]',
            '[data-testid="stCodeBlock"]',
            '[data-testid="stSlider"]',
            '[data-testid="stDataEditor"]',
            '[data-baseweb="tag"]',
            '[data-testid="stExpander"]',
            '[data-testid="stExpander"] summary',
            '[data-testid="stExpanderDetails"]',
            '[data-testid="stTextInputRootElement"]',
            '[data-testid="stNumberInputContainer"]',
            '[data-baseweb="input"] input',
            '[data-testid="stPopover"] button',
            'button[data-testid="stPopoverButton"]',
            '[aria-checked="false"]',
            'div.stButton > button[kind="secondary"]:disabled',
            'div.stDownloadButton > button:disabled',
            "@media (max-width: 1120px)",
            "@media (max-width: 640px)",
            '[data-testid="stSidebarCollapseButton"]',
            '[data-testid="collapsedControl"]',
            ".rp-table",
            ".rp-table-wrap",
            ".rp-onboard",
        ):
            assert selector in css, f"Отсутствует CSS-правило {selector!r} в теме {name}!"

    assert "rgba(15, 23, 42, 0.07)" in css_light
    assert "rgba(255, 255, 255, 0.08)" in css_dark

    # Инверсия canvas для stDataEditor должна применяться только в светлой теме
    assert "filter: invert(" in css_light
    assert "filter: invert(" not in css_dark

    # Проверка новых палитр Plotly
    assert PLOT_PALETTES["dark"]["grid"] == "#1E2635"
    assert PLOT_PALETTES["dark"]["diff_line"] == "#38BDF8"
    assert PLOT_PALETTES["light"]["grid"] == "#E2E8F0"
    assert PLOT_PALETTES["light"]["obs_marker"] == "#0F172A"
    assert PLOT_PALETTES["light"]["diff_line"] == "#0284C7"

    svg = brand_logo_svg(30)
    assert "<svg" in svg and "currentColor" in svg and "--rp-accent" in svg
    print("  OK | Обе темы Diffracta, color-scheme, все системные виджеты, stDataEditor (light) и Plotly проверены.")


def _check_no_color_emojis() -> None:
    print("\n[2] Проверка отсутствия цветных эмодзи в app.py, ui/sidebar.py и ui/components.py:")
    for rel_path in ("app.py", "ui/sidebar.py", "ui/components.py"):
        text = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")
        found = [ch for ch in FORBIDDEN_COLOR_EMOJIS if ch in text]
        assert not found, f"Найдены запрещённые цветные эмодзи в {rel_path}: {found}"
    print("  OK | В app.py, ui/sidebar.py и ui/components.py нет цветных эмодзи-кнопок.")


def _check_styled_table_component() -> None:
    print("\n[3] Проверка нативного компонента таблиц build_styled_table_html / render_styled_table:")
    assert callable(render_styled_table)
    html_out = build_styled_table_html(
        headers=[
            "Фаза",
            "R<sub>F</sub> (%)",
            "U<sub>iso</sub>/U<sub>eq</sub> (Å²)",
            "F<sub>o</sub>²/F<sub>c</sub>²",
        ],
        rows=[
            ['<script>alert("xss")</script>', "4.12", "0.0215(4)", "1.032"],
            ["Phase A & B <1>", "5.80", "0.0180(3)", "0.975"],
        ],
        numeric_cols={1, 2, 3},
        max_height=340,
    )
    assert 'class="rp-table-wrap"' in html_out
    assert 'style="max-height:340px;"' in html_out
    assert 'class="rp-table"' in html_out
    assert "R<sub>F</sub> (%)" in html_out
    assert "U<sub>iso</sub>/U<sub>eq</sub> (Å²)" in html_out
    assert "F<sub>o</sub>²/F<sub>c</sub>²" in html_out
    assert "<script>" not in html_out
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_out
    assert "Phase A &amp; B &lt;1&gt;" in html_out
    assert 'class="rp-num"' in html_out

    # Проверка format_scientific_html() (единая реализация для UI и HTML-отчёта)
    assert format_scientific_html is exporter_format_scientific_html
    assert format_scientific_html("|F_calc(hkl)|²") == "|F<sub>calc</sub>(hkl)|²"
    assert format_scientific_html("R_wp = 5.4%, U_iso = 0.02 Å², 1/μ_eff") == (
        "R<sub>wp</sub> = 5.4%, U<sub>iso</sub> = 0.02 Å², 1/μ<sub>eff</sub>"
    )
    assert format_scientific_html("Σ w_i (Y_obs,i − Y_calc,i)²") == (
        "Σ w<sub>i</sub> (Y<sub>obs,i</sub> − Y<sub>calc,i</sub>)²"
    )
    assert format_scientific_html("Δ2θ_zero и 2θ_min..2θ_max") == (
        "Δ2θ<sub>zero</sub> и 2θ<sub>min</sub>..2θ<sub>max</sub>"
    )
    # Защита от XSS и сохранность имён файлов / кодов диагностики
    safe_out = format_scientific_html(
        '<script>alert(1)</script> history_meta.json step_id RWP_DEGRADED fit_curves.csv'
    )
    assert "<script>" not in safe_out and "&lt;script&gt;" in safe_out
    assert "history_meta.json" in safe_out
    assert "step_id" in safe_out
    assert "RWP_DEGRADED" in safe_out
    assert "fit_curves.csv" in safe_out
    assert "<sub>" not in safe_out

    print("  OK | HTML-экранирование, format_scientific_html() и нативные таблицы работают корректно.")


def _check_apptest_dark_and_light_full_flow(work_dir: Path) -> None:
    print("\n[4] Сквозной AppTest: онбординг, реальное уточнение и все 5 вкладок в Dark и Light:")
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception, f"Ошибка старта app.py: {at.exception}"
    assert at.session_state["rp_theme"] == "dark"

    # Стартовый онбординг Diffracta без ZIF-8
    md_init = "\n".join(m.value for m in list(at.markdown) + list(at.sidebar.markdown))
    assert "rp-onboard" in md_init
    assert f"Рабочее пространство {APP_NAME}" in md_init
    assert f"v{APP_VERSION}" in md_init
    assert "Данные и излучение" in md_init
    assert "Отчёт и публикация" in md_init
    assert "ZIF-8" not in md_init

    # Переключение стартового экрана в светлую тему
    at.radio(key="rp_theme").set_value("light").run()
    assert not at.exception and at.session_state["rp_theme"] == "light"
    md_init_light = "\n".join(m.value for m in list(at.markdown) + list(at.sidebar.markdown))
    assert "color-scheme: light;" in md_init_light

    # Загружаем фикстуру и выполняем 1 шаг реального уточнения GSAS-II
    sess = RietveldSession(
        session_name="stage11_visual_ui",
        workspace_root=work_dir,
    )
    sess.load_data(
        data_path=DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=5,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess.set_background(n_coeffs=8, refine=True)
    sess.set_scale_refinement(True)
    sess.save_state()

    at.session_state["rp_session"] = sess
    at.session_state["rp_session_name"] = sess.session_name
    at.session_state["rp_result"] = None
    at.session_state["rp_prev_result"] = None
    at.session_state["rp_issues"] = []
    at.session_state["rp_last_error"] = None
    at.session_state["rp_export_cache"] = None
    at.session_state["rp_quick_report_cache"] = None
    at.session_state["rp_peaks_cache"] = None
    at.session_state["rp_state_version"] = int(at.session_state["rp_state_version"]) + 1
    at.run()
    assert not at.exception, f"Ошибка рендера загруженной сессии в light: {at.exception}"

    # Запускаем 1 шаг уточнения в светлой теме
    btn_run = next(b for b in at.sidebar.button if b.key == "btn_run_refinement")
    btn_run.click().run()
    assert not at.exception, f"Ошибка после шага уточнения в light: {at.exception}"
    assert at.session_state["rp_result"] is not None

    # Проверяем наличие всех 5 вкладок, научных индексов и нативных HTML-таблиц .rp-table
    assert len(at.tabs) == 5, f"Ожидалось 5 вкладок, получено {len(at.tabs)}"
    md_light = "\n".join(m.value for m in list(at.markdown) + list(at.sidebar.markdown))
    assert "color-scheme: light;" in md_light
    assert "R<sub>wp</sub>" in md_light
    assert "R<sub>F</sub> (%)" in md_light
    assert "U<sub>iso</sub>/U<sub>eq</sub> (Å²)" in md_light
    assert "F<sub>o</sub>²/F<sub>c</sub>²" in md_light
    assert "F<sub>calc</sub>" in md_light, "В справочнике должны отображаться форматированные индексы F<sub>calc</sub>!"
    assert 'class="rp-table"' in md_light
    # В UI остаётся только 1 интерактивный st.data_editor (редактор атомов); read-only st.dataframe удалены
    assert len(at.dataframe) == 1, f"Ожидался ровно 1 интерактивный data_editor, найдено {len(at.dataframe)}"
    comp_src = (PROJECT_ROOT / "ui" / "components.py").read_text(encoding="utf-8")
    assert "st.dataframe(" not in comp_src, "В ui/components.py не должно оставаться read-only st.dataframe()!"

    # Переходим на Шаг 5 (Экспорт) и проверяем структурированные группы экспорта в light
    step_radio = next(r for r in at.sidebar.radio if r.key == "wizard_step")
    step_radio.set_value("5. Экспорт для статьи").run()
    assert not at.exception
    btn_prep = next(b for b in at.sidebar.button if b.key == "btn_prepare_export")
    btn_prep.click().run()
    assert not at.exception
    sb_md_light = "\n".join(m.value for m in at.sidebar.markdown)
    for grp in ("Основные пакеты", "Графики", "Таблицы и данные", "Проекты и структуры"):
        assert grp in sb_md_light, f"Отсутствует группа экспорта {grp!r} на Шаге 5"

    # Переключаемся обратно в тёмную тему и убеждаемся в чистом рендере
    at.radio(key="rp_theme").set_value("dark").run()
    assert not at.exception and at.session_state["rp_theme"] == "dark"
    md_dark = "\n".join(m.value for m in list(at.markdown) + list(at.sidebar.markdown))
    assert "color-scheme: dark;" in md_dark
    assert 'class="rp-table"' in md_dark

    print("  OK | Стартовый онбординг, 5 вкладок, нативные таблицы .rp-table, Шаг 5 и Dark <-> Light пройдены.")


def test_stage11_visual_and_light_theme(tmp_path: Path) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 90)
    print(f"{APP_NAME.upper()} v{APP_VERSION} — ВЕРИФИКАЦИЯ ЭТАПА 11 (Визуальная доводка и Светлая тема)")
    print("=" * 90)

    _check_themes_and_css_coverage()
    _check_no_color_emojis()
    _check_styled_table_component()
    _check_apptest_dark_and_light_full_flow(tmp_path)

    print("\n" + "=" * 90)
    print("ВСЕ ПРОВЕРКИ ЭТАПА 11 ПРОЙДЕНЫ УСПЕШНО (0 ОШИБОК)")
    print("=" * 90)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="diffracta_stage11_") as _tmp:
        test_stage11_visual_and_light_theme(Path(_tmp))
