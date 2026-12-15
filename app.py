"""RietveldPilot — интерактивное приложение для полнопрофильного уточнения PXRD (GSAS-II)."""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path
from typing import Optional

# Обеспечиваем загрузку нативных DLL (MKL/BLAS/GSAS-II) и импорт модулей проекта
PROJECT_ROOT: Path = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if os.name == "nt":
    _lib_bin = Path(sys.prefix) / "Library" / "bin"
    if _lib_bin.exists():
        _cur_path = os.environ.get("PATH", "")
        if str(_lib_bin) not in _cur_path.split(os.pathsep):
            os.environ["PATH"] = str(_lib_bin) + os.pathsep + _cur_path

import streamlit as st

st.set_page_config(
    page_title="RietveldPilot — PXRD Уточнение (GSAS-II)",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

from core.gsas_engine import RefinementResult, RietveldSession
from ui.components import (
    render_atoms_editor,
    render_diagnostics_panel,
    render_history_and_glossary_tab,
    render_kpi_row,
    render_results_and_phases_tab,
)
from ui.plots import SCALE_LABELS, build_diffraction_figure, build_raw_diffraction_figure
from ui.sidebar import apply_rollback, bump_state_version, init_state, render_sidebar
from ui.styles import THEME_LABELS, inject_custom_css, severity_badge_html


def main() -> None:
    """Точка входа веб-приложения RietveldPilot."""
    init_state()

    cur_theme: str = st.session_state["rp_theme"]
    inject_custom_css(theme=cur_theme)

    sess: RietveldSession = st.session_state["rp_session"]
    render_sidebar(sess)

    cur_theme = st.session_state["rp_theme"]
    cur_res: Optional[RefinementResult] = st.session_state.get("rp_result")
    prev_res: Optional[RefinementResult] = st.session_state.get("rp_prev_result")
    issues = st.session_state.get("rp_issues", [])
    v = st.session_state["rp_state_version"]

    # Верхняя шапка рабочего пространства + компактный переключатель темы (shadcn popover)
    sample_label = (
        sess.diffraction_data.sample_name or sess.diffraction_data.source_path.name
        if sess.diffraction_data is not None
        else "Образец не загружен"
    )
    mode_badge = (
        severity_badge_html("INFO", "Le Bail" if sess.mode == "lebail" else "Полный Ритвельд", theme=cur_theme)
        if sess.gpx is not None
        else severity_badge_html("NEUTRAL", "Ожидание данных", theme=cur_theme)
    )
    step_pill = (
        f'<span class="rp-pill-neutral">Шаг #{cur_res.step_id}</span>'
        if cur_res is not None
        else '<span class="rp-pill-neutral">Инициализация</span>'
    )

    col_hdr, col_theme = st.columns([0.93, 0.07], vertical_alignment="center")
    with col_hdr:
        st.markdown(
            f"""
            <div class="rp-header">
                <div>
                    <div class="rp-brand-title">RietveldPilot <span style="font-weight:400;color:var(--rp-muted);">· {html.escape(sample_label)}</span></div>
                    <div class="rp-brand-sub">Сессия: <span class="rp-mono">{html.escape(sess.session_name)}</span> · Движок: GSASIIscriptable</div>
                </div>
                <div style="display:flex;gap:8px;align-items:center;">
                    {mode_badge}
                    {step_pill}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_theme:
        with st.container(key="rp_theme_popover"):
            with st.popover("◐", help="Переключить тему (Тёмная / Светлая)", width="stretch"):
                st.radio(
                    "Тема оформления",
                    options=list(THEME_LABELS.keys()),
                    format_func=lambda k: THEME_LABELS[k],
                    key="rp_theme",
                )

    # Отображение реальных ошибок GSAS-II без заглушек
    last_err = st.session_state.get("rp_last_error")
    if last_err is not None:
        err_msg, err_log = last_err
        st.error(err_msg)
        if err_log:
            with st.expander("Подробный лог GSAS-II"):
                st.code(err_log, language="text")

    # Ряд 4 KPI-карточек (shadcn Dashboard)
    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
    phase_names = sess.get_phase_names(active_only=True) if sess.gpx is not None else []
    render_kpi_row(
        current=cur_res,
        previous=prev_res,
        issues=issues,
        data=sess.diffraction_data,
        phase_names=phase_names,
        theme=cur_theme,
    )

    # Главный интерактивный график Plotly в карточке Total Visitors style
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    with st.container(key="rp_plot_card"):
        if sess.diffraction_data is None:
            st.markdown(
                """
                <div style="text-align:center;padding:2.6rem 1.5rem;">
                    <div style="font-size:1.02rem;font-weight:600;color:var(--rp-text);margin-bottom:0.4rem;">
                        Загрузите экспериментальную дифрактограмму или откройте сохранённую сессию слева
                    </div>
                    <div style="font-size:0.86rem;color:var(--rp-muted);">
                        Поддерживаются сырые файлы <b>.txt</b> дифрактометра ДРОН-8Т, файлы <b>.dat</b> (FullProf, GSAS, табличные), <b>.xy / .xye</b> и приборные <b>.irf / .instprm</b>.<br>
                        Для быстрого старта нажмите <b>«⚡ Загрузить демо-образец ZIF-8 3.1»</b> на Шаге 1.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            cur_limits = (float(sess.hist.Limits("lower")), float(sess.hist.Limits("upper")))
            c_title, c_seg, c_bkg = st.columns([0.52, 0.36, 0.12], vertical_alignment="center")
            with c_title:
                st.markdown(
                    f"""
                    <div class="rp-card-title">Дифрактограмма и разностная кривая</div>
                    <div class="rp-card-subtitle">Диапазон 2θ: {cur_limits[0]:.2f}° – {cur_limits[1]:.2f}° · {sess.diffraction_data.num_points} точек</div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_seg:
                scale_choice = (
                    st.segmented_control(
                        "Шкала интенсивности",
                        options=list(SCALE_LABELS.keys()),
                        default="linear",
                        required=True,
                        format_func=lambda k: SCALE_LABELS[k],
                        key="plot_intensity_scale",
                        label_visibility="collapsed",
                    )
                    or "linear"
                )
            with c_bkg:
                show_bkg_line = st.checkbox("Фон", value=True, key="plot_show_bkg")

            live_excl = sess.get_excluded_regions() if sess.gpx is not None else []
            if cur_res is not None:
                fig = build_diffraction_figure(
                    result=cur_res,
                    intensity_scale=scale_choice,
                    show_background=show_bkg_line,
                    theme=cur_theme,
                    excluded_regions=live_excl,
                )
            else:
                fig = build_raw_diffraction_figure(
                    data=sess.diffraction_data,
                    limits=cur_limits,
                    intensity_scale=scale_choice,
                    theme=cur_theme,
                    excluded_regions=live_excl,
                )

            st.plotly_chart(
                fig,
                width="stretch",
                theme=None,
                config={"displaylogo": False, "scrollZoom": True},
            )

    # Нижние 4 вкладки рабочего пространства (Pill Tabs со счетчиками)
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    n_issues = len(issues)
    n_phases = len(phase_names)
    n_hist = len(sess.get_history()) if sess.gpx is not None else 0

    tab_critic, tab_results, tab_atoms, tab_history = st.tabs(
        [
            f"Научный критик · {n_issues}" if n_issues > 0 else "Научный критик",
            f"Результаты и фазы · {n_phases}" if n_phases > 0 else "Результаты и фазы",
            "Атомы (Ритвельд)",
            f"История и Справочник · {n_hist}" if n_hist > 0 else "История и Справочник",
        ]
    )

    with tab_critic:
        can_undo = sess.gpx is not None and len(sess.get_history()) >= 2
        if render_diagnostics_panel(issues, can_rollback=can_undo, key_prefix="main_diag", theme=cur_theme):
            history = sess.get_history()
            if len(history) >= 2:
                apply_rollback(history[-2].step_id)
                st.rerun()

    with tab_results:
        render_results_and_phases_tab(sess, cur_res, issues=issues)

    with tab_atoms:
        if sess.gpx is None:
            st.info("Загрузите дифрактограмму и хотя бы одну фазу `.cif`.")
        elif sess.mode == "lebail":
            st.info("В режиме **Le Bail** атомная модель не используется. Переключите режим на **Полный Ритвельд** в сайдбаре.")
        else:
            all_phases = sess.get_phase_names()
            if not all_phases:
                st.info("Добавьте фазу `.cif` на Шаге 2.")
            else:
                sel_atom_phase = (
                    all_phases[0]
                    if len(all_phases) == 1
                    else st.selectbox("Выберите фазу для редактирования атомов", all_phases, key="sel_atom_phase")
                )
                if render_atoms_editor(sess, sel_atom_phase, state_version=v, theme=cur_theme):
                    bump_state_version()
                    st.rerun()

    with tab_history:
        target_step = render_history_and_glossary_tab(sess if sess.gpx is not None else None)
        if target_step is not None:
            apply_rollback(target_step)
            st.rerun()


if __name__ == "__main__":
    main()
