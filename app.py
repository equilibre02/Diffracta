"""Diffracta — интерактивное приложение для полнопрофильного уточнения PXRD (GSAS-II)."""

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

from core.version import APP_NAME, APP_TAGLINE, APP_VERSION

st.set_page_config(
    page_title=f"{APP_NAME} — {APP_TAGLINE}",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

from core.gsas_engine import EngineError, RefinementResult, RietveldSession
from core.phase_analysis import ExperimentalPeak, detect_experimental_peaks
from core.updater import UpdateCheckResult, check_for_updates, is_allowed_github_url, resolve_github_repo
from ui.components import (
    render_atoms_editor,
    render_diagnostics_panel,
    render_history_and_glossary_tab,
    render_kpi_row,
    render_phase_screening_and_texture_tab,
    render_results_and_phases_tab,
)
from ui.plots import SCALE_LABELS, build_diffraction_figure, build_raw_diffraction_figure
from ui.sidebar import apply_rollback, bump_state_version, init_state, render_sidebar
from ui.styles import THEME_LABELS, brand_logo_svg, inject_custom_css, severity_badge_html


def main() -> None:
    """Точка входа веб-приложения Diffracta."""
    try:
        init_state()
    except EngineError as exc:
        st.error(
            f"Не удалось инициализировать расчётный движок GSAS-II ({APP_NAME} v{APP_VERSION}). "
            "Проверьте целостность conda-среды `env/` (выполните `install.bat` или `update.bat --check-only`)."
        )
        with st.expander("Подробности ошибки инициализации"):
            st.code(str(exc), language="text")
        return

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

    update_info: Optional[UpdateCheckResult] = st.session_state.get("rp_update_info")
    has_update = (
        isinstance(update_info, UpdateCheckResult)
        and update_info.status == "update_available"
        and bool(update_info.latest_version)
    )

    if has_update:
        col_hdr, col_upd, col_theme = st.columns([0.79, 0.14, 0.07], vertical_alignment="center")
    else:
        col_hdr, col_theme = st.columns([0.93, 0.07], vertical_alignment="center")
        col_upd = None

    with col_hdr:
        st.markdown(
            f"""
            <div class="rp-header">
                <div>
                    <div class="rp-brand-title">{html.escape(APP_NAME)} <span class="rp-pill-neutral" style="font-size:0.72rem;vertical-align:middle;margin-left:4px;">v{html.escape(APP_VERSION)}</span> <span style="font-weight:400;color:var(--rp-muted);">· {html.escape(sample_label)}</span></div>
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

    if col_upd is not None and update_info is not None and update_info.latest_version:
        with col_upd:
            with st.container(key="rp_update_popover"):
                with st.popover(
                    f"● v{update_info.latest_version}",
                    help=f"Доступна новая версия {APP_NAME} v{update_info.latest_version}",
                    width="stretch",
                ):
                    pub_date = (
                        f" · {html.escape(update_info.published_at[:10])}"
                        if update_info.published_at
                        else ""
                    )
                    st.markdown(
                        f"**Доступна {html.escape(APP_NAME)} v{html.escape(update_info.latest_version)}**  \n"
                        f'<span style="font-size:0.82rem;color:var(--rp-muted);">'
                        f"Текущая: v{html.escape(update_info.current_version)}{pub_date}</span>",
                        unsafe_allow_html=True,
                    )
                    if update_info.release_notes:
                        notes_raw = update_info.release_notes.strip()
                        if len(notes_raw) > 900:
                            notes_raw = notes_raw[:900].rstrip() + "\n..."
                        notes_html = html.escape(notes_raw).replace("\n", "<br>")
                        st.markdown(
                            f'<div class="rp-release-notes">{notes_html}</div>',
                            unsafe_allow_html=True,
                        )
                    if update_info.release_url and is_allowed_github_url(update_info.release_url):
                        st.link_button(
                            "Открыть релиз на GitHub",
                            url=update_info.release_url,
                            width="stretch",
                        )
                    st.caption(
                        "Для быстрого обновления кода (без перекачивания `env/` и без потери `workspace/`): "
                        "закройте окно приложения и запустите `update.bat` в папке Diffracta."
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
                st.divider()
                st.caption(f"{APP_NAME} v{APP_VERSION}")
                if resolve_github_repo():
                    if st.button(
                        "Проверить обновления",
                        key="btn_check_updates_manual",
                        width="stretch",
                    ):
                        st.session_state["rp_update_info"] = check_for_updates()
                        st.rerun()
                    cur_upd = st.session_state.get("rp_update_info")
                    if isinstance(cur_upd, UpdateCheckResult):
                        if cur_upd.status == "up_to_date":
                            st.caption("Установлена актуальная версия")
                        elif cur_upd.status == "offline":
                            st.caption("Нет связи с GitHub")
                        elif cur_upd.status == "update_available" and cur_upd.latest_version:
                            st.caption(f"Доступна v{cur_upd.latest_version}")

    # Отображение реальных ошибок GSAS-II без заглушек
    last_err = st.session_state.get("rp_last_error")
    if last_err is not None:
        err_msg, err_log = last_err
        st.error(err_msg)
        if err_log:
            with st.expander("Подробный лог GSAS-II"):
                st.code(err_log, language="text")

    is_stale: bool = bool(st.session_state.get("rp_result_stale", False))
    if is_stale and cur_res is not None:
        st.warning(
            f"Параметры модели были изменены после шага #{cur_res.step_id}. "
            "Отображаемые график и метрики относятся к предыдущему расчёту (устарели); "
            "экспорт заблокирован до повторного запуска уточнения («▸ Запустить уточнение»)."
        )

    # Ряд 4 KPI-карточек (shadcn Dashboard)
    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
    phase_names = sess.get_phase_names(active_only=True) if (sess.gpx is not None and sess.hist is not None) else []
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
        if sess.diffraction_data is None or sess.gpx is None or sess.hist is None:
            st.markdown(
                f"""
                <div class="rp-onboard">
                    <div class="rp-onboard-hero">
                        <div class="rp-onboard-icon">{brand_logo_svg(30)}</div>
                        <div>
                            <div class="rp-onboard-title">Рабочее пространство {html.escape(APP_NAME)}</div>
                            <div class="rp-onboard-sub">{html.escape(APP_TAGLINE)} · v{html.escape(APP_VERSION)}</div>
                        </div>
                    </div>
                    <div class="rp-onboard-grid">
                        <div class="rp-onboard-step">
                            <div class="rp-onboard-num">01</div>
                            <div class="rp-onboard-step-title">Данные и излучение</div>
                            <div class="rp-onboard-step-desc">Загрузите дифрактограмму, выберите длину волны и приборный профиль .irf.</div>
                        </div>
                        <div class="rp-onboard-step">
                            <div class="rp-onboard-num">02</div>
                            <div class="rp-onboard-step-title">Фазы .cif и геометрия</div>
                            <div class="rp-onboard-step-desc">Подключите кристаллические модели, проверьте штрихи Брэгга и геометрию съёмки.</div>
                        </div>
                        <div class="rp-onboard-step">
                            <div class="rp-onboard-num">03</div>
                            <div class="rp-onboard-step-title">Профиль и структура</div>
                            <div class="rp-onboard-step-desc">Пошагово уточняйте фон, ячейку, ОКР, текстуру и атомные параметры с контролем Критика.</div>
                        </div>
                        <div class="rp-onboard-step">
                            <div class="rp-onboard-num">04</div>
                            <div class="rp-onboard-step-title">Отчёт и публикация</div>
                            <div class="rp-onboard-step-desc">Выгрузите графики 300/600 DPI, таблицы IUCr val(esd), отчёт HTML, CIF и ZIP-пакет.</div>
                        </div>
                    </div>
                    <div class="rp-onboard-formats">
                        <div class="rp-onboard-chips">
                            <span class="rp-format-chip">.txt</span>
                            <span class="rp-format-chip">.dat</span>
                            <span class="rp-format-chip">.xy / .xye</span>
                            <span class="rp-format-chip">.irf / .instprm</span>
                            <span class="rp-format-chip">.cif</span>
                            <span class="rp-format-chip">.gpx</span>
                        </div>
                        <div>Начните с <b>Шага 1</b> или откройте сохранённую сессию в боковой панели слева.</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            cur_limits = (float(sess.hist.Limits("lower")), float(sess.hist.Limits("upper")))
            live_excl = sess.get_excluded_regions() if sess.gpx is not None else []
            preview_refls = (
                sess.preview_phase_reflections(limits=cur_limits, active_only=True)
                if cur_res is None and sess.gpx is not None and phase_names
                else {}
            )
            active_refls_map = (
                {ph.name: ph.reflections for ph in cur_res.phases.values() if ph.active}
                if cur_res is not None
                else preview_refls
            )

            pk_sigma = float(st.session_state.get("pk_prom_sigma", 5.0))
            pk_tol = float(st.session_state.get("pk_match_tol", 0.25))
            rad_info = sess.get_radiation_info() if sess.gpx is not None else {}
            lam1_val = (
                rad_info.get("lambda1")
                or (sess.diffraction_data.radiation.lambda1 if sess.diffraction_data.radiation else None)
                or 1.54056
            )
            peaks_cache_key = (
                sess.session_name,
                v,
                int(cur_res.step_id) if cur_res is not None else -1,
                round(cur_limits[0], 3),
                round(cur_limits[1], 3),
                tuple((round(lo, 3), round(hi, 3)) for lo, hi in live_excl),
                tuple(sorted((k, len(rlist)) for k, rlist in active_refls_map.items())),
                round(pk_sigma, 2),
                round(pk_tol, 3),
            )
            pk_cache = st.session_state.get("rp_peaks_cache")
            if isinstance(pk_cache, dict) and pk_cache.get("key") == peaks_cache_key:
                exp_peaks: list[ExperimentalPeak] = pk_cache["peaks"]
            else:
                exp_peaks = detect_experimental_peaks(
                    two_theta=sess.diffraction_data.two_theta,
                    intensity=sess.diffraction_data.intensity,
                    lambda1=float(lam1_val),
                    lambda2=rad_info.get("lambda2"),
                    wavelength_ratio=rad_info.get("ratio"),
                    limits=cur_limits,
                    excluded_regions=live_excl,
                    prominence_sigma=pk_sigma,
                    phase_reflections=active_refls_map or None,
                    match_tol_deg=pk_tol,
                )
                st.session_state["rp_peaks_cache"] = {"key": peaks_cache_key, "peaks": exp_peaks}

            c_title, c_seg, c_bkg, c_unidx = st.columns([0.42, 0.30, 0.10, 0.18], vertical_alignment="center")
            stale_suffix = " · ⚠ устаревший расчёт" if (is_stale and cur_res is not None) else ""
            with c_title:
                st.markdown(
                    f"""
                    <div class="rp-card-title">Дифрактограмма и разностная кривая</div>
                    <div class="rp-card-subtitle">Диапазон 2θ: {cur_limits[0]:.2f}° – {cur_limits[1]:.2f}° · {sess.diffraction_data.num_points} точек{stale_suffix}</div>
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
                show_bkg_line = st.checkbox("Фон", value=True, key="plot_show_bkg", disabled=(cur_res is None))
            with c_unidx:
                show_unindexed = st.checkbox("Непокрытые пики", value=False, key="plot_show_unindexed")

            unindexed_to_plot = [p for p in exp_peaks if p.unindexed] if show_unindexed else None
            if cur_res is not None:
                fig = build_diffraction_figure(
                    result=cur_res,
                    intensity_scale=scale_choice,
                    show_background=show_bkg_line,
                    theme=cur_theme,
                    excluded_regions=live_excl,
                    unindexed_peaks=unindexed_to_plot,
                )
            else:
                fig = build_raw_diffraction_figure(
                    data=sess.diffraction_data,
                    limits=cur_limits,
                    intensity_scale=scale_choice,
                    theme=cur_theme,
                    excluded_regions=live_excl,
                    phase_reflections=preview_refls or None,
                    unindexed_peaks=unindexed_to_plot,
                )

            st.plotly_chart(
                fig,
                width="stretch",
                theme=None,
                config={"displaylogo": False, "scrollZoom": True},
            )

    # Нижние вкладки рабочего пространства (Pill Tabs со счетчиками)
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    n_issues = len(issues)
    n_phases = len(phase_names)
    n_hist = len(sess.get_history()) if sess.gpx is not None else 0
    if sess.diffraction_data is None or sess.gpx is None or sess.hist is None:
        exp_peaks = []
    n_unidx = sum(1 for p in exp_peaks if p.unindexed)

    tab_critic, tab_results, tab_screening, tab_atoms, tab_history = st.tabs(
        [
            f"Научный критик · {n_issues}" if n_issues > 0 else "Научный критик",
            f"Результаты и фазы · {n_phases}" if n_phases > 0 else "Результаты и фазы",
            f"Фазовый скрининг и текстура · {n_unidx}" if n_unidx > 0 else "Фазовый скрининг и текстура",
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

    with tab_screening:
        if render_phase_screening_and_texture_tab(sess, cur_res, peaks=exp_peaks, state_version=v):
            bump_state_version()
            st.rerun()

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
