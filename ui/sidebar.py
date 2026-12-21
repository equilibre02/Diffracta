"""Левая панель управления (Guided Wizard) для Diffracta."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import streamlit as st

from core.diagnostics import analyze_refinement
from core.dron_parser import (
    DEFAULT_INSTRUMENTS_DIR,
    DEFAULT_WORKSPACE_DIR,
    RADIATION_PRESET_LABELS,
    RADIATION_PRESETS,
    RadiationMetadata,
)
from core.exporter import build_export_bundle_artifacts
from core.gsas_engine import (
    GEOMETRY_OPTIONS,
    RefinementError,
    RefinementResult,
    RietveldSession,
    list_saved_sessions,
)
from core.updater import get_cached_update_result, start_background_update_check
from core.version import APP_NAME, APP_VERSION
from ui.components import render_label_with_help, render_param_help
from ui.styles import brand_logo_svg

NO_IRF_OPTION: str = "Без файла .irf (базовый профиль)"

WIZARD_STEPS: tuple[str, ...] = (
    "1. Данные и фон",
    "2. Фазы и ячейка",
    "3. Профиль пиков",
    "4. Структура и текстура",
    "5. Экспорт для статьи",
)


def _clamp(value: float, lo: float, hi: float, fallback: Optional[float] = None) -> float:
    """Безопасно ограничивает вещественное число диапазоном [lo, hi] для виджетов Streamlit."""
    val = float(value)
    if not math.isfinite(val):
        val = float(fallback if fallback is not None else lo)
    if val < lo:
        return float(lo)
    if val > hi:
        return float(hi)
    return val


def _clamp_int(value: int, lo: int, hi: int) -> int:
    """Безопасно ограничивает целое число диапазоном [lo, hi]."""
    return max(int(lo), min(int(hi), int(value)))


def init_state() -> None:
    """Инициализирует ключи состояния Streamlit для сессии Diffracta."""
    if "rp_theme" not in st.session_state:
        st.session_state["rp_theme"] = "dark"
    if "rp_session_name" not in st.session_state:
        st.session_state["rp_session_name"] = "ui_session"
    if "rp_session" not in st.session_state:
        st.session_state["rp_session"] = RietveldSession(
            session_name=st.session_state["rp_session_name"],
            workspace_root=DEFAULT_WORKSPACE_DIR,
        )
    if "rp_result" not in st.session_state:
        st.session_state["rp_result"] = None
    if "rp_prev_result" not in st.session_state:
        st.session_state["rp_prev_result"] = None
    if "rp_issues" not in st.session_state:
        st.session_state["rp_issues"] = []
    if "rp_last_error" not in st.session_state:
        st.session_state["rp_last_error"] = None
    if "rp_state_version" not in st.session_state:
        st.session_state["rp_state_version"] = 0
    if "rp_export_cache" not in st.session_state:
        st.session_state["rp_export_cache"] = None
    if "rp_quick_report_cache" not in st.session_state:
        st.session_state["rp_quick_report_cache"] = None
    if "rp_peaks_cache" not in st.session_state:
        st.session_state["rp_peaks_cache"] = None
    if "rp_result_stale" not in st.session_state:
        st.session_state["rp_result_stale"] = False
    if "rp_phase_warnings" not in st.session_state:
        st.session_state["rp_phase_warnings"] = []
    if "pk_prom_sigma" not in st.session_state:
        st.session_state["pk_prom_sigma"] = 5.0
    if "pk_match_tol" not in st.session_state:
        st.session_state["pk_match_tol"] = 0.25
    if "rp_atom_equiv_notice" not in st.session_state:
        st.session_state["rp_atom_equiv_notice"] = None
    if "rp_update_info" not in st.session_state:
        st.session_state["rp_update_info"] = start_background_update_check()
    elif st.session_state["rp_update_info"] is None:
        cached_upd = get_cached_update_result()
        if cached_upd is not None:
            st.session_state["rp_update_info"] = cached_upd


def mark_model_mutated(bump_version: bool = False) -> None:
    """Помечает текущий результат устаревшим после изменения модели и очищает кэш экспорта."""
    st.session_state["rp_export_cache"] = None
    st.session_state["rp_quick_report_cache"] = None
    st.session_state["rp_peaks_cache"] = None
    if st.session_state.get("rp_result") is not None:
        st.session_state["rp_result_stale"] = True
    if bump_version:
        st.session_state["rp_state_version"] += 1


def bump_state_version(mark_stale: bool = True) -> None:
    st.session_state["rp_state_version"] += 1
    st.session_state["rp_export_cache"] = None
    st.session_state["rp_quick_report_cache"] = None
    st.session_state["rp_peaks_cache"] = None
    if mark_stale and st.session_state.get("rp_result") is not None:
        st.session_state["rp_result_stale"] = True


def _save_uploaded_file(uploaded_file: Any, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name
    dst = target_dir / safe_name
    dst.write_bytes(uploaded_file.getbuffer())
    return dst


def create_new_session(name: str) -> None:
    sess = RietveldSession(session_name=name, workspace_root=DEFAULT_WORKSPACE_DIR)
    st.session_state["rp_session_name"] = sess.session_name
    st.session_state["rp_session"] = sess
    st.session_state["rp_result"] = None
    st.session_state["rp_prev_result"] = None
    st.session_state["rp_issues"] = []
    st.session_state["rp_last_error"] = None
    st.session_state["rp_result_stale"] = False
    st.session_state["rp_phase_warnings"] = []
    bump_state_version(mark_stale=False)


def open_existing_session(session_name: str) -> None:
    """Открывает существующую сессию из workspace/<session_name>/project.gpx."""
    try:
        sess = RietveldSession(session_name=session_name, workspace_root=DEFAULT_WORKSPACE_DIR)
        res = sess.load_existing_session(session_name)
        issues = analyze_refinement(current=res, previous=None) if res is not None else []
        st.session_state["rp_session_name"] = sess.session_name
        st.session_state["rp_session"] = sess
        st.session_state["rp_result"] = res
        st.session_state["rp_prev_result"] = None
        st.session_state["rp_issues"] = issues
        st.session_state["rp_last_error"] = None
        st.session_state["rp_result_stale"] = False
        st.session_state["rp_phase_warnings"] = []
        bump_state_version(mark_stale=False)
    except Exception as exc:
        st.session_state["rp_last_error"] = (f"Не удалось открыть сессию «{session_name}»: {exc}", "")


def import_external_gpx(uploaded_gpx: Any, target_session_name: Optional[str] = None) -> None:
    """Импортирует внешний .gpx файл в рабочую сессию."""
    try:
        stem = Path(uploaded_gpx.name).stem
        sess_name = target_session_name or stem or st.session_state["rp_session_name"]
        sess = RietveldSession(session_name=sess_name, workspace_root=DEFAULT_WORKSPACE_DIR)
        saved_gpx = _save_uploaded_file(uploaded_gpx, sess.session_dir / "_uploads")
        res = sess.load_gpx(saved_gpx, copy_into_session=True)
        issues = analyze_refinement(current=res, previous=None) if res is not None else []
        st.session_state["rp_session_name"] = sess.session_name
        st.session_state["rp_session"] = sess
        st.session_state["rp_result"] = res
        st.session_state["rp_prev_result"] = None
        st.session_state["rp_issues"] = issues
        st.session_state["rp_last_error"] = None
        st.session_state["rp_result_stale"] = False
        st.session_state["rp_phase_warnings"] = []
        bump_state_version(mark_stale=False)
    except Exception as exc:
        st.session_state["rp_last_error"] = (f"Ошибка импорта .gpx: {exc}", "")


def run_refinement_step(description: str, max_cycles: int, damping: float = 0.0) -> None:
    sess: RietveldSession = st.session_state["rp_session"]
    prev_res: Optional[RefinementResult] = st.session_state.get("rp_result")
    try:
        res = sess.run_refinement(
            description=description,
            max_cycles=max_cycles,
            damping=damping,
        )
        issues = analyze_refinement(current=res, previous=prev_res)
        st.session_state["rp_prev_result"] = prev_res
        st.session_state["rp_result"] = res
        st.session_state["rp_issues"] = issues
        st.session_state["rp_last_error"] = None
        st.session_state["rp_result_stale"] = False
        bump_state_version(mark_stale=False)
    except RefinementError as exc:
        st.session_state["rp_last_error"] = (str(exc), exc.gsas_log)
    except Exception as exc:
        st.session_state["rp_last_error"] = (str(exc), "")


def apply_rollback(step_id: int) -> None:
    sess: RietveldSession = st.session_state["rp_session"]
    try:
        restored = sess.rollback(step_id)
        if step_id == 0 and not sess.has_calculated_results():
            st.session_state["rp_result"] = None
            st.session_state["rp_prev_result"] = None
            st.session_state["rp_issues"] = []
        else:
            st.session_state["rp_result"] = restored
            st.session_state["rp_prev_result"] = None
            st.session_state["rp_issues"] = analyze_refinement(current=restored, previous=None)
        st.session_state["rp_last_error"] = None
        st.session_state["rp_result_stale"] = False
        bump_state_version(mark_stale=False)
    except Exception as exc:
        st.session_state["rp_last_error"] = (f"Не удалось выполнить откат: {exc}", "")


def _build_step_description(sess: RietveldSession, current_wizard_step: str) -> str:
    mode_lbl = "Le Bail" if sess.mode == "lebail" else "Ритвельд"
    short_step = current_wizard_step.split(". ", 1)[-1]
    return f"{mode_lbl}: {short_step}"


def _get_live_snapshot(sess: RietveldSession) -> Optional[RefinementResult]:
    """Всегда считывает актуальные флаги и значения из живого .gpx без устаревшего кэша."""
    if sess.gpx is None:
        return None
    cur_res: Optional[RefinementResult] = st.session_state.get("rp_result")
    step_id = cur_res.step_id if cur_res is not None else 0
    desc = cur_res.description if cur_res is not None else "Текущие параметры проекта"
    return sess.get_results(step_id=step_id, description=desc)


def render_sidebar(sess: RietveldSession) -> None:
    """Рендерит левую панель управления Diffracta."""
    v = st.session_state["rp_state_version"]

    with st.sidebar:
        st.markdown(
            f"""
            <div class="rp-sidebar-brand">
                {brand_logo_svg(18)}
                <div>
                    <div class="rp-sidebar-brand-title">{APP_NAME}</div>
                    <div class="rp-sidebar-brand-sub">v{APP_VERSION} · PXRD (GSAS-II)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="rp-sidebar-section">Проект</div>', unsafe_allow_html=True)
        with st.expander("Сессия и режим", expanded=(sess.gpx is None)):
            new_sess_name = st.text_input(
                "Имя сессии (папка в workspace/)",
                value=st.session_state["rp_session_name"],
                key=f"input_session_name_v{v}",
            )
            if st.button("Создать / очистить сессию", key="btn_new_session", width="stretch"):
                create_new_session(new_sess_name)
                st.rerun()

            saved_sessions = list_saved_sessions(DEFAULT_WORKSPACE_DIR)
            if saved_sessions:
                default_idx = (
                    saved_sessions.index(sess.session_name)
                    if sess.session_name in saved_sessions
                    else 0
                )
                chosen_existing = st.selectbox(
                    "Сохранённые сессии в workspace/",
                    options=saved_sessions,
                    index=default_idx,
                    key=f"sel_existing_session_v{v}",
                )
                if st.button(
                    "Открыть сохранённую сессию",
                    key="btn_open_existing_session",
                    width="stretch",
                ):
                    open_existing_session(chosen_existing)
                    st.rerun()

            up_gpx = st.file_uploader(
                "Или загрузить внешний .gpx",
                type=["gpx"],
                key=f"up_ext_gpx_v{v}",
            )
            if up_gpx is not None and st.button(
                "Импортировать .gpx",
                key="btn_import_gpx",
                width="stretch",
            ):
                import_external_gpx(up_gpx)
                st.rerun()

        if sess.gpx is not None:
            col_mode, col_mode_h = st.columns([0.82, 0.18], vertical_alignment="center")
            with col_mode:
                mode_options = ["Полный Ритвельд", "Le Bail (без структуры)"]
                cur_idx = 1 if sess.mode == "lebail" else 0
                chosen_mode = st.radio(
                    "Режим уточнения",
                    mode_options,
                    index=cur_idx,
                    key=f"radio_mode_v{v}",
                )
                target_mode = "lebail" if "Le Bail" in chosen_mode else "rietveld"
                if target_mode != sess.mode:
                    sess.set_mode(target_mode)
                    sess.save_state()
                    bump_state_version()
                    st.rerun()
            with col_mode_h:
                render_param_help("lebail_vs_rietveld")

        st.markdown('<div class="rp-sidebar-section">Мастер уточнения</div>', unsafe_allow_html=True)
        wizard_step = st.radio(
            "Шаги мастера",
            list(WIZARD_STEPS),
            key="wizard_step",
            label_visibility="collapsed",
        )
        st.markdown('<div class="rp-sidebar-section">Параметры шага</div>', unsafe_allow_html=True)

        # ------------------------------------------------------------------
        # ШАГ 1: Данные, прибор и фон
        # ------------------------------------------------------------------
        if wizard_step == WIZARD_STEPS[0]:
            up_data = st.file_uploader(
                "Дифрактограмма (.txt, .dat, .xy, .xye)",
                type=["txt", "dat", "xy", "xye"],
                key=f"up_data_v{v}",
            )

            rad_choice = st.selectbox(
                "Излучение (трубка / λ)",
                options=list(RADIATION_PRESET_LABELS.keys()),
                format_func=lambda k: RADIATION_PRESET_LABELS[k],
                key="sel_radiation_preset",
            )
            rad_override: Optional[RadiationMetadata] = RADIATION_PRESETS.get(rad_choice)
            if rad_choice == "manual":
                c_r1, c_r2, c_r3 = st.columns(3, gap="small")
                man_l1 = float(
                    c_r1.number_input(
                        "λ₁ (Å)",
                        min_value=0.1,
                        max_value=5.0,
                        value=1.54060,
                        step=0.0001,
                        format="%.5f",
                        key="num_rad_lam1",
                    )
                )
                man_l2 = float(
                    c_r2.number_input(
                        "λ₂ (0=моно)",
                        min_value=0.0,
                        max_value=5.0,
                        value=1.54440,
                        step=0.0001,
                        format="%.5f",
                        key="num_rad_lam2",
                    )
                )
                man_ratio = float(
                    c_r3.number_input(
                        "R",
                        min_value=0.0,
                        max_value=2.0,
                        value=0.5,
                        step=0.05,
                        format="%.3f",
                        key="num_rad_ratio",
                        disabled=(man_l2 <= 0.0),
                    )
                )
                is_man_mono = man_l2 <= 0.0 or abs(man_l2 - man_l1) < 1e-6
                rad_override = RadiationMetadata(
                    lambda1=man_l1,
                    lambda2=None if is_man_mono else man_l2,
                    ratio=None if is_man_mono else man_ratio,
                    monochromatic=is_man_mono,
                )

            irf_presets = (
                sorted(DEFAULT_INSTRUMENTS_DIR.glob("*.irf"))
                if DEFAULT_INSTRUMENTS_DIR.exists()
                else []
            )
            preset_names = [p.name for p in irf_presets] + [NO_IRF_OPTION]
            chosen_preset = st.selectbox(
                "Приборный профиль (.irf)",
                preset_names,
                key="sel_irf_preset",
            )
            up_inst = st.file_uploader(
                "Или загрузите свой .irf / .instprm",
                type=["irf", "instprm"],
                key=f"up_inst_v{v}",
            )

            if up_data is not None and st.button(
                "Загрузить выбранные файлы в проект",
                key="btn_load_uploaded",
                width="stretch",
            ):
                uploads_dir = sess.session_dir / "_uploads"
                saved_data = _save_uploaded_file(up_data, uploads_dir)
                irf_path: Optional[Path] = None
                instprm_path: Optional[Path] = None
                use_default_irf = True
                if up_inst is not None:
                    saved_inst = _save_uploaded_file(up_inst, uploads_dir)
                    if saved_inst.suffix.lower() == ".instprm":
                        instprm_path = saved_inst
                    else:
                        irf_path = saved_inst
                elif chosen_preset == NO_IRF_OPTION:
                    irf_path = None
                    use_default_irf = False
                else:
                    match_irf = next((p for p in irf_presets if p.name == chosen_preset), None)
                    irf_path = match_irf

                try:
                    sess.load_data(
                        data_path=saved_data,
                        irf_path=irf_path,
                        instprm_path=instprm_path,
                        max_cycles=5,
                        radiation_override=rad_override,
                        use_default_irf=use_default_irf,
                    )
                    st.session_state["rp_result"] = None
                    st.session_state["rp_prev_result"] = None
                    st.session_state["rp_issues"] = []
                    st.session_state["rp_last_error"] = None
                    st.session_state["rp_result_stale"] = False
                    st.session_state["rp_phase_warnings"] = []
                    bump_state_version(mark_stale=False)
                    st.rerun()
                except Exception as exc:
                    st.session_state["rp_last_error"] = (f"Ошибка загрузки файла: {exc}", "")

            if sess.gpx is not None and sess.hist is not None and sess.diffraction_data is not None:
                rad = sess.get_radiation_info()
                l1 = f"{rad['lambda1']:.5f}" if rad.get("lambda1") else "—"
                if rad.get("lambda2") is None and rad.get("lambda1"):
                    rad_caption = f"Излучение: λ = `{l1}` Å (монохроматическое)"
                else:
                    l2 = f"{rad['lambda2']:.5f}" if rad.get("lambda2") else "—"
                    rr = f"{rad['ratio']:.3f}" if rad.get("ratio") else "—"
                    rad_caption = f"Излучение: λ₁ = `{l1}` Å · λ₂ = `{l2}` Å · R = `{rr}`"
                st.caption(
                    f"Формат: `{sess.diffraction_data.source_format}` · Точек: `{sess.diffraction_data.num_points}`  \n"
                    f"{rad_caption}"
                )
                if getattr(sess, "multi_histogram_warning", None):
                    st.warning(sess.multi_histogram_warning)
                for irf_warn in getattr(sess, "irf_warnings", []) or []:
                    st.warning(irf_warn)
                dd = sess.diffraction_data
                if (
                    dd.is_fractional_counts
                    and dd.source_format not in ("xye", "dat_xye", "dat_gsas_bank")
                    and dd.noise_variance_ratio is not None
                    and (dd.noise_variance_ratio < 0.7 or dd.noise_variance_ratio > 1.4)
                ):
                    st.warning(
                        f"Обнаружены дробные интенсивности без столбца ESD (оценка σ²/I ≈ {dd.noise_variance_ratio:.2f} ≠ 1). "
                        "Вероятно, данные в cps или нормированы — абсолютные GOF/χ² могут быть смещены; "
                        "при наличии экспортируйте сырые импульсы или файл .xye."
                    )

                render_label_with_help("Диапазон 2θ (Limits)", "limits")
                b_lo_raw, b_hi_raw = sess.get_limits_bounds()
                b_lo = float(round(b_lo_raw, 4))
                b_hi = float(round(max(b_hi_raw, b_lo_raw + 0.1), 4))
                cur_lo = _clamp(float(sess.hist.Limits("lower")), b_lo, b_hi)
                cur_hi = _clamp(float(sess.hist.Limits("upper")), cur_lo, b_hi)
                lim_lo, lim_hi = st.slider(
                    "Границы 2θ (°)",
                    min_value=b_lo,
                    max_value=b_hi,
                    value=(float(round(cur_lo, 4)), float(round(cur_hi, 4))),
                    step=0.1,
                    key=f"slider_limits_v{v}",
                    label_visibility="collapsed",
                )
                if abs(lim_lo - cur_lo) > 1e-4 or abs(lim_hi - cur_hi) > 1e-4:
                    sess.set_limits(lim_lo, lim_hi)
                    sess.save_state()
                    mark_model_mutated()

                render_label_with_help("Фон Чебышева", "background_chebyshev")
                bkg_cfg = sess.get_background_settings()
                cur_bkg_n = _clamp_int(int(bkg_cfg["n_coeffs"]), 3, 24)
                n_coeffs = st.slider(
                    "Число членов полинома",
                    min_value=3,
                    max_value=24,
                    value=cur_bkg_n,
                    key=f"slider_bkg_n_v{v}",
                )
                ref_bkg = st.checkbox(
                    "Уточнять полиномиальный фон",
                    value=bool(bkg_cfg["refine"]),
                    key=f"chk_bkg_ref_v{v}",
                )
                if n_coeffs != cur_bkg_n or ref_bkg != bool(bkg_cfg["refine"]):
                    sess.set_background(n_coeffs=n_coeffs, refine=ref_bkg)
                    sess.save_state()
                    mark_model_mutated()

                render_label_with_help("Фоновые пики (аморфное гало)", "background_peaks")
                with st.expander("Настройка фоновых пиков", expanded=False):
                    bp_default = _clamp(20.0, b_lo, b_hi, fallback=b_lo)
                    bp_pos = st.number_input(
                        "Позиция 2θ (°)",
                        min_value=b_lo,
                        max_value=b_hi,
                        value=round(bp_default, 2),
                        step=0.5,
                        key=f"bp_pos_v{v}",
                    )
                    c_bp1, c_bp2 = st.columns(2)
                    with c_bp1:
                        bp_int = st.number_input(
                            "Инт.",
                            min_value=1.0,
                            max_value=5_000_000.0,
                            value=5000.0,
                            step=500.0,
                            key=f"bp_int_v{v}",
                        )
                    with c_bp2:
                        bp_sig = st.number_input(
                            "Sigma",
                            min_value=10.0,
                            max_value=500_000.0,
                            value=5000.0,
                            step=500.0,
                            key=f"bp_sig_v{v}",
                        )
                    if st.button("+ Добавить фоновый пик", key="btn_add_bp", width="stretch"):
                        try:
                            sess.add_background_peak(pos=bp_pos, intensity=bp_int, sigma=bp_sig, refine_int=True)
                            sess.save_state()
                            st.session_state["rp_last_error"] = None
                            bump_state_version()
                            st.rerun()
                        except Exception as exc:
                            st.session_state["rp_last_error"] = (f"Не удалось добавить фоновый пик: {exc}", "")

                    for bpk in sess.get_background_peaks():
                        st.caption(f"Пик #{bpk.index + 1}: 2θ = `{bpk.pos:.2f}°`")
                        c1, c2, c3, c4 = st.columns([0.26, 0.26, 0.26, 0.22])
                        r_p = c1.checkbox("Поз", value=bpk.refine_pos, key=f"bp_rp_{bpk.index}_v{v}")
                        r_i = c2.checkbox("Инт", value=bpk.refine_int, key=f"bp_ri_{bpk.index}_v{v}")
                        r_s = c3.checkbox("Шир", value=bpk.refine_sig, key=f"bp_rs_{bpk.index}_v{v}")
                        if (r_p, r_i, r_s) != (bpk.refine_pos, bpk.refine_int, bpk.refine_sig):
                            sess.set_background_peak_flags(bpk.index, refine_pos=r_p, refine_int=r_i, refine_sig=r_s)
                            sess.save_state()
                            mark_model_mutated()
                        if c4.button("×", key=f"bp_del_{bpk.index}_v{v}", help="Удалить фоновый пик"):
                            try:
                                sess.remove_background_peak(bpk.index)
                                sess.save_state()
                                st.session_state["rp_last_error"] = None
                                bump_state_version()
                                st.rerun()
                            except Exception as exc:
                                st.session_state["rp_last_error"] = (f"Не удалось удалить фоновый пик: {exc}", "")

                # Расширенные параметры Шага 1: Исключенные области 2theta
                with st.expander("Расширенные параметры: исключенные области 2θ", expanded=False):
                    render_label_with_help("Исключенные области (Excluded Regions)", "excluded_regions")
                    ex_def_lo = _clamp(b_lo + 2.0, b_lo, max(b_lo, b_hi - 0.5))
                    ex_def_hi = _clamp(ex_def_lo + 2.0, ex_def_lo, b_hi)
                    ce1, ce2 = st.columns(2)
                    with ce1:
                        ex_lo = st.number_input(
                            "От 2θ (°)",
                            min_value=b_lo,
                            max_value=b_hi,
                            value=round(ex_def_lo, 2),
                            step=0.5,
                            key=f"excl_lo_v{v}",
                        )
                    with ce2:
                        ex_hi = st.number_input(
                            "До 2θ (°)",
                            min_value=b_lo,
                            max_value=b_hi,
                            value=round(ex_def_hi, 2),
                            step=0.5,
                            key=f"excl_hi_v{v}",
                        )
                    if st.button("+ Исключить интервал 2θ", key="btn_add_excl", width="stretch"):
                        if ex_hi <= ex_lo:
                            st.warning("Правая граница интервала должна быть больше левой.")
                        else:
                            try:
                                sess.add_excluded_region(ex_lo, ex_hi)
                                sess.save_state()
                                st.session_state["rp_last_error"] = None
                                bump_state_version()
                                st.rerun()
                            except Exception as exc:
                                st.session_state["rp_last_error"] = (f"Не удалось добавить исключённую область: {exc}", "")

                    excl_list = sess.get_excluded_regions()
                    if excl_list:
                        for idx, (r_lo, r_hi) in enumerate(excl_list):
                            c_txt, c_del = st.columns([0.78, 0.22], vertical_alignment="center")
                            c_txt.caption(f"#{idx + 1}: `{r_lo:.2f}° – {r_hi:.2f}°`")
                            if c_del.button("×", key=f"excl_del_{idx}_v{v}", help="Удалить область"):
                                try:
                                    sess.remove_excluded_region(idx)
                                    sess.save_state()
                                    st.session_state["rp_last_error"] = None
                                    bump_state_version()
                                    st.rerun()
                                except Exception as exc:
                                    st.session_state["rp_last_error"] = (f"Не удалось удалить исключённую область: {exc}", "")
                    else:
                        st.caption("Исключенные интервалы не заданы.")

        # ------------------------------------------------------------------
        # ШАГ 2: Фазы, масштаб и положения пиков
        # ------------------------------------------------------------------
        elif wizard_step == WIZARD_STEPS[1]:
            if sess.gpx is None:
                st.info("Сначала загрузите дифрактограмму на Шаге 1.")
            else:
                up_cifs = st.file_uploader(
                    "Загрузить фазы (.cif)",
                    type=["cif"],
                    accept_multiple_files=True,
                    key=f"up_cifs_v{v}",
                )
                if up_cifs and st.button("+ Добавить загруженные .cif", key="btn_add_cifs", width="stretch"):
                    uploads_dir = sess.session_dir / "_uploads"
                    collected_warnings: list[str] = []
                    try:
                        for cif_f in up_cifs:
                            saved_cif = _save_uploaded_file(cif_f, uploads_dir)
                            added_name = sess.add_phase(saved_cif)
                            collected_warnings.extend(sess.get_phase_warnings(added_name))
                        st.session_state["rp_phase_warnings"] = collected_warnings
                        st.session_state["rp_last_error"] = None
                        bump_state_version()
                        st.rerun()
                    except Exception as exc:
                        st.session_state["rp_last_error"] = (f"Ошибка загрузки фазы .cif: {exc}", "")

                phase_names = sess.get_phase_names()
                active_names = sess.get_phase_names(active_only=True)
                snap = _get_live_snapshot(sess)

                for pname in phase_names:
                    for warn_msg in sess.get_phase_warnings(pname):
                        st.warning(warn_msg)

                if not phase_names:
                    st.warning("Добавьте хотя бы одну фазу .cif.")
                else:
                    st.markdown("**Подключенные фазы:**")
                    for pname in phase_names:
                        is_act = pname in active_names
                        c_act, c_del = st.columns([0.78, 0.22], vertical_alignment="center")
                        new_act = c_act.checkbox(f"{pname}", value=is_act, key=f"ph_act_{pname}_v{v}")
                        if new_act != is_act:
                            try:
                                sess.set_phase_active(pname, new_act)
                                st.session_state["rp_last_error"] = None
                                bump_state_version()
                                st.rerun()
                            except Exception as exc:
                                st.session_state["rp_last_error"] = (f"Ошибка переключения фазы «{pname}»: {exc}", "")
                        if c_del.button("×", key=f"ph_del_{pname}_v{v}", help=f"Удалить фазу {pname}"):
                            try:
                                sess.remove_phase(pname)
                                st.session_state["rp_last_error"] = None
                                bump_state_version()
                                st.rerun()
                            except Exception as exc:
                                st.session_state["rp_last_error"] = (f"Ошибка удаления фазы «{pname}»: {exc}", "")

                    scale_key = "phase_fraction" if len(active_names) >= 2 else "histogram_scale"
                    render_label_with_help("Масштаб / Фазовые доли (Scale)", scale_key)
                    if sess.mode == "lebail":
                        st.caption("В режиме Le Bail масштабы автоматически зафиксированы.")
                    elif len(active_names) <= 1:
                        st.caption("1 фаза: уточняется глобальный `Histogram Scale`.")
                    else:
                        st.caption("≥ 2 фаз: `Histogram Scale` зафиксирован, уточняются `HAP Scale` (QPA).")

                    scale_flags = sess.get_scale_flags()
                    cur_scale_ref = (
                        scale_flags["histogram_scale_refine"]
                        if len(active_names) <= 1
                        else any(scale_flags["hap_scale_refine"].values())
                    )
                    if sess.mode != "lebail":
                        new_scale_ref = st.checkbox(
                            "Уточнять масштаб (Scale)",
                            value=bool(cur_scale_ref),
                            key=f"chk_scale_v{v}",
                        )
                        if new_scale_ref != cur_scale_ref:
                            sess.set_scale_refinement(new_scale_ref)
                            sess.save_state()
                            mark_model_mutated()

                    render_label_with_help("Параметры элементарной ячейки (Cell)", "cell")
                    for pname in active_names:
                        ph_snap = snap.phases.get(pname) if snap else None
                        cur_cell_ref = bool(ph_snap.cell.is_refined) if ph_snap else False
                        new_cell_ref = st.checkbox(
                            f"Уточнять ячейку: {pname}",
                            value=cur_cell_ref,
                            key=f"chk_cell_{pname}_v{v}",
                        )
                        if new_cell_ref != cur_cell_ref:
                            sess.set_cell_refinement(new_cell_ref, phase_name=pname)
                            sess.save_state()
                            mark_model_mutated()

                    st.markdown("**Геометрия дифрактометра**")
                    cur_geom = sess.get_sample_geometry()
                    geom_keys = list(GEOMETRY_OPTIONS.keys())
                    chosen_geom = st.selectbox(
                        "Геометрия съёмки",
                        options=geom_keys,
                        format_func=lambda k: GEOMETRY_OPTIONS[k],
                        index=geom_keys.index(cur_geom) if cur_geom in geom_keys else 0,
                        key=f"sel_geometry_v{v}",
                    )
                    if chosen_geom != cur_geom:
                        sess.set_sample_geometry(chosen_geom)
                        bump_state_version()
                        st.rerun()

                    cur_zero_ref = bool(snap.zero.refined) if snap else False
                    cur_disp_ref = bool(snap.sample_displacement.refined) if snap else False
                    cur_tr_ref = bool(snap.transparency.refined) if (snap and snap.transparency) else False

                    if snap is not None:
                        nonzero_fixed: list[str] = []
                        if not cur_disp_ref and abs(float(snap.sample_displacement.value)) > 1e-6:
                            nonzero_fixed.append(
                                f"{snap.sample_displacement_key} = {snap.sample_displacement.value:+.4g}"
                            )
                        if not cur_tr_ref and snap.transparency and abs(float(snap.transparency.value)) > 1e-6:
                            nonzero_fixed.append(f"Transparency = {snap.transparency.value:+.4g}")
                        if nonzero_fixed:
                            st.warning(
                                "Зафиксированные ненулевые поправки образца продолжают смещать пики: "
                                + ", ".join(nonzero_fixed)
                                + ". При смене геометрии они обнуляются автоматически."
                            )

                    if chosen_geom == "parallel_beam":
                        render_label_with_help("Нулевой сдвиг (Zero-shift)", "zero_shift")
                        new_zero_ref = st.checkbox(
                            "Уточнять Zero-shift (рекомендуется для параллельного пучка)",
                            value=cur_zero_ref,
                            key=f"chk_zero_v{v}",
                        )
                        if new_zero_ref != cur_zero_ref:
                            sess.set_zero_shift(new_zero_ref)
                            sess.save_state()
                            mark_model_mutated()

                        with st.expander("Доп. поправки (для фокусирующей геометрии)", expanded=False):
                            st.caption("Для параллельного пучка смещение образца и прозрачность обычно выключены.")
                            render_label_with_help("Смещение образца (Sample displacement)", "sample_displacement")
                            new_disp_ref = st.checkbox(
                                "Уточнять Sample displacement (Shift)",
                                value=cur_disp_ref,
                                key=f"chk_disp_v{v}",
                            )
                            if new_disp_ref != cur_disp_ref:
                                sess.set_sample_displacement(new_disp_ref)
                                sess.save_state()
                                mark_model_mutated()

                            render_label_with_help("Прозрачность образца (Transparency)", "transparency")
                            new_tr_ref = st.checkbox(
                                "Уточнять Transparency (см, 1/μ_eff)",
                                value=cur_tr_ref,
                                key=f"chk_transp_v{v}",
                            )
                            if new_tr_ref != cur_tr_ref:
                                sess.set_transparency(new_tr_ref)
                                sess.save_state()
                                mark_model_mutated()

                    elif chosen_geom == "bragg_brentano":
                        render_label_with_help("Смещение образца (Sample displacement)", "sample_displacement")
                        new_disp_ref = st.checkbox(
                            "Уточнять Sample displacement / Shift (рекомендуется для Брэгга–Брентано)",
                            value=cur_disp_ref,
                            key=f"chk_disp_v{v}",
                        )
                        if new_disp_ref != cur_disp_ref:
                            sess.set_sample_displacement(new_disp_ref)
                            sess.save_state()
                            mark_model_mutated()

                        render_label_with_help("Прозрачность образца (Transparency)", "transparency")
                        new_tr_ref = st.checkbox(
                            "Уточнять Transparency (см, 1/μ_eff; для слабопоглощающих образцов)",
                            value=cur_tr_ref,
                            key=f"chk_transp_v{v}",
                        )
                        if new_tr_ref != cur_tr_ref:
                            sess.set_transparency(new_tr_ref)
                            sess.save_state()
                            mark_model_mutated()

                        render_label_with_help("Нулевой сдвиг (Zero-shift)", "zero_shift")
                        new_zero_ref = st.checkbox(
                            "Уточнять Zero-shift (осторожно: коррелирует с Shift)",
                            value=cur_zero_ref,
                            key=f"chk_zero_v{v}",
                        )
                        if new_zero_ref != cur_zero_ref:
                            sess.set_zero_shift(new_zero_ref)
                            sess.save_state()
                            mark_model_mutated()

                    else:  # debye_scherrer
                        render_label_with_help("Нулевой сдвиг (Zero-shift)", "zero_shift")
                        new_zero_ref = st.checkbox(
                            "Уточнять Zero-shift",
                            value=cur_zero_ref,
                            key=f"chk_zero_v{v}",
                        )
                        if new_zero_ref != cur_zero_ref:
                            sess.set_zero_shift(new_zero_ref)
                            sess.save_state()
                            mark_model_mutated()

                        render_label_with_help("Смещение капилляра (DisplaceX)", "sample_displacement")
                        new_disp_ref = st.checkbox(
                            "Уточнять смещение капилляра (DisplaceX)",
                            value=cur_disp_ref,
                            key=f"chk_disp_v{v}",
                        )
                        if new_disp_ref != cur_disp_ref:
                            sess.set_sample_displacement(new_disp_ref)
                            sess.save_state()
                            mark_model_mutated()

                        with st.expander("Доп. поправки (плоский образец)", expanded=False):
                            st.caption("Поправка Transparency для плоской пластины обычно не используется в капилляре.")
                            render_label_with_help("Прозрачность образца (Transparency)", "transparency")
                            new_tr_ref = st.checkbox(
                                "Уточнять Transparency (см, 1/μ_eff)",
                                value=cur_tr_ref,
                                key=f"chk_transp_v{v}",
                            )
                            if new_tr_ref != cur_tr_ref:
                                sess.set_transparency(new_tr_ref)
                                sess.save_state()
                                mark_model_mutated()

        # ------------------------------------------------------------------
        # ШАГ 3: Профиль пиков
        # ------------------------------------------------------------------
        elif wizard_step == WIZARD_STEPS[2]:
            if sess.gpx is None:
                st.info("Сначала загрузите дифрактограмму на Шаге 1.")
            elif not sess.get_phase_names():
                st.info("Добавьте хотя бы одну кристаллическую фазу (.cif) на Шаге 2.")
            elif not sess.get_phase_names(active_only=True):
                st.warning("Все фазы в проекте отключены. Включите нужную фазу на Шаге 2.")
            else:
                st.caption("Инструментальные `U, V, W, X, Y` из `.irf` зафиксированы по умолчанию. Уширение образца задается в HAP:")
                snap = _get_live_snapshot(sess)
                active_names = sess.get_phase_names(active_only=True)

                for pname in active_names:
                    ph_snap = snap.phases.get(pname) if snap else None
                    if ph_snap is None:
                        continue
                    st.markdown(f"**Фаза: {pname}**")

                    render_label_with_help("Размер ОКР (Size)", "size")
                    cur_size_ref = bool(ph_snap.size.refined)
                    cur_size_raw = float(ph_snap.size.value)
                    cur_size_ui = _clamp(round(cur_size_raw, 4), 0.0001, 50.0, fallback=0.1)
                    new_size_ref = st.checkbox(
                        f"Уточнять Size ({pname})",
                        value=cur_size_ref,
                        key=f"chk_size_{pname}_v{v}",
                    )
                    new_size_val = st.number_input(
                        f"Начальный Size, мкм ({pname})",
                        min_value=0.0001,
                        max_value=50.0,
                        value=cur_size_ui,
                        step=0.01,
                        format="%.4f",
                        help="Для нанокристаллических порошков удобен старт 0.05–0.10 мкм (50–100 нм).",
                        key=f"num_size_{pname}_v{v}",
                    )
                    size_changed = abs(new_size_val - cur_size_ui) > 1e-5
                    if new_size_ref != cur_size_ref or size_changed:
                        sess.set_profile_refinement(
                            phase_name=pname,
                            refine_size=new_size_ref,
                            size_value=new_size_val if size_changed else None,
                        )
                        sess.save_state()
                        mark_model_mutated()

                    render_label_with_help("Микродеформации (Mustrain)", "mustrain")
                    cur_ms_ref = bool(ph_snap.mustrain.refined)
                    cur_ms_raw = float(ph_snap.mustrain.value)
                    cur_ms_ui = _clamp(round(cur_ms_raw, 1), 0.0, 100000.0, fallback=0.0)
                    new_ms_ref = st.checkbox(
                        f"Уточнять Mustrain ({pname})",
                        value=cur_ms_ref,
                        key=f"chk_ms_{pname}_v{v}",
                    )
                    new_ms_val = st.number_input(
                        f"Начальный Mustrain, ×10⁻⁶ ({pname})",
                        min_value=0.0,
                        max_value=100000.0,
                        value=cur_ms_ui,
                        step=100.0,
                        format="%.1f",
                        key=f"num_ms_{pname}_v{v}",
                    )
                    ms_changed = abs(new_ms_val - cur_ms_ui) > 1e-3
                    if new_ms_ref != cur_ms_ref or ms_changed:
                        sess.set_profile_refinement(
                            phase_name=pname,
                            refine_mustrain=new_ms_ref,
                            mustrain_value=new_ms_val if ms_changed else None,
                        )
                        sess.save_state()
                        mark_model_mutated()

                render_label_with_help("Асимметрия пиков (SH/L)", "sh_l")
                cur_shl_ref = bool(snap.sh_l.refined) if snap else False
                cur_shl_raw = float(snap.sh_l.value) if snap else 0.002
                cur_shl_ui = _clamp(round(cur_shl_raw, 4), 0.0001, 0.2500, fallback=0.002)
                new_shl_ref = st.checkbox(
                    "Уточнять SH/L",
                    value=cur_shl_ref,
                    key=f"chk_shl_v{v}",
                )
                new_shl_val = st.number_input(
                    "Начальный SH/L",
                    min_value=0.0001,
                    max_value=0.2500,
                    value=cur_shl_ui,
                    step=0.005,
                    format="%.4f",
                    help="Параметр аксиальной дивергенции Finger–Cox–Jephcoat (обычно 0.0020–0.0500).",
                    key=f"num_shl_v{v}",
                )
                shl_changed = abs(new_shl_val - cur_shl_ui) > 1e-5
                if new_shl_ref != cur_shl_ref or shl_changed:
                    sess.set_profile_refinement(
                        refine_shl=new_shl_ref,
                        shl_value=new_shl_val if shl_changed else None,
                    )
                    sess.save_state()
                    mark_model_mutated()

                with st.expander("Расширенные параметры: инструментальный профиль (U, V, W, X, Y)", expanded=False):
                    render_label_with_help("Инструментальные U, V, W, X, Y", "instrument_uvwxy")
                    st.warning(
                        "При наличии откалиброванного .irf эти параметры обычно держат зафиксированными. "
                        "Включайте их только при отсутствии эталона или калибровке самого прибора."
                    )
                    inst_flags = sess.get_instrument_profile_flags()
                    c_u, c_v, c_w = st.columns(3)
                    c_x, c_y, _ = st.columns(3)
                    col_map = {"U": c_u, "V": c_v, "W": c_w, "X": c_x, "Y": c_y}
                    updates: dict[str, bool] = {}
                    for p_key, col in col_map.items():
                        if p_key in inst_flags:
                            cur_f = bool(inst_flags[p_key])
                            new_f = col.checkbox(p_key, value=cur_f, key=f"chk_inst_{p_key}_v{v}")
                            if new_f != cur_f:
                                updates[p_key] = new_f
                    if updates:
                        sess.set_instrument_profile_refinement(**updates)
                        sess.save_state()
                        mark_model_mutated()

        # ------------------------------------------------------------------
        # ШАГ 4: Структура и текстура
        # ------------------------------------------------------------------
        elif wizard_step == WIZARD_STEPS[3]:
            if sess.gpx is None:
                st.info("Сначала загрузите дифрактограмму на Шаге 1.")
            elif not sess.get_phase_names():
                st.info("Добавьте хотя бы одну кристаллическую фазу (.cif) на Шаге 2.")
            elif not sess.get_phase_names(active_only=True):
                st.warning("Все фазы в проекте отключены. Включите нужную фазу на Шаге 2.")
            else:
                snap = _get_live_snapshot(sess)
                active_names = sess.get_phase_names(active_only=True)

                render_label_with_help("Текстура March–Dollase", "march_dollase")
                for pname in active_names:
                    ph_snap = snap.phases.get(pname) if snap else None
                    if ph_snap is None:
                        continue
                    cur_md_ref = bool(ph_snap.march_dollase.refined)
                    cur_hkl = ph_snap.march_dollase_hkl
                    new_md_ref = st.checkbox(
                        f"Уточнять March–Dollase ({pname})",
                        value=cur_md_ref,
                        key=f"chk_md_{pname}_v{v}",
                    )
                    c_h, c_k, c_l = st.columns(3)
                    h_val = c_h.number_input("h", -10, 10, _clamp_int(cur_hkl[0], -10, 10), key=f"md_h_{pname}_v{v}")
                    k_val = c_k.number_input("k", -10, 10, _clamp_int(cur_hkl[1], -10, 10), key=f"md_k_{pname}_v{v}")
                    l_val = c_l.number_input("l", -10, 10, _clamp_int(cur_hkl[2], -10, 10), key=f"md_l_{pname}_v{v}")
                    new_hkl = (int(h_val), int(k_val), int(l_val))
                    if new_md_ref != cur_md_ref or (new_hkl != cur_hkl and any(new_hkl)):
                        if any(new_hkl):
                            sess.set_preferred_orientation(
                                phase_name=pname,
                                refine=new_md_ref,
                                hkl=new_hkl,
                            )
                            sess.save_state()
                            mark_model_mutated()

                st.divider()
                render_label_with_help("Групповое уточнение U_iso (B_overall)", "atom_uiso")
                if sess.mode == "lebail":
                    st.caption("В режиме Le Bail атомная модель не используется.")
                else:
                    for pname in active_names:
                        atoms = sess.get_atoms(pname)
                        n_u = sum(1 for a in atoms if "U" in a.refine_flags.upper())
                        n_x = sum(1 for a in atoms if "X" in a.refine_flags.upper())
                        is_eq = sess.has_coupled_uiso_constraint(pname)
                        eq_tag = " · Equiv" if is_eq else ""
                        st.caption(f"Фаза `{pname}`: {len(atoms)} поз. (активны: U={n_u}{eq_tag}, XYZ={n_x})")

                        if st.button(
                            f"Общий U_iso (Equiv) · {pname}",
                            key=f"sb_u_equiv_{pname}_v{v}",
                            width="stretch",
                        ):
                            sess.set_group_uiso_refinement(pname, refine_u=True, coupled=True)
                            sess.save_state()
                            bump_state_version()
                            st.rerun()

                        b1, b2 = st.columns(2, gap="small")
                        if b1.button("U_iso (все)", key=f"sb_u_all_{pname}_v{v}", width="stretch"):
                            sess.set_group_uiso_refinement(pname, refine_u=True)
                            sess.save_state()
                            bump_state_version()
                            st.rerun()
                        if b2.button("U_iso (тяж.)", key=f"sb_u_heavy_{pname}_v{v}", width="stretch"):
                            sess.set_group_uiso_refinement(pname, refine_u=True, heavy_only=True)
                            sess.save_state()
                            bump_state_version()
                            st.rerun()
                        if st.button(f"Снять все флаги ({pname})", key=f"sb_u_clear_{pname}_v{v}", width="stretch"):
                            sess.clear_all_atom_refinements(pname)
                            sess.save_state()
                            bump_state_version()
                            st.rerun()

                st.divider()
                render_label_with_help("Поатомные флаги (XYZ / U_iso / Frac)", "atom_xyz")
                st.caption(
                    "Точечный выбор флагов по элементам и отдельным атомам (с предохранителем "
                    "для легких элементов) расположен во вкладке **«Атомы (Ритвельд)»** справа."
                )

        # ------------------------------------------------------------------
        # ШАГ 5: Экспорт для статьи
        # ------------------------------------------------------------------
        elif wizard_step == WIZARD_STEPS[4]:
            cur_res: Optional[RefinementResult] = st.session_state.get("rp_result")
            is_stale: bool = bool(st.session_state.get("rp_result_stale", False))
            if sess.gpx is None or cur_res is None:
                st.info("Сначала выполните хотя бы один шаг уточнения, чтобы сформировать графики и таблицы.")
            else:
                if is_stale:
                    st.warning(
                        "Модель или параметры уточнения были изменены после последнего расчёта. "
                        "Запустите уточнение повторно («▸ Запустить уточнение»), чтобы синхронизировать "
                        "`project.gpx` с графиками и таблицами перед экспортом."
                    )
                exp_style = st.selectbox("Стиль графика", ["iucr", "acs", "elsevier"], format_func=str.upper, key="exp_style")
                exp_dpi = st.selectbox("Разрешение PNG (DPI)", [300, 600], key="exp_dpi")
                lo_lim = float(round(cur_res.limits[0], 2))
                hi_lim = float(round(max(cur_res.limits[1], cur_res.limits[0] + 0.5), 2))
                exp_range = st.slider(
                    "Диапазон 2θ для графика (°)",
                    min_value=lo_lim,
                    max_value=hi_lim,
                    value=(lo_lim, hi_lim),
                    step=0.5,
                    key=f"exp_range_v{v}",
                )
                exp_show_bkg = st.checkbox("Показывать кривую фона", value=True, key="exp_show_bkg")
                exp_show_metrics = st.checkbox("Показывать блок метрик", value=True, key="exp_show_metrics")

                if st.button(
                    "Подготовить файлы экспорта",
                    key="btn_prepare_export",
                    type="secondary",
                    width="stretch",
                    disabled=is_stale,
                ):
                    crop = exp_range if (abs(exp_range[0] - lo_lim) > 1e-3 or abs(exp_range[1] - hi_lim) > 1e-3) else None
                    cur_issues = st.session_state.get("rp_issues") or analyze_refinement(cur_res)
                    try:
                        st.session_state["rp_export_cache"] = build_export_bundle_artifacts(
                            session=sess,
                            result=cur_res,
                            dpi=int(exp_dpi),
                            style=exp_style,
                            two_theta_range=crop,
                            show_background=exp_show_bkg,
                            show_metrics_box=exp_show_metrics,
                            issues=cur_issues,
                        )
                        st.session_state["rp_last_error"] = None
                    except Exception as exc:
                        st.session_state["rp_last_error"] = (f"Ошибка подготовки пакета экспорта: {exc}", "")

                cache = None if is_stale else st.session_state.get("rp_export_cache")
                if cache:
                    st.image(cache["png"], caption=f"Публикационный график ({cache['dpi']} DPI)", width="stretch")

                    st.markdown('<div class="rp-export-group-label">Основные пакеты</div>', unsafe_allow_html=True)
                    st.download_button(
                        "Скачать полный пакет (ZIP)",
                        cache["zip"],
                        file_name="diffracta_bundle.zip",
                        mime="application/zip",
                        type="primary",
                        width="stretch",
                    )
                    if cache.get("report_html"):
                        st.download_button(
                            "Сводный отчёт (HTML)",
                            cache["report_html"],
                            file_name="report.html",
                            mime="text/html",
                            key="dl_sb_report_html",
                            width="stretch",
                        )

                    st.markdown('<div class="rp-export-group-label">Графики</div>', unsafe_allow_html=True)
                    d1, d2 = st.columns(2, gap="small")
                    d1.download_button(
                        f"PNG ({cache['dpi']} DPI)",
                        cache["png"],
                        file_name=f"rietveld_fit_{cache['dpi']}dpi.png",
                        mime="image/png",
                        width="stretch",
                    )
                    d2.download_button(
                        "SVG (вектор)",
                        cache["svg"],
                        file_name="rietveld_fit.svg",
                        mime="image/svg+xml",
                        width="stretch",
                    )

                    st.markdown('<div class="rp-export-group-label">Таблицы и данные</div>', unsafe_allow_html=True)
                    d3, d4 = st.columns(2, gap="small")
                    d3.download_button(
                        "Сводка CSV",
                        cache["csv"],
                        file_name="summary.csv",
                        mime="text/csv",
                        width="stretch",
                    )
                    d4.download_button(
                        "LaTeX (.tex)",
                        cache["tex"],
                        file_name="summary.tex",
                        mime="application/x-tex",
                        width="stretch",
                    )
                    if cache.get("fit_curves_csv") or cache.get("report_md"):
                        r1, r2 = st.columns(2, gap="small")
                        if cache.get("fit_curves_csv"):
                            r1.download_button(
                                "Кривые CSV",
                                cache["fit_curves_csv"],
                                file_name="fit_curves.csv",
                                mime="text/csv",
                                key="dl_sb_fit_curves_csv",
                                width="stretch",
                            )
                        if cache.get("report_md"):
                            r2.download_button(
                                "Отчёт MD",
                                cache["report_md"],
                                file_name="report.md",
                                mime="text/markdown",
                                key="dl_sb_report_md",
                                width="stretch",
                            )
                    if cache.get("atoms_csv"):
                        a1, a2 = st.columns(2, gap="small")
                        a1.download_button(
                            "Атомы CSV",
                            cache["atoms_csv"],
                            file_name="atoms.csv",
                            mime="text/csv",
                            width="stretch",
                        )
                        a2.download_button(
                            "Атомы TeX",
                            cache["atoms_tex"],
                            file_name="atoms.tex",
                            mime="application/x-tex",
                            width="stretch",
                        )

                    st.markdown('<div class="rp-export-group-label">Проекты и структуры</div>', unsafe_allow_html=True)
                    st.download_button(
                        "Проект GSAS-II (.gpx)",
                        cache["gpx"],
                        file_name="project.gpx",
                        mime="application/octet-stream",
                        width="stretch",
                    )
                    for cif_name, cif_data in cache["cifs"].items():
                        st.download_button(
                            f"CIF: {cif_name}",
                            cif_data,
                            file_name=cif_name,
                            mime="chemical/x-cif",
                            width="stretch",
                        )

        # ------------------------------------------------------------------
        # Нижняя панель запуска и отката (всегда видна в сайдбаре)
        # ------------------------------------------------------------------
        st.markdown('<div class="rp-sidebar-section">Управление расчетом</div>', unsafe_allow_html=True)
        can_run = sess.gpx is not None and len(sess.get_phase_names(active_only=True)) > 0
        can_undo = sess.gpx is not None and len(sess.get_history()) >= 2

        default_cyc = _clamp_int(sess.get_max_cycles(), 1, 30) if sess.gpx is not None else 5
        c_cyc, c_dmp, c_dmp_h = st.columns([0.42, 0.42, 0.16], vertical_alignment="bottom")
        with c_cyc:
            max_cyc = int(
                st.number_input(
                    "Циклов",
                    min_value=1,
                    max_value=30,
                    value=default_cyc,
                    step=1,
                    key=f"num_max_cycles_v{v}",
                )
            )
        cur_damp = _clamp(sess.get_damping() if sess.gpx is not None else 0.0, 0.0, 0.9, fallback=0.0)
        with c_dmp:
            damping_val = float(
                st.number_input(
                    "Damping",
                    min_value=0.0,
                    max_value=0.9,
                    value=round(cur_damp, 2),
                    step=0.1,
                    format="%.1f",
                    key=f"num_damping_v{v}",
                )
            )
        with c_dmp_h:
            render_param_help("damping")

        if sess.gpx is not None and max_cyc != default_cyc:
            sess.set_max_cycles(max_cyc)
            sess.save_state()
            mark_model_mutated()

        if sess.gpx is not None and abs(damping_val - cur_damp) > 1e-4:
            sess.set_damping(damping_val)
            sess.save_state()
            mark_model_mutated()

        if st.button(
            "▸ Запустить уточнение",
            key="btn_run_refinement",
            type="primary",
            width="stretch",
            disabled=not can_run,
        ):
            desc = _build_step_description(sess, wizard_step)
            run_refinement_step(description=desc, max_cycles=max_cyc, damping=damping_val)
            st.rerun()

        if st.button(
            "↩ Откатить шаг (Undo)",
            key="btn_undo_step",
            type="secondary",
            width="stretch",
            disabled=not can_undo,
        ):
            history = sess.get_history()
            apply_rollback(history[-2].step_id)
            st.rerun()
