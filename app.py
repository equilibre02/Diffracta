"""RietveldPilot — интерактивное приложение для полнопрофильного уточнения PXRD (GSAS-II)."""

from __future__ import annotations

import html
import math
import os
import sys
from pathlib import Path
from typing import Any, Optional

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

from core.diagnostics import analyze_refinement
from core.dron_parser import (
    DEFAULT_INSTRUMENTS_DIR,
    DEFAULT_SAMPLES_DIR,
    DEFAULT_WORKSPACE_DIR,
)
from core.exporter import (
    build_summary_rows,
    export_article_bundle,
    export_gpx_copy,
    export_phase_cifs,
    export_publication_plot,
    export_summary_csv,
    export_summary_latex,
)
from core.gsas_engine import RefinementError, RefinementResult, RietveldSession
from ui.components import (
    render_atoms_editor,
    render_diagnostics_panel,
    render_history_and_glossary_tab,
    render_kpi_row,
    render_label_with_help,
    render_param_help,
    render_results_and_phases_tab,
)
from ui.plots import SCALE_LABELS, build_diffraction_figure, build_raw_diffraction_figure
from ui.styles import THEME_LABELS, brand_logo_svg, inject_custom_css, severity_badge_html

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


def _init_state() -> None:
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


def _bump_state_version() -> None:
    st.session_state["rp_state_version"] += 1
    st.session_state["rp_export_cache"] = None


def _save_uploaded_file(uploaded_file: Any, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name
    dst = target_dir / safe_name
    dst.write_bytes(uploaded_file.getbuffer())
    return dst


def _create_new_session(name: str) -> None:
    sess = RietveldSession(session_name=name, workspace_root=DEFAULT_WORKSPACE_DIR)
    st.session_state["rp_session_name"] = sess.session_name
    st.session_state["rp_session"] = sess
    st.session_state["rp_result"] = None
    st.session_state["rp_prev_result"] = None
    st.session_state["rp_issues"] = []
    st.session_state["rp_last_error"] = None
    _bump_state_version()


def _load_demo_sample() -> None:
    demo_txt = DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt"
    demo_irf = DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf"
    demo_cif = DEFAULT_SAMPLES_DIR / "zif-8.cif"

    if not demo_txt.exists() or not demo_cif.exists():
        st.session_state["rp_last_error"] = (
            "Демо-файлы не найдены в data/samples/ (ожидаются ZIF-8 3.1.txt и zif-8.cif).",
            "",
        )
        return

    sess = RietveldSession(
        session_name=st.session_state["rp_session_name"],
        workspace_root=DEFAULT_WORKSPACE_DIR,
    )
    sess.load_data(
        data_path=demo_txt,
        irf_path=demo_irf if demo_irf.exists() else None,
        max_cycles=5,
    )
    sess.add_phase(demo_cif, name="ZIF-8")
    sess.set_background(n_coeffs=8, refine=True)

    st.session_state["rp_session"] = sess
    st.session_state["rp_result"] = None
    st.session_state["rp_prev_result"] = None
    st.session_state["rp_issues"] = []
    st.session_state["rp_last_error"] = None
    _bump_state_version()


def _run_refinement_step(description: str, max_cycles: int, damping: float = 0.0) -> None:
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
        _bump_state_version()
    except RefinementError as exc:
        st.session_state["rp_last_error"] = (str(exc), exc.gsas_log)
    except Exception as exc:
        st.session_state["rp_last_error"] = (str(exc), "")


def _apply_rollback(step_id: int) -> None:
    sess: RietveldSession = st.session_state["rp_session"]
    try:
        restored = sess.rollback(step_id)
        if step_id == 0:
            st.session_state["rp_result"] = None
            st.session_state["rp_prev_result"] = None
            st.session_state["rp_issues"] = []
        else:
            st.session_state["rp_result"] = restored
            st.session_state["rp_prev_result"] = None
            st.session_state["rp_issues"] = analyze_refinement(current=restored, previous=None)
        st.session_state["rp_last_error"] = None
        _bump_state_version()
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


def _render_sidebar(sess: RietveldSession) -> None:
    v = st.session_state["rp_state_version"]

    with st.sidebar:
        st.markdown(
            f"""
            <div class="rp-sidebar-brand">
                {brand_logo_svg(18)}
                <div>
                    <div class="rp-sidebar-brand-title">RietveldPilot</div>
                    <div class="rp-sidebar-brand-sub">PXRD Уточнение · GSAS-II</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="rp-sidebar-section">Проект</div>', unsafe_allow_html=True)
        # Управление сессией
        with st.expander("Сессия и режим", expanded=(sess.gpx is None)):
            new_sess_name = st.text_input(
                "Имя сессии (папка в workspace/)",
                value=st.session_state["rp_session_name"],
                key="input_session_name",
            )
            if st.button("Создать / очистить сессию", key="btn_new_session", width="stretch"):
                _create_new_session(new_sess_name)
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
                    _bump_state_version()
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
            if st.button(
                "⚡ Загрузить демо-образец ZIF-8 3.1",
                key="btn_load_demo",
                type="secondary",
                width="stretch",
            ):
                _load_demo_sample()
                st.rerun()

            up_data = st.file_uploader(
                "Дифрактограмма (.txt ДРОН-8Т, .xy, .xye)",
                type=["txt", "xy", "xye"],
                key=f"up_data_v{v}",
            )

            irf_presets = (
                sorted(DEFAULT_INSTRUMENTS_DIR.glob("*.irf"))
                if DEFAULT_INSTRUMENTS_DIR.exists()
                else []
            )
            preset_names = [p.name for p in irf_presets] + ["Cu Kα (базовый по умолчанию)"]
            chosen_preset = st.selectbox(
                "Приборный файл .irf из data/instruments/",
                preset_names,
                key="sel_irf_preset",
            )
            up_inst = st.file_uploader(
                "Или загрузите свой .irf / .instprm",
                type=["irf", "instprm"],
                key=f"up_inst_v{v}",
            )

            if up_data is not None and st.button(
                "📥 Загрузить выбранные файлы в проект",
                key="btn_load_uploaded",
                width="stretch",
            ):
                uploads_dir = sess.session_dir / "_uploads"
                saved_data = _save_uploaded_file(up_data, uploads_dir)
                irf_path: Optional[Path] = None
                instprm_path: Optional[Path] = None
                if up_inst is not None:
                    saved_inst = _save_uploaded_file(up_inst, uploads_dir)
                    if saved_inst.suffix.lower() == ".instprm":
                        instprm_path = saved_inst
                    else:
                        irf_path = saved_inst
                else:
                    match_irf = next((p for p in irf_presets if p.name == chosen_preset), None)
                    irf_path = match_irf

                try:
                    sess.load_data(
                        data_path=saved_data,
                        irf_path=irf_path,
                        instprm_path=instprm_path,
                        max_cycles=5,
                    )
                    st.session_state["rp_result"] = None
                    st.session_state["rp_prev_result"] = None
                    st.session_state["rp_issues"] = []
                    st.session_state["rp_last_error"] = None
                    _bump_state_version()
                    st.rerun()
                except Exception as exc:
                    st.session_state["rp_last_error"] = (f"Ошибка загрузки файла: {exc}", "")

            if sess.gpx is not None and sess.diffraction_data is not None:
                rad = sess.get_radiation_info()
                l1 = f"{rad['lambda1']:.5f}" if rad.get("lambda1") else "—"
                l2 = f"{rad['lambda2']:.5f}" if rad.get("lambda2") else "—"
                rr = f"{rad['ratio']:.3f}" if rad.get("ratio") else "—"
                st.caption(
                    f"Излучение: λ₁ = `{l1}` Å · λ₂ = `{l2}` Å · R = `{rr}`  \n"
                    f"Точек: `{sess.diffraction_data.num_points}`"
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
                            key="bp_int",
                        )
                    with c_bp2:
                        bp_sig = st.number_input(
                            "Sigma",
                            min_value=10.0,
                            max_value=500_000.0,
                            value=5000.0,
                            step=500.0,
                            key="bp_sig",
                        )
                    if st.button("➕ Добавить фоновый пик", key="btn_add_bp", width="stretch"):
                        sess.add_background_peak(pos=bp_pos, intensity=bp_int, sigma=bp_sig, refine_int=True)
                        _bump_state_version()
                        st.rerun()

                    for bpk in sess.get_background_peaks():
                        st.caption(f"Пик #{bpk.index + 1}: 2θ = `{bpk.pos:.2f}°`")
                        c1, c2, c3, c4 = st.columns([0.26, 0.26, 0.26, 0.22])
                        r_p = c1.checkbox("Поз", value=bpk.refine_pos, key=f"bp_rp_{bpk.index}_v{v}")
                        r_i = c2.checkbox("Инт", value=bpk.refine_int, key=f"bp_ri_{bpk.index}_v{v}")
                        r_s = c3.checkbox("Шир", value=bpk.refine_sig, key=f"bp_rs_{bpk.index}_v{v}")
                        if (r_p, r_i, r_s) != (bpk.refine_pos, bpk.refine_int, bpk.refine_sig):
                            sess.set_background_peak_flags(bpk.index, refine_pos=r_p, refine_int=r_i, refine_sig=r_s)
                        if c4.button("🗑", key=f"bp_del_{bpk.index}_v{v}"):
                            sess.remove_background_peak(bpk.index)
                            _bump_state_version()
                            st.rerun()

                # Расширенные параметры Шага 1: Исключенные области 2theta (Excluded Regions)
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
                    if st.button("➕ Исключить интервал 2θ", key="btn_add_excl", width="stretch"):
                        if ex_hi <= ex_lo:
                            st.warning("Правая граница интервала должна быть больше левой.")
                        else:
                            sess.add_excluded_region(ex_lo, ex_hi)
                            _bump_state_version()
                            st.rerun()

                    excl_list = sess.get_excluded_regions()
                    if excl_list:
                        for idx, (r_lo, r_hi) in enumerate(excl_list):
                            c_txt, c_del = st.columns([0.78, 0.22], vertical_alignment="center")
                            c_txt.caption(f"#{idx + 1}: `{r_lo:.2f}° – {r_hi:.2f}°`")
                            if c_del.button("🗑", key=f"excl_del_{idx}_v{v}", help="Удалить область"):
                                sess.remove_excluded_region(idx)
                                _bump_state_version()
                                st.rerun()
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
                if up_cifs and st.button("➕ Добавить загруженные .cif", key="btn_add_cifs", width="stretch"):
                    uploads_dir = sess.session_dir / "_uploads"
                    for cif_f in up_cifs:
                        saved_cif = _save_uploaded_file(cif_f, uploads_dir)
                        sess.add_phase(saved_cif)
                    _bump_state_version()
                    st.rerun()

                sample_cifs = sorted(DEFAULT_SAMPLES_DIR.glob("*.cif")) if DEFAULT_SAMPLES_DIR.exists() else []
                if sample_cifs:
                    sel_sample_cif = st.selectbox(
                        "Или выбрать .cif из data/samples/",
                        [p.name for p in sample_cifs],
                        key="sel_sample_cif",
                    )
                    if st.button("➕ Подключить .cif из data/samples", key="btn_add_sample_cif", width="stretch"):
                        cif_match = next(p for p in sample_cifs if p.name == sel_sample_cif)
                        sess.add_phase(cif_match)
                        _bump_state_version()
                        st.rerun()

                phase_names = sess.get_phase_names()
                active_names = sess.get_phase_names(active_only=True)
                snap = _get_live_snapshot(sess)

                if not phase_names:
                    st.warning("Добавьте хотя бы одну фазу .cif.")
                else:
                    st.markdown("**Подключенные фазы:**")
                    for pname in phase_names:
                        is_act = pname in active_names
                        c_act, c_del = st.columns([0.78, 0.22], vertical_alignment="center")
                        new_act = c_act.checkbox(f"{pname}", value=is_act, key=f"ph_act_{pname}_v{v}")
                        if new_act != is_act:
                            sess.set_phase_active(pname, new_act)
                            _bump_state_version()
                            st.rerun()
                        if c_del.button("🗑", key=f"ph_del_{pname}_v{v}", help=f"Удалить фазу {pname}"):
                            sess.remove_phase(pname)
                            _bump_state_version()
                            st.rerun()

                    # Scale / Phase Fractions с автопереключением без вырождения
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

                    # Ячейка по фазам
                    render_label_with_help("Параметры элементарной ячейки (Cell)", "cell")
                    for pname in active_names:
                        ph_snap = snap.phases.get(pname) if snap else None
                        cur_cell_ref = bool(ph_snap.cell.a.refined) if ph_snap else False
                        new_cell_ref = st.checkbox(
                            f"Уточнять ячейку: {pname}",
                            value=cur_cell_ref,
                            key=f"chk_cell_{pname}_v{v}",
                        )
                        if new_cell_ref != cur_cell_ref:
                            sess.set_cell_refinement(new_cell_ref, phase_name=pname)

                    # Zero-shift (по умолчанию для параллельного пучка)
                    render_label_with_help("Нулевой сдвиг (Zero-shift)", "zero_shift")
                    cur_zero_ref = bool(snap.zero.refined) if snap else False
                    new_zero_ref = st.checkbox(
                        "Уточнять Zero-shift (рекомендуется для параллельного пучка)",
                        value=cur_zero_ref,
                        key=f"chk_zero_v{v}",
                    )
                    if new_zero_ref != cur_zero_ref:
                        sess.set_zero_shift(new_zero_ref)

                    # Расширенные параметры геометрии: Sample displacement + Transparency
                    with st.expander("Расширенные параметры: геометрия Брэгга–Брентано", expanded=False):
                        render_label_with_help("Смещение образца (Sample displacement)", "sample_displacement")
                        cur_disp_ref = bool(snap.sample_displacement.refined) if snap else False
                        new_disp_ref = st.checkbox(
                            "Уточнять Sample displacement (выкл. для параллельного пучка)",
                            value=cur_disp_ref,
                            key=f"chk_disp_v{v}",
                        )
                        if new_disp_ref != cur_disp_ref:
                            sess.set_sample_displacement(new_disp_ref)

                        render_label_with_help("Прозрачность образца (Transparency)", "transparency")
                        cur_tr_ref = bool(snap.transparency.refined) if (snap and snap.transparency) else False
                        new_tr_ref = st.checkbox(
                            "Уточнять Transparency (для слабопоглощающих образцов)",
                            value=cur_tr_ref,
                            key=f"chk_transp_v{v}",
                        )
                        if new_tr_ref != cur_tr_ref:
                            sess.set_transparency(new_tr_ref)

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

                render_label_with_help("Асимметрия пиков (SH/L)", "sh_l")
                cur_shl_ref = bool(snap.sh_l.refined) if snap else False
                new_shl_ref = st.checkbox(
                    "Уточнять SH/L",
                    value=cur_shl_ref,
                    key=f"chk_shl_v{v}",
                )
                if new_shl_ref != cur_shl_ref:
                    sess.set_profile_refinement(refine_shl=new_shl_ref)

                # Расширенные параметры Шага 3: инструментальный профиль U, V, W, X, Y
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

                st.divider()
                render_label_with_help("Групповое уточнение U_iso (B_overall)", "atom_uiso")
                if sess.mode == "lebail":
                    st.caption("В режиме Le Bail атомная модель не используется.")
                else:
                    for pname in active_names:
                        atoms = sess.get_atoms(pname)
                        n_u = sum(1 for a in atoms if "U" in a.refine_flags.upper())
                        n_x = sum(1 for a in atoms if "X" in a.refine_flags.upper())
                        st.caption(f"Фаза `{pname}`: {len(atoms)} поз. (активны: U={n_u}, XYZ={n_x})")
                        b1, b2 = st.columns(2, gap="small")
                        if b1.button("U_iso (все)", key=f"sb_u_all_{pname}_v{v}", width="stretch"):
                            sess.set_group_uiso_refinement(pname, refine_u=True)
                            _bump_state_version()
                            st.rerun()
                        if b2.button("U_iso (тяжёлые)", key=f"sb_u_heavy_{pname}_v{v}", width="stretch"):
                            sess.set_group_uiso_refinement(pname, refine_u=True, heavy_only=True)
                            _bump_state_version()
                            st.rerun()
                        if st.button(f"Снять все флаги ({pname})", key=f"sb_u_clear_{pname}_v{v}", width="stretch"):
                            sess.clear_all_atom_refinements(pname)
                            _bump_state_version()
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
            if sess.gpx is None or cur_res is None:
                st.info("Сначала выполните хотя бы один шаг уточнения, чтобы сформировать графики и таблицы.")
            else:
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

                if st.button("📦 Подготовить файлы экспорта", key="btn_prepare_export", type="secondary", width="stretch"):
                    sample_name = sess.diffraction_data.sample_name if sess.diffraction_data else None
                    radiation = sess.diffraction_data.radiation if sess.diffraction_data else None
                    crop = exp_range if (abs(exp_range[0] - lo_lim) > 1e-3 or abs(exp_range[1] - hi_lim) > 1e-3) else None

                    png_bytes = export_publication_plot(
                        cur_res, fmt="png", dpi=int(exp_dpi), style=exp_style,
                        two_theta_range=crop, show_background=exp_show_bkg, show_metrics_box=exp_show_metrics,
                    )
                    svg_bytes = export_publication_plot(
                        cur_res, fmt="svg", style=exp_style,
                        two_theta_range=crop, show_background=exp_show_bkg, show_metrics_box=exp_show_metrics,
                    )
                    rows = build_summary_rows(cur_res, sample_name=sample_name, radiation=radiation)
                    csv_bytes = export_summary_csv(rows)
                    tex_text = export_summary_latex(rows)

                    exp_tmp = sess.session_dir / "_ui_export"
                    gpx_copy = export_gpx_copy(sess, exp_tmp / "project.gpx")
                    gpx_bytes = gpx_copy.read_bytes()
                    cif_paths = export_phase_cifs(sess, exp_tmp, active_only=True)
                    cif_bytes_map = {p.name: p.read_bytes() for p in cif_paths.values()}

                    zip_bytes = export_article_bundle(
                        sess, cur_res, dpi=int(exp_dpi), style=exp_style,
                        two_theta_range=crop, show_background=exp_show_bkg, show_metrics_box=exp_show_metrics,
                    )

                    st.session_state["rp_export_cache"] = {
                        "dpi": int(exp_dpi),
                        "png": png_bytes,
                        "svg": svg_bytes,
                        "csv": csv_bytes,
                        "tex": tex_text.encode("utf-8"),
                        "gpx": gpx_bytes,
                        "cifs": cif_bytes_map,
                        "zip": zip_bytes,
                    }

                cache = st.session_state.get("rp_export_cache")
                if cache:
                    st.image(cache["png"], caption=f"Публикационный график ({cache['dpi']} DPI)", width="stretch")
                    d1, d2 = st.columns(2)
                    d1.download_button("🖼 PNG", cache["png"], file_name=f"rietveld_fit_{cache['dpi']}dpi.png", mime="image/png", width="stretch")
                    d2.download_button("📐 SVG", cache["svg"], file_name="rietveld_fit.svg", mime="image/svg+xml", width="stretch")
                    d3, d4 = st.columns(2)
                    d3.download_button("📊 CSV", cache["csv"], file_name="summary.csv", mime="text/csv", width="stretch")
                    d4.download_button("📄 LaTeX", cache["tex"], file_name="summary.tex", mime="application/x-tex", width="stretch")
                    st.download_button("💾 Проект GSAS-II (.gpx)", cache["gpx"], file_name="project.gpx", mime="application/octet-stream", width="stretch")
                    for cif_name, cif_data in cache["cifs"].items():
                        st.download_button(f"💎 {cif_name}", cif_data, file_name=cif_name, mime="chemical/x-cif", width="stretch")
                    st.download_button("🗜 Скачать всё (ZIP)", cache["zip"], file_name="rietveld_article_bundle.zip", mime="application/zip", type="primary", width="stretch")

        # ------------------------------------------------------------------
        # Нижняя панель запуска и отката (всегда видна в сайдбаре)
        # ------------------------------------------------------------------
        st.markdown('<div class="rp-sidebar-section">Управление расчетом</div>', unsafe_allow_html=True)
        can_run = sess.gpx is not None and len(sess.get_phase_names(active_only=True)) > 0
        can_undo = sess.gpx is not None and len(sess.get_history()) >= 2

        c_cyc, c_dmp, c_dmp_h = st.columns([0.42, 0.42, 0.16], vertical_alignment="bottom")
        with c_cyc:
            max_cyc = int(
                st.number_input(
                    "Циклов",
                    min_value=1,
                    max_value=30,
                    value=5,
                    step=1,
                    key="num_max_cycles",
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

        if sess.gpx is not None and abs(damping_val - cur_damp) > 1e-4:
            sess.set_damping(damping_val)

        if st.button(
            "▶ Запустить уточнение",
            key="btn_run_refinement",
            type="primary",
            width="stretch",
            disabled=not can_run,
        ):
            desc = _build_step_description(sess, wizard_step)
            _run_refinement_step(description=desc, max_cycles=max_cyc, damping=damping_val)
            st.rerun()

        if st.button(
            "↩ Откатить шаг (Undo)",
            key="btn_undo_step",
            type="secondary",
            width="stretch",
            disabled=not can_undo,
        ):
            history = sess.get_history()
            _apply_rollback(history[-2].step_id)
            st.rerun()


def main() -> None:
    _init_state()

    cur_theme: str = st.session_state["rp_theme"]
    inject_custom_css(theme=cur_theme)

    sess: RietveldSession = st.session_state["rp_session"]
    _render_sidebar(sess)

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
                        Загрузите экспериментальную дифрактограмму в левой панели
                    </div>
                    <div style="font-size:0.86rem;color:var(--rp-muted);">
                        Поддерживаются сырые файлы <b>.txt</b> дифрактометра ДРОН-8Т, стандартные <b>.xy / .xye</b> и приборные <b>.irf / .instprm</b>.<br>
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
                _apply_rollback(history[-2].step_id)
                st.rerun()

    with tab_results:
        render_results_and_phases_tab(sess, cur_res)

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
                    _bump_state_version()
                    st.rerun()

    with tab_history:
        target_step = render_history_and_glossary_tab(sess if sess.gpx is not None else None)
        if target_step is not None:
            _apply_rollback(target_step)
            st.rerun()


if __name__ == "__main__":
    main()
