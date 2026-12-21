"""Переиспользуемые научные UI-компоненты для Diffracta (Streamlit + Diffracta Design System)."""

from __future__ import annotations

import html
from typing import Any, Optional, Sequence

import pandas as pd
import streamlit as st

from core.diagnostics import (
    DiagnosticIssue,
    DiagnosticSeverity,
    check_light_atom_xyz_risk,
    humanize_gsas_param,
)
from core.dron_parser import DiffractionData
from core.exporter import (
    build_atoms_rows,
    build_summary_rows,
    export_analysis_report_html,
    export_fit_curves_csv,
    export_summary_csv,
    format_scientific_html,
    format_val_esd,
    resolve_session_radiation,
)
from core.glossary import GLOSSARY, GlossaryEntry, get_glossary_entry
from core.gsas_engine import EIGHT_PI_SQ, RefinementResult, RietveldSession
from core.phase_analysis import ExperimentalPeak, analyze_reflection_texture, export_peaks_csv
from ui.styles import get_status_meta, severity_badge_html


def _render_glossary_card_body(entry: GlossaryEntry) -> None:
    """Рендерит все 4 научных поля карточки параметра внутри popover или раскрытия."""
    st.markdown(
        f"""
        <div class="rp-glossary-card">
            <div style="font-weight:650;font-size:0.95rem;color:var(--rp-text);margin-bottom:0.2rem;">
                {format_scientific_html(entry.title)}
            </div>
            <div style="font-size:0.78rem;color:var(--rp-muted);margin-bottom:0.55rem;">
                Обозначение: <code class="rp-mono">{format_scientific_html(entry.symbol)}</code> · Шаг: {html.escape(entry.stage)}
            </div>
            <p style="margin:0 0 0.42rem 0;line-height:1.5;"><strong>Физический смысл:</strong> {format_scientific_html(entry.physics)}</p>
            <p style="margin:0 0 0.42rem 0;line-height:1.5;"><strong>Как увидеть на графике:</strong> {format_scientific_html(entry.visual_cue)}</p>
            <p style="margin:0 0 0.42rem 0;line-height:1.5;"><strong>Когда включать:</strong> {format_scientific_html(entry.when_to_refine)}</p>
            <p style="margin:0;line-height:1.5;"><strong>Риски и корреляции:</strong> {format_scientific_html(entry.risks_and_correlations)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_param_help(glossary_key: str, label: str = "?") -> None:
    """Показывает компактную кнопку научной справки `?` с 4 полями из core/glossary.py."""
    entry = get_glossary_entry(glossary_key)
    with st.popover(label, help=entry.title):
        _render_glossary_card_body(entry)


def render_label_with_help(text: str, glossary_key: str) -> None:
    """Выводит заголовок секции/параметра в паре с компактной кнопкой справки `?`."""
    col_lbl, col_help = st.columns([0.82, 0.18], vertical_alignment="center")
    with col_lbl:
        st.markdown(f"**{text}**")
    with col_help:
        render_param_help(glossary_key)


def build_styled_table_html(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    numeric_cols: Optional[set[int]] = None,
    mono_cols: Optional[set[int]] = None,
    max_height: Optional[int] = None,
) -> str:
    """Формирует чистую HTML-таблицу с липкой шапкой, tabular-nums и экранированием данных.

    В `headers` допускаются безопасные научные теги (`<sub>`, `<sup>`, `<i>`),
    а все значения ячеек `rows` строго экранируются через `html.escape`.
    """
    num_set = numeric_cols or set()
    mono_set = mono_cols or set()

    th_cells: list[str] = []
    for idx, hdr in enumerate(headers):
        cls = ' class="rp-num"' if idx in num_set else ""
        th_cells.append(f"<th{cls}>{hdr}</th>")

    body_rows: list[str] = []
    for row in rows:
        td_cells: list[str] = []
        for idx, val in enumerate(row):
            if idx in num_set:
                cls = ' class="rp-num"'
            elif idx in mono_set:
                cls = ' class="rp-mono-col"'
            else:
                cls = ""
            td_cells.append(f"<td{cls}>{html.escape(str(val))}</td>")
        body_rows.append(f"<tr>{''.join(td_cells)}</tr>")

    style_attr = f' style="max-height:{int(max_height)}px;"' if max_height else ""
    return (
        f'<div class="rp-table-wrap"{style_attr}>'
        f'<table class="rp-table">'
        f"<thead><tr>{''.join(th_cells)}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table>"
        f"</div>"
    )


def render_styled_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    numeric_cols: Optional[set[int]] = None,
    mono_cols: Optional[set[int]] = None,
    max_height: Optional[int] = None,
) -> str:
    """Рендерит нативную стилизованную таблицу Diffracta (адаптивную под тёмную и светлую темы)."""
    table_html = build_styled_table_html(
        headers=headers,
        rows=rows,
        numeric_cols=numeric_cols,
        mono_cols=mono_cols,
        max_height=max_height,
    )
    st.markdown(table_html, unsafe_allow_html=True)
    return table_html


def _render_kpi_card(
    label: str,
    badge_html: str,
    value_html: str,
    sub_main: str,
    sub_muted: str = "",
    label_html: Optional[str] = None,
) -> None:
    rendered_label = label_html if label_html is not None else html.escape(label)
    muted_block = f'<div class="rp-kpi-sub-muted">{sub_muted}</div>' if sub_muted else ""
    st.markdown(
        f"""
        <div class="rp-kpi-card">
            <div class="rp-kpi-top">
                <div class="rp-kpi-label">{rendered_label}</div>
                <div>{badge_html}</div>
            </div>
            <div class="rp-kpi-value">{value_html}</div>
            <div>
                <div class="rp-kpi-sub-main">{sub_main}</div>
                {muted_block}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(
    current: Optional[RefinementResult],
    previous: Optional[RefinementResult],
    issues: list[DiagnosticIssue],
    data: Optional[DiffractionData] = None,
    phase_names: Optional[list[str]] = None,
    theme: str = "dark",
) -> None:
    """Рендерит верхний ряд из 4 KPI-карточек в эталонной композиции shadcn Dashboard."""
    c1, c2, c3, c4 = st.columns(4, gap="medium")

    if current is None:
        n_pts = f"{data.num_points}" if data is not None else "—"
        range_str = (
            f"2θ: {data.two_theta_min:.2f}° – {data.two_theta_max:.2f}°"
            if data is not None
            else "Загрузите дифрактограмму"
        )
        n_ph = len(phase_names) if phase_names is not None else 0
        ph_str = ", ".join(phase_names) if phase_names else "фазы не добавлены"
        with c1:
            _render_kpi_card(
                "R_wp (профильный)",
                severity_badge_html("NEUTRAL", "Ожидание", theme=theme),
                "—",
                "Запустите шаг уточнения",
                "Профильный фактор невязки",
                label_html="R<sub>wp</sub> (профильный)",
            )
        with c2:
            _render_kpi_card(
                "GOF / χ²",
                severity_badge_html("NEUTRAL", f"{n_pts} точек" if data else "Нет данных", theme=theme),
                "—",
                html.escape(range_str),
                "Статистическая оценка согласия",
            )
        with c3:
            _render_kpi_card(
                "Фазы в проекте",
                severity_badge_html("INFO" if n_ph else "NEUTRAL", f"{n_ph} акт.", theme=theme),
                f"{n_ph}",
                html.escape(ph_str),
                "Кристаллические модели .cif",
            )
        with c4:
            _render_kpi_card(
                "Научный критик",
                severity_badge_html("OK" if data else "NEUTRAL", "Готово" if data else "Нет данных", theme=theme),
                "Готов" if data else "—",
                "Выберите параметры в сайдбаре",
                "Физический аудит шага",
            )
        return

    m = current.metrics
    # 1. Карточка R_wp
    with c1:
        rwp_str = f"{m.rwp:.2f}%" if m.rwp is not None else "—"
        if (
            previous is not None
            and m.rwp is not None
            and previous.metrics.rwp is not None
        ):
            diff = m.rwp - previous.metrics.rwp
            if diff <= -0.005:
                rwp_badge = severity_badge_html("OK", f"↓ {diff:+.2f}%", theme=theme)
            elif diff >= 0.005:
                rwp_badge = severity_badge_html("ERROR", f"↑ {diff:+.2f}%", theme=theme)
            else:
                rwp_badge = severity_badge_html("NEUTRAL", "±0.00%", theme=theme)
        else:
            rwp_badge = severity_badge_html("NEUTRAL", "Базовый шаг", theme=theme)
        rp_str = f"R<sub>p</sub> = {m.rp:.2f}%" if m.rp is not None else "R<sub>p</sub> = —"
        _render_kpi_card(
            "R_wp (профильный)",
            rwp_badge,
            rwp_str,
            rp_str,
            f"Шаг #{current.step_id} · {html.escape(current.mode.upper())}",
            label_html="R<sub>wp</sub> (профильный)",
        )

    # 2. Карточка GOF / chi2 + сходимость Max shift/ESD
    with c2:
        gof_str = f"{m.gof:.2f}" if m.gof is not None else "—"
        chi2_str = f"χ² = {m.chi2:.2f}" if m.chi2 is not None else "χ² = —"
        rexp_str = f"R<sub>exp</sub> = {m.rexp:.2f}%" if m.rexp is not None else "R<sub>exp</sub> = —"
        if m.max_shift_esd is not None:
            is_conv = bool(m.converged and abs(m.max_shift_esd) <= 0.1)
            c2_badge = severity_badge_html(
                "OK" if is_conv else "WARNING",
                "Сошлось" if is_conv else f"Δ/σ={abs(m.max_shift_esd):.2f}",
                theme=theme,
            )
            c2_sub_main = f"{chi2_str} · {rexp_str}"
            c2_sub_muted = f"Max Δ/σ = {abs(m.max_shift_esd):.3f} · N<sub>vars</sub> = {m.n_vars}"
        else:
            c2_badge = severity_badge_html("NEUTRAL", chi2_str, theme=theme)
            c2_sub_main = rexp_str
            c2_sub_muted = f"Параметров (N<sub>vars</sub>): {m.n_vars}"
        _render_kpi_card(
            "GOF / χ²",
            c2_badge,
            gof_str,
            c2_sub_main,
            c2_sub_muted,
        )

    # 3. Карточка Параметры / Фазы
    with c3:
        active_phases = [ph for ph in current.phases.values() if ph.active]
        if not active_phases:
            _render_kpi_card(
                "Параметры / Фазы",
                severity_badge_html("WARNING", "0 фаз", theme=theme),
                "0",
                "Включите хотя бы одну фазу",
                "Шаг 2: Фазы и ячейка",
            )
        elif len(active_phases) == 1:
            ph = active_phases[0]
            c = ph.cell
            size_nm = ph.size.value * 1000.0
            size_esd_nm = ph.size.esd * 1000.0 if (ph.size.refined and ph.size.esd) else None
            size_fmt = format_val_esd(size_nm, size_esd_nm, fixed_suffix=not ph.size.refined, fixed_decimals=1)
            laue_norm = str(c.crystal_system or "").strip().lower().replace("-", "")
            is_cubic = laue_norm in ("m3", "m3m", "cubic")
            if is_cubic:
                a_esd = c.a.esd if (c.a.refined and c.a.esd) else None
                a_fmt = format_val_esd(c.a.value, a_esd, fixed_suffix=not c.a.refined)
                _render_kpi_card(
                    f"Ячейка a ({ph.name})",
                    severity_badge_html("NEUTRAL", ph.space_group, theme=theme),
                    f"{html.escape(a_fmt)} Å",
                    f"ОКР = {html.escape(size_fmt)} нм",
                    f"Zero = {current.zero.value:+.3f}°",
                    label_html=f"Ячейка <i>a</i> ({html.escape(ph.name)})",
                )
            else:
                v_esd = c.volume.esd if (c.volume.refined and c.volume.esd) else None
                v_fmt = format_val_esd(
                    c.volume.value, v_esd, fixed_suffix=not c.volume.refined, fixed_decimals=2
                )
                _render_kpi_card(
                    f"Объём V ({ph.name})",
                    severity_badge_html("NEUTRAL", ph.space_group, theme=theme),
                    f"{html.escape(v_fmt)} Å³",
                    f"<i>a</i>={c.a.value:.3f} · <i>b</i>={c.b.value:.3f} · <i>c</i>={c.c.value:.3f} Å",
                    f"ОКР = {html.escape(size_fmt)} нм · Zero = {current.zero.value:+.3f}°",
                    label_html=f"Объём <i>V</i> ({html.escape(ph.name)})",
                )
        else:
            if current.mode == "lebail" or any(ph.lebail for ph in active_phases):
                _render_kpi_card(
                    "Фазы (Le Bail)",
                    severity_badge_html("INFO", f"{len(active_phases)} фаз", theme=theme),
                    f"{len(active_phases)} фаз",
                    "QPA недоступен в режиме Le Bail",
                    f"Zero = {current.zero.value:+.3f}°",
                )
            else:
                qpa_parts = []
                for ph in active_phases[:3]:
                    if ph.weight_fraction_pct is not None:
                        qpa_parts.append(f"{ph.name}: {ph.weight_fraction_pct:.1f}%")
                main_qpa = html.escape(" / ".join(qpa_parts[:2])) if qpa_parts else "QPA недоступен"
                sub_qpa = (
                    html.escape(" · ".join(qpa_parts[2:]))
                    if len(qpa_parts) > 2
                    else ("Количественный фазовый анализ" if qpa_parts else "Проверьте вкладку Критика")
                )
                _render_kpi_card(
                    "Фазовый состав (QPA)",
                    severity_badge_html("NEUTRAL" if qpa_parts else "WARNING", f"{len(active_phases)} фаз", theme=theme),
                    main_qpa,
                    sub_qpa,
                    f"Zero = {current.zero.value:+.3f}°",
                )

    # 4. Карточка Научный критик
    with c4:
        n_err = sum(1 for i in issues if i.severity == DiagnosticSeverity.ERROR)
        n_warn = sum(1 for i in issues if i.severity == DiagnosticSeverity.WARNING)
        n_info = sum(1 for i in issues if i.severity == DiagnosticSeverity.INFO)

        if n_err > 0:
            badge = severity_badge_html("ERROR", f"{n_err} ошиб.", theme=theme)
            val = f"{n_err} ошиб."
            sub_main = f"Предупреждений: {n_warn} · Подсказок: {n_info}"
            sub_muted = "Рекомендуется откат шага"
        elif n_warn > 0:
            badge = severity_badge_html("WARNING", f"{n_warn} пред.", theme=theme)
            val = f"{n_warn} пред."
            sub_main = f"Подсказок: {n_info} · Ошибок: 0"
            sub_muted = "Проверьте вкладку Критика"
        elif n_info > 0:
            badge = severity_badge_html("INFO", f"{n_info} подск.", theme=theme)
            val = "Норма"
            sub_main = f"Подсказок: {n_info}"
            sub_muted = "Критических отклонений нет"
        else:
            badge = severity_badge_html("OK", "Чисто", theme=theme)
            val = "Чисто"
            sub_main = "0 ошибок · 0 предупреждений"
            sub_muted = "Физических аномалий нет"
        _render_kpi_card("Научный критик", badge, val, sub_main, sub_muted)


def render_diagnostic_card(issue: DiagnosticIssue, theme: str = "dark") -> None:
    """Отображает минималистичную карточку диагностического сообщения со статус-точкой."""
    sev = issue.severity.value
    meta = get_status_meta(sev)
    badge = severity_badge_html(sev, meta["label"], theme=theme)
    st.markdown(
        f"""
        <div class="rp-diag-card">
            <div class="rp-diag-header">
                {badge}
                <span class="rp-diag-title-text">{format_scientific_html(issue.title)}</span>
            </div>
            <div class="rp-diag-body">{format_scientific_html(issue.explanation)}</div>
            <div class="rp-diag-rec"><b>Рекомендация:</b> {format_scientific_html(issue.recommendation)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_diagnostics_panel(
    issues: list[DiagnosticIssue],
    can_rollback: bool,
    key_prefix: str = "diag",
    theme: str = "dark",
) -> bool:
    """Рендерит список карточек Критика. Возвращает True, если нажата кнопка Undo рядом с ERROR."""
    if not issues:
        st.info("Запустите первый шаг уточнения, чтобы получить аудит «Научного критика».")
        return False

    rollback_clicked = False
    for idx, issue in enumerate(issues):
        render_diagnostic_card(issue, theme=theme)
        if issue.severity == DiagnosticSeverity.ERROR and can_rollback:
            if st.button(
                "↩ Откатить шаг (Undo)",
                key=f"{key_prefix}_rollback_err_{idx}_{issue.code}",
                type="secondary",
            ):
                rollback_clicked = True
    return rollback_clicked


def render_atoms_editor(
    session: RietveldSession,
    phase_name: str,
    state_version: int,
    theme: str = "dark",
) -> bool:
    """Интерактивный редактор флагов атомов фазы с групповым U_iso и предохранителем для легких элементов.

    Возвращает True, если флаги атомов были изменены (индивидуально или группой).
    """
    atoms = session.get_atoms(phase_name)
    if not atoms:
        st.info(f"В фазе «{phase_name}» нет загруженных атомных позиций.")
        return False

    col_hdr, col_help1, col_help2 = st.columns([0.76, 0.12, 0.12], vertical_alignment="center")
    with col_hdr:
        st.markdown(f"**Атомная модель фазы `{phase_name}`** ({len(atoms)} позиций)")
    with col_help1:
        render_param_help("atom_xyz", label="XYZ ?")
    with col_help2:
        render_param_help("atom_uiso", label="Uiso ?")

    is_coupled_active = session.has_coupled_uiso_constraint(phase_name)
    had_equiv = is_coupled_active
    equiv_notice = st.session_state.pop("rp_atom_equiv_notice", None)
    if equiv_notice:
        st.info(equiv_notice)
    if is_coupled_active:
        st.markdown(
            f'{severity_badge_html("INFO", f"Активен связанный общий U_iso (Equiv) для {phase_name}", theme=theme)}',
            unsafe_allow_html=True,
        )

    # Групповое управление U_iso (аналог B_overall) и быстрая очистка флагов
    st.caption("Групповое уточнение тепловых факторов U_iso (аналог B_overall):")
    use_coupled = st.checkbox(
        "Связывать выбранные атомы одной переменной U_iso (ограничение Equiv)",
        value=is_coupled_active,
        key=f"chk_coupled_u_{phase_name}_v{state_version}",
    )

    g1, g2, g3, g4 = st.columns(4, gap="small")
    if g1.button(
        "Общий U_iso (Equiv)",
        key=f"btn_grp_u_equiv_{phase_name}_v{state_version}",
        type="secondary",
        width="stretch",
    ):
        session.set_group_uiso_refinement(phase_name, refine_u=True, coupled=True)
        session.save_state()
        return True
    if g2.button(
        "U_iso для всех атомов",
        key=f"btn_grp_u_all_{phase_name}_v{state_version}",
        type="secondary",
        width="stretch",
    ):
        session.set_group_uiso_refinement(phase_name, refine_u=True, coupled=use_coupled)
        session.save_state()
        return True
    if g3.button(
        "U_iso (тяж.)",
        key=f"btn_grp_u_heavy_{phase_name}_v{state_version}",
        type="secondary",
        width="stretch",
    ):
        session.set_group_uiso_refinement(phase_name, refine_u=True, heavy_only=True, coupled=use_coupled)
        session.save_state()
        return True
    if g4.button(
        "Снять все флаги",
        key=f"btn_grp_clear_{phase_name}_v{state_version}",
        type="secondary",
        width="stretch",
    ):
        session.clear_all_atom_refinements(phase_name)
        session.save_state()
        return True

    unique_elements = sorted({a.element for a in atoms if a.element})
    if len(unique_elements) > 1:
        ge1, ge2, ge3 = st.columns([0.52, 0.24, 0.24], vertical_alignment="bottom")
        selected_elems = ge1.multiselect(
            "Групповой U_iso по элементам",
            options=unique_elements,
            key=f"ms_elem_u_{phase_name}_v{state_version}",
        )
        if ge2.button(
            "Вкл. U_iso",
            key=f"btn_elem_u_on_{phase_name}_v{state_version}",
            disabled=not selected_elems,
            width="stretch",
        ):
            session.set_group_uiso_refinement(
                phase_name, refine_u=True, elements=selected_elems, coupled=use_coupled
            )
            session.save_state()
            return True
        if ge3.button(
            "Выкл. U_iso",
            key=f"btn_elem_u_off_{phase_name}_v{state_version}",
            disabled=not selected_elems,
            width="stretch",
        ):
            session.set_group_uiso_refinement(
                phase_name, refine_u=False, elements=selected_elems, coupled=False
            )
            session.save_state()
            return True

    rows = []
    for a in atoms:
        flags = a.refine_flags.upper()
        x_esd = a.x_esd if ("X" in flags or a.x_esd) else None
        y_esd = a.y_esd if ("X" in flags or a.y_esd) else None
        z_esd = a.z_esd if ("X" in flags or a.z_esd) else None
        f_esd = a.frac_esd if ("F" in flags or a.frac_esd) else None
        u_esd = a.u_iso_esd if ("U" in flags or a.u_iso_esd) else None
        b_esd = (EIGHT_PI_SQ * float(u_esd)) if (u_esd is not None and float(u_esd) > 0.0) else None
        rows.append(
            {
                "Метка": a.label,
                "Элемент": a.element,
                "x": format_val_esd(a.x, x_esd, fixed_decimals=5),
                "y": format_val_esd(a.y, y_esd, fixed_decimals=5),
                "z": format_val_esd(a.z, z_esd, fixed_decimals=5),
                "frac": format_val_esd(a.frac, f_esd, fixed_decimals=4),
                "U_iso (Å²)": format_val_esd(a.u_iso, u_esd, fixed_decimals=4),
                "B_iso (Å²)": format_val_esd(a.b_iso, b_esd, fixed_decimals=2),
                "Тип": a.adp_type,
                "XYZ": "X" in flags,
                "U_iso": "U" in flags,
                "Frac": "F" in flags,
            }
        )

    df = pd.DataFrame(rows)
    edited = st.data_editor(
        df,
        width="stretch",
        hide_index=True,
        disabled=["Метка", "Элемент", "x", "y", "z", "frac", "U_iso (Å²)", "B_iso (Å²)", "Тип"],
        column_config={
            "x": st.column_config.TextColumn("x"),
            "y": st.column_config.TextColumn("y"),
            "z": st.column_config.TextColumn("z"),
            "frac": st.column_config.TextColumn("frac"),
            "U_iso (Å²)": st.column_config.TextColumn("U_iso (Å²)"),
            "B_iso (Å²)": st.column_config.TextColumn("B_iso (Å²)"),
            "XYZ": st.column_config.CheckboxColumn("Уточн. XYZ"),
            "U_iso": st.column_config.CheckboxColumn("Уточн. U_iso"),
            "Frac": st.column_config.CheckboxColumn("Уточн. Frac"),
        },
        key=f"atoms_editor_{phase_name}_v{state_version}",
    )

    # Предохранитель: сразу проверяем выбранные для XYZ легкие атомы (C, N, O, H...)
    xyz_selected = edited[edited["XYZ"] == True]  # noqa: E712
    if not xyz_selected.empty:
        risky_input = [
            {"label": str(r["Метка"]), "element": str(r["Элемент"])}
            for _, r in xyz_selected.iterrows()
        ]
        light_warning = check_light_atom_xyz_risk(risky_input)
        if light_warning is not None:
            render_diagnostic_card(light_warning, theme=theme)

    if any(a.adp_type == "A" for a in atoms):
        st.caption(
            "Примечание: часть атомов задана анизотропно (`Тип = A`). При включении флага «Уточн. U_iso» "
            "атом автоматически переводится в изотропный режим (`A → I`) с сохранением эквивалентного U_eq."
        )

    orig_flags_by_label = {
        a.label: (
            "X" in a.refine_flags.upper(),
            "U" in a.refine_flags.upper(),
            "F" in a.refine_flags.upper(),
        )
        for a in atoms
    }

    if st.button(
        "Применить флаги атомов в проект",
        key=f"btn_apply_atoms_{phase_name}_v{state_version}",
        type="secondary",
    ):
        any_changed = False
        for _, row in edited.iterrows():
            lbl = str(row["Метка"])
            new_triple = (bool(row["XYZ"]), bool(row["U_iso"]), bool(row["Frac"]))
            if orig_flags_by_label.get(lbl) == new_triple:
                continue
            session.set_atom_refinement(
                phase_name=phase_name,
                atom_label=lbl,
                refine_xyz=new_triple[0],
                refine_u=new_triple[1],
                refine_frac=new_triple[2],
            )
            any_changed = True
        if any_changed:
            session.save_state()
        if had_equiv and not session.has_coupled_uiso_constraint(phase_name):
            st.session_state["rp_atom_equiv_notice"] = (
                f"Снятие флага U_iso у части атомов фазы «{phase_name}» автоматически "
                "разорвало связанное ограничение Equiv (общий U_iso), чтобы избежать конфликта "
                "ограничений GSAS-II. При необходимости включите «Общий U_iso (Equiv)» заново."
            )
        st.success("Флаги уточнения атомов обновлены. Нажмите «▸ Запустить уточнение» в сайдбаре.")
        return True
    return False


def render_results_and_phases_tab(
    session: RietveldSession,
    result: Optional[RefinementResult],
    issues: Optional[list[DiagnosticIssue]] = None,
) -> None:
    """Рендерит таблицу параметров val(esd), QPA и матрицу сильных корреляций."""
    if result is None:
        st.info("После запуска уточнения здесь появятся параметры в формате IUCr `val(esd)`, QPA и корреляции.")
        return

    sample_name = (
        session.diffraction_data.sample_name
        if session.diffraction_data is not None
        else None
    )
    radiation = resolve_session_radiation(session)
    rows = build_summary_rows(result, sample_name=sample_name, radiation=radiation)
    summary_table_rows = [[r.section, r.parameter, r.value_str, r.unit] for r in rows]

    col_left, col_right = st.columns([0.58, 0.42], gap="medium")
    with col_left:
        st.markdown("**Сводка параметров (стандарт IUCr `val(esd)`)**")
        render_styled_table(
            headers=["Раздел", "Параметр", "Значение (ESD)", "Единицы"],
            rows=summary_table_rows,
            numeric_cols={2},
            max_height=420,
        )

    with col_right:
        phase_name_map = {ph.phase_id: ph.name for ph in result.phases.values()}
        is_lebail_mode = result.mode == "lebail" or any(ph.lebail for ph in result.phases.values() if ph.active)
        if is_lebail_mode:
            st.markdown("**Активные фазы (режим Le Bail)**")
            st.info(
                "В режиме **Le Bail** структурные амплитуды не моделируются — уточняются только параметры "
                "элементарной ячейки и профиля. Массовые доли (QPA), R_F и R_F² в этом режиме не определены."
            )
        else:
            st.markdown("**Количественный фазовый анализ (QPA)**")
            if getattr(result, "qpa_error", None):
                st.warning(f"QPA недоступен: {result.qpa_error}")
        qpa_table_rows: list[list[Any]] = []
        for ph in result.phases.values():
            if not ph.active:
                continue
            wt_esd = (
                ph.weight_fraction_esd_pct
                if (ph.weight_fraction_esd_pct and ph.weight_fraction_esd_pct > 0)
                else None
            )
            wt_str = (
                format_val_esd(ph.weight_fraction_pct, wt_esd, fixed_decimals=2)
                if ph.weight_fraction_pct is not None
                else "—"
            )
            qpa_table_rows.append(
                [
                    ph.name,
                    ph.space_group,
                    wt_str,
                    f"{ph.rf:.2f}" if ph.rf is not None else "—",
                    f"{ph.rf2:.2f}" if ph.rf2 is not None else "—",
                    len(ph.reflections),
                ]
            )
        if qpa_table_rows:
            render_styled_table(
                headers=[
                    "Фаза",
                    "Пр. группа",
                    "Массовая доля (wt.%)",
                    "R<sub>F</sub> (%)",
                    "R<sub>F</sub>² (%)",
                    "Рефлексов",
                ],
                rows=qpa_table_rows,
                numeric_cols={2, 3, 4, 5},
                mono_cols={1},
            )

        st.markdown("**Сильные корреляции (|r| > 0.85)**")
        if result.high_correlations:
            corr_table_rows = [
                [
                    humanize_gsas_param(c.var1, phase_name_map),
                    humanize_gsas_param(c.var2, phase_name_map),
                    f"{c.correlation:+.3f}",
                ]
                for c in result.high_correlations
            ]
            render_styled_table(
                headers=["Параметр 1", "Параметр 2", "<i>r</i>"],
                rows=corr_table_rows,
                numeric_cols={2},
            )
        else:
            st.success("Корреляций с |r| > 0.85 не обнаружено.")

    if result.mode == "lebail":
        atom_rows = []
        st.info("В режиме **Le Bail** атомные координаты и тепловые факторы не уточняются и не включаются в отчёт.")
    else:
        atom_rows = build_atoms_rows(result, active_only=True)
        if atom_rows:
            st.markdown("**Атомные координаты и тепловые параметры (стандарт IUCr `val(esd)`)**")
            atoms_table_rows = [
                [
                    r.phase,
                    r.label,
                    r.element,
                    r.mult,
                    r.x_str,
                    r.y_str,
                    r.z_str,
                    r.frac_str,
                    r.u_iso_str,
                    r.b_iso_str,
                    r.adp_type,
                    r.refine_flags or "fix",
                ]
                for r in atom_rows
            ]
            render_styled_table(
                headers=[
                    "Фаза",
                    "Атом",
                    "Элем.",
                    "Кратн.",
                    "<i>x</i>",
                    "<i>y</i>",
                    "<i>z</i>",
                    "frac",
                    "U<sub>iso</sub>/U<sub>eq</sub> (Å²)",
                    "B<sub>iso</sub> (Å²)",
                    "ADP",
                    "Флаги",
                ],
                rows=atoms_table_rows,
                numeric_cols={3, 4, 5, 6, 7, 8, 9},
                mono_cols={1, 10, 11},
                max_height=380,
            )

    st.divider()
    st.markdown("**Быстрая выгрузка сводки**")
    if bool(st.session_state.get("rp_result_stale", False)):
        st.warning(
            "Модель изменена после последнего расчёта — быстрая выгрузка заблокирована до повторного "
            "запуска уточнения («▸ Запустить уточнение»)."
        )
        return

    cache_key = (
        session.session_name,
        int(result.step_id),
        int(st.session_state.get("rp_state_version", 0)),
    )
    quick = st.session_state.get("rp_quick_report_cache")
    if not isinstance(quick, dict) or quick.get("key") != cache_key:
        exp_cache = st.session_state.get("rp_export_cache")
        cached_html = (
            exp_cache.get("report_html")
            if (
                isinstance(exp_cache, dict)
                and exp_cache.get("report_html")
                and isinstance(exp_cache.get("settings_key"), tuple)
                and exp_cache["settings_key"][:2] == (session.session_name, int(result.step_id))
            )
            else None
        )
        quick = {
            "key": cache_key,
            "summary_csv": export_summary_csv(rows),
            "report_html": cached_html,
            "fit_curves_csv": export_fit_curves_csv(result),
        }
        st.session_state["rp_quick_report_cache"] = quick

    q1, q2, q3 = st.columns(3, gap="small")
    q1.download_button(
        "Сводка CSV",
        quick["summary_csv"],
        file_name="summary.csv",
        mime="text/csv",
        key="dl_quick_summary_csv",
        width="stretch",
    )
    with q2:
        if quick.get("report_html"):
            st.download_button(
                "Отчёт HTML",
                quick["report_html"],
                file_name="report.html",
                mime="text/html",
                key="dl_quick_report_html",
                width="stretch",
            )
        else:
            if st.button(
                "Сформировать HTML-отчёт",
                key="btn_gen_quick_report_html",
                type="secondary",
                width="stretch",
            ):
                exp_cache = st.session_state.get("rp_export_cache")
                png_bytes = exp_cache.get("png") if isinstance(exp_cache, dict) else None
                quick["report_html"] = export_analysis_report_html(
                    session,
                    result,
                    issues=issues,
                    plot_png_bytes=png_bytes,
                    dpi=300,
                    style="iucr",
                    summary_rows=rows,
                    atom_rows=atom_rows,
                    radiation=radiation,
                )
                st.session_state["rp_quick_report_cache"] = quick
                st.rerun()
    q3.download_button(
        "Кривые CSV",
        quick["fit_curves_csv"],
        file_name="fit_curves.csv",
        mime="text/csv",
        key="dl_quick_fit_curves_csv",
        width="stretch",
    )


def render_phase_screening_and_texture_tab(
    session: RietveldSession,
    result: Optional[RefinementResult],
    peaks: list[ExperimentalPeak],
    state_version: int = 0,
) -> bool:
    """Рендерит вкладку поиска пиков эксперимента (2θ/d/I_rel) и диагностики текстуры (Fo²/Fc²).

    Возвращает True, если пользователь применил ось [h k l] для March–Dollase.
    """
    if session.diffraction_data is None:
        st.info(
            "Загрузите экспериментальную дифрактограмму на Шаге 1, чтобы выполнить поиск пиков "
            "и проверить покрытие подключёнными фазами."
        )
        return False

    col_peaks, col_tex = st.columns([0.52, 0.48], gap="medium")

    with col_peaks:
        st.markdown("**Поиск пиков эксперимента и фазовый скрининг**")
        if "pk_prom_sigma" not in st.session_state:
            st.session_state["pk_prom_sigma"] = 5.0
        if "pk_match_tol" not in st.session_state:
            st.session_state["pk_match_tol"] = 0.25
        c_p1, c_p2, c_p3 = st.columns([0.34, 0.34, 0.32], vertical_alignment="bottom")
        with c_p1:
            st.number_input(
                "Порог пиков (σ)",
                min_value=2.0,
                max_value=20.0,
                step=0.5,
                format="%.1f",
                key="pk_prom_sigma",
            )
        with c_p2:
            st.number_input(
                "Окно сопост. (°)",
                min_value=0.05,
                max_value=1.0,
                step=0.05,
                format="%.2f",
                key="pk_match_tol",
            )
        with c_p3:
            only_unindexed = st.checkbox(
                "Только непокрытые",
                value=False,
                key="pk_only_unindexed",
            )

        n_total = len(peaks)
        n_unidx = sum(1 for p in peaks if p.unindexed)
        n_cov = n_total - n_unidx
        st.caption(
            f"Найдено пиков: `{n_total}` · Покрыто фазами: `{n_cov}` · Не индексировано: `{n_unidx}`"
        )

        shown_peaks = [p for p in peaks if p.unindexed] if only_unindexed else peaks
        if shown_peaks:
            peak_table_rows = [
                [
                    f"{p.two_theta:.3f}",
                    f"{p.d_spacing:.4f}",
                    f"{p.rel_intensity_pct:.1f}",
                    f"{p.intensity:.1f}",
                    ", ".join(p.matched_phases) if p.matched_phases else "—",
                    "Не индексирован" if p.unindexed else "Покрыт",
                ]
                for p in shown_peaks
            ]
            render_styled_table(
                headers=["2θ (°)", "<i>d</i> (Å)", "I<sub>rel</sub> (%)", "I<sub>obs</sub>", "Фазы", "Статус"],
                rows=peak_table_rows,
                numeric_cols={0, 1, 2, 3},
                max_height=340,
            )
        else:
            st.info(
                "Нет непокрытых пиков в текущем окне допуска."
                if only_unindexed and n_total > 0
                else "Значимые пики при текущем пороге σ не найдены."
            )

        st.download_button(
            "Скачать peaks.csv",
            data=export_peaks_csv(peaks),
            file_name="peaks.csv",
            mime="text/csv",
            key="dl_peaks_csv",
            disabled=(len(peaks) == 0),
        )

    with col_tex:
        st.markdown("**Диагностика текстуры по рефлексам (h k l)**")
        if result is None:
            st.info(
                "Выполните хотя бы один шаг уточнения, чтобы сравнить экспериментальные и расчётные "
                "интенсивности Fo² и Fc² и подобрать ось March–Dollase."
            )
            return False

        active_phases = [ph for ph in result.phases.values() if ph.active]
        if not active_phases:
            st.info("В текущем проекте нет активных кристаллических фаз.")
            return False

        if len(active_phases) == 1:
            sel_ph = active_phases[0]
        else:
            sel_name = st.selectbox(
                "Фаза для анализа рефлексов",
                options=[ph.name for ph in active_phases],
                key=f"sel_tex_phase_v{state_version}",
            )
            sel_ph = next(ph for ph in active_phases if ph.name == sel_name)

        if result.mode == "lebail" or sel_ph.lebail:
            st.info(
                f"Фаза «{sel_ph.name}» рассчитана в режиме **Le Bail**: расчётные структурные амплитуды "
                "Fc² не моделируются, поэтому диагностика текстуры по отношению Fo²/Fc² неприменима. "
                "Переключите режим на **Полный Ритвельд** и повторите расчёт для анализа текстуры."
            )
            return False

        tex = analyze_reflection_texture(sel_ph.reflections, top_n=25)
        if not tex.strongest_reflections:
            st.info(
                f"Для фазы «{sel_ph.name}» отсутствуют значения Fo²/Fc² "
                "(в режиме Le Bail расчётные структурные факторы Fc² не вычисляются)."
            )
            return False

        st.caption(
            f"Медиана Fo²/Fc² = `{tex.median_ratio:.3f}` · "
            f"Разброс (max/min) = `{tex.spread_factor:.2f}×` · "
            f"Текущая March–Dollase: `{sel_ph.march_dollase_hkl}` (`MD = {sel_ph.march_dollase.value:.3f}`)"
        )
        if tex.texture_suspected and not sel_ph.march_dollase.refined:
            st.warning(
                f"Обнаружен выраженный разброс Fo²/Fc² ({tex.spread_factor:.1f}×). "
                "Проверьте усиленные/ослабленные рефлексы и рассмотрите включение March–Dollase."
            )

        tex_table_rows = [
            [
                r.hkl_str,
                f"{r.two_theta:.3f}",
                f"{r.d_spacing:.4f}",
                r.mult,
                f"{r.f_obs_sq:.1f}",
                f"{r.f_calc_sq:.1f}",
                f"{r.norm_ratio:.3f}",
            ]
            for r in tex.strongest_reflections
        ]
        render_styled_table(
            headers=[
                "(<i>h k l</i>)",
                "2θ (°)",
                "<i>d</i> (Å)",
                "Кратн.",
                "F<sub>o</sub>²",
                "F<sub>c</sub>²",
                "F<sub>o</sub>²/F<sub>c</sub>² (норм.)",
            ],
            rows=tex_table_rows,
            numeric_cols={1, 2, 3, 4, 5, 6},
            mono_cols={0},
            max_height=290,
        )

        with st.expander("Наиболее усиленные и ослабленные рефлексы", expanded=False):
            c_enh, c_sup = st.columns(2)
            with c_enh:
                st.caption("Усиленные (норм. Fo²/Fc² > 1)")
                for r in tex.top_enhanced[:5]:
                    st.text(f"{r.hkl_str:12s} 2θ={r.two_theta:5.2f}°  ×{r.norm_ratio:.2f}")
            with c_sup:
                st.caption("Ослабленные (норм. Fo²/Fc² < 1)")
                for r in tex.top_suppressed[:5]:
                    st.text(f"{r.hkl_str:12s} 2θ={r.two_theta:5.2f}°  ×{r.norm_ratio:.2f}")

        axes_options: list[tuple[int, int, int]] = []
        seen_ax: set[tuple[int, int, int]] = set()
        for ax in tex.candidate_axes + [
            (r.h, r.k, r.l) for r in tex.strongest_reflections[:6]
        ]:
            if ax != (0, 0, 0) and ax not in seen_ax:
                seen_ax.add(ax)
                axes_options.append(ax)

        if axes_options:
            c_ax, c_btn = st.columns([0.46, 0.54], vertical_alignment="bottom")
            with c_ax:
                chosen_axis = st.selectbox(
                    "Ось [h k l] для March–Dollase",
                    options=axes_options,
                    format_func=lambda ax: f"[{ax[0]} {ax[1]} {ax[2]}]",
                    key=f"sel_md_axis_{sel_ph.name}_v{state_version}",
                )
            with c_btn:
                if st.button(
                    f"Применить ось [{chosen_axis[0]} {chosen_axis[1]} {chosen_axis[2]}] для March–Dollase",
                    key=f"btn_apply_md_axis_{sel_ph.name}_v{state_version}",
                    type="secondary",
                    width="stretch",
                ):
                    session.set_preferred_orientation(
                        phase_name=sel_ph.name,
                        refine=True,
                        hkl=chosen_axis,
                    )
                    session.save_state()
                    return True

    return False


def render_history_and_glossary_tab(session: Optional[RietveldSession]) -> Optional[int]:
    """Рендерит журнал чекпоинтов (Undo) и интерактивный поиск по научному справочнику.

    Возвращает step_id для отката, если нажата кнопка отката к конкретному шагу.
    """
    col_hist, col_glos = st.columns([0.46, 0.54], gap="medium")
    rollback_target: Optional[int] = None

    with col_hist:
        st.markdown("**История шагов (Checkpoints / Undo)**")
        if session is None or session.gpx is None:
            st.info("Загрузите данные, чтобы начать запись истории шагов `.gpx`.")
        else:
            history = session.get_history()
            if not history:
                st.info("История шагов пуста.")
            else:
                for rec in reversed(history):
                    rwp_txt = f"{rec.rwp:.2f}%" if rec.rwp is not None else "—"
                    gof_txt = f"{rec.gof:.2f}" if rec.gof is not None else "—"
                    c_info, c_btn = st.columns([0.74, 0.26], vertical_alignment="center")
                    with c_info:
                        st.markdown(
                            f"**Шаг {rec.step_id}:** {rec.description}  \n"
                            f"`R_wp={rwp_txt}` · `GOF={gof_txt}` · {rec.timestamp}"
                        )
                    with c_btn:
                        is_latest = rec.step_id == history[-1].step_id
                        if st.button(
                            "Текущий" if is_latest else "↩ Откат",
                            key=f"hist_rollback_{rec.step_id}",
                            disabled=is_latest,
                            width="stretch",
                        ):
                            rollback_target = rec.step_id
                    st.divider()

    with col_glos:
        st.markdown("**Научный справочник по PXRD и уточнению Ритвельда**")
        query = st.text_input(
            "Поиск по терминам (например: Zero, Size, Transparency, Damping, R_wp)",
            key="glossary_search_query",
        ).strip().lower()

        stages = ["Все разделы"] + list(dict.fromkeys(e.stage for e in GLOSSARY.values()))
        selected_stage = st.selectbox("Раздел справочника", stages, key="glossary_stage_filter")

        matched = 0
        for key, entry in GLOSSARY.items():
            if selected_stage != "Все разделы" and entry.stage != selected_stage:
                continue
            haystack = " ".join(
                [key, entry.title, entry.symbol, entry.physics, entry.visual_cue, entry.when_to_refine, entry.risks_and_correlations]
            ).lower()
            if query and query not in haystack:
                continue
            matched += 1
            with st.expander(f"{entry.title} — `{entry.symbol}`", expanded=bool(query)):
                _render_glossary_card_body(entry)

        if matched == 0:
            st.warning("По вашему запросу термины не найдены.")

    return rollback_target
