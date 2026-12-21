"""Интерактивные графики Plotly для Diffracta с адаптацией под тёмную и светлую темы."""

from __future__ import annotations

from typing import Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.dron_parser import DiffractionData
from core.gsas_engine import BraggReflection, RefinementResult
from core.phase_analysis import ExperimentalPeak

# Палитры штрихов Брэгга по фазам для тёмной и светлой тем Diffracta
PHASE_TICK_COLORS_BY_THEME: dict[str, tuple[str, ...]] = {
    "dark": ("#3898EC", "#F59E0B", "#A78BFA", "#10B981", "#F472B6", "#38BDF8"),
    "light": ("#1D78D1", "#D97706", "#7C3AED", "#059669", "#DB2777", "#0284C7"),
}
PHASE_TICK_COLORS: tuple[str, ...] = PHASE_TICK_COLORS_BY_THEME["dark"]

PLOT_PALETTES: dict[str, dict[str, str]] = {
    "dark": {
        "template": "plotly_dark",
        "paper_bg": "rgba(0,0,0,0)",
        "plot_bg": "rgba(0,0,0,0)",
        "grid": "#1E2635",
        "axis_line": "#293448",
        "text": "#94A3B8",
        "tick_text": "#64748B",
        "legend_bg": "rgba(0, 0, 0, 0)",
        "hover_bg": "#161C27",
        "hover_border": "#293448",
        "hover_text": "#F1F5F9",
        "obs_marker": "#E2E8F0",
        "obs_line": "rgba(226, 232, 240, 0.24)",
        "calc_line": "#F43F5E",
        "bkg_line": "#64748B",
        "diff_line": "#38BDF8",
        "zero_line": "#293448",
        "excluded_fill": "rgba(244, 63, 94, 0.14)",
        "excluded_line": "rgba(244, 63, 94, 0.42)",
        "crop_fill": "rgba(100, 116, 139, 0.18)",
    },
    "light": {
        "template": "plotly_white",
        "paper_bg": "rgba(0,0,0,0)",
        "plot_bg": "rgba(0,0,0,0)",
        "grid": "#E2E8F0",
        "axis_line": "#CBD5E1",
        "text": "#475569",
        "tick_text": "#64748B",
        "legend_bg": "rgba(255, 255, 255, 0)",
        "hover_bg": "#FFFFFF",
        "hover_border": "#CBD5E1",
        "hover_text": "#0F172A",
        "obs_marker": "#0F172A",
        "obs_line": "rgba(15, 23, 42, 0.22)",
        "calc_line": "#DC2626",
        "bkg_line": "#64748B",
        "diff_line": "#0284C7",
        "zero_line": "#CBD5E1",
        "excluded_fill": "rgba(220, 38, 38, 0.09)",
        "excluded_line": "rgba(220, 38, 38, 0.36)",
        "crop_fill": "rgba(148, 163, 184, 0.16)",
    },
}

SCALE_LABELS: dict[str, str] = {
    "linear": "Линейная",
    "sqrt": "√I",
    "log": "Log",
}


def _transform_intensity(values: np.ndarray, intensity_scale: str) -> np.ndarray:
    """Преобразует интенсивность согласно выбранной шкале (linear / sqrt / log)."""
    arr = np.asarray(values, dtype=np.float64)
    if intensity_scale == "sqrt":
        return np.sqrt(np.maximum(arr, 0.0))
    if intensity_scale == "log":
        finite_pos = arr[np.isfinite(arr) & (arr > 0.0)]
        if finite_pos.size == 0:
            floor = 1.0
        else:
            max_pos = float(np.max(finite_pos))
            min_pos = float(np.min(finite_pos))
            if max_pos <= 10.0:
                floor = max(1e-12, min(min_pos * 0.5, max_pos * 1e-6))
            else:
                floor = min(1.0, max(1e-12, min_pos * 0.5))
        return np.maximum(arr, floor)
    return arr


def _yaxis_title(intensity_scale: str) -> str:
    if intensity_scale == "sqrt":
        return "√I (имп.^½)"
    if intensity_scale == "log":
        return "Интенсивность, log (имп.)"
    return "Интенсивность (имп.)"


def _add_bragg_ticks_traces(
    fig: go.Figure,
    phase_items: list[tuple[str, list[BraggReflection]]],
    tick_colors: tuple[str, ...],
    row: int = 2,
    col: int = 1,
) -> tuple[list[float], list[str]]:
    """Добавляет цветные штрихи Брэгга по фазам на указанный сабплот."""
    y_tick_vals: list[float] = []
    y_tick_labels: list[str] = []
    total = len(phase_items)

    tick_size = 8.5 if total >= 4 else 10.0

    for idx, (ph_name, refls) in enumerate(phase_items):
        color = tick_colors[idx % len(tick_colors)]
        y_level = float(total - idx)
        y_tick_vals.append(y_level)
        short_lbl = f"{ph_name[:17]}…" if len(ph_name) > 18 else ph_name
        y_tick_labels.append(short_lbl)

        if refls:
            rx = [r.two_theta for r in refls]
            ry = [y_level] * len(refls)
            rcustom = [[ph_name, r.h, r.k, r.l, r.d_spacing] for r in refls]
            fig.add_trace(
                go.Scattergl(
                    x=rx,
                    y=ry,
                    customdata=rcustom,
                    mode="markers",
                    name=f"hkl: {ph_name}",
                    marker={
                        "symbol": "line-ns-open",
                        "size": tick_size,
                        "line": {"width": 1.4, "color": color},
                        "color": color,
                    },
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> | (%{customdata[1]} %{customdata[2]} %{customdata[3]})"
                        "<br>2θ = %{x:.3f}° | d = %{customdata[4]:.4f} Å<extra></extra>"
                    ),
                ),
                row=row,
                col=col,
            )

    return y_tick_vals, y_tick_labels


def _add_unindexed_peaks_trace(
    fig: go.Figure,
    unindexed_peaks: Optional[list[ExperimentalPeak]],
    scale_key: str,
    theme_key: str,
    row: Optional[int] = None,
    col: Optional[int] = None,
) -> None:
    """Подсвечивает непокрытые активными фазами пики эксперимента."""
    if not unindexed_peaks:
        return

    px = np.asarray([p.two_theta for p in unindexed_peaks], dtype=np.float64)
    raw_y = np.asarray([p.intensity for p in unindexed_peaks], dtype=np.float64)
    py = _transform_intensity(raw_y, scale_key)
    pcustom = [[float(p.intensity), float(p.d_spacing), float(p.rel_intensity_pct)] for p in unindexed_peaks]
    marker_color = "#F59E0B" if theme_key == "dark" else "#D97706"
    edge_color = "#18181B" if theme_key == "dark" else "#FFFFFF"

    trace = go.Scattergl(
        x=px,
        y=py,
        customdata=pcustom,
        mode="markers",
        name="Непокрытые пики",
        marker={
            "symbol": "triangle-down",
            "size": 9,
            "color": marker_color,
            "line": {"width": 1.0, "color": edge_color},
        },
        hovertemplate=(
            "<b>Неиндексированный пик</b>"
            "<br>2θ = %{x:.3f}° | d = %{customdata[1]:.4f} Å"
            "<br>I = %{customdata[0]:.1f} имп. (I_rel = %{customdata[2]:.1f}%)<extra></extra>"
        ),
    )
    if row is not None and col is not None:
        fig.add_trace(trace, row=row, col=col)
    else:
        fig.add_trace(trace)


def build_diffraction_figure(
    result: RefinementResult,
    intensity_scale: str = "linear",
    show_background: bool = True,
    height: int = 590,
    theme: str = "dark",
    excluded_regions: Optional[list[tuple[float, float]]] = None,
    unindexed_peaks: Optional[list[ExperimentalPeak]] = None,
) -> go.Figure:
    """Строит синхронизированный интерактивный график Ритвельда / Ле Беля.

    Полностью адаптирован к тёмной и светлой темам shadcn/ui и подсвечивает
    исключенные области 2theta полупрозрачными вертикальными полосами.
    """
    scale_key = intensity_scale.strip().lower()
    if scale_key not in SCALE_LABELS:
        raise ValueError(f"Неизвестная шкала интенсивности: {intensity_scale!r}")

    t_key = "light" if theme == "light" else "dark"
    pal = PLOT_PALETTES[t_key]
    tick_colors = PHASE_TICK_COLORS_BY_THEME[t_key]

    tth = np.asarray(result.two_theta, dtype=np.float64)
    y_obs_raw = np.asarray(result.y_obs, dtype=np.float64)
    y_calc_raw = np.asarray(result.y_calc, dtype=np.float64)
    y_bkg_raw = np.asarray(result.y_bkg, dtype=np.float64)
    y_diff = np.asarray(result.y_diff, dtype=np.float64)

    if tth.size == 0:
        raise ValueError("Пустой массив данных 2theta — невозможно построить график уточнения.")

    y_obs = _transform_intensity(y_obs_raw, scale_key)
    y_calc = _transform_intensity(y_calc_raw, scale_key)
    y_bkg = _transform_intensity(y_bkg_raw, scale_key)

    active_phases = [ph for ph in result.phases.values() if ph.active]
    n_phases = max(len(active_phases), 1)
    tick_frac = min(0.22, 0.09 + 0.028 * max(0, n_phases - 1))
    diff_frac = 0.22
    main_frac = round(1.0 - tick_frac - diff_frac, 4)
    eff_height = int(height) + max(0, n_phases - 3) * 26

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=[main_frac, tick_frac, diff_frac],
    )

    # 1. Верхняя панель: эксперимент, расчет, фон
    fig.add_trace(
        go.Scattergl(
            x=tth,
            y=y_obs,
            customdata=y_obs_raw,
            mode="markers+lines",
            name="Y_obs",
            marker={"color": pal["obs_marker"], "size": 3.2, "opacity": 0.80},
            line={"color": pal["obs_line"], "width": 0.8},
            hovertemplate="2θ = %{x:.4f}°<br>Y_obs = %{customdata:.1f} имп.<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scattergl(
            x=tth,
            y=y_calc,
            customdata=y_calc_raw,
            mode="lines",
            name="Y_calc",
            line={"color": pal["calc_line"], "width": 1.7},
            hovertemplate="2θ = %{x:.4f}°<br>Y_calc = %{customdata:.1f} имп.<extra></extra>",
        ),
        row=1,
        col=1,
    )

    if show_background:
        fig.add_trace(
            go.Scattergl(
                x=tth,
                y=y_bkg,
                customdata=y_bkg_raw,
                mode="lines",
                name="Фон (Y_bkg)",
                line={"color": pal["bkg_line"], "width": 1.2, "dash": "dash"},
                hovertemplate="2θ = %{x:.4f}°<br>Фон = %{customdata:.1f} имп.<extra></extra>",
            ),
            row=1,
            col=1,
        )

    _add_unindexed_peaks_trace(fig, unindexed_peaks, scale_key, t_key, row=1, col=1)

    # 2. Полоса штрихов Брэгга hkl отдельно для каждой активной фазы
    y_tick_vals, y_tick_labels = _add_bragg_ticks_traces(
        fig,
        [(ph.name, ph.reflections) for ph in active_phases],
        tick_colors,
        row=2,
        col=1,
    )

    # 3. Нижняя панель: разностная кривая Y_obs - Y_calc + нулевая линия
    fig.add_hline(
        y=0.0,
        line_width=1.0,
        line_dash="dot",
        line_color=pal["zero_line"],
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scattergl(
            x=tth,
            y=y_diff,
            mode="lines",
            name="Y_obs - Y_calc",
            line={"color": pal["diff_line"], "width": 1.2},
            hovertemplate="2θ = %{x:.4f}°<br>Разность = %{y:+.1f} имп.<extra></extra>",
        ),
        row=3,
        col=1,
    )

    # 4. Визуальная подсветка исключенных областей (Excluded Regions)
    excl_list = excluded_regions if excluded_regions is not None else list(result.excluded_regions)
    for ex_lo, ex_hi in excl_list:
        fig.add_vrect(
            x0=float(ex_lo),
            x1=float(ex_hi),
            fillcolor=pal["excluded_fill"],
            line_width=1,
            line_color=pal["excluded_line"],
            annotation_text="Исключено",
            annotation_position="top left",
            annotation_font={"size": 10, "color": pal["calc_line"]},
            row=1,
            col=1,
        )
        fig.add_vrect(
            x0=float(ex_lo),
            x1=float(ex_hi),
            fillcolor=pal["excluded_fill"],
            line_width=0,
            row=3,
            col=1,
        )

    lo, hi = float(tth[0]), float(tth[-1])
    fig.update_layout(
        height=eff_height,
        template=pal["template"],
        paper_bgcolor=pal["paper_bg"],
        plot_bgcolor=pal["plot_bg"],
        margin={"l": 72, "r": 20, "t": 50, "b": 48},
        font={
            "family": '-apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif',
            "size": 12,
            "color": pal["text"],
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": pal["legend_bg"],
            "font": {"size": 11.5, "color": pal["text"]},
            "tracegroupgap": 8,
        },
        hoverlabel={
            "bgcolor": pal["hover_bg"],
            "bordercolor": pal["hover_border"],
            "font": {"color": pal["hover_text"], "size": 12},
        },
        hovermode="closest",
        dragmode="zoom",
    )

    grid_style = {
        "showgrid": True,
        "gridcolor": pal["grid"],
        "gridwidth": 1,
        "zeroline": False,
        "linecolor": pal["axis_line"],
        "tickfont": {"color": pal["tick_text"]},
        "title_font": {"color": pal["text"]},
    }

    fig.update_yaxes(
        title_text=_yaxis_title(scale_key),
        type="log" if scale_key == "log" else "linear",
        row=1,
        col=1,
        **grid_style,
    )
    fig.update_yaxes(
        range=[0.4, n_phases + 0.6],
        tickmode="array" if y_tick_vals else "auto",
        tickvals=y_tick_vals,
        ticktext=y_tick_labels,
        showgrid=False,
        zeroline=False,
        linecolor=pal["axis_line"],
        tickfont={"size": 10, "color": pal["tick_text"]},
        row=2,
        col=1,
    )
    fig.update_yaxes(
        title_text="ΔY",
        row=3,
        col=1,
        **grid_style,
    )

    fig.update_xaxes(
        range=[lo, hi],
        showgrid=False,
        linecolor=pal["axis_line"],
        tickfont={"color": pal["tick_text"]},
        row=1,
        col=1,
    )
    fig.update_xaxes(range=[lo, hi], showgrid=False, linecolor=pal["axis_line"], row=2, col=1)
    fig.update_xaxes(
        title_text="2θ (°)",
        range=[lo, hi],
        showgrid=False,
        linecolor=pal["axis_line"],
        tickfont={"color": pal["tick_text"]},
        title_font={"color": pal["text"]},
        row=3,
        col=1,
    )
    return fig


def build_raw_diffraction_figure(
    data: DiffractionData,
    limits: Optional[tuple[float, float]] = None,
    intensity_scale: str = "linear",
    height: int = 470,
    theme: str = "dark",
    excluded_regions: Optional[list[tuple[float, float]]] = None,
    phase_reflections: Optional[dict[str, list[BraggReflection]]] = None,
    unindexed_peaks: Optional[list[ExperimentalPeak]] = None,
) -> go.Figure:
    """Строит интерактивный график сырой дифрактограммы до запуска уточнения."""
    scale_key = intensity_scale.strip().lower()
    if scale_key not in SCALE_LABELS:
        raise ValueError(f"Неизвестная шкала интенсивности: {intensity_scale!r}")

    t_key = "light" if theme == "light" else "dark"
    pal = PLOT_PALETTES[t_key]
    tick_colors = PHASE_TICK_COLORS_BY_THEME[t_key]

    tth = np.asarray(data.two_theta, dtype=np.float64)
    y_raw = np.asarray(data.intensity, dtype=np.float64)
    if tth.size == 0:
        raise ValueError("Пустой массив данных 2theta — невозможно построить график сырой дифрактограммы.")
    y_vals = _transform_intensity(y_raw, scale_key)
    phase_items = list(phase_reflections.items()) if phase_reflections else []

    if phase_items:
        n_phases = len(phase_items)
        tick_frac = min(0.28, 0.11 + 0.03 * n_phases)
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.02,
            row_heights=[1.0 - tick_frac, tick_frac],
        )
        fig.add_trace(
            go.Scattergl(
                x=tth,
                y=y_vals,
                customdata=y_raw,
                mode="lines",
                name=data.sample_name or data.source_path.stem,
                line={"color": pal["obs_marker"], "width": 1.35},
                hovertemplate="2θ = %{x:.4f}°<br>I = %{customdata:.1f} имп.<extra></extra>",
            ),
            row=1,
            col=1,
        )
        _add_unindexed_peaks_trace(fig, unindexed_peaks, scale_key, t_key, row=1, col=1)
        y_tick_vals, y_tick_labels = _add_bragg_ticks_traces(fig, phase_items, tick_colors, row=2, col=1)

        if limits is not None:
            lo_lim, hi_lim = float(limits[0]), float(limits[1])
            x_min, x_max = float(tth[0]), float(tth[-1])
            if lo_lim > x_min:
                fig.add_vrect(x0=x_min, x1=lo_lim, fillcolor=pal["crop_fill"], line_width=0, row=1, col=1)
            if hi_lim < x_max:
                fig.add_vrect(x0=hi_lim, x1=x_max, fillcolor=pal["crop_fill"], line_width=0, row=1, col=1)

        for ex_lo, ex_hi in (excluded_regions or []):
            fig.add_vrect(
                x0=float(ex_lo),
                x1=float(ex_hi),
                fillcolor=pal["excluded_fill"],
                line_width=1,
                line_color=pal["excluded_line"],
                annotation_text="Исключено",
                annotation_position="top left",
                annotation_font={"size": 10, "color": pal["calc_line"]},
                row=1,
                col=1,
            )

        lo_x, hi_x = float(tth[0]), float(tth[-1])
        eff_raw_height = int(height) + max(0, n_phases - 3) * 24
        fig.update_layout(
            height=eff_raw_height,
            template=pal["template"],
            paper_bgcolor=pal["paper_bg"],
            plot_bgcolor=pal["plot_bg"],
            margin={"l": 72, "r": 20, "t": 50, "b": 48},
            font={
                "family": '-apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif',
                "size": 12,
                "color": pal["text"],
            },
            showlegend=True,
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "left",
                "x": 0.0,
                "bgcolor": pal["legend_bg"],
                "font": {"size": 11.5, "color": pal["text"]},
                "tracegroupgap": 8,
            },
            hoverlabel={
                "bgcolor": pal["hover_bg"],
                "bordercolor": pal["hover_border"],
                "font": {"color": pal["hover_text"], "size": 12},
            },
            hovermode="closest",
            dragmode="zoom",
        )
        fig.update_yaxes(
            title_text=_yaxis_title(scale_key),
            type="log" if scale_key == "log" else "linear",
            showgrid=True,
            gridcolor=pal["grid"],
            gridwidth=1,
            linecolor=pal["axis_line"],
            tickfont={"color": pal["tick_text"]},
            title_font={"color": pal["text"]},
            row=1,
            col=1,
        )
        fig.update_yaxes(
            range=[0.4, n_phases + 0.6],
            tickmode="array" if y_tick_vals else "auto",
            tickvals=y_tick_vals,
            ticktext=y_tick_labels,
            showgrid=False,
            zeroline=False,
            linecolor=pal["axis_line"],
            tickfont={"size": 10, "color": pal["tick_text"]},
            row=2,
            col=1,
        )
        fig.update_xaxes(range=[lo_x, hi_x], showgrid=False, linecolor=pal["axis_line"], row=1, col=1)
        fig.update_xaxes(
            title_text="2θ (°)",
            range=[lo_x, hi_x],
            showgrid=False,
            linecolor=pal["axis_line"],
            tickfont={"color": pal["tick_text"]},
            title_font={"color": pal["text"]},
            row=2,
            col=1,
        )
        return fig

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=tth,
            y=y_vals,
            customdata=y_raw,
            mode="lines",
            name=data.sample_name or data.source_path.stem,
            line={"color": pal["obs_marker"], "width": 1.35},
            hovertemplate="2θ = %{x:.4f}°<br>I = %{customdata:.1f} имп.<extra></extra>",
        )
    )
    _add_unindexed_peaks_trace(fig, unindexed_peaks, scale_key, t_key)

    if limits is not None:
        lo, hi = float(limits[0]), float(limits[1])
        x_min, x_max = float(tth[0]), float(tth[-1])
        if lo > x_min:
            fig.add_vrect(x0=x_min, x1=lo, fillcolor=pal["crop_fill"], line_width=0)
        if hi < x_max:
            fig.add_vrect(x0=hi, x1=x_max, fillcolor=pal["crop_fill"], line_width=0)

    for ex_lo, ex_hi in (excluded_regions or []):
        fig.add_vrect(
            x0=float(ex_lo),
            x1=float(ex_hi),
            fillcolor=pal["excluded_fill"],
            line_width=1,
            line_color=pal["excluded_line"],
            annotation_text="Исключено",
            annotation_position="top left",
            annotation_font={"size": 10, "color": pal["calc_line"]},
        )

    fig.update_layout(
        height=height,
        template=pal["template"],
        paper_bgcolor=pal["paper_bg"],
        plot_bgcolor=pal["plot_bg"],
        margin={"l": 72, "r": 20, "t": 38, "b": 48},
        font={
            "family": '-apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif',
            "size": 12,
            "color": pal["text"],
        },
        showlegend=bool(unindexed_peaks),
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": pal["legend_bg"],
            "font": {"size": 11.5, "color": pal["text"]},
        } if unindexed_peaks else None,
        hoverlabel={
            "bgcolor": pal["hover_bg"],
            "bordercolor": pal["hover_border"],
            "font": {"color": pal["hover_text"], "size": 12},
        },
        dragmode="zoom",
    )
    fig.update_xaxes(
        title_text="2θ (°)",
        showgrid=False,
        linecolor=pal["axis_line"],
        tickfont={"color": pal["tick_text"]},
        title_font={"color": pal["text"]},
    )
    fig.update_yaxes(
        title_text=_yaxis_title(scale_key),
        type="log" if scale_key == "log" else "linear",
        showgrid=True,
        gridcolor=pal["grid"],
        gridwidth=1,
        linecolor=pal["axis_line"],
        tickfont={"color": pal["tick_text"]},
        title_font={"color": pal["text"]},
    )
    return fig
