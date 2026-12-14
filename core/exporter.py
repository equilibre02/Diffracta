"""Экспорт результатов полнопрофильного уточнения на уровне публикаций.

Функционал:
- Кристаллографическое форматирование погрешностей по правилу IUCr (Rule of 19):
  `format_val_esd(value, esd)` -> `'16.9993(15)'`, `'16.999(2)'`.
- Публикационные графики Matplotlib (300/600 DPI PNG, векторный SVG) в стилях
  IUCr / ACS / Elsevier с Yobs, Ycalc, фоном, смещенной разностной кривой
  и цветными штрихами Брэгга по фазам.
- Сводные таблицы результатов в форматах CSV (UTF-8-BOM), Markdown и LaTeX (booktabs).
- Экспорт реального проекта `.gpx`, уточненных `.cif` через `phase.export_CIF(...)`
  и единого ZIP-архива «Пакет для статьи».
"""

from __future__ import annotations

import csv
import io
import math
import re
import shutil
import zipfile
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.dron_parser import RadiationMetadata
from core.gsas_engine import EIGHT_PI_SQ, ParamValue, RefinementResult, RietveldSession

# Палитра для штрихов Брэгга отдельных фаз (контрастная и дружелюбная к печати)
BRAGG_PHASE_COLORS: tuple[str, ...] = (
    "#1B7837",
    "#762A83",
    "#D95F02",
    "#1F78B4",
    "#A65628",
)

# Пресеты журнальных стилей для публикационных графиков
JOURNAL_STYLES: dict[str, dict[str, Any]] = {
    "iucr": {
        "obs_color": "#1F4E79",
        "calc_color": "#D9381E",
        "bkg_color": "#7F8C8D",
        "diff_color": "#3B4252",
        "font_size": 9.5,
        "figsize": (7.4, 4.8),
        "line_width": 1.15,
    },
    "acs": {
        "obs_color": "#2B2D42",
        "calc_color": "#C1121F",
        "bkg_color": "#8D99AE",
        "diff_color": "#4A5568",
        "font_size": 9.0,
        "figsize": (7.0, 4.6),
        "line_width": 1.10,
    },
    "elsevier": {
        "obs_color": "#264653",
        "calc_color": "#E76F51",
        "bkg_color": "#6C757D",
        "diff_color": "#495057",
        "font_size": 9.5,
        "figsize": (7.4, 4.8),
        "line_width": 1.15,
    },
}


@dataclass(frozen=True)
class SummaryRow:
    """Строка сводной таблицы результатов уточнения."""

    section: str
    parameter: str
    value_str: str
    unit: str = ""


@dataclass(frozen=True)
class AtomTableRow:
    """Строка кристаллографической таблицы атомных параметров в формате IUCr val(esd)."""

    phase: str
    label: str
    element: str
    mult: int
    x_str: str
    y_str: str
    z_str: str
    frac_str: str
    u_iso_str: str
    b_iso_str: str
    adp_type: str
    refine_flags: str


def _sanitize_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_")
    return safe or "phase"


def _normalize_decimal_zero(val_d: Decimal, quant: Optional[Decimal] = None) -> Decimal:
    """Убирает отрицательный ноль (-0.0000 -> 0.0000) при округлении Decimal."""
    if val_d == 0:
        zero = Decimal("0")
        return zero.quantize(quant) if quant is not None else zero
    return val_d


def format_val_esd(
    value: float,
    esd: Optional[float],
    fixed_suffix: bool = False,
    fixed_decimals: int = 4,
) -> str:
    """Форматирует число и его стандартную неопределенность по правилу IUCr (Rule of 19).

    Правило:
    - Если первые две значащие цифры esd лежат в диапазоне 10..19 -> оставляются
      2 значащие цифры в скобках (16.99934 ± 0.00145 -> '16.9993(15)').
    - Если >= 20 -> оставляется 1 значащая цифра (16.99934 ± 0.0024 -> '16.999(2)',
      а при округлении 9.6 -> 10 сохраняется '1.235(10)').
    - Если esd is None или <= 0 -> выводится число с `fixed_decimals` знаками
      (и пометкой ' (fix)', если fixed_suffix=True).
    """
    if value is None or not math.isfinite(float(value)):
        return "—"

    val_d = Decimal(str(float(value)))

    if esd is None or not math.isfinite(float(esd)) or float(esd) <= 0.0:
        if fixed_decimals > 0:
            quant = Decimal(10) ** (-fixed_decimals)
            val_rounded = _normalize_decimal_zero(
                val_d.quantize(quant, rounding=ROUND_HALF_UP), quant
            )
            text = f"{val_rounded:.{fixed_decimals}f}"
        else:
            val_rounded = _normalize_decimal_zero(
                val_d.quantize(Decimal("1"), rounding=ROUND_HALF_UP), Decimal("1")
            )
            text = f"{int(val_rounded)}"
        return f"{text} (fix)" if fixed_suffix else text

    esd_d = Decimal(str(float(esd)))
    exp = esd_d.adjusted()

    scale_2 = Decimal(10) ** (exp - 1)
    esd_2_int = int((esd_d / scale_2).quantize(Decimal("1"), rounding=ROUND_HALF_UP))

    if 10 <= esd_2_int <= 19:
        prec_exp = exp - 1
        esd_digits = esd_2_int
    else:
        scale_1 = Decimal(10) ** exp
        esd_1_int = int((esd_d / scale_1).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        prec_exp = exp
        esd_digits = esd_1_int

    quant = Decimal("1").scaleb(prec_exp)
    val_rounded = _normalize_decimal_zero(
        val_d.quantize(quant, rounding=ROUND_HALF_UP), quant
    )

    if prec_exp <= 0:
        decimals = -prec_exp
        return f"{val_rounded:.{decimals}f}({esd_digits})"

    val_int = int(val_rounded)
    esd_full = esd_digits * (10**prec_exp)
    return f"{val_int}({esd_full})"


def _format_param_value(param: ParamValue, fixed_decimals: int = 4, scale: float = 1.0) -> str:
    val = param.value * scale
    esd = param.esd * scale if (param.refined and param.esd is not None) else None
    return format_val_esd(val, esd, fixed_suffix=not param.refined, fixed_decimals=fixed_decimals)


def build_publication_figure(
    result: RefinementResult,
    style: str = "iucr",
    figsize: Optional[tuple[float, float]] = None,
    two_theta_range: Optional[tuple[float, float]] = None,
    show_background: bool = True,
    show_metrics_box: bool = True,
    title: Optional[str] = None,
) -> matplotlib.figure.Figure:
    """Строит публикационную фигуру Matplotlib (Yobs, Ycalc, фон, Yobs-Ycalc, штрихи Брэгга)."""
    style_key = style.strip().lower()
    if style_key not in JOURNAL_STYLES:
        raise ValueError(
            f"Неизвестный стиль графика {style!r}. Доступны: {', '.join(JOURNAL_STYLES.keys())}"
        )
    cfg = JOURNAL_STYLES[style_key]
    fig_size = figsize if figsize is not None else cfg["figsize"]

    tth = np.asarray(result.two_theta, dtype=np.float64)
    y_obs = np.asarray(result.y_obs, dtype=np.float64)
    y_calc = np.asarray(result.y_calc, dtype=np.float64)
    y_bkg = np.asarray(result.y_bkg, dtype=np.float64)
    y_diff = np.asarray(result.y_diff, dtype=np.float64)

    if two_theta_range is not None:
        lo, hi = float(two_theta_range[0]), float(two_theta_range[1])
        if lo >= hi:
            raise ValueError(f"Некорректный диапазон 2theta: {lo} >= {hi}")
        mask = (tth >= lo) & (tth <= hi)
        if not np.any(mask):
            raise ValueError(f"В диапазоне 2theta [{lo}, {hi}] нет экспериментальных точек.")
        tth = tth[mask]
        y_obs = y_obs[mask]
        y_calc = y_calc[mask]
        y_bkg = y_bkg[mask]
        y_diff = y_diff[mask]
    else:
        lo, hi = float(tth[0]), float(tth[-1])

    y_min = float(min(np.min(y_obs), np.min(y_calc)))
    y_max = float(max(np.max(y_obs), np.max(y_calc)))
    span = max(y_max - y_min, 1.0)

    active_phases = [ph for ph in result.phases.values() if ph.active]
    n_phases = len(active_phases)

    tick_height = 0.032 * span
    tick_step = 0.052 * span
    y_tick_top = y_min - 0.055 * span
    if n_phases > 0:
        y_ticks_bottom = y_tick_top - (n_phases - 1) * tick_step - 0.5 * tick_height
    else:
        y_ticks_bottom = y_min - 0.03 * span

    diff_max = float(np.max(y_diff))
    diff_min = float(np.min(y_diff))
    diff_offset = y_ticks_bottom - 0.045 * span - diff_max
    y_diff_shifted = y_diff + diff_offset

    ylim_bottom = diff_offset + diff_min - 0.05 * span
    ylim_top = y_max + 0.07 * span

    with plt.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": cfg["font_size"],
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    ):
        fig, ax = plt.subplots(figsize=fig_size, facecolor="white")
        ax.set_facecolor("white")

        # 1. Экспериментальные точки, расчет и фон
        ax.plot(
            tth,
            y_obs,
            marker="o",
            markersize=2.4,
            markerfacecolor="none",
            markeredgecolor=cfg["obs_color"],
            markeredgewidth=0.55,
            linestyle="none",
            label=r"$Y_{\mathrm{obs}}$",
            zorder=2,
        )
        ax.plot(
            tth,
            y_calc,
            color=cfg["calc_color"],
            linewidth=cfg["line_width"],
            label=r"$Y_{\mathrm{calc}}$",
            zorder=3,
        )
        if show_background:
            ax.plot(
                tth,
                y_bkg,
                color=cfg["bkg_color"],
                linestyle="--",
                linewidth=0.85,
                label="Фон",
                zorder=1,
            )

        # 2. Штрихи Брэгга по фазам
        x_span = max(hi - lo, 1.0)
        for idx, ph in enumerate(active_phases):
            color = BRAGG_PHASE_COLORS[idx % len(BRAGG_PHASE_COLORS)]
            row_center = y_tick_top - idx * tick_step
            pos_list = [r.two_theta for r in ph.reflections if lo <= r.two_theta <= hi]
            if pos_list:
                ax.vlines(
                    pos_list,
                    row_center - 0.5 * tick_height,
                    row_center + 0.5 * tick_height,
                    colors=color,
                    linewidth=0.85,
                    zorder=4,
                )
            ax.text(
                hi - 0.008 * x_span,
                row_center,
                ph.name,
                color=color,
                fontsize=max(cfg["font_size"] - 1.5, 7.5),
                ha="right",
                va="center",
                bbox={"boxstyle": "square,pad=0.1", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
                zorder=5,
            )

        # 3. Разностная кривая + нулевая линия
        ax.axhline(
            diff_offset,
            color="#A0AEC0",
            linestyle=":",
            linewidth=0.75,
            zorder=1,
        )
        ax.plot(
            tth,
            y_diff_shifted,
            color=cfg["diff_color"],
            linewidth=0.8,
            label=r"$Y_{\mathrm{obs}} - Y_{\mathrm{calc}}$",
            zorder=2,
        )

        # 4. Оформление осей и тиков
        ax.set_xlim(lo, hi)
        ax.set_ylim(ylim_bottom, ylim_top)
        ax.set_xlabel(r"$2\theta$ (°)", fontsize=cfg["font_size"] + 0.5)
        ax.set_ylabel("Интенсивность (имп.)", fontsize=cfg["font_size"] + 0.5)
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.tick_params(which="major", length=5, width=0.8)
        ax.tick_params(which="minor", length=2.5, width=0.6)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
            spine.set_color("#2D3748")

        # 5. Блок метрик качества (в правом верхнем углу внутри рамки)
        if show_metrics_box:
            m = result.metrics
            lines: list[str] = []
            if m.rwp is not None:
                lines.append(rf"$R_{{wp}} = {m.rwp:.2f}\%$")
            if m.rp is not None:
                lines.append(rf"$R_p = {m.rp:.2f}\%$")
            if m.gof is not None:
                lines.append(rf"$\mathrm{{GOF}} = {m.gof:.2f}$")
            if m.chi2 is not None:
                lines.append(rf"$\chi^2 = {m.chi2:.2f}$")
            if lines:
                ax.text(
                    0.975,
                    0.96,
                    "\n".join(lines),
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=max(cfg["font_size"] - 0.5, 8.0),
                    bbox={
                        "boxstyle": "round,pad=0.35",
                        "facecolor": "white",
                        "edgecolor": "#CBD5E0",
                        "linewidth": 0.7,
                        "alpha": 0.92,
                    },
                    zorder=6,
                )

        # Горизонтальная легенда над верхней рамкой исключает пересечение с пиками и метриками
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=4 if show_background else 3,
            frameon=False,
            fontsize=max(cfg["font_size"] - 0.5, 8.0),
            handletextpad=0.5,
            columnspacing=1.2,
        )
        if title:
            fig.suptitle(title, fontsize=cfg["font_size"] + 1.5, y=0.99)
            fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
        else:
            fig.tight_layout()

    return fig


def export_publication_plot(
    result: RefinementResult,
    fmt: str = "png",
    dpi: int = 300,
    style: str = "iucr",
    output_path: Optional[Path] = None,
    figsize: Optional[tuple[float, float]] = None,
    two_theta_range: Optional[tuple[float, float]] = None,
    show_background: bool = True,
    show_metrics_box: bool = True,
    title: Optional[str] = None,
) -> bytes:
    """Рендерит публикационный график в PNG (300/600 DPI) или SVG и возвращает bytes."""
    fmt_clean = fmt.strip().lower().lstrip(".")
    if fmt_clean not in ("png", "svg"):
        raise ValueError(f"Поддерживаются только форматы 'png' и 'svg', получено: {fmt!r}")
    if fmt_clean == "png" and int(dpi) not in (300, 600):
        raise ValueError(f"Для PNG поддерживается разрешение 300 или 600 DPI, получено: {dpi}")

    fig = build_publication_figure(
        result=result,
        style=style,
        figsize=figsize,
        two_theta_range=two_theta_range,
        show_background=show_background,
        show_metrics_box=show_metrics_box,
        title=title,
    )
    try:
        buf = io.BytesIO()
        save_kwargs: dict[str, Any] = {"format": fmt_clean, "bbox_inches": "tight", "facecolor": "white"}
        if fmt_clean == "png":
            save_kwargs["dpi"] = int(dpi)
        fig.savefig(buf, **save_kwargs)
        payload = buf.getvalue()
    finally:
        plt.close(fig)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(payload)
    return payload


def build_summary_rows(
    result: RefinementResult,
    sample_name: Optional[str] = None,
    radiation: Optional[RadiationMetadata] = None,
) -> list[SummaryRow]:
    """Формирует структурированную таблицу итогов уточнения (с погрешностями val(esd))."""
    rows: list[SummaryRow] = []

    if sample_name:
        rows.append(SummaryRow("Эксперимент", "Образец", sample_name, ""))
    rows.append(
        SummaryRow(
            "Эксперимент",
            "Режим уточнения",
            "Le Bail" if result.mode == "lebail" else "Ритвельд",
            "",
        )
    )
    rows.append(
        SummaryRow(
            "Эксперимент",
            "Диапазон 2θ",
            f"{result.limits[0]:.2f} — {result.limits[1]:.2f}",
            "°",
        )
    )
    rows.append(SummaryRow("Эксперимент", "Число точек (N_obs)", str(result.metrics.n_obs), ""))
    rows.append(SummaryRow("Эксперимент", "Варьируемые параметры (N_vars)", str(result.metrics.n_vars), ""))

    if radiation is not None and radiation.lambda1 is not None:
        rows.append(SummaryRow("Излучение", "Lambda1", f"{radiation.lambda1:.5f}", "Å"))
        if radiation.lambda2 is not None:
            rows.append(SummaryRow("Излучение", "Lambda2", f"{radiation.lambda2:.5f}", "Å"))
        if radiation.ratio is not None:
            rows.append(SummaryRow("Излучение", "I(L2)/I(L1)", f"{radiation.ratio:.3f}", ""))

    m = result.metrics
    if m.rwp is not None:
        rows.append(SummaryRow("Метрики качества", "R_wp", f"{m.rwp:.2f}", "%"))
    if m.rp is not None:
        rows.append(SummaryRow("Метрики качества", "R_p", f"{m.rp:.2f}", "%"))
    if m.rexp is not None:
        rows.append(SummaryRow("Метрики качества", "R_exp", f"{m.rexp:.2f}", "%"))
    if m.gof is not None:
        rows.append(SummaryRow("Метрики качества", "GOF", f"{m.gof:.3f}", ""))
    if m.chi2 is not None:
        rows.append(SummaryRow("Метрики качества", "chi^2", f"{m.chi2:.3f}", ""))
    if m.max_shift_esd is not None:
        rows.append(SummaryRow("Метрики качества", "Max shift/ESD", f"{m.max_shift_esd:.3f}", ""))
        conv_lbl = "Да" if (m.converged and m.max_shift_esd <= 0.1) else "Требуются циклы"
        rows.append(SummaryRow("Метрики качества", "Сходимость МНК", conv_lbl, ""))

    rows.append(SummaryRow("Глобальные параметры", "Zero-shift", _format_param_value(result.zero, 4), "°"))
    if result.sample_displacement.refined or abs(result.sample_displacement.value) > 1e-6:
        rows.append(
            SummaryRow(
                "Глобальные параметры",
                f"Sample displacement ({result.sample_displacement_key})",
                _format_param_value(result.sample_displacement, 2),
                "мкм",
            )
        )
    rows.append(SummaryRow("Глобальные параметры", "Асимметрия (SH/L)", _format_param_value(result.sh_l, 4), ""))

    for ph in result.phases.values():
        if not ph.active:
            continue
        sec = f"Фаза: {ph.name}"
        rows.append(SummaryRow(sec, "Пространственная группа", ph.space_group or "—", ""))
        if ph.rf is not None:
            rows.append(SummaryRow(sec, "R_F (Брэгга)", f"{ph.rf:.2f}", "%"))
        if ph.rf2 is not None:
            rows.append(SummaryRow(sec, "R_F^2 (Брэгга)", f"{ph.rf2:.2f}", "%"))
        if ph.weight_fraction_pct is not None:
            wt_esd = ph.weight_fraction_esd_pct if (ph.weight_fraction_esd_pct and ph.weight_fraction_esd_pct > 0) else None
            wt_str = format_val_esd(ph.weight_fraction_pct, wt_esd, fixed_suffix=False, fixed_decimals=2)
            rows.append(SummaryRow(sec, "Массовая доля (QPA)", wt_str, "wt.%"))

        c = ph.cell
        rows.append(SummaryRow(sec, "a", _format_param_value(c.a, 4), "Å"))
        rows.append(SummaryRow(sec, "b", _format_param_value(c.b, 4), "Å"))
        rows.append(SummaryRow(sec, "c", _format_param_value(c.c, 4), "Å"))
        rows.append(SummaryRow(sec, "alpha", _format_param_value(c.alpha, 3), "°"))
        rows.append(SummaryRow(sec, "beta", _format_param_value(c.beta, 3), "°"))
        rows.append(SummaryRow(sec, "gamma", _format_param_value(c.gamma, 3), "°"))
        rows.append(SummaryRow(sec, "Объем ячейки V", _format_param_value(c.volume, 2), "Å³"))
        rows.append(SummaryRow(sec, "Размер ОКР (Size)", _format_param_value(ph.size, 1, scale=1000.0), "нм"))
        rows.append(SummaryRow(sec, "Микродеформации (Mustrain)", _format_param_value(ph.mustrain, 1), "10^-6"))
        if ph.march_dollase.refined or abs(ph.march_dollase.value - 1.0) > 1e-6:
            rows.append(
                SummaryRow(
                    sec,
                    f"March-Dollase {ph.march_dollase_hkl}",
                    _format_param_value(ph.march_dollase, 3),
                    "",
                )
            )

    return rows


def export_summary_csv(
    rows: list[SummaryRow],
    output_path: Optional[Path] = None,
) -> bytes:
    """Экспортирует сводную таблицу в CSV (UTF-8 с BOM для Excel)."""
    sio = io.StringIO()
    writer = csv.writer(sio, lineterminator="\n")
    writer.writerow(["Раздел", "Параметр", "Значение", "Единицы"])
    for row in rows:
        writer.writerow([row.section, row.parameter, row.value_str, row.unit])

    payload = ("\ufeff" + sio.getvalue()).encode("utf-8")
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(payload)
    return payload


def export_summary_markdown(
    rows: list[SummaryRow],
    output_path: Optional[Path] = None,
) -> str:
    """Экспортирует сводную таблицу в формат GitHub-Flavored Markdown."""
    lines = [
        "| Раздел | Параметр | Значение | Единицы |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for row in rows:
        lines.append(f"| {row.section} | {row.parameter} | `{row.value_str}` | {row.unit} |")
    text = "\n".join(lines) + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return text


def _escape_latex(text: str) -> str:
    """Экранирует спецсимволы LaTeX и переводит типовые греческие/кристаллографические символы."""
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("Å³", r"\AA$^{3}$"),
        ("Å", r"\AA{}"),
        ("°", r"$^{\circ}$"),
        ("α", r"$\alpha$"),
        ("β", r"$\beta$"),
        ("γ", r"$\gamma$"),
        ("2θ", r"$2\theta$"),
        ("χ²", r"$\chi^{2}$"),
        ("10^-6", r"$10^{-6}$"),
        ("—", "---"),
    )
    out = str(text)
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out


def export_summary_latex(
    rows: list[SummaryRow],
    caption: str = "Crystallographic parameters and Rietveld refinement metrics.",
    label: str = "tab:rietveld_summary",
    output_path: Optional[Path] = None,
) -> str:
    """Генерирует готовую LaTeX-таблицу в стиле `booktabs` для научной статьи."""
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        f"  \\caption{{{_escape_latex(caption)}}}",
        f"  \\label{{{label}}}",
        r"  \begin{tabular}{lllr}",
        r"    \toprule",
        r"    Section & Parameter & Value & Unit \\",
        r"    \midrule",
    ]

    prev_section: Optional[str] = None
    for row in rows:
        if prev_section is not None and row.section != prev_section:
            lines.append(r"    \midrule")
        sec_cell = _escape_latex(row.section) if row.section != prev_section else ""
        prev_section = row.section
        lines.append(
            f"    {sec_cell} & {_escape_latex(row.parameter)} & "
            f"{_escape_latex(row.value_str)} & {_escape_latex(row.unit)} \\\\"
        )

    lines.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    text = "\n".join(lines)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return text


def build_atoms_rows(
    result: RefinementResult,
    phase_name: Optional[str] = None,
    active_only: bool = True,
) -> list[AtomTableRow]:
    """Формирует строки таблицы атомных координат и U_iso/U_eq в стандарте IUCr val(esd)."""
    rows: list[AtomTableRow] = []
    for ph in result.phases.values():
        if phase_name is not None and ph.name != phase_name:
            continue
        if phase_name is None and active_only and not ph.active:
            continue
        for atom in ph.atoms:
            flags = atom.refine_flags.upper()
            x_esd = atom.x_esd if ("X" in flags or atom.x_esd) else None
            y_esd = atom.y_esd if ("X" in flags or atom.y_esd) else None
            z_esd = atom.z_esd if ("X" in flags or atom.z_esd) else None
            f_esd = atom.frac_esd if ("F" in flags or atom.frac_esd) else None
            u_esd = atom.u_iso_esd if ("U" in flags or atom.u_iso_esd) else None
            b_esd = (EIGHT_PI_SQ * float(u_esd)) if (u_esd is not None and float(u_esd) > 0.0) else None

            rows.append(
                AtomTableRow(
                    phase=ph.name,
                    label=atom.label,
                    element=atom.element,
                    mult=int(atom.mult),
                    x_str=format_val_esd(atom.x, x_esd, fixed_suffix=False, fixed_decimals=5),
                    y_str=format_val_esd(atom.y, y_esd, fixed_suffix=False, fixed_decimals=5),
                    z_str=format_val_esd(atom.z, z_esd, fixed_suffix=False, fixed_decimals=5),
                    frac_str=format_val_esd(atom.frac, f_esd, fixed_suffix=False, fixed_decimals=4),
                    u_iso_str=format_val_esd(atom.u_iso, u_esd, fixed_suffix=False, fixed_decimals=4),
                    b_iso_str=format_val_esd(atom.b_iso, b_esd, fixed_suffix=False, fixed_decimals=2),
                    adp_type=atom.adp_type,
                    refine_flags=atom.refine_flags.strip(),
                )
            )
    return rows


def export_atoms_csv(
    rows: list[AtomTableRow],
    output_path: Optional[Path] = None,
) -> bytes:
    """Экспортирует таблицу атомных координат и тепловых факторов в CSV (UTF-8-BOM)."""
    sio = io.StringIO()
    writer = csv.writer(sio, lineterminator="\n")
    writer.writerow(["Фаза", "Метка", "Элемент", "Кратность", "x", "y", "z", "Заселенность", "U_iso/U_eq (Å²)", "B_iso (Å²)", "ADP", "Флаги"])
    for r in rows:
        writer.writerow([
            r.phase, r.label, r.element, r.mult,
            r.x_str, r.y_str, r.z_str, r.frac_str, r.u_iso_str, r.b_iso_str,
            r.adp_type, r.refine_flags or "fix",
        ])
    payload = ("\ufeff" + sio.getvalue()).encode("utf-8")
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(payload)
    return payload


def export_atoms_markdown(
    rows: list[AtomTableRow],
    output_path: Optional[Path] = None,
) -> str:
    """Экспортирует таблицу атомных координат и U_iso/U_eq в Markdown."""
    lines = [
        "| Фаза | Атом | Элем. | Кратн. | x | y | z | frac | U_iso/U_eq (Å²) | B_iso (Å²) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r.phase} | `{r.label}` | {r.element} | {r.mult} | "
            f"`{r.x_str}` | `{r.y_str}` | `{r.z_str}` | `{r.frac_str}` | `{r.u_iso_str}` | `{r.b_iso_str}` |"
        )
    text = "\n".join(lines) + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return text


def export_atoms_latex(
    rows: list[AtomTableRow],
    caption: str = "Refined fractional atomic coordinates and isotropic displacement parameters.",
    label: str = "tab:atomic_coordinates",
    output_path: Optional[Path] = None,
) -> str:
    """Экспортирует таблицу атомных координат и U_iso/U_eq в LaTeX (`booktabs`)."""
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        f"  \\caption{{{_escape_latex(caption)}}}",
        f"  \\label{{{label}}}",
        r"  \begin{tabular}{llcllllll}",
        r"    \toprule",
        r"    Phase & Atom & Mult. & $x$ & $y$ & $z$ & Occ. & $U_{\mathrm{iso}}/U_{\mathrm{eq}}$ (\AA$^{2}$) & $B_{\mathrm{iso}}$ (\AA$^{2}$) \\",
        r"    \midrule",
    ]
    prev_phase: Optional[str] = None
    for r in rows:
        if prev_phase is not None and r.phase != prev_phase:
            lines.append(r"    \midrule")
        ph_cell = _escape_latex(r.phase) if r.phase != prev_phase else ""
        prev_phase = r.phase
        lines.append(
            f"    {ph_cell} & {_escape_latex(r.label)} & {r.mult} & "
            f"{_escape_latex(r.x_str)} & {_escape_latex(r.y_str)} & {_escape_latex(r.z_str)} & "
            f"{_escape_latex(r.frac_str)} & {_escape_latex(r.u_iso_str)} & {_escape_latex(r.b_iso_str)} \\\\"
        )
    lines.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    text = "\n".join(lines)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return text


def export_gpx_copy(session: RietveldSession, output_path: Path) -> Path:
    """Сохраняет и копирует актуальный файл проекта GSAS-II (.gpx) по указанному пути."""
    src_gpx = session.export_gpx_path()
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_gpx, dst)
    return dst


def export_phase_cifs(
    session: RietveldSession,
    output_dir: Path,
    active_only: bool = True,
) -> dict[str, Path]:
    """Экспортирует уточненную структуру каждой фазы в стандартный .cif через GSASIIscriptable."""
    if session.gpx is None or session.hist is None:
        raise RuntimeError("Сессия не инициализирована.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exported: dict[str, Path] = {}
    for phase in session.gpx.phases():
        if active_only:
            hap = phase.data.get("Histograms", {}).get(session.hist.name, {})
            if not hap.get("Use", True):
                continue
        safe_name = _sanitize_name(phase.name)
        cif_out = out_dir / f"refined_{safe_name}.cif"
        # В текущей версии GSASIIscriptable поддерживается только quickmode=True
        phase.export_CIF(str(cif_out), quickmode=True)
        exported[phase.name] = cif_out

    return exported


def export_article_bundle(
    session: RietveldSession,
    result: RefinementResult,
    output_zip_path: Optional[Path] = None,
    dpi: int = 300,
    style: str = "iucr",
    two_theta_range: Optional[tuple[float, float]] = None,
    show_background: bool = True,
    show_metrics_box: bool = True,
) -> bytes:
    """Собирает единый ZIP-архив «Пакет для статьи» (PNG, SVG, CSV, MD, TEX, GPX, CIF)."""
    sample_name = (
        session.diffraction_data.sample_name
        if session.diffraction_data is not None
        else None
    )
    radiation = (
        session.diffraction_data.radiation
        if session.diffraction_data is not None
        else None
    )

    png_bytes = export_publication_plot(
        result=result,
        fmt="png",
        dpi=dpi,
        style=style,
        two_theta_range=two_theta_range,
        show_background=show_background,
        show_metrics_box=show_metrics_box,
    )
    svg_bytes = export_publication_plot(
        result=result,
        fmt="svg",
        style=style,
        two_theta_range=two_theta_range,
        show_background=show_background,
        show_metrics_box=show_metrics_box,
    )

    rows = build_summary_rows(result, sample_name=sample_name, radiation=radiation)
    csv_bytes = export_summary_csv(rows)
    md_text = export_summary_markdown(rows)
    tex_text = export_summary_latex(rows)

    bundle_dir = session.session_dir / "_bundle_tmp"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    try:
        gpx_file = session.export_gpx_path()
        cif_files = export_phase_cifs(session, bundle_dir, active_only=True)

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"plot_{int(dpi)}dpi.png", png_bytes)
            zf.writestr("plot.svg", svg_bytes)
            zf.writestr("summary.csv", csv_bytes)
            zf.writestr("summary.md", md_text.encode("utf-8"))
            zf.writestr("summary.tex", tex_text.encode("utf-8"))
            zf.write(gpx_file, arcname="project.gpx")
            for cif_path in cif_files.values():
                zf.write(cif_path, arcname=cif_path.name)
            for ph in result.phases.values():
                if not ph.active or not ph.atoms:
                    continue
                ph_rows = build_atoms_rows(result, phase_name=ph.name, active_only=False)
                if not ph_rows:
                    continue
                safe_ph = _sanitize_name(ph.name)
                zf.writestr(f"atoms_{safe_ph}.csv", export_atoms_csv(ph_rows))
                zf.writestr(f"atoms_{safe_ph}.md", export_atoms_markdown(ph_rows).encode("utf-8"))
                zf.writestr(
                    f"atoms_{safe_ph}.tex",
                    export_atoms_latex(
                        ph_rows,
                        caption=f"Atomic coordinates and displacement parameters for {ph.name}.",
                        label=f"tab:atoms_{safe_ph}",
                    ).encode("utf-8"),
                )
        zip_bytes = zip_buf.getvalue()
    finally:
        shutil.rmtree(bundle_dir, ignore_errors=True)

    if output_zip_path is not None:
        out = Path(output_zip_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(zip_bytes)

    return zip_bytes
