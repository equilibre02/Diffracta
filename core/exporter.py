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

import base64
import csv
import html
import io
import math
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.diagnostics import (
    DiagnosticIssue,
    DiagnosticSeverity,
    analyze_refinement,
    humanize_gsas_param,
)
from core.dron_parser import RadiationMetadata
from core.gsas_engine import EIGHT_PI_SQ, ParamValue, RefinementResult, RietveldSession, _CYRILLIC_TRANSLIT
from core.version import APP_NAME, APP_VERSION

# Кристаллографические обозначения для безопасного преобразования в HTML-индексы <sub>
_SCIENTIFIC_SUBSCRIPT_MAP: dict[str, str] = {
    "F_calc": "F<sub>calc</sub>",
    "F_obs": "F<sub>obs</sub>",
    "F_hkl": "F<sub>hkl</sub>",
    "d_hkl": "d<sub>hkl</sub>",
    "d_min": "d<sub>min</sub>",
    "Q_max": "Q<sub>max</sub>",
    "R_wp": "R<sub>wp</sub>",
    "R_p": "R<sub>p</sub>",
    "R_exp": "R<sub>exp</sub>",
    "R_F": "R<sub>F</sub>",
    "Y_obs,i": "Y<sub>obs,i</sub>",
    "Y_calc,i": "Y<sub>calc,i</sub>",
    "Y_obs": "Y<sub>obs</sub>",
    "Y_calc": "Y<sub>calc</sub>",
    "Y_bkg": "Y<sub>bkg</sub>",
    "U_iso": "U<sub>iso</sub>",
    "U_eq": "U<sub>eq</sub>",
    "B_iso": "B<sub>iso</sub>",
    "B_overall": "B<sub>overall</sub>",
    "N_obs": "N<sub>obs</sub>",
    "N_vars": "N<sub>vars</sub>",
    "S_hist": "S<sub>hist</sub>",
    "S_p": "S<sub>p</sub>",
    "S_j": "S<sub>j</sub>",
    "W_p": "W<sub>p</sub>",
    "Z_p": "Z<sub>p</sub>",
    "M_p": "M<sub>p</sub>",
    "V_p": "V<sub>p</sub>",
    "Z_j": "Z<sub>j</sub>",
    "M_j": "M<sub>j</sub>",
    "V_j": "V<sub>j</sub>",
    "r_MD": "r<sub>MD</sub>",
    "μ_eff": "μ<sub>eff</sub>",
    "θ_max": "θ<sub>max</sub>",
    "2θ_min": "2θ<sub>min</sub>",
    "2θ_max": "2θ<sub>max</sub>",
    "2θ_start": "2θ<sub>start</sub>",
    "2θ_end": "2θ<sub>end</sub>",
    "Δ2θ_zero": "Δ2θ<sub>zero</sub>",
    "β_size": "β<sub>size</sub>",
    "β_strain": "β<sub>strain</sub>",
    "σ_i": "σ<sub>i</sub>",
    "σ_p": "σ<sub>p</sub>",
    "w_i": "w<sub>i</sub>",
    "T_k": "T<sub>k</sub>",
    "A_ij": "A<sub>ij</sub>",
    "B_0": "B<sub>0</sub>",
    "B_n": "B<sub>n</sub>",
}

_SCIENTIFIC_SUBSCRIPT_RE: re.Pattern[str] = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё0-9_])("
    + "|".join(re.escape(k) for k in sorted(_SCIENTIFIC_SUBSCRIPT_MAP, key=len, reverse=True))
    + r")(?![A-Za-zА-Яа-яЁё0-9_])"
)


def format_scientific_html(text: str) -> str:
    """Экранирует HTML и преобразует кристаллографические обозначения в нижние индексы <sub>.

    Безопасна к XSS и не искажает имена файлов (например, `history_meta.json`),
    идентификаторы (`step_id`) и коды диагностики (`RWP_DEGRADED`).
    """
    escaped = html.escape(str(text))
    return _SCIENTIFIC_SUBSCRIPT_RE.sub(
        lambda match: _SCIENTIFIC_SUBSCRIPT_MAP[match.group(1)],
        escaped,
    )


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
    translit = "".join(_CYRILLIC_TRANSLIT.get(ch, ch) for ch in str(name).strip())
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", translit).strip("_")
    safe = re.sub(r"_+", "_", safe)
    return safe or "phase"


def _unique_phase_slug(phase_name: str, phase_id: int, used_lower: set[str]) -> str:
    """Возвращает регистронезависимо уникальное безопасное имя фазы для CIF и таблиц в ZIP."""
    base = _sanitize_name(phase_name)
    if base.lower() not in used_lower:
        used_lower.add(base.lower())
        return base
    cand = f"{base}_p{int(phase_id)}"
    if cand.lower() not in used_lower:
        used_lower.add(cand.lower())
        return cand
    idx = 2
    while f"{cand}_{idx}".lower() in used_lower:
        idx += 1
    unique = f"{cand}_{idx}"
    used_lower.add(unique.lower())
    return unique


_SUPERSCRIPT_DIGITS: dict[str, str] = {
    "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
    "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", "-": "⁻",
}


def _to_superscript(num: int) -> str:
    return "".join(_SUPERSCRIPT_DIGITS[ch] for ch in str(int(num)))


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

    Правило (Acta Cryst. C §2.15):
    - Если первые две значащие цифры esd лежат в диапазоне 10..19 -> оставляются
      2 значащие цифры в скобках (16.99934 ± 0.00145 -> '16.9993(15)').
    - Если >= 20 -> оставляется 1 значащая цифра (16.99934 ± 0.0024 -> '16.999(2)',
      а при округлении 9.6 -> 10 сохраняется '1.235(10)').
    - Если prec_exp > 0 (ошибка >= 10), число выводится в научной записи
      ('1.2(2) × 10²', '1.235(15) × 10⁴'), чтобы скобки всегда лежали в (2..19).
    - Если esd is None или == 0 -> выводится фиксированное число с `fixed_decimals`
      знаками (и пометкой ' (fix)', если fixed_suffix=True).
    - Если esd отрицателен или не конечен (NaN/Inf) -> возвращается '—'.
    """
    if value is None or not math.isfinite(float(value)):
        return "—"

    val_d = Decimal(str(float(value)))

    if esd is not None:
        esd_f = float(esd)
        if not math.isfinite(esd_f) or esd_f < 0.0:
            return "—"
    else:
        esd_f = 0.0

    if esd is None or esd_f == 0.0:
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

    esd_d = Decimal(str(esd_f))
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

    # prec_exp > 0: используем научную нотацию (Acta Cryst. C §2.15), чтобы s.u. в скобках была в (2..19)
    val_exp = val_rounded.adjusted() if val_rounded != 0 else prec_exp
    if val_exp < prec_exp:
        val_exp = prec_exp
    mant_decimals = val_exp - prec_exp
    mant_quant = Decimal(10) ** (-mant_decimals) if mant_decimals > 0 else Decimal("1")
    mantissa = _normalize_decimal_zero(
        val_rounded.scaleb(-val_exp).quantize(mant_quant, rounding=ROUND_HALF_UP),
        mant_quant,
    )
    mant_str = f"{mantissa:.{mant_decimals}f}" if mant_decimals > 0 else f"{int(mantissa)}"
    return f"{mant_str}({esd_digits}) × 10{_to_superscript(val_exp)}"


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

    if tth.size == 0:
        raise ValueError("Пустой массив данных 2theta — невозможно построить публикационный график.")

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

    excl_mask = np.zeros(tth.shape, dtype=bool)
    excl_regions_clipped: list[tuple[float, float]] = []
    for ex_a, ex_b in (result.excluded_regions or []):
        ex_lo = min(float(ex_a), float(ex_b))
        ex_hi = max(float(ex_a), float(ex_b))
        excl_mask |= (tth >= ex_lo) & (tth <= ex_hi)
        clip_lo = max(lo, ex_lo)
        clip_hi = min(hi, ex_hi)
        if clip_hi > clip_lo:
            excl_regions_clipped.append((clip_lo, clip_hi))

    incl_mask = (~excl_mask) & np.isfinite(y_obs) & np.isfinite(y_calc) & np.isfinite(y_diff)
    if not np.any(incl_mask):
        incl_mask = np.isfinite(y_obs) & np.isfinite(y_calc) & np.isfinite(y_diff)
    if not np.any(incl_mask):
        raise ValueError("Нет конечных экспериментальных точек для построения графика.")

    y_min = float(min(np.min(y_obs[incl_mask]), np.min(y_calc[incl_mask])))
    y_max = float(max(np.max(y_obs[incl_mask]), np.max(y_calc[incl_mask])))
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

    diff_max = float(np.max(y_diff[incl_mask]))
    diff_min = float(np.min(y_diff[incl_mask]))
    diff_offset = y_ticks_bottom - 0.045 * span - diff_max
    y_diff_shifted = y_diff + diff_offset

    y_obs_plot = np.where(excl_mask, np.nan, y_obs)
    y_calc_plot = np.where(excl_mask, np.nan, y_calc)
    y_bkg_plot = np.where(excl_mask, np.nan, y_bkg)
    y_diff_plot = np.where(excl_mask, np.nan, y_diff_shifted)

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

        # 0. Штриховка исключённых областей 2theta
        for ex_idx, (ex_lo, ex_hi) in enumerate(excl_regions_clipped):
            ax.axvspan(
                ex_lo,
                ex_hi,
                facecolor="#F1F5F9",
                edgecolor="#94A3B8",
                hatch="///",
                alpha=0.55,
                linewidth=0.5,
                label="Исключено" if ex_idx == 0 else None,
                zorder=1,
            )

        # 1. Экспериментальные точки, расчет и фон
        ax.plot(
            tth,
            y_obs_plot,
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
            y_calc_plot,
            color=cfg["calc_color"],
            linewidth=cfg["line_width"],
            label=r"$Y_{\mathrm{calc}}$",
            zorder=3,
        )
        if show_background:
            ax.plot(
                tth,
                y_bkg_plot,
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
            y_diff_plot,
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
            "Le Bail (бесструктурный; только ячейка и профиль)" if result.mode == "lebail" else "Ритвельд",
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
        if radiation.monochromatic or radiation.lambda2 is None:
            rows.append(SummaryRow("Излучение", "Lambda (монохром.)", f"{radiation.lambda1:.5f}", "Å"))
        else:
            rows.append(SummaryRow("Излучение", "Lambda1", f"{radiation.lambda1:.5f}", "Å"))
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
        rows.append(SummaryRow("Метрики качества", "Max shift/ESD", f"{abs(m.max_shift_esd):.3f}", ""))
        conv_lbl = "Да" if (m.converged and abs(m.max_shift_esd) <= 0.1) else "Требуются циклы"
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
    if result.transparency.refined or abs(result.transparency.value) > 1e-6:
        rows.append(
            SummaryRow(
                "Глобальные параметры",
                "Прозрачность (Transparency)",
                _format_param_value(result.transparency, 4),
                "см (1/μ_eff; μ_eff в см⁻¹)",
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


def _escape_markdown_cell(text: Any) -> str:
    """Экранирует символ разделителя столбцов `|` и переносы строк в ячейках Markdown-таблиц."""
    s = str(text)
    s = s.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return s.replace("|", r"\|")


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
        lines.append(
            f"| {_escape_markdown_cell(row.section)} | {_escape_markdown_cell(row.parameter)} | "
            f"`{_escape_markdown_cell(row.value_str)}` | {_escape_markdown_cell(row.unit)} |"
        )
    text = "\n".join(lines) + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return text


_LATEX_TOKEN_MAP: dict[str, str] = {
    "R_F^2": r"$R_{F}^{2}$",
    "R_F²": r"$R_{F}^{2}$",
    "R_wp": r"$R_{\mathrm{wp}}$",
    "R_exp": r"$R_{\mathrm{exp}}$",
    "R_p": r"$R_{p}$",
    "R_F": r"$R_{F}$",
    "chi^2": r"$\chi^{2}$",
    "χ²": r"$\chi^{2}$",
    "N_obs": r"$N_{\mathrm{obs}}$",
    "N_vars": r"$N_{\mathrm{vars}}$",
    "U_iso": r"$U_{\mathrm{iso}}$",
    "U_eq": r"$U_{\mathrm{eq}}$",
    "B_iso": r"$B_{\mathrm{iso}}$",
    "μ_eff": r"$\mu_{\mathrm{eff}}$",
    "2θ": r"$2\theta$",
    "Å³": r"\AA{}$^{3}$",
    "Å²": r"\AA{}$^{2}$",
    "Å": r"\AA{}",
    "⁻¹": r"$^{-1}$",
    "²": r"$^{2}$",
    "³": r"$^{3}$",
    "⁰": r"$^{0}$",
    "¹": r"$^{1}$",
    "⁴": r"$^{4}$",
    "⁵": r"$^{5}$",
    "⁶": r"$^{6}$",
    "⁷": r"$^{7}$",
    "⁸": r"$^{8}$",
    "⁹": r"$^{9}$",
    "°": r"$^{\circ}$",
    "α": r"$\alpha$",
    "β": r"$\beta$",
    "γ": r"$\gamma$",
    "θ": r"$\theta$",
    "μ": r"$\mu$",
    "Δ": r"$\Delta$",
    "σ": r"$\sigma$",
    "λ": r"$\lambda$",
    "×": r"$\times$",
    "±": r"$\pm$",
    "—": "---",
    "–": "--",
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
}

_SUPERSCRIPT_TO_ASCII: dict[str, str] = {
    "⁰": "0",
    "¹": "1",
    "²": "2",
    "³": "3",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9",
    "⁻": "-",
    "⁺": "+",
}
_CYRILLIC_RE: re.Pattern[str] = re.compile(r"[А-Яа-яЁё]")


def _superscript_to_ascii(sup: str) -> str:
    return "".join(_SUPERSCRIPT_TO_ASCII.get(ch, ch) for ch in sup)


_LATEX_SINGLE_PASS_RE: re.Pattern[str] = re.compile(
    r"(?P<times_pow10>×\s*10(?P<times_exp>[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+))"
    r"|(?P<pow10_uni>10(?P<uni_exp>[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+))"
    r"|(?P<pow10_ascii>10\^(?P<ascii_exp>[+-]?\d+))"
    r"|"
    + "|".join(re.escape(k) for k in sorted(_LATEX_TOKEN_MAP, key=len, reverse=True))
)


def _escape_latex_match(match: re.Match[str]) -> str:
    times_exp = match.group("times_exp")
    if times_exp is not None:
        return rf"$\times 10^{{{_superscript_to_ascii(times_exp)}}}$"
    uni_exp = match.group("uni_exp")
    if uni_exp is not None:
        return rf"$10^{{{_superscript_to_ascii(uni_exp)}}}$"
    ascii_exp = match.group("ascii_exp")
    if ascii_exp is not None:
        return rf"$10^{{{ascii_exp}}}$"
    return _LATEX_TOKEN_MAP[match.group(0)]


def _escape_latex(text: str) -> str:
    """Однопроходно экранирует спецсимволы LaTeX и переводит научные метки в корректный math mode."""
    return _LATEX_SINGLE_PASS_RE.sub(_escape_latex_match, str(text))


def _latex_preamble_comments(texts: Iterable[str]) -> list[str]:
    """Формирует информационные комментарии о требуемых пакетах/компиляторе перед LaTeX-таблицей."""
    comments = [r"% Requires \usepackage{booktabs}."]
    if any(_CYRILLIC_RE.search(str(t)) for t in texts):
        comments.append(
            r"% Contains Cyrillic text: compile with XeLaTeX/LuaLaTeX (fontspec) "
            r"or pdfLaTeX with \usepackage[T2A]{fontenc}\usepackage[utf8]{inputenc}\usepackage[russian]{babel}."
        )
    return comments


def export_summary_latex(
    rows: list[SummaryRow],
    caption: str = "Crystallographic parameters and Rietveld refinement metrics.",
    label: str = "tab:rietveld_summary",
    output_path: Optional[Path] = None,
) -> str:
    """Генерирует готовую LaTeX-таблицу в стиле `booktabs` для научной статьи."""
    text_samples = [caption]
    for row in rows:
        text_samples.extend((row.section, row.parameter, row.value_str, row.unit))
    lines = _latex_preamble_comments(text_samples) + [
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
    if result.mode == "lebail":
        return []
    rows: list[AtomTableRow] = []
    for ph in result.phases.values():
        if phase_name is not None and ph.name != phase_name:
            continue
        if phase_name is None and active_only and not ph.active:
            continue
        if ph.lebail:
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
            f"| {_escape_markdown_cell(r.phase)} | `{_escape_markdown_cell(r.label)}` | {_escape_markdown_cell(r.element)} | {r.mult} | "
            f"`{_escape_markdown_cell(r.x_str)}` | `{_escape_markdown_cell(r.y_str)}` | `{_escape_markdown_cell(r.z_str)}` | "
            f"`{_escape_markdown_cell(r.frac_str)}` | `{_escape_markdown_cell(r.u_iso_str)}` | `{_escape_markdown_cell(r.b_iso_str)}` |"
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
    text_samples = [caption]
    for r in rows:
        text_samples.extend((r.phase, r.label))
    lines = _latex_preamble_comments(text_samples) + [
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


def export_fit_curves_csv(
    result: RefinementResult,
    output_path: Optional[Path] = None,
) -> bytes:
    """Экспортирует кривые профиля (two_theta, y_obs, y_calc, y_bkg, y_diff, used_in_fit, sigma, weight) в CSV (UTF-8-BOM)."""
    tth_arr = np.asarray(result.two_theta, dtype=np.float64)
    y_obs_arr = np.asarray(result.y_obs, dtype=np.float64)
    y_calc_arr = np.asarray(result.y_calc, dtype=np.float64)
    y_bkg_arr = np.asarray(result.y_bkg, dtype=np.float64)
    y_diff_arr = np.asarray(result.y_diff, dtype=np.float64)
    yw_arr = (
        np.asarray(result.y_weight, dtype=np.float64)
        if (result.y_weight is not None and len(result.y_weight) == tth_arr.size)
        else None
    )

    excl_mask = np.zeros(tth_arr.shape, dtype=bool)
    for ex_a, ex_b in (result.excluded_regions or []):
        ex_lo = min(float(ex_a), float(ex_b))
        ex_hi = max(float(ex_a), float(ex_b))
        excl_mask |= (tth_arr >= ex_lo) & (tth_arr <= ex_hi)

    sio = io.StringIO()
    writer = csv.writer(sio, lineterminator="\n")
    writer.writerow(["two_theta", "y_obs", "y_calc", "y_bkg", "y_diff", "used_in_fit", "sigma", "weight"])
    for idx in range(tth_arr.size):
        tth = float(tth_arr[idx])
        y_o = float(y_obs_arr[idx])
        y_c = float(y_calc_arr[idx])
        y_b = float(y_bkg_arr[idx])
        y_d = float(y_diff_arr[idx])
        is_excl = bool(excl_mask[idx])
        if yw_arr is not None:
            w_raw = float(yw_arr[idx])
            used = 0 if (is_excl or not math.isfinite(w_raw) or w_raw <= 0.0) else 1
            w_val = w_raw if used else 0.0
            sig_val = (1.0 / math.sqrt(w_val)) if (used and w_val > 0.0) else float("nan")
        else:
            used = 0 if (is_excl or not math.isfinite(y_o) or y_o <= 0.0) else 1
            sig_val = math.sqrt(max(y_o, 1.0)) if used else float("nan")
            w_val = (1.0 / (sig_val * sig_val)) if (used and sig_val > 0.0) else 0.0
        sig_str = f"{sig_val:.6f}" if math.isfinite(sig_val) else ""
        writer.writerow([
            f"{tth:.6f}",
            f"{y_o:.6f}",
            f"{y_c:.6f}",
            f"{y_b:.6f}",
            f"{y_d:.6f}",
            str(used),
            sig_str,
            f"{w_val:.10g}",
        ])

    payload = ("\ufeff" + sio.getvalue()).encode("utf-8")
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(payload)
    return payload


def resolve_session_radiation(session: RietveldSession) -> Optional[RadiationMetadata]:
    """Возвращает фактическое излучение из InstrumentParameters гистограммы GSAS-II (с фолбэком на diffraction_data)."""
    if session.gpx is not None and session.hist is not None:
        try:
            rad_info = session.get_radiation_info()
            if rad_info.get("lambda1") is not None:
                return RadiationMetadata(
                    lambda1=rad_info.get("lambda1"),
                    lambda2=rad_info.get("lambda2"),
                    ratio=rad_info.get("ratio"),
                    monochromatic=(rad_info.get("lambda2") is None),
                )
        except Exception:
            pass
    data = session.diffraction_data
    if data is not None and data.radiation.has_wavelengths:
        return data.radiation
    return None


def _resolve_report_context(
    session: RietveldSession,
    result: RefinementResult,
    issues: Optional[list[DiagnosticIssue]],
    summary_rows: Optional[list[SummaryRow]] = None,
    atom_rows: Optional[list[AtomTableRow]] = None,
    radiation: Optional[RadiationMetadata] = None,
) -> dict[str, Any]:
    """Собирает единый контекст метаданных, фаз, атомов, Критика и истории для сводного отчета."""
    data = session.diffraction_data
    sample_name = (
        (data.sample_name or data.source_path.name)
        if data is not None
        else session.session_name
    )
    source_file = data.source_path.name if data is not None else "—"
    source_format = data.source_format if data is not None else "—"

    resolved_rad: Optional[RadiationMetadata] = (
        radiation if radiation is not None else resolve_session_radiation(session)
    )

    excluded = list(result.excluded_regions)
    if not excluded and session.gpx is not None:
        excluded = session.get_excluded_regions()

    resolved_issues = list(issues) if issues is not None else analyze_refinement(current=result, previous=None)
    history = session.get_history() if session.gpx is not None else []
    phase_name_map = {ph.phase_id: ph.name for ph in result.phases.values()}
    active_phases = [ph for ph in result.phases.values() if ph.active]
    resolved_atom_rows = (
        list(atom_rows)
        if atom_rows is not None
        else (build_atoms_rows(result, active_only=True) if result.mode != "lebail" else [])
    )
    resolved_summary_rows = (
        list(summary_rows)
        if summary_rows is not None
        else build_summary_rows(result, sample_name=sample_name, radiation=resolved_rad)
    )

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "session_name": session.session_name,
        "sample_name": sample_name,
        "source_file": source_file,
        "source_format": source_format,
        "radiation": resolved_rad,
        "excluded_regions": excluded,
        "issues": resolved_issues,
        "history": history,
        "phase_name_map": phase_name_map,
        "active_phases": active_phases,
        "atom_rows": resolved_atom_rows,
        "summary_rows": resolved_summary_rows,
    }


def _format_radiation_summary(radiation: Optional[RadiationMetadata]) -> str:
    if radiation is None or radiation.lambda1 is None:
        return "—"
    if radiation.monochromatic or radiation.lambda2 is None:
        return f"λ = {radiation.lambda1:.5f} Å (монохроматическое)"
    parts = [f"λ₁ = {radiation.lambda1:.5f} Å", f"λ₂ = {radiation.lambda2:.5f} Å"]
    if radiation.ratio is not None:
        parts.append(f"R = {radiation.ratio:.3f}")
    return ", ".join(parts)


def _format_phase_report_records(result: RefinementResult) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for ph in result.phases.values():
        if not ph.active:
            continue
        wt_esd = (
            ph.weight_fraction_esd_pct
            if (ph.weight_fraction_esd_pct is not None and ph.weight_fraction_esd_pct > 0)
            else None
        )
        qpa_str = (
            format_val_esd(ph.weight_fraction_pct, wt_esd, fixed_decimals=2)
            if ph.weight_fraction_pct is not None
            else "—"
        )
        c = ph.cell
        md_str = (
            f"{_format_param_value(ph.march_dollase, 3)} {ph.march_dollase_hkl}"
            if (ph.march_dollase.refined or abs(ph.march_dollase.value - 1.0) > 1e-6)
            else "1.000 (fix)"
        )
        records.append(
            {
                "Фаза": ph.name,
                "Пр. группа": ph.space_group or "—",
                "QPA (wt.%)": qpa_str,
                "R_F (%)": f"{ph.rf:.2f}" if ph.rf is not None else "—",
                "R_F² (%)": f"{ph.rf2:.2f}" if ph.rf2 is not None else "—",
                "a (Å)": _format_param_value(c.a, 4),
                "b (Å)": _format_param_value(c.b, 4),
                "c (Å)": _format_param_value(c.c, 4),
                "α (°)": _format_param_value(c.alpha, 3),
                "β (°)": _format_param_value(c.beta, 3),
                "γ (°)": _format_param_value(c.gamma, 3),
                "V (Å³)": _format_param_value(c.volume, 2),
                "Size (нм)": _format_param_value(ph.size, 1, scale=1000.0),
                "Mustrain (10⁻⁶)": _format_param_value(ph.mustrain, 1),
                "March–Dollase": md_str,
            }
        )
    return records


def export_analysis_report_markdown(
    session: RietveldSession,
    result: RefinementResult,
    issues: Optional[list[DiagnosticIssue]] = None,
    output_path: Optional[Path] = None,
    summary_rows: Optional[list[SummaryRow]] = None,
    atom_rows: Optional[list[AtomTableRow]] = None,
    radiation: Optional[RadiationMetadata] = None,
) -> str:
    """Формирует единый самодостаточный аналитический отчёт в формате Markdown."""
    ctx = _resolve_report_context(
        session,
        result,
        issues,
        summary_rows=summary_rows,
        atom_rows=atom_rows,
        radiation=radiation,
    )
    m = result.metrics
    rad: Optional[RadiationMetadata] = ctx["radiation"]
    excl_list: list[tuple[float, float]] = ctx["excluded_regions"]
    excl_text = (
        ", ".join(f"{lo:.2f}°–{hi:.2f}°" for lo, hi in excl_list)
        if excl_list
        else "Нет"
    )
    mode_label = "Le Bail (бесструктурный)" if result.mode == "lebail" else "Полный метод Ритвельда"

    lines: list[str] = [
        f"# Отчёт по полнопрофильному рентгеноструктурному анализу — {ctx['sample_name']}",
        "",
        f"*Сформировано в {APP_NAME} v{APP_VERSION}: {ctx['generated_at']}*",
        "",
        "## 1. Метаданные эксперимента и глобальные параметры",
        "",
        "| Параметр | Значение |",
        "| :--- | :--- |",
        f"| Сессия | `{_escape_markdown_cell(ctx['session_name'])}` |",
        f"| Образец | {_escape_markdown_cell(ctx['sample_name'])} |",
        f"| Исходный файл | `{_escape_markdown_cell(ctx['source_file'])}` (формат: `{_escape_markdown_cell(ctx['source_format'])}`) |",
        f"| Излучение | {_escape_markdown_cell(_format_radiation_summary(rad))} |",
        f"| Режим уточнения | {_escape_markdown_cell(mode_label)} |",
        f"| Текущий шаг | #{result.step_id}: {_escape_markdown_cell(result.description)} |",
        f"| Диапазон 2θ | {result.limits[0]:.2f}° — {result.limits[1]:.2f}° |",
        f"| Исключённые области 2θ | {excl_text} |",
        f"| Zero-shift (°) | `{_format_param_value(result.zero, 4)}` |",
        f"| Sample displacement ({result.sample_displacement_key}, мкм) | `{_format_param_value(result.sample_displacement, 2)}` |",
        f"| Transparency (см, 1/μ_eff; μ_eff в см⁻¹) | `{_format_param_value(result.transparency, 4)}` |",
        f"| Асимметрия SH/L | `{_format_param_value(result.sh_l, 4)}` |",
        f"| Демпфирование (Damping) | `{result.damping:.2f}` |",
        "",
        "## 2. Метрики качества подгонки",
        "",
        "| Метрика | Значение | Единицы |",
        "| :--- | :--- | :--- |",
        f"| R_wp | {f'{m.rwp:.2f}' if m.rwp is not None else '—'} | % |",
        f"| R_p | {f'{m.rp:.2f}' if m.rp is not None else '—'} | % |",
        f"| R_exp | {f'{m.rexp:.2f}' if m.rexp is not None else '—'} | % |",
        f"| GOF | {f'{m.gof:.3f}' if m.gof is not None else '—'} | — |",
        f"| χ² | {f'{m.chi2:.3f}' if m.chi2 is not None else '—'} | — |",
        f"| Max shift/ESD (Δ/σ) | {f'{abs(m.max_shift_esd):.3f}' if m.max_shift_esd is not None else '—'} | — |",
        f"| Сходимость МНК | {'Да' if (m.converged and (m.max_shift_esd is None or abs(m.max_shift_esd) <= 0.1)) else 'Требуются циклы'} | — |",
        f"| Число точек (N_obs) / параметров (N_vars) | {m.n_obs} / {m.n_vars} | — |",
        "",
        "## 3. Сводная таблица активных фаз (формат IUCr `val(esd)`)",
        "",
    ]

    phase_records = _format_phase_report_records(result)
    if phase_records:
        cols = list(phase_records[0].keys())
        lines.append("| " + " | ".join(_escape_markdown_cell(c) for c in cols) + " |")
        lines.append("| " + " | ".join([":---"] * len(cols)) + " |")
        for rec in phase_records:
            lines.append("| " + " | ".join(_escape_markdown_cell(rec[c]) for c in cols) + " |")
        if result.mode != "lebail":
            lines.append("")
            lines.append(
                "> *Примечание по CIF:* экспортируемые файлы `refined_*.cif` формируются в структурном режиме "
                "GSAS-II (`quickmode`, без стандартных неопределённостей s.u.); полные значения `val(esd)` "
                "приведены в таблицах данного отчёта, `summary.csv` и `summary.tex`."
            )
    else:
        lines.append("_Активные фазы отсутствуют._")
    lines.append("")

    atom_rows: list[AtomTableRow] = ctx["atom_rows"]
    if atom_rows:
        lines.extend(
            [
                "## 4. Кристаллографическая таблица атомных параметров",
                "",
                export_atoms_markdown(atom_rows).strip(),
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## 4. Кристаллографическая таблица атомных параметров",
                "",
                "_В режиме Le Bail или при отсутствии атомной модели не формируется._",
                "",
            ]
        )

    lines.extend(["## 5. Диагностика «Научного критика» и сильные корреляции", ""])
    issues_list: list[DiagnosticIssue] = ctx["issues"]
    if issues_list:
        for iss in issues_list:
            lines.append(
                f"- **[{iss.severity.value} · `{iss.code}`] {iss.title}**  \n"
                f"  {iss.explanation}  \n"
                f"  *Рекомендация:* {iss.recommendation}"
            )
    else:
        lines.append("- Замечаний нет.")
    lines.append("")

    if result.high_correlations:
        phase_map = ctx["phase_name_map"]
        lines.extend(
            [
                "### Сильные корреляции (|r| > 0.85)",
                "",
                "| Параметр 1 | Параметр 2 | r |",
                "| :--- | :--- | :---: |",
            ]
        )
        for corr in result.high_correlations:
            v1 = _escape_markdown_cell(humanize_gsas_param(corr.var1, phase_map))
            v2 = _escape_markdown_cell(humanize_gsas_param(corr.var2, phase_map))
            lines.append(f"| {v1} | {v2} | {corr.correlation:.3f} |")
        lines.append("")
    else:
        lines.extend(["Корреляций с `|r| > 0.85` не обнаружено.", ""])

    lines.extend(
        [
            "## 6. Журнал истории шагов",
            "",
            "| Шаг | Описание | R_wp (%) | GOF | Время |",
            "| :---: | :--- | :---: | :---: | :--- |",
        ]
    )
    history = ctx["history"]
    if history:
        for rec in history:
            rwp_s = f"{rec.rwp:.2f}" if rec.rwp is not None else "—"
            gof_s = f"{rec.gof:.3f}" if rec.gof is not None else "—"
            lines.append(
                f"| {rec.step_id} | {_escape_markdown_cell(rec.description)} | {rwp_s} | {gof_s} | {_escape_markdown_cell(rec.timestamp)} |"
            )
    else:
        lines.append("| 0 | Нет записей истории | — | — | — |")

    text = "\n".join(lines) + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return text


def export_analysis_report_html(
    session: RietveldSession,
    result: RefinementResult,
    issues: Optional[list[DiagnosticIssue]] = None,
    plot_png_bytes: Optional[bytes] = None,
    dpi: int = 300,
    style: str = "iucr",
    two_theta_range: Optional[tuple[float, float]] = None,
    show_background: bool = True,
    show_metrics_box: bool = True,
    output_path: Optional[Path] = None,
    summary_rows: Optional[list[SummaryRow]] = None,
    atom_rows: Optional[list[AtomTableRow]] = None,
    radiation: Optional[RadiationMetadata] = None,
) -> bytes:
    """Формирует самодостаточный печатный HTML-отчёт (без внешних CDN) со встроенным графиком PNG."""
    ctx = _resolve_report_context(
        session,
        result,
        issues,
        summary_rows=summary_rows,
        atom_rows=atom_rows,
        radiation=radiation,
    )
    m = result.metrics
    rad: Optional[RadiationMetadata] = ctx["radiation"]

    if plot_png_bytes is None:
        plot_png_bytes = export_publication_plot(
            result=result,
            fmt="png",
            dpi=int(dpi),
            style=style,
            two_theta_range=two_theta_range,
            show_background=show_background,
            show_metrics_box=show_metrics_box,
        )
    img_b64 = base64.b64encode(plot_png_bytes).decode("ascii")

    excl_list: list[tuple[float, float]] = ctx["excluded_regions"]
    excl_text = ", ".join(f"{lo:.2f}°–{hi:.2f}°" for lo, hi in excl_list) if excl_list else "Нет"
    mode_label = "Le Bail (бесструктурный)" if result.mode == "lebail" else "Полный метод Ритвельда"
    conv_ok = bool(m.converged and (m.max_shift_esd is None or abs(m.max_shift_esd) <= 0.1))

    phase_records = _format_phase_report_records(result)
    if phase_records:
        p_cols = list(phase_records[0].keys())
        phases_thead = "".join(f"<th>{html.escape(c)}</th>" for c in p_cols)
        phases_tbody = "".join(
            "<tr>" + "".join(f"<td>{html.escape(rec[c])}</td>" for c in p_cols) + "</tr>"
            for rec in phase_records
        )
        phases_html = (
            f'<div class="table-wrap"><table><thead><tr>{phases_thead}</tr></thead>'
            f"<tbody>{phases_tbody}</tbody></table></div>"
        )
        if result.mode != "lebail":
            phases_html += (
                '<p class="muted" style="font-size:11.5px;margin-top:4px;">'
                "Примечание: экспортируемые файлы <code>refined_*.cif</code> формируются в структурном режиме "
                "GSAS-II (<code>quickmode</code>, без стандартных неопределённостей s.u.); полные значения "
                "<code>val(esd)</code> приведены в таблицах отчёта, <code>summary.csv</code> и <code>summary.tex</code>."
                "</p>"
            )
    else:
        phases_html = '<p class="muted">Активные фазы отсутствуют.</p>'

    atom_rows: list[AtomTableRow] = ctx["atom_rows"]
    if atom_rows:
        atom_headers = ("Фаза", "Атом", "Элем.", "Кратн.", "x", "y", "z", "frac", "U_iso/U_eq (Å²)", "B_iso (Å²)", "ADP", "Флаги")
        atoms_thead = "".join(f"<th>{html.escape(h)}</th>" for h in atom_headers)
        atoms_tbody = "".join(
            "<tr>"
            f"<td>{html.escape(r.phase)}</td>"
            f"<td><b>{html.escape(r.label)}</b></td>"
            f"<td>{html.escape(r.element)}</td>"
            f"<td>{r.mult}</td>"
            f'<td class="mono">{html.escape(r.x_str)}</td>'
            f'<td class="mono">{html.escape(r.y_str)}</td>'
            f'<td class="mono">{html.escape(r.z_str)}</td>'
            f'<td class="mono">{html.escape(r.frac_str)}</td>'
            f'<td class="mono">{html.escape(r.u_iso_str)}</td>'
            f'<td class="mono">{html.escape(r.b_iso_str)}</td>'
            f"<td>{html.escape(r.adp_type)}</td>"
            f"<td>{html.escape(r.refine_flags or 'fix')}</td>"
            "</tr>"
            for r in atom_rows
        )
        atoms_html = (
            f'<div class="table-wrap"><table><thead><tr>{atoms_thead}</tr></thead>'
            f"<tbody>{atoms_tbody}</tbody></table></div>"
        )
    else:
        atoms_html = '<p class="muted">Атомная таблица недоступна (режим Le Bail или отсутствие атомной модели).</p>'

    sev_class_map = {
        DiagnosticSeverity.ERROR: "sev-error",
        DiagnosticSeverity.WARNING: "sev-warn",
        DiagnosticSeverity.INFO: "sev-info",
        DiagnosticSeverity.OK: "sev-ok",
    }
    issues_cards = []
    for iss in ctx["issues"]:
        scls = sev_class_map.get(iss.severity, "sev-info")
        issues_cards.append(
            f'<div class="issue-card {scls}">'
            f'<div class="issue-head"><span class="badge">{html.escape(iss.severity.value)}</span> '
            f'<span class="mono">{html.escape(iss.code)}</span> — <strong>{format_scientific_html(iss.title)}</strong></div>'
            f'<div class="issue-body">{format_scientific_html(iss.explanation)}</div>'
            f'<div class="issue-rec"><b>Рекомендация:</b> {format_scientific_html(iss.recommendation)}</div>'
            "</div>"
        )
    issues_html = "\n".join(issues_cards) if issues_cards else '<p class="muted">Замечаний нет.</p>'

    if result.high_correlations:
        pmap = ctx["phase_name_map"]
        corr_rows_html = "".join(
            "<tr>"
            f"<td>{html.escape(humanize_gsas_param(c.var1, pmap))}</td>"
            f"<td>{html.escape(humanize_gsas_param(c.var2, pmap))}</td>"
            f'<td class="mono">{c.correlation:.3f}</td>'
            "</tr>"
            for c in result.high_correlations
        )
        corr_html = (
            "<h3>Сильные корреляции (|r| &gt; 0.85)</h3>"
            '<div class="table-wrap"><table><thead><tr><th>Параметр 1</th><th>Параметр 2</th><th>r</th></tr></thead>'
            f"<tbody>{corr_rows_html}</tbody></table></div>"
        )
    else:
        corr_html = '<p class="muted">Сильных корреляций (|r| &gt; 0.85) не обнаружено.</p>'

    hist_rows_html = "".join(
        "<tr>"
        f"<td>{rec.step_id}</td>"
        f"<td>{html.escape(rec.description)}</td>"
        f'<td class="mono">{f"{rec.rwp:.2f}" if rec.rwp is not None else "—"}</td>'
        f'<td class="mono">{f"{rec.gof:.3f}" if rec.gof is not None else "—"}</td>'
        f'<td class="mono">{html.escape(rec.timestamp)}</td>'
        "</tr>"
        for rec in ctx["history"]
    )
    history_html = (
        '<div class="table-wrap"><table><thead><tr><th>Шаг</th><th>Описание</th><th>R_wp (%)</th><th>GOF</th><th>Время</th></tr></thead>'
        f"<tbody>{hist_rows_html or '<tr><td colspan=5>Нет записей истории</td></tr>'}</tbody></table></div>"
    )

    doc_html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>{html.escape(APP_NAME)} — Отчёт: {html.escape(ctx['sample_name'])}</title>
<style>
  @page {{ margin: 14mm; size: A4; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: system-ui, -apple-system, 'Segoe UI', Roboto, Arial, sans-serif;
    color: #18181b;
    background: #ffffff;
    margin: 0;
    padding: 24px 32px;
    line-height: 1.45;
    font-size: 13px;
  }}
  .container {{ max-width: 1080px; margin: 0 auto; }}
  .doc-header {{
    border-bottom: 2px solid #18181b;
    padding-bottom: 10px;
    margin-bottom: 18px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
  }}
  h1 {{ font-size: 20px; margin: 0; font-weight: 700; }}
  h2 {{ font-size: 15px; margin: 22px 0 8px 0; border-bottom: 1px solid #e4e4e7; padding-bottom: 4px; }}
  h3 {{ font-size: 13.5px; margin: 14px 0 6px 0; }}
  .sub {{ color: #52525b; font-size: 12px; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; }}
  .muted {{ color: #71717a; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 10px;
    margin: 12px 0 18px 0;
  }}
  .kpi {{
    border: 1px solid #d4d4d8;
    border-radius: 6px;
    padding: 8px 10px;
    background: #fafafa;
  }}
  .kpi-label {{ font-size: 11px; color: #52525b; text-transform: uppercase; letter-spacing: 0.03em; }}
  .kpi-val {{ font-size: 16px; font-weight: 700; margin-top: 2px; }}
  .table-wrap {{ overflow-x: auto; margin-bottom: 10px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border: 1px solid #d4d4d8; padding: 5px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #f4f4f5; font-weight: 600; }}
  .plot-box {{ text-align: center; margin: 14px 0; page-break-inside: avoid; }}
  .plot-box img {{ max-width: 100%; height: auto; border: 1px solid #e4e4e7; }}
  .issue-card {{
    border: 1px solid #d4d4d8;
    border-left-width: 4px;
    border-radius: 5px;
    padding: 8px 10px;
    margin-bottom: 8px;
    page-break-inside: avoid;
  }}
  .sev-error {{ border-left-color: #dc2626; background: #fef2f2; }}
  .sev-warn {{ border-left-color: #d97706; background: #fffbeb; }}
  .sev-info {{ border-left-color: #2563eb; background: #eff6ff; }}
  .sev-ok {{ border-left-color: #16a34a; background: #f0fdf4; }}
  .badge {{ font-weight: 700; font-size: 11px; }}
  .issue-body {{ margin-top: 4px; }}
  .issue-rec {{ margin-top: 3px; color: #3f3f46; font-size: 12px; }}
  sub, sup {{ font-size: 0.72em; line-height: 0; }}
  @media print {{
    body {{ padding: 0; }}
    h2 {{ page-break-after: avoid; }}
  }}
</style>
</head>
<body>
<div class="container">
  <div class="doc-header">
    <div>
      <h1>Отчёт по рентгеноструктурному анализу: {html.escape(ctx['sample_name'])}</h1>
      <div class="sub">Сессия: <span class="mono">{html.escape(ctx['session_name'])}</span> · Режим: {html.escape(mode_label)} · Шаг #{result.step_id}: {html.escape(result.description)}</div>
    </div>
    <div class="sub">{html.escape(APP_NAME)} v{html.escape(APP_VERSION)} (GSAS-II)<br>{html.escape(ctx['generated_at'])}</div>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">R_wp</div><div class="kpi-val">{f"{m.rwp:.2f}%" if m.rwp is not None else "—"}</div></div>
    <div class="kpi"><div class="kpi-label">R_p / R_exp</div><div class="kpi-val">{f"{m.rp:.2f}%" if m.rp is not None else "—"} / {f"{m.rexp:.2f}%" if m.rexp is not None else "—"}</div></div>
    <div class="kpi"><div class="kpi-label">GOF / χ²</div><div class="kpi-val">{f"{m.gof:.3f}" if m.gof is not None else "—"} / {f"{m.chi2:.3f}" if m.chi2 is not None else "—"}</div></div>
    <div class="kpi"><div class="kpi-label">Max Δ/σ</div><div class="kpi-val">{f"{abs(m.max_shift_esd):.3f}" if m.max_shift_esd is not None else "—"}</div></div>
    <div class="kpi"><div class="kpi-label">Сходимость</div><div class="kpi-val">{"Да" if conv_ok else "Нет"}</div></div>
  </div>

  <div class="plot-box">
    <img src="data:image/png;base64,{img_b64}" alt="График уточнения Ритвельда">
  </div>

  <h2>1. Метаданные эксперимента и глобальные параметры</h2>
  <div class="table-wrap">
    <table>
      <tbody>
        <tr><th>Исходный файл и формат</th><td><span class="mono">{html.escape(ctx['source_file'])}</span> ({html.escape(ctx['source_format'])})</td><th>Излучение</th><td>{html.escape(_format_radiation_summary(rad))}</td></tr>
        <tr><th>Диапазон 2θ</th><td>{result.limits[0]:.2f}° — {result.limits[1]:.2f}°</td><th>Исключённые области</th><td>{html.escape(excl_text)}</td></tr>
        <tr><th>N_obs / N_vars</th><td>{m.n_obs} / {m.n_vars}</td><th>Damping</th><td class="mono">{result.damping:.2f}</td></tr>
        <tr><th>Zero-shift (°)</th><td class="mono">{html.escape(_format_param_value(result.zero, 4))}</td><th>Sample disp. ({html.escape(result.sample_displacement_key)}, мкм)</th><td class="mono">{html.escape(_format_param_value(result.sample_displacement, 2))}</td></tr>
        <tr><th>Transparency (см, 1/μ_eff; μ_eff в см⁻¹)</th><td class="mono">{html.escape(_format_param_value(result.transparency, 4))}</td><th>Асимметрия SH/L</th><td class="mono">{html.escape(_format_param_value(result.sh_l, 4))}</td></tr>
      </tbody>
    </table>
  </div>

  <h2>2. Сводная таблица активных фаз (формат IUCr val(esd))</h2>
  {phases_html}

  <h2>3. Кристаллографическая таблица атомных параметров</h2>
  {atoms_html}

  <h2>4. Диагностика «Научного критика» и сильные корреляции</h2>
  {issues_html}
  {corr_html}

  <h2>5. Журнал истории шагов</h2>
  {history_html}
</div>
</body>
</html>
"""
    payload = doc_html.encode("utf-8")
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(payload)
    return payload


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
    """Экспортирует уточненную структуру каждой фазы в структурный .cif через GSASIIscriptable (quickmode)."""
    if session.gpx is None or session.hist is None:
        raise RuntimeError("Сессия не инициализирована.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exported: dict[str, Path] = {}
    used_slugs_lower: set[str] = set()
    hist_phases = (
        session._hist_phases()
        if hasattr(session, "_hist_phases")
        else list(session.gpx.phases())
    )
    for phase in hist_phases:
        if active_only:
            hap = phase.data.get("Histograms", {}).get(session.hist.name, {})
            if not hap.get("Use", True):
                continue
        safe_name = _unique_phase_slug(phase.name, int(phase.id), used_slugs_lower)
        cif_out = out_dir / f"refined_{safe_name}.cif"
        # В текущей версии GSASIIscriptable поддерживается только quickmode=True (структурный CIF без s.u.)
        phase.export_CIF(str(cif_out), quickmode=True)
        exported[phase.name] = cif_out

    return exported


def build_export_bundle_artifacts(
    session: RietveldSession,
    result: RefinementResult,
    output_zip_path: Optional[Path] = None,
    dpi: int = 300,
    style: str = "iucr",
    two_theta_range: Optional[tuple[float, float]] = None,
    show_background: bool = True,
    show_metrics_box: bool = True,
    issues: Optional[list[DiagnosticIssue]] = None,
) -> dict[str, Any]:
    """За один проход формирует все артефакты экспорта (PNG, SVG, таблицы, отчёты, GPX, CIF) и ZIP."""
    sample_name = (
        session.diffraction_data.sample_name
        if session.diffraction_data is not None
        else None
    )
    radiation = resolve_session_radiation(session)
    is_lebail = result.mode == "lebail"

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
    md_bytes = export_summary_markdown(rows).encode("utf-8")
    tex_bytes = export_summary_latex(rows).encode("utf-8")

    atom_rows = [] if is_lebail else build_atoms_rows(result, active_only=True)
    atoms_csv_bytes = export_atoms_csv(atom_rows) if atom_rows else b""
    atoms_tex_bytes = export_atoms_latex(atom_rows).encode("utf-8") if atom_rows else b""

    fit_curves_bytes = export_fit_curves_csv(result)
    report_md_bytes = export_analysis_report_markdown(
        session,
        result,
        issues=issues,
        summary_rows=rows,
        atom_rows=atom_rows,
        radiation=radiation,
    ).encode("utf-8")
    report_html_bytes = export_analysis_report_html(
        session,
        result,
        issues=issues,
        plot_png_bytes=png_bytes,
        dpi=dpi,
        style=style,
        two_theta_range=two_theta_range,
        show_background=show_background,
        show_metrics_box=show_metrics_box,
        summary_rows=rows,
        atom_rows=atom_rows,
        radiation=radiation,
    )

    with tempfile.TemporaryDirectory(prefix="diffracta_bundle_") as tmp_dir_str:
        bundle_dir = Path(tmp_dir_str)
        gpx_file = session.export_gpx_path()
        gpx_bytes = gpx_file.read_bytes()
        if is_lebail:
            cif_bytes_map: dict[str, bytes] = {}
        else:
            cif_files = export_phase_cifs(session, bundle_dir, active_only=True)
            lebail_phase_names = {ph.name for ph in result.phases.values() if ph.lebail}
            cif_bytes_map = {
                p.name: p.read_bytes()
                for pname, p in cif_files.items()
                if pname not in lebail_phase_names
            }

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"plot_{int(dpi)}dpi.png", png_bytes)
            zf.writestr("plot.svg", svg_bytes)
            zf.writestr("summary.csv", csv_bytes)
            zf.writestr("summary.md", md_bytes)
            zf.writestr("summary.tex", tex_bytes)
            zf.writestr("fit_curves.csv", fit_curves_bytes)
            zf.writestr("report.md", report_md_bytes)
            zf.writestr("report.html", report_html_bytes)
            zf.writestr("project.gpx", gpx_bytes)
            for cif_name, cif_data in cif_bytes_map.items():
                zf.writestr(cif_name, cif_data)
            if not is_lebail:
                used_atom_slugs_lower: set[str] = set()
                atom_rows_by_phase: dict[str, list[AtomTableRow]] = {}
                for ar in atom_rows:
                    atom_rows_by_phase.setdefault(ar.phase, []).append(ar)
                for ph in result.phases.values():
                    if not ph.active or ph.lebail or not ph.atoms:
                        continue
                    ph_rows = atom_rows_by_phase.get(ph.name) or []
                    if not ph_rows:
                        continue
                    safe_ph = _unique_phase_slug(ph.name, int(ph.phase_id), used_atom_slugs_lower)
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

    if output_zip_path is not None:
        out = Path(output_zip_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(zip_bytes)

    return {
        "dpi": int(dpi),
        "png": png_bytes,
        "svg": svg_bytes,
        "csv": csv_bytes,
        "md": md_bytes,
        "tex": tex_bytes,
        "atoms_csv": atoms_csv_bytes,
        "atoms_tex": atoms_tex_bytes,
        "fit_curves_csv": fit_curves_bytes,
        "report_md": report_md_bytes,
        "report_html": report_html_bytes,
        "gpx": gpx_bytes,
        "cifs": cif_bytes_map,
        "zip": zip_bytes,
    }


def export_article_bundle(
    session: RietveldSession,
    result: RefinementResult,
    output_zip_path: Optional[Path] = None,
    dpi: int = 300,
    style: str = "iucr",
    two_theta_range: Optional[tuple[float, float]] = None,
    show_background: bool = True,
    show_metrics_box: bool = True,
    issues: Optional[list[DiagnosticIssue]] = None,
) -> bytes:
    """Собирает единый ZIP-архив «Пакет для статьи» (PNG, SVG, CSV, MD, TEX, HTML отчёт, кривые, GPX, CIF)."""
    artifacts = build_export_bundle_artifacts(
        session=session,
        result=result,
        output_zip_path=output_zip_path,
        dpi=dpi,
        style=style,
        two_theta_range=two_theta_range,
        show_background=show_background,
        show_metrics_box=show_metrics_box,
        issues=issues,
    )
    return bytes(artifacts["zip"])
