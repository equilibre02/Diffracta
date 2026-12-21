"""Инструменты фазового скрининга, поиска пиков и диагностики текстуры для Diffracta.

Функционал:
- Поиск значимых пиков на экспериментальной порошковой дифрактограмме с устойчивой
  оценкой локального фона и шума (корректно работает при высоком флуоресцентном фоне).
- Сопоставление найденных пиков со штрихами Брэгга подключённых фаз и выявление
  неиндексированных пиков (потенциальных примесей).
- Экспорт списка экспериментальных пиков (2θ, d, I_rel) в CSV для фазового поиска.
- Диагностика преимущественной ориентации (текстуры) по отношению Fo²/Fc² рефлексов (h k l)
  с ранжированием осей-кандидатов для модели March–Dollase.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np
from scipy import ndimage, signal

if TYPE_CHECKING:
    from core.gsas_engine import BraggReflection


@dataclass
class ExperimentalPeak:
    """Найденный пик экспериментальной дифрактограммы."""

    two_theta: float
    d_spacing: float
    intensity: float
    net_intensity: float
    rel_intensity_pct: float
    prominence: float
    matched_phases: list[str] = field(default_factory=list)
    unindexed: bool = False


@dataclass(frozen=True)
class ReflectionTextureRow:
    """Строка анализа текстуры по конкретному брэгговскому рефлексу (h k l)."""

    h: int
    k: int
    l: int
    hkl_str: str
    mult: int
    two_theta: float
    d_spacing: float
    f_obs_sq: float
    f_calc_sq: float
    raw_ratio: float
    norm_ratio: float


@dataclass
class TextureAnalysisReport:
    """Сводный результат анализа отклонений Fo²/Fc² для выявления текстуры."""

    median_ratio: float
    spread_factor: float
    strongest_reflections: list[ReflectionTextureRow]
    top_enhanced: list[ReflectionTextureRow]
    top_suppressed: list[ReflectionTextureRow]
    candidate_axes: list[tuple[int, int, int]]
    texture_suspected: bool


def _primitive_hkl(h: int, k: int, l: int) -> tuple[int, int, int]:
    """Приводит вектор (h, k, l) к примитивному взаимно простому виду."""
    g = math.gcd(abs(h), math.gcd(abs(k), abs(l)))
    if g <= 1:
        return (int(h), int(k), int(l))
    return (int(h // g), int(k // g), int(l // g))


def detect_experimental_peaks(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    lambda1: float,
    limits: Optional[tuple[float, float]] = None,
    excluded_regions: Optional[Sequence[tuple[float, float]]] = None,
    prominence_sigma: float = 5.0,
    min_distance_deg: float = 0.15,
    phase_reflections: Optional[dict[str, list["BraggReflection"]]] = None,
    match_tol_deg: float = 0.25,
    lambda2: Optional[float] = None,
    wavelength_ratio: Optional[float] = None,
    min_rel_fc2: float = 0.005,
) -> list[ExperimentalPeak]:
    """Находит значимые пики эксперимента и сопоставляет их со штрихами Брэгга фаз.

    Учитывает исключённые области ДО расчёта фона/шума/порогов, поддерживает дублет Kα2
    и фильтрует рефлексы с пренебрежимо малым Fc² (< min_rel_fc2 * max_Fc²) в режиме Ритвельда.
    """
    tth = np.asarray(two_theta, dtype=np.float64)
    y = np.asarray(intensity, dtype=np.float64)
    if tth.size != y.size or tth.size < 5 or lambda1 <= 0.0 or not math.isfinite(lambda1):
        return []

    finite_mask = np.isfinite(tth) & np.isfinite(y)
    if limits is not None:
        lo, hi = float(limits[0]), float(limits[1])
        finite_mask &= (tth >= lo) & (tth <= hi)
    tth = tth[finite_mask]
    y = y[finite_mask]
    if tth.size < 5:
        return []

    # 1. Маскируем исключённые области ДО оценки фона, шума и порога max_net (P1-09)
    excl = [(float(min(a, b)), float(max(a, b))) for a, b in (excluded_regions or [])]
    allowed_mask = np.ones(tth.size, dtype=bool)
    for ex_lo, ex_hi in excl:
        allowed_mask &= ~((tth >= ex_lo) & (tth <= ex_hi))
    if int(np.sum(allowed_mask)) < 5:
        return []

    diffs = np.diff(tth)
    pos_diffs = diffs[diffs > 0.0]
    if pos_diffs.size == 0:
        return []
    step = float(np.median(pos_diffs))
    if step <= 0.0 or not math.isfinite(step):
        return []

    # Для сглаживающих/процентильных фильтров интерполируем исключённые провалы/пики держателя
    if not np.all(allowed_mask):
        y_clean = np.interp(tth, tth[allowed_mask], y[allowed_mask])
    else:
        y_clean = y

    # Устойчивая оценка плавно меняющегося фона (в т.ч. высокий флуоресцентный фон)
    win = max(15, min(int(round(3.0 / step)), max(15, tth.size // 4)))
    if win % 2 == 0:
        win += 1
    bkg_raw = ndimage.percentile_filter(y_clean, percentile=15, size=win, mode="nearest")
    smooth_win = max(5, win // 3)
    if smooth_win % 2 == 0:
        smooth_win += 1
    bkg_local = ndimage.uniform_filter1d(bkg_raw, size=smooth_win, mode="nearest")
    y_net = y_clean - bkg_local

    # Двойная робастная оценка шума строго на разрешённых точках
    tri_ok = allowed_mask[:-2] & allowed_mask[1:-1] & allowed_mask[2:]
    if np.any(tri_ok):
        d2 = y[2:][tri_ok] - 2.0 * y[1:-1][tri_ok] + y[:-2][tri_ok]
        sigma_diff = float(np.median(np.abs(d2 - np.median(d2)))) / (0.67448975 * math.sqrt(6.0))
    else:
        sigma_diff = 0.0
    y_net_allowed = y_net[allowed_mask]
    bg_cut = np.percentile(y_net_allowed, 65)
    bg_vals = y_net_allowed[y_net_allowed <= bg_cut]
    sigma_bkg = (
        1.4826 * float(np.median(np.abs(bg_vals - np.median(bg_vals))))
        if bg_vals.size > 0
        else 0.0
    )
    sigma_noise = max(sigma_diff, sigma_bkg)

    # Мягкое сглаживание от одиночных выбросов для поиска вершин при мелком шаге
    y_search = ndimage.gaussian_filter1d(y_net, sigma=1.0) if step < 0.05 else y_net.copy()
    y_search[~allowed_mask] = 0.0
    max_net = float(np.max(y_search[allowed_mask]))
    if max_net <= 0.0 or not math.isfinite(max_net):
        return []

    min_prom = max(float(prominence_sigma) * sigma_noise, 0.002 * max_net)
    min_height = max(3.0 * sigma_noise, 0.0015 * max_net)
    distance_pts = max(1, int(round(float(min_distance_deg) / step)))

    peak_indices, props = signal.find_peaks(
        y_search,
        prominence=min_prom,
        distance=distance_pts,
        height=min_height,
    )
    if len(peak_indices) == 0:
        return []

    refine_half = max(1, int(round(0.04 / step)))
    prominences = props.get("prominences", np.zeros(len(peak_indices), dtype=np.float64))

    dedup_by_idx: dict[int, tuple[float, float]] = {}
    for raw_idx, prom_val in zip(peak_indices, prominences):
        i0 = max(0, int(raw_idx) - refine_half)
        i1 = min(int(y_net.size), int(raw_idx) + refine_half + 1)
        seg_mask = allowed_mask[i0:i1]
        if not np.any(seg_mask):
            continue
        seg_vals = np.where(seg_mask, y_net[i0:i1], -np.inf)
        best_idx = i0 + int(np.argmax(seg_vals))
        peak_tth = float(tth[best_idx])
        if not allowed_mask[best_idx]:
            continue
        net_val = max(float(y_net[best_idx]), 0.0)
        prev = dedup_by_idx.get(best_idx)
        if prev is None or net_val > prev[0]:
            dedup_by_idx[best_idx] = (net_val, float(prom_val))

    if not dedup_by_idx:
        return []

    # Готовим отсортированные массивы положений рефлексов (с фильтром по Fc² и дублетом Kα2)
    use_ka2 = (
        lambda2 is not None
        and math.isfinite(float(lambda2))
        and float(lambda2) > 0.0
        and abs(float(lambda2) - float(lambda1)) >= 1e-6
        and (wavelength_ratio is None or float(wavelength_ratio) > 0.0)
    )
    lam_ratio_factor = (float(lambda2) / float(lambda1)) if use_ka2 else 1.0

    phase_arrays: dict[str, np.ndarray] = {}
    if phase_reflections:
        for pname, refls in phase_reflections.items():
            if not refls:
                continue
            fc2_vals = [
                float(r.f_calc_sq)
                for r in refls
                if r.f_calc_sq is not None and math.isfinite(float(r.f_calc_sq))
            ]
            if fc2_vals:
                max_fc2 = max(fc2_vals)
                if max_fc2 <= 0.0:
                    continue
                thresh = max(0.0, float(min_rel_fc2)) * max_fc2
                kept_refls = [
                    r
                    for r in refls
                    if r.f_calc_sq is not None
                    and math.isfinite(float(r.f_calc_sq))
                    and float(r.f_calc_sq) >= thresh
                ]
            else:
                kept_refls = list(refls)

            if not kept_refls:
                continue

            positions: list[float] = []
            for r in kept_refls:
                pos1 = float(r.two_theta)
                if not math.isfinite(pos1):
                    continue
                positions.append(pos1)
                if use_ka2:
                    s2 = math.sin(math.radians(pos1 / 2.0)) * lam_ratio_factor
                    if 0.0 < s2 < 1.0:
                        pos2 = 2.0 * math.degrees(math.asin(s2))
                        if math.isfinite(pos2):
                            positions.append(pos2)
            if positions:
                phase_arrays[pname] = np.sort(np.asarray(positions, dtype=np.float64))

    max_net_found = max((val[0] for val in dedup_by_idx.values()), default=1.0)
    if max_net_found <= 0.0:
        max_net_found = 1.0
    tol = max(float(match_tol_deg), 1e-6)

    peaks_out: list[ExperimentalPeak] = []
    for idx in sorted(dedup_by_idx.keys()):
        net_val, prom_val = dedup_by_idx[idx]
        peak_tth = float(tth[idx])
        sin_th = math.sin(math.radians(peak_tth / 2.0))
        if sin_th <= 0.0:
            continue
        d_val = float(lambda1) / (2.0 * sin_th)

        matched: list[str] = []
        for pname, ref_tths in phase_arrays.items():
            pos = int(np.searchsorted(ref_tths, peak_tth))
            hit_right = pos < ref_tths.size and abs(float(ref_tths[pos]) - peak_tth) <= tol
            hit_left = pos > 0 and abs(float(ref_tths[pos - 1]) - peak_tth) <= tol
            if hit_right or hit_left:
                matched.append(pname)
        matched.sort()

        peaks_out.append(
            ExperimentalPeak(
                two_theta=peak_tth,
                d_spacing=d_val,
                intensity=float(y[idx]),
                net_intensity=net_val,
                rel_intensity_pct=100.0 * net_val / max_net_found,
                prominence=prom_val,
                matched_phases=matched,
                unindexed=(len(matched) == 0),
            )
        )

    peaks_out.sort(key=lambda p: p.two_theta)
    return peaks_out


def export_peaks_csv(
    peaks: Sequence[ExperimentalPeak],
    output_path: Optional[Path] = None,
) -> bytes:
    """Экспортирует список найденных пиков эксперимента (2θ, d, I_rel) в CSV (UTF-8-BOM)."""
    sio = io.StringIO()
    writer = csv.writer(sio, lineterminator="\n")
    writer.writerow(["2theta (deg)", "d (A)", "I_obs", "I_net", "I_rel (%)", "Фазы", "Статус"])
    for pk in peaks:
        phases_str = ", ".join(pk.matched_phases) if pk.matched_phases else "—"
        status_str = "Не индексирован" if pk.unindexed else "Покрыт"
        writer.writerow(
            [
                f"{pk.two_theta:.4f}",
                f"{pk.d_spacing:.5f}",
                f"{pk.intensity:.1f}",
                f"{pk.net_intensity:.1f}",
                f"{pk.rel_intensity_pct:.2f}",
                phases_str,
                status_str,
            ]
        )

    payload = ("\ufeff" + sio.getvalue()).encode("utf-8")
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(payload)
    return payload


def analyze_reflection_texture(
    reflections: Sequence["BraggReflection"],
    top_n: int = 20,
) -> TextureAnalysisReport:
    """Анализирует отношение Fo²/Fc² по рефлексам (h k l) для выявления текстуры."""
    valid = [
        r
        for r in reflections
        if (
            r.f_obs_sq is not None
            and r.f_calc_sq is not None
            and math.isfinite(float(r.f_obs_sq))
            and math.isfinite(float(r.f_calc_sq))
            and float(r.f_obs_sq) > 0.0
            and float(r.f_calc_sq) > 0.0
        )
    ]
    if not valid:
        return TextureAnalysisReport(
            median_ratio=1.0,
            spread_factor=1.0,
            strongest_reflections=[],
            top_enhanced=[],
            top_suppressed=[],
            candidate_axes=[],
            texture_suspected=False,
        )

    max_fc2 = max(float(r.f_calc_sq) for r in valid)  # type: ignore[arg-type]
    max_fo2 = max(float(r.f_obs_sq) for r in valid)  # type: ignore[arg-type]

    significant = [r for r in valid if float(r.f_calc_sq) >= 0.02 * max_fc2]  # type: ignore[arg-type]
    if len(significant) < 5:
        significant = [r for r in valid if float(r.f_calc_sq) >= 0.005 * max_fc2]  # type: ignore[arg-type]
    if len(significant) < 5:
        significant = valid

    raw_ratios = np.asarray(
        [float(r.f_obs_sq) / float(r.f_calc_sq) for r in significant],  # type: ignore[arg-type]
        dtype=np.float64,
    )
    median_ratio = float(np.median(raw_ratios))
    if median_ratio <= 0.0 or not math.isfinite(median_ratio):
        median_ratio = 1.0

    rows: list[ReflectionTextureRow] = []
    for r in significant:
        fo2 = float(r.f_obs_sq)  # type: ignore[arg-type]
        fc2 = float(r.f_calc_sq)  # type: ignore[arg-type]
        raw_r = fo2 / fc2
        norm_r = raw_r / median_ratio
        rows.append(
            ReflectionTextureRow(
                h=int(r.h),
                k=int(r.k),
                l=int(r.l),
                hkl_str=f"({int(r.h)} {int(r.k)} {int(r.l)})",
                mult=int(r.mult),
                two_theta=float(r.two_theta),
                d_spacing=float(r.d_spacing),
                f_obs_sq=fo2,
                f_calc_sq=fc2,
                raw_ratio=raw_r,
                norm_ratio=norm_r,
            )
        )

    n_cap = max(int(top_n), 1)
    strongest = sorted(rows, key=lambda x: x.f_obs_sq, reverse=True)[:n_cap]
    top_enhanced = sorted(
        (x for x in rows if x.norm_ratio > 1.0),
        key=lambda x: x.norm_ratio,
        reverse=True,
    )[: min(n_cap, 10)]
    top_suppressed = sorted(
        (x for x in rows if x.norm_ratio < 1.0),
        key=lambda x: x.norm_ratio,
    )[: min(n_cap, 10)]

    strong_subset = [
        x for x in rows if x.f_calc_sq >= 0.05 * max_fc2 and x.f_obs_sq >= 0.05 * max_fo2
    ]
    spread_source = strong_subset if len(strong_subset) >= 4 else rows
    min_nr = min(x.norm_ratio for x in spread_source)
    max_nr = max(x.norm_ratio for x in spread_source)
    spread_factor = float(max_nr / min_nr) if min_nr > 0.0 else 1.0
    # Не объявляем текстуру по единственному выбросу (например, перекрытию 1 линии с примесью):
    # требуем систематического отклонения >= 2 сильных рефлексов от медианы (>= 1.5x или <= 1/1.5x).
    deviant_count = sum(
        1 for x in strong_subset if (x.norm_ratio >= 1.5 or x.norm_ratio <= (1.0 / 1.5))
    )
    texture_suspected = bool(
        len(strong_subset) >= 4 and spread_factor > 2.5 and deviant_count >= 2
    )

    scored = sorted(
        rows,
        key=lambda x: abs(math.log(max(x.norm_ratio, 1e-6))) * math.sqrt(max(x.f_obs_sq / max_fo2, 0.0)),
        reverse=True,
    )
    candidate_axes: list[tuple[int, int, int]] = []
    seen_axes: set[tuple[int, int, int]] = set()
    for row in scored:
        ax = _primitive_hkl(row.h, row.k, row.l)
        if ax == (0, 0, 0) or ax in seen_axes:
            continue
        seen_axes.add(ax)
        candidate_axes.append(ax)
        if len(candidate_axes) >= 6:
            break

    return TextureAnalysisReport(
        median_ratio=median_ratio,
        spread_factor=spread_factor,
        strongest_reflections=strongest,
        top_enhanced=top_enhanced,
        top_suppressed=top_suppressed,
        candidate_axes=candidate_axes,
        texture_suspected=texture_suspected,
    )
