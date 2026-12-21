"""Научный «Критик» (универсальный физический аудит результатов уточнения PXRD).

Анализирует результаты GSAS-II (RefinementResult) для любых порошковых материалов:
- деградация сходимости (рост R_wp);
- нефизичный профиль (Mustrain < 0, Size <= 0 или < 2 нм, SH/L вне [0, 0.1]);
- критический Zero-shift и конфликт Zero + Sample displacement;
- нефизичные атомные параметры (U_iso < 0, U_iso > 0.15 Å² [0.25 Å² для H/D], frac вне [0, 1.05])
  и экстремальная текстура;
- сильные корреляции из ковариационной матрицы с переводом имен GSAS-II на понятный русский;
- риск свободного уточнения координат легких атомов (H, D, Li, Be, B, C, N, O, F) на лабораторном XRD;
- повышенный R_wp / GOF в режиме Ритвельда при корректном профиле (структурная диагностика).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Optional

from core.gsas_engine import EIGHT_PI_SQ, AtomInfo, RefinementResult, is_p1_large_atom_model
from core.phase_analysis import analyze_reflection_texture

# Легкие элементы, координаты которых опасно свободно уточнять на лабораторном Cu/Mo/Co XRD
LIGHT_ELEMENTS: frozenset[str] = frozenset({"H", "D", "LI", "BE", "B", "C", "N", "O", "F"})
# Водород/дейтерий в молекулярных и органических фрагментах обычно имеет более высокий U_iso (до ~0.25 Å²)
HYDROGEN_ELEMENTS: frozenset[str] = frozenset({"H", "D"})


class DiagnosticSeverity(str, Enum):
    """Уровень серьезности диагностического сообщения."""

    ERROR = "ERROR"      # Красный: физически неверно / нужен откат
    WARNING = "WARNING"  # Желтый: требует внимания оператора
    INFO = "INFO"        # Синий: научная подсказка
    OK = "OK"            # Зеленый: шаг чистый


_SEVERITY_ORDER: dict[DiagnosticSeverity, int] = {
    DiagnosticSeverity.ERROR: 0,
    DiagnosticSeverity.WARNING: 1,
    DiagnosticSeverity.INFO: 2,
    DiagnosticSeverity.OK: 3,
}


@dataclass(frozen=True)
class DiagnosticIssue:
    """Структурированное замечание или рекомендация «Научного критика»."""

    severity: DiagnosticSeverity
    code: str
    title: str
    explanation: str
    recommendation: str


def _normalize_element_symbol(raw_symbol: str) -> str:
    """Извлекает чистый химический символ (например, 'Zn2+' -> 'ZN', 'C' -> 'C')."""
    match = re.match(r"^\s*([A-Za-z]{1,2})", str(raw_symbol or ""))
    return match.group(1).upper() if match else ""


def _phase_label(phase_id_str: str, phase_names: Optional[dict[int, str]] = None) -> str:
    try:
        pid = int(phase_id_str)
    except ValueError:
        return f"фаза {phase_id_str}"
    if phase_names and pid in phase_names:
        return f"фаза {phase_names[pid]}"
    return f"фаза {pid}"


def humanize_gsas_param(
    raw_name: str,
    phase_names: Optional[dict[int, str]] = None,
) -> str:
    """Переводит внутреннее имя переменной GSAS-II в понятное русское название."""
    name = str(raw_name).strip()

    # Фазовые параметры вида 'p::Name' (ячейка, атомы)
    if m := re.match(r"^(\d+)::A([0-5])$", name):
        ph = _phase_label(m.group(1), phase_names)
        return f"Параметр ячейки A{m.group(2)} ({ph})"

    if m := re.match(r"^(\d+)::(dAx|dAy|dAz|Afrac|AUiso|AU\d\d):(\d+)$", name):
        ph = _phase_label(m.group(1), phase_names)
        prop = m.group(2)
        atom_idx = m.group(3)
        prop_map = {
            "dAx": "Смещение координаты x",
            "dAy": "Смещение координаты y",
            "dAz": "Смещение координаты z",
            "Afrac": "Заселенность (frac)",
            "AUiso": "Тепловой фактор U_iso",
            "AU11": "Анизотропный U11",
            "AU22": "Анизотропный U22",
            "AU33": "Анизотропный U33",
            "AU12": "Анизотропный U12",
            "AU13": "Анизотропный U13",
            "AU23": "Анизотропный U23",
        }
        prop_ru = prop_map.get(prop, prop)
        return f"{prop_ru} атома #{atom_idx} ({ph})"

    if m := re.match(r"^(\d+)::A(\d+):(.+)$", name):
        ph = _phase_label(m.group(1), phase_names)
        atom_idx = m.group(2)
        prop = m.group(3)
        prop_map = {
            "x": "Координата x",
            "y": "Координата y",
            "z": "Координата z",
            "frac": "Заселенность (frac)",
            "Uiso": "Тепловой фактор U_iso",
        }
        prop_ru = prop_map.get(prop, f"параметр {prop}")
        return f"{prop_ru} атома #{atom_idx} ({ph})"

    # Гистограммные параметры вида ':h:Name'
    if m := re.match(r"^:(\d+):(.+)$", name):
        param = m.group(2)
        if param == "Zero":
            return "Сдвиг нуля (Zero)"
        if param == "Scale":
            return "Масштабный фактор гистограммы (Scale)"
        if param == "Shift":
            return "Смещение образца (Shift, Брэгг–Брентано)"
        if param in ("DisplaceX", "DisplaceY"):
            return f"Смещение образца ({param})"
        if param == "Transparency":
            return "Прозрачность образца (Transparency)"
        if param == "SH/L":
            return "Асимметрия пиков (SH/L)"
        if bm := re.match(r"^Back;(\d+)$", param):
            return f"Фон Чебышева (B{bm.group(1)})"
        if param.startswith("Back"):
            return f"Фон / фоновый пик ({param})"
        if param in ("U", "V", "W", "X", "Y", "Z"):
            return f"Инструментальный профиль ({param})"
        if param == "Polariz.":
            return "Поляризация (Polariz.)"
        return f"Параметр гистограммы ({param})"

    # HAP-параметры вида 'p:h:Name'
    if m := re.match(r"^(\d+):(\d+):(.+)$", name):
        ph = _phase_label(m.group(1), phase_names)
        param = m.group(3)
        if param == "Scale":
            return f"Фазовая доля / HAP Scale ({ph})"
        if param.startswith("Size"):
            return f"Размер ОКР ({ph})"
        if param.startswith("Mustrain"):
            return f"Микродеформации ({ph})"
        if param == "MD":
            return f"Текстура March–Dollase ({ph})"
        if param.startswith("HStrain"):
            return f"Гидростатическая деформация ({ph})"
        if param == "Extinction":
            return f"Экстинкция ({ph})"
        return f"Параметр {param} ({ph})"

    return name


def _recommend_for_correlation(var1: str, var2: str) -> str:
    """Формирует адресную рекомендацию, какой параметр пары лучше временно зафиксировать."""
    pair = f"{var1} {var2}"
    if "Zero" in pair and ("::A" in pair):
        return (
            "Зафиксируйте Zero на одном шаге и уточните параметры ячейки отдельно (или расширьте "
            "верхний предел 2θ, чтобы в расчет попали высокоугловые рефлексы, разделяющие 1/sin θ и const)."
        )
    if "Zero" in pair and ("Shift" in pair or "Displace" in pair or "Transparency" in pair):
        return (
            "Отключите Sample displacement / Transparency и оставьте только Zero-shift "
            "(либо, для схемы Брэгга–Брентано, зафиксируйте калиброванный Zero и уточняйте только смещение)."
        )
    if "Size" in pair and "Mustrain" in pair:
        return (
            "Временно зафиксируйте Mustrain и уточните только размер ОКР (Size); добавляйте "
            "Mustrain позже, только если на высоких углах остается выраженное уширение."
        )
    if "Back;" in var1 and "Back;" in var2:
        return (
            "Уменьшите число коэффициентов полинома Чебышева; при наличии широкого аморфного "
            "гало используйте фоновый пик (BackPeak) вместо полинома высокого порядка."
        )
    if "Scale" in pair and ("Uiso" in pair or "Back;" in pair or "MD" in pair):
        return (
            "Уточняйте масштабный фактор и тепловые/текстурные параметры поочередно: временно "
            "зафиксируйте U_iso (или March–Dollase) до полной стабилизации Scale и фона."
        )
    if "Uiso" in pair and "frac" in pair:
        return (
            "Не уточняйте заселенность (frac) и тепловой фактор (U_iso) одного атома "
            "одновременно — зафиксируйте U_iso на физически разумном значении."
        )
    return (
        "Временно зафиксируйте один из параметров этой пары (менее физически значимый на "
        "текущем шаге) и выполните уточнение поочередно."
    )


def check_light_atom_xyz_risk(atoms_to_refine: Iterable[Any]) -> Optional[DiagnosticIssue]:
    """Предохранитель UI: проверяет риск уточнения координат XYZ легких атомов на лабораторном XRD.

    Args:
        atoms_to_refine: Список атомов (AtomInfo, dict с ключами 'label'/'element' или строки
            элементов), для которых оператор включает уточнение координат (X).

    Returns:
        DiagnosticIssue уровня WARNING, если среди атомов есть H, D, Li, Be, B, C, N, O, F;
        иначе None.
    """
    risky_labels: list[str] = []
    for item in atoms_to_refine:
        if isinstance(item, AtomInfo):
            elem = _normalize_element_symbol(item.element)
            label = f"{item.label} ({item.element})"
        elif isinstance(item, dict):
            raw_elem = item.get("element") or item.get("type") or item.get("symbol") or ""
            elem = _normalize_element_symbol(raw_elem)
            lbl = item.get("label") or raw_elem
            label = f"{lbl} ({raw_elem})" if raw_elem and lbl != raw_elem else str(lbl)
        else:
            raw_str = str(item)
            elem = _normalize_element_symbol(raw_str)
            label = raw_str

        if elem in LIGHT_ELEMENTS:
            risky_labels.append(label)

    if not risky_labels:
        return None

    preview = ", ".join(risky_labels[:8])
    if len(risky_labels) > 8:
        preview += f" и еще {len(risky_labels) - 8}"

    return DiagnosticIssue(
        severity=DiagnosticSeverity.WARNING,
        code="LIGHT_ATOM_XYZ_RISK",
        title="Опасность уточнения координат (XYZ) легких атомов на лабораторном XRD",
        explanation=(
            f"Выбрано свободное уточнение координат легких атомов: {preview}. "
            "На лабораторном рентгеновском излучении вклад легких элементов (H, Li, B, C, N, O, F) "
            "в рассеяние мал (∝ Z²), поэтому свободное варьирование их позиций без геометрических "
            "ограничений может исказить длины связей и валентную геометрию структуры."
        ),
        recommendation=(
            "Оставьте координаты легких атомов зафиксированными (либо используйте жесткие фрагменты / "
            "ограничения длин связей). На лабораторных рентгеновских данных в первую очередь "
            "допустимо уточнять позиции более тяжелых атомов с высоким фактором рассеяния."
        ),
    )


def _results_comparable_for_rwp(
    current: RefinementResult,
    previous: RefinementResult,
) -> tuple[bool, str]:
    """Проверяет, сопоставимы ли два шага по режиму, диапазону 2θ, исключениям и активным фазам."""
    reasons: list[str] = []
    if current.mode != previous.mode:
        reasons.append(f"режим уточнения ({previous.mode} → {current.mode})")
    if (
        abs(float(current.limits[0]) - float(previous.limits[0])) > 1e-3
        or abs(float(current.limits[1]) - float(previous.limits[1])) > 1e-3
    ):
        reasons.append(
            f"границы 2θ ({previous.limits[0]:.2f}–{previous.limits[1]:.2f}° → "
            f"{current.limits[0]:.2f}–{current.limits[1]:.2f}°)"
        )
    cur_excl = sorted((round(float(a), 3), round(float(b), 3)) for a, b in current.excluded_regions)
    prev_excl = sorted((round(float(a), 3), round(float(b), 3)) for a, b in previous.excluded_regions)
    if cur_excl != prev_excl:
        reasons.append("исключённые области 2θ")
    cur_phases = {ph.name for ph in current.phases.values() if ph.active}
    prev_phases = {ph.name for ph in previous.phases.values() if ph.active}
    if cur_phases != prev_phases:
        reasons.append("набор активных фаз")
    return (len(reasons) == 0), ", ".join(reasons)


def _find_non_finite_fields(current: RefinementResult) -> list[str]:
    """Ищет NaN / Inf в метриках, глобальных и фазовых параметрах RefinementResult."""
    bad: list[str] = []
    m = current.metrics
    for name, val in (
        ("R_wp", m.rwp),
        ("R_p", m.rp),
        ("R_exp", m.rexp),
        ("GOF", m.gof),
        ("chi^2", m.chi2),
        ("chisq_total", m.chisq_total),
        ("Max Δ/σ", m.max_shift_esd),
    ):
        if val is not None and not math.isfinite(float(val)):
            bad.append(name)

    for name, param in (
        ("Zero", current.zero),
        (current.sample_displacement_key, current.sample_displacement),
        ("SH/L", current.sh_l),
        ("Transparency", current.transparency),
        ("Scale", current.histogram_scale),
    ):
        if not math.isfinite(float(param.value)):
            bad.append(name)

    for ph in current.phases.values():
        if not ph.active:
            continue
        for pname, val in (
            (f"{ph.name}.Size", ph.size.value),
            (f"{ph.name}.Mustrain", ph.mustrain.value),
            (f"{ph.name}.MD", ph.march_dollase.value),
            (f"{ph.name}.a", ph.cell.a.value),
            (f"{ph.name}.b", ph.cell.b.value),
            (f"{ph.name}.c", ph.cell.c.value),
            (f"{ph.name}.V", ph.cell.volume.value),
        ):
            if not math.isfinite(float(val)):
                bad.append(pname)
        for atom in ph.atoms:
            if not all(
                math.isfinite(float(v))
                for v in (atom.x, atom.y, atom.z, atom.frac, atom.u_iso)
            ):
                bad.append(f"{ph.name}.{atom.label}")
    return bad


class RietveldCritic:
    """Анализатор физической корректности и сходимости результатов уточнения GSAS-II."""

    def __init__(
        self,
        rwp_increase_tolerance: float = 0.05,
        min_size_um: float = 0.002,
        zero_warn_deg: float = 0.15,
        zero_err_deg: float = 0.25,
        max_uiso: float = 0.15,
        max_uiso_h: float = 0.25,
        max_frac: float = 1.05,
        shl_max: float = 0.1,
        md_min: float = 0.3,
        md_max: float = 3.0,
        corr_warn: float = 0.85,
        corr_err: float = 0.92,
        max_shift_esd_threshold: float = 0.1,
        structural_rwp_threshold: float = 15.0,
        structural_gof_threshold: float = 3.0,
    ) -> None:
        self.rwp_increase_tolerance = float(rwp_increase_tolerance)
        self.min_size_um = float(min_size_um)
        self.zero_warn_deg = float(zero_warn_deg)
        self.zero_err_deg = float(zero_err_deg)
        self.max_uiso = float(max_uiso)
        self.max_uiso_h = float(max_uiso_h)
        self.max_frac = float(max_frac)
        self.shl_max = float(shl_max)
        self.md_min = float(md_min)
        self.md_max = float(md_max)
        self.corr_warn = float(corr_warn)
        self.corr_err = float(corr_err)
        self.max_shift_esd_threshold = float(max_shift_esd_threshold)
        self.structural_rwp_threshold = float(structural_rwp_threshold)
        self.structural_gof_threshold = float(structural_gof_threshold)

    def _check_non_finite(self, current: RefinementResult) -> list[DiagnosticIssue]:
        non_finite = _find_non_finite_fields(current)
        if not non_finite:
            return []
        return [
            DiagnosticIssue(
                severity=DiagnosticSeverity.ERROR,
                code="NON_FINITE_VALUES",
                title=f"Обнаружены неконечные значения (NaN/Inf): {', '.join(non_finite[:5])}",
                explanation=(
                    "В метриках или параметрах шага обнаружены неконечные числовые значения "
                    f"({', '.join(non_finite)}). Такой расчёт математически невалиден и не может "
                    "использоваться для интерпретации или публикации."
                ),
                recommendation=(
                    "Откатите шаг (Undo), уменьшите число одновременно уточняемых параметров "
                    "и проверьте начальные значения профиля/ячейки."
                ),
            )
        ]

    def _check_non_poisson(self, current: RefinementResult) -> list[DiagnosticIssue]:
        noise_ratio = getattr(current, "noise_variance_ratio", None)
        is_frac_counts = bool(getattr(current, "is_fractional_counts", False))
        has_explicit_esd = bool(getattr(current, "has_explicit_esd", False))
        if not (
            is_frac_counts
            and not has_explicit_esd
            and noise_ratio is not None
            and math.isfinite(float(noise_ratio))
            and (float(noise_ratio) < 0.7 or float(noise_ratio) > 1.4)
        ):
            return []
        r_val = float(noise_ratio)
        return [
            DiagnosticIssue(
                severity=DiagnosticSeverity.WARNING,
                code="NON_POISSON_COUNTS",
                title=f"Непуассоновская статистика дробных отсчётов (σ²/I ≈ {r_val:.2f})",
                explanation=(
                    "Интенсивности дифрактограммы содержат дробные значения без явного столбца σ "
                    f"(вероятно, пересчёт в имп/с, усреднение или нормировка), а эмпирическая оценка "
                    f"отношения дисперсии шума к интенсивности на фоне составила σ²/I ≈ {r_val:.2f} "
                    "(для сырых пуассоновских отсчётов ожидается ≈ 1.0). Использование стандартных "
                    "весов σ = √I систематически смещает R_exp, GOF и χ² (при этом R_wp и "
                    "масштабированные на GOF погрешности ESD параметров остаются инвариантными)."
                ),
                recommendation=(
                    "Учитывайте смещение R_exp / GOF при интерпретации качества подгонки; "
                    "для точных статистических метрик экспортируйте спектр в сырых импульсах "
                    "или в 3-колоночном формате .xye с истинными погрешностями σ."
                ),
            )
        ]

    def _check_rwp_delta(
        self,
        current: RefinementResult,
        previous: Optional[RefinementResult],
    ) -> list[DiagnosticIssue]:
        if not (
            previous is not None
            and current.metrics.rwp is not None
            and previous.metrics.rwp is not None
            and math.isfinite(float(current.metrics.rwp))
            and math.isfinite(float(previous.metrics.rwp))
        ):
            return []
        delta_rwp = current.metrics.rwp - previous.metrics.rwp
        if delta_rwp <= self.rwp_increase_tolerance:
            return []
        comparable, diff_reason = _results_comparable_for_rwp(current, previous)
        if comparable:
            return [
                DiagnosticIssue(
                    severity=DiagnosticSeverity.ERROR,
                    code="RWP_DEGRADED",
                    title=f"Ухудшение сходимости: R_wp вырос на +{delta_rwp:.2f}%",
                    explanation=(
                        f"Взвешенный профильный фактор ухудшился с {previous.metrics.rwp:.2f}% "
                        f"до {current.metrics.rwp:.2f}% (прирост +{delta_rwp:.2f}% > {self.rwp_increase_tolerance:.2f}%). "
                        "Уточнение сошлось в худший локальный минимум или разошлось из-за неудачной комбинации параметров."
                    ),
                    recommendation=(
                        "Нажмите «Откатить шаг (Undo)», чтобы вернуться к предыдущему устойчивому "
                        "состоянию .gpx, и включайте новые параметры по одному (при необходимости используйте Damping)."
                    ),
                )
            ]
        return [
            DiagnosticIssue(
                severity=DiagnosticSeverity.INFO,
                code="RWP_INCOMPARABLE_STEPS",
                title=f"Изменение R_wp (+{delta_rwp:.2f}%) между несопоставимыми шагами",
                explanation=(
                    f"R_wp изменился с {previous.metrics.rwp:.2f}% до {current.metrics.rwp:.2f}%, "
                    f"но шаги несопоставимы напрямую, так как изменились: {diff_reason}. "
                    "Сравнение R_wp корректно только при одинаковых данных, диапазоне, режиме и наборе фаз."
                ),
                recommendation=(
                    "Оценивайте качество текущего шага по разностной кривой и абсолютным метрикам "
                    "внутри новой постановки задачи."
                ),
            )
        ]

    def _check_profile_and_phases(
        self,
        current: RefinementResult,
        active_phases: list[Any],
    ) -> tuple[list[DiagnosticIssue], bool]:
        issues: list[DiagnosticIssue] = []
        profile_has_error = False
        for ph in active_phases:
            mustrain_val = ph.mustrain.value
            if mustrain_val < 0.0:
                profile_has_error = True
                issues.append(
                    DiagnosticIssue(
                        severity=DiagnosticSeverity.ERROR,
                        code="NEGATIVE_MUSTRAIN",
                        title=f"Нефизичные отрицательные микродеформации ({ph.name})",
                        explanation=(
                            f"Для фазы «{ph.name}» получено Mustrain = {mustrain_val:.1f} × 10⁻⁶ (< 0). "
                            "Отрицательные микродеформации физически невозможны и указывают на "
                            "переуточнение профиля (уширение уже полностью описано размером ОКР Size) "
                            "или на завышенную приборную ширину в .irf."
                        ),
                        recommendation=(
                            "Отключите уточнение Mustrain (верните положительное фиксированное значение, "
                            "например 0 или 1000) и оставьте уточняться только размер ОКР (Size), либо "
                            "проверьте корректность эталонного файла разрешения .irf."
                        ),
                    )
                )

            size_val = ph.size.value
            if size_val <= 0.0:
                profile_has_error = True
                issues.append(
                    DiagnosticIssue(
                        severity=DiagnosticSeverity.ERROR,
                        code="NONPOSITIVE_SIZE",
                        title=f"Нефизичный размер ОКР ≤ 0 ({ph.name})",
                        explanation=(
                            f"Для фазы «{ph.name}» получено Size = {size_val:.4f} мкм (≤ 0). "
                            "Отрицательный или нулевой размер кристаллитов не имеет физического смысла "
                            "и возникает при переходе 1/Size через ноль (слишком крупные кристаллиты "
                            "или завышенные U, V, W в .irf)."
                        ),
                        recommendation=(
                            "Откатите шаг и зафиксируйте Size = 1.0 мкм (либо сначала уточните "
                            "ячейку и Zero до полной сходимости)."
                        ),
                    )
                )
            elif size_val < self.min_size_um:
                issues.append(
                    DiagnosticIssue(
                        severity=DiagnosticSeverity.WARNING,
                        code="TINY_CRYSTALLITE_SIZE",
                        title=f"Экстремально малый размер ОКР < 2 нм ({ph.name})",
                        explanation=(
                            f"Для фазы «{ph.name}» размер ОКР составил {size_val:.4f} мкм "
                            f"({size_val * 1000.0:.2f} нм < {self.min_size_um * 1000.0:.1f} нм). "
                            "Столь малый размер соответствует практически аморфному состоянию или "
                            "переуточнению профиля пиков (компенсации ошибок фона/положений пиков)."
                        ),
                        recommendation=(
                            "Проверьте визуально ширину расчетных пиков на дифрактограмме и "
                            "убедитесь, что кристаллиты действительно ультрадисперсные, а не "
                            "маскируют аморфное гало."
                        ),
                    )
                )

        shl_val = current.sh_l.value
        if shl_val < 0.0 or shl_val > self.shl_max:
            issues.append(
                DiagnosticIssue(
                    severity=DiagnosticSeverity.WARNING,
                    code="UNPHYSICAL_SHL",
                    title=f"Нефизичная асимметрия пиков SH/L = {shl_val:.4f}",
                    explanation=(
                        f"Параметр аксиальной дивергенции SH/L = {shl_val:.4f} вышел за физически "
                        f"разумный диапазон [0.0, {self.shl_max:.2f}]. Это часто означает попытку "
                        "компенсировать примесный пик или ошибку фона на малых углах."
                    ),
                    recommendation=(
                        "Зафиксируйте SH/L на значении из приборного файла .instprm (или 0.002–0.02) "
                        "и проверьте малоугловую область разностной кривой."
                    ),
                )
            )

        refined_inst_prof = [k for k, v in current.instrument_profile_flags.items() if v]
        sample_prof_phases = [ph.name for ph in active_phases if ph.size.refined or ph.mustrain.refined]
        if refined_inst_prof and sample_prof_phases:
            issues.append(
                DiagnosticIssue(
                    severity=DiagnosticSeverity.WARNING,
                    code="PROFILE_DEGENERACY",
                    title=(
                        f"Вырождение профиля: инструментальные {', '.join(refined_inst_prof)} "
                        "вместе с Size/Mustrain"
                    ),
                    explanation=(
                        f"Одновременно уточняются инструментальные параметры ({', '.join(refined_inst_prof)}) "
                        f"и микроструктурное уширение образца (Size/Mustrain для фаз: {', '.join(sample_prof_phases)}). "
                        "Приборное и образцовое уширение имеют одинаковую угловую зависимость (tan θ / 1/cos θ) "
                        "и взаимно вырождаются, делая оценки ОКР и микродеформаций нефизичными."
                    ),
                    recommendation=(
                        "Зафиксируйте инструментальные U, V, W, X, Y из откалиброванного .irf "
                        "и уточняйте только Size/Mustrain образца (либо наоборот при калибровке эталона)."
                    ),
                )
            )
        return issues, profile_has_error

    def _check_global_geometry(self, current: RefinementResult) -> tuple[list[DiagnosticIssue], bool]:
        issues: list[DiagnosticIssue] = []

        tr_val = float(current.transparency.value)
        if (current.transparency.refined or abs(tr_val) > 1e-6) and math.isfinite(tr_val) and tr_val < 0.0:
            issues.append(
                DiagnosticIssue(
                    severity=DiagnosticSeverity.WARNING,
                    code="NEGATIVE_TRANSPARENCY",
                    title=f"Нефизичная отрицательная прозрачность Transparency = {tr_val:.4f} см",
                    explanation=(
                        f"Параметр прозрачности образца (1/μ_eff) принял отрицательное значение ({tr_val:.4f} см < 0), "
                        "что физически невозможно (линейный коэффициент поглощения μ_eff положителен). "
                        "Обычно это указывает на корреляцию с Zero-shift или Sample displacement."
                    ),
                    recommendation=(
                        "Отключите уточнение Transparency, сбросьте значение в 0.0 и проверьте "
                        "выбранную геометрию съёмки."
                    ),
                )
            )

        zero_val = current.zero.value
        abs_zero = abs(zero_val)
        zero_has_error = False
        if abs_zero > self.zero_err_deg:
            zero_has_error = True
            issues.append(
                DiagnosticIssue(
                    severity=DiagnosticSeverity.ERROR,
                    code="ZERO_SHIFT_EXTREME",
                    title=f"Критически большой сдвиг нуля |Zero| = {abs_zero:.4f}° (> {self.zero_err_deg:.2f}°)",
                    explanation=(
                        f"Получено Zero = {zero_val:+.4f}°, что превышает допустимый предел ±{self.zero_err_deg:.2f}°. "
                        "Такой сдвиг указывает на серьезную разъюстировку гониометра, неправильную высоту "
                        "кюветы, ошибку длины волны или сильную корреляцию с параметрами элементарной ячейки."
                    ),
                    recommendation=(
                        "Проверьте юстировку дифрактометра и длины волн в заголовке спектра/.instprm; "
                        "попробуйте зафиксировать Zero = 0 и уточнить ячейку отдельно, либо откатите шаг."
                    ),
                )
            )
        elif abs_zero > self.zero_warn_deg:
            issues.append(
                DiagnosticIssue(
                    severity=DiagnosticSeverity.WARNING,
                    code="ZERO_SHIFT_HIGH",
                    title=f"Повышенный сдвиг нуля |Zero| = {abs_zero:.4f}° (> {self.zero_warn_deg:.2f}°)",
                    explanation=(
                        f"Получено Zero = {zero_val:+.4f}° (в зоне предупреждения "
                        f"{self.zero_warn_deg:.2f}° < |Zero| ≤ {self.zero_err_deg:.2f}°). "
                        "Возможен небольшой уход юстировки прибора, неточность установки кюветы "
                        "или частичная корреляция с параметрами ячейки."
                    ),
                    recommendation=(
                        "Проверьте юстировку прибора / высоту кюветы и убедитесь, что смещение "
                        "не коррелирует с параметрами ячейки на малых углах."
                    ),
                )
            )

        if current.zero.refined and current.sample_displacement.refined:
            issues.append(
                DiagnosticIssue(
                    severity=DiagnosticSeverity.WARNING,
                    code="ZERO_DISPLACEMENT_CONFLICT",
                    title="Одновременное уточнение Zero-shift и Sample displacement",
                    explanation=(
                        f"Одновременно включены Zero и {current.sample_displacement_key}. "
                        "Эти два параметра почти линейно зависимы на малых и средних углах, что "
                        "приводит к их взаимной компенсации; в геометрии параллельного пучка "
                        "смещение образца физически подавлено."
                    ),
                    recommendation=(
                        f"Выключите уточнение {current.sample_displacement_key} и оставьте только "
                        "Zero-shift (или наоборот — для классического Брэгга–Брентано при калиброванном Zero)."
                    ),
                )
            )
        return issues, zero_has_error

    def _check_texture(
        self,
        current: RefinementResult,
        ph: Any,
        zero_has_error: bool,
        profile_has_error: bool,
    ) -> list[DiagnosticIssue]:
        md_val = ph.march_dollase.value
        md_esd = (
            float(ph.march_dollase.esd)
            if (
                ph.march_dollase.refined
                and ph.march_dollase.esd is not None
                and math.isfinite(float(ph.march_dollase.esd))
                and float(ph.march_dollase.esd) > 0.0
            )
            else 0.0
        )
        if md_val < self.md_min or md_val > self.md_max:
            return [
                DiagnosticIssue(
                    severity=DiagnosticSeverity.WARNING,
                    code="EXTREME_MARCH_DOLLASE",
                    title=f"Экстремальная текстура March–Dollase = {md_val:.3f} ({ph.name})",
                    explanation=(
                        f"Коэффициент преимущественной ориентации March–Dollase для фазы «{ph.name}» "
                        f"(вектор {ph.march_dollase_hkl}) составил {md_val:.3f}, что выходит за "
                        f"разумный интервал [{self.md_min:.1f}, {self.md_max:.1f}]. Экстремальная "
                        "текстура часто искусственно компенсирует ошибки структурной модели "
                        "или неучтенную разупорядоченность."
                    ),
                    recommendation=(
                        "Проверьте морфологию кристаллитов и выбранное направление [hkl]; "
                        "для изотропных порошков зафиксируйте March–Dollase = 1.0."
                    ),
                )
            ]
        if ph.march_dollase.refined and abs(md_val - 1.0) > max(0.08, 3.0 * md_esd):
            habit = (
                "пластинчатый (чешуйчатый) габитус кристаллитов"
                if md_val < 1.0
                else "игольчатый или столбчатый габитус кристаллитов"
            )
            return [
                DiagnosticIssue(
                    severity=DiagnosticSeverity.INFO,
                    code="TEXTURE_DETECTED_HINT",
                    title=f"Выраженная текстура по оси {ph.march_dollase_hkl} ({ph.name})",
                    explanation=(
                        f"Уточненный коэффициент March–Dollase для фазы «{ph.name}» составил {md_val:.3f} "
                        f"(статистически значимое отклонение от изотропного значения 1.0), что указывает на {habit} "
                        f"с преимущественной ориентацией вдоль {ph.march_dollase_hkl}."
                    ),
                    recommendation=(
                        "Оцените физичность морфологии кристаллитов и при необходимости сравните "
                        "отношения Fo²/Fc² соседних рефлексов (h k l) во вкладке «Фазовый скрининг и текстура»."
                    ),
                )
            ]
        if (
            current.mode == "rietveld"
            and not ph.lebail
            and current.metrics.converged
            and not zero_has_error
            and not profile_has_error
            and not ph.march_dollase.refined
            and abs(md_val - 1.0) <= 0.08
            and ph.reflections
        ):
            tex_report = analyze_reflection_texture(ph.reflections)
            if tex_report.texture_suspected:
                axes_str = (
                    ", ".join(str(ax) for ax in tex_report.candidate_axes[:3])
                    if tex_report.candidate_axes
                    else "сильнейшим рефлексам"
                )
                return [
                    DiagnosticIssue(
                        severity=DiagnosticSeverity.INFO,
                        code="TEXTURE_DETECTED_HINT",
                        title=f"Аномалия интенсивностей Fo²/Fc² (разброс {tex_report.spread_factor:.1f}×, {ph.name})",
                        explanation=(
                            f"Для фазы «{ph.name}» отношение наблюдаемых и расчетных интенсивностей "
                            f"Fo²/Fc² по нескольким сильным рефлексам меняется в {tex_report.spread_factor:.1f} раз "
                            f"при выключенной поправке March–Dollase. Это может указывать на преимущественную "
                            "ориентацию кристаллитов, неучтённые дефекты/замещение или перекрытие с примесной фазой."
                        ),
                        recommendation=(
                            f"Откройте вкладку «Фазовый скрининг и текстура» для анализа Fo²/Fc² "
                            f"и при подтверждении текстуры проверьте March–Dollase для осей {axes_str}."
                        ),
                    )
                ]
        return []

    def _check_atoms_and_texture(
        self,
        current: RefinementResult,
        active_phases: list[Any],
        zero_has_error: bool,
        profile_has_error: bool,
    ) -> list[DiagnosticIssue]:
        issues: list[DiagnosticIssue] = []
        for ph in active_phases:
            neg_u_atoms: list[str] = []
            high_u_atoms: list[str] = []
            bad_frac_atoms: list[str] = []
            xyz_refined_atoms: list[AtomInfo] = []

            for atom in ph.atoms:
                elem = _normalize_element_symbol(atom.element)
                u_limit = self.max_uiso_h if elem in HYDROGEN_ELEMENTS else self.max_uiso
                if atom.u_iso < 0.0:
                    neg_u_atoms.append(f"{atom.label} (U={atom.u_iso:.4f}, B={atom.b_iso:.2f})")
                elif atom.u_iso > u_limit:
                    high_u_atoms.append(f"{atom.label} (U={atom.u_iso:.4f}, B={atom.b_iso:.2f})")

                if atom.frac < 0.0 or atom.frac > self.max_frac:
                    bad_frac_atoms.append(f"{atom.label} (frac={atom.frac:.3f})")

                if "X" in atom.refine_flags.upper():
                    xyz_refined_atoms.append(atom)

            if neg_u_atoms:
                issues.append(
                    DiagnosticIssue(
                        severity=DiagnosticSeverity.ERROR,
                        code="NEGATIVE_UISO",
                        title=f"Отрицательный тепловой фактор U_iso < 0 ({ph.name})",
                        explanation=(
                            f"В фазе «{ph.name}» обнаружены нефизичные отрицательные тепловые факторы: "
                            f"{', '.join(neg_u_atoms)}. Отрицательный U_iso невозможен физически и "
                            "обычно вызван неучтенным поглощением, ошибкой фона на больших углах или "
                            "корреляцией с заселенностью/масштабом."
                        ),
                        recommendation=(
                            "Откатите шаг и зафиксируйте U_iso этих атомов на разумных положительных "
                            "значениях (0.01–0.05 Å² для тяжелых атомов, 0.03–0.08 Å² для легких)."
                        ),
                    )
                )

            if high_u_atoms:
                issues.append(
                    DiagnosticIssue(
                        severity=DiagnosticSeverity.WARNING,
                        code="HIGH_UISO",
                        title=f"Высокий тепловой фактор U_iso ({ph.name})",
                        explanation=(
                            f"В фазе «{ph.name}» отмечены повышенные значения U_iso "
                            f"(> {self.max_uiso:.2f} Å² для неводородных атомов, "
                            f"> {self.max_uiso_h:.2f} Å² для H/D): {', '.join(high_u_atoms)}. "
                            "Атом «размывается» — возможна неполная заселенность, статическая "
                            "разупорядоченность, вакансии или неверный тип атома в позиции."
                        ),
                        recommendation=(
                            "Если это не разупорядоченные терминальные группы из исходного CIF, проверьте "
                            "заселенность позиции (frac) и не уточняйте U_iso этих атомов свободно."
                        ),
                    )
                )

            if bad_frac_atoms:
                issues.append(
                    DiagnosticIssue(
                        severity=DiagnosticSeverity.ERROR,
                        code="INVALID_OCCUPANCY",
                        title=f"Нефизичная заселенность позиций frac ({ph.name})",
                        explanation=(
                            f"В фазе «{ph.name}» заселенность вышла за физические границы [0, {self.max_frac:.2f}]: "
                            f"{', '.join(bad_frac_atoms)}."
                        ),
                        recommendation=(
                            "Откатите шаг, зафиксируйте заселенность (frac = 1.0 или химически "
                            "обоснованное значение) и не уточняйте ее одновременно с U_iso."
                        ),
                    )
                )

            if xyz_refined_atoms:
                light_warn = check_light_atom_xyz_risk(xyz_refined_atoms)
                if light_warn is not None:
                    issues.append(light_warn)

            issues.extend(self._check_texture(current, ph, zero_has_error, profile_has_error))
        return issues

    def _check_correlations(
        self,
        current: RefinementResult,
        phase_name_map: dict[int, str],
    ) -> list[DiagnosticIssue]:
        issues: list[DiagnosticIssue] = []
        for corr in current.high_correlations:
            abs_r = abs(corr.correlation)
            if abs_r <= self.corr_warn:
                continue

            name1 = humanize_gsas_param(corr.var1, phase_name_map)
            name2 = humanize_gsas_param(corr.var2, phase_name_map)
            rec = _recommend_for_correlation(corr.var1, corr.var2)

            if abs_r > self.corr_err:
                issues.append(
                    DiagnosticIssue(
                        severity=DiagnosticSeverity.ERROR,
                        code="SEVERE_CORRELATION",
                        title=f"Критическая корреляция ({corr.correlation:+.2f}): {name1} ↔ {name2}",
                        explanation=(
                            f"Параметры «{name1}» ({corr.var1}) и «{name2}» ({corr.var2}) имеют "
                            f"корреляцию r = {corr.correlation:+.3f} (|r| > {self.corr_err:.2f}). "
                            "При такой корреляции погрешности ESD раздуваются, а значения параметров "
                            "могут взаимно компенсировать друг друга."
                        ),
                        recommendation=rec,
                    )
                )
            else:
                issues.append(
                    DiagnosticIssue(
                        severity=DiagnosticSeverity.WARNING,
                        code="HIGH_CORRELATION",
                        title=f"Повышенная корреляция ({corr.correlation:+.2f}): {name1} ↔ {name2}",
                        explanation=(
                            f"Параметры «{name1}» ({corr.var1}) и «{name2}» ({corr.var2}) заметно "
                            f"коррелируют (r = {corr.correlation:+.3f}, {self.corr_warn:.2f} < |r| ≤ {self.corr_err:.2f})."
                        ),
                        recommendation=rec,
                    )
                )
        return issues

    def _check_convergence(self, current: RefinementResult) -> list[DiagnosticIssue]:
        ms = current.metrics.max_shift_esd
        if ms is not None and math.isfinite(float(ms)) and (
            abs(ms) > self.max_shift_esd_threshold or not current.metrics.converged
        ):
            return [
                DiagnosticIssue(
                    severity=DiagnosticSeverity.WARNING,
                    code="NOT_CONVERGED",
                    title=f"МНК еще не достиг строгой сходимости (Max Δ/σ = {abs(ms):.2f})",
                    explanation=(
                        f"Максимальный относительный сдвиг параметров на последней итерации составил "
                        f"Max Δp/σ = {abs(ms):.3f} (при пороге строгой сходимости ≤ {self.max_shift_esd_threshold:.2f}, "
                        f"флаг converged={current.metrics.converged}). Итоговые значения параметров и их "
                        "погрешности ESD еще могут измениться при дополнительных циклах уточнения."
                    ),
                    recommendation=(
                        "Повторите шаг с теми же параметрами или увеличьте число циклов (например, до 10–20). "
                        "Если параметры осциллируют или R_wp скачет, включите демпфирование (Damping = 0.3–0.5)."
                    ),
                )
            ]
        if not current.metrics.converged:
            return [
                DiagnosticIssue(
                    severity=DiagnosticSeverity.WARNING,
                    code="NOT_CONVERGED",
                    title="МНК не достиг сходимости (converged = False)",
                    explanation=(
                        "Алгоритм Левенберга–Марквардта завершил шаг без подтверждения сходимости "
                        "(флаг converged=False, данные о последнем сдвиге Δ/σ отсутствуют)."
                    ),
                    recommendation=(
                        "Увеличьте число циклов уточнения или включите демпфирование (Damping = 0.3–0.5) "
                        "и проверьте корреляции параметров."
                    ),
                )
            ]
        return []

    def _check_qpa_and_structure(
        self,
        current: RefinementResult,
        active_phases: list[Any],
        zero_has_error: bool,
        profile_has_error: bool,
    ) -> list[DiagnosticIssue]:
        issues: list[DiagnosticIssue] = []

        any_active_lebail = current.mode == "lebail" or any(ph.lebail for ph in active_phases)
        if not any_active_lebail:
            qpa_err_msg = getattr(current, "qpa_error", None)
            if qpa_err_msg:
                issues.append(
                    DiagnosticIssue(
                        severity=DiagnosticSeverity.ERROR,
                        code="QPA_UNAVAILABLE",
                        title="Невозможно рассчитать массовые доли фаз (QPA)",
                        explanation=str(qpa_err_msg),
                        recommendation=(
                            "Проверьте положительность фазовых масштабов (HAP Scale), наличие "
                            "корректной химической формулы/массы ячейки в .cif и сходимость ковариационной матрицы."
                        ),
                    )
                )
            elif len(active_phases) >= 2 and any(ph.weight_fraction_pct is None for ph in active_phases):
                issues.append(
                    DiagnosticIssue(
                        severity=DiagnosticSeverity.WARNING,
                        code="QPA_UNAVAILABLE",
                        title="Массовые доли фаз (QPA) не определены",
                        explanation=(
                            "Для многофазной модели в режиме Ритвельда не удалось получить валидные "
                            "массовые доли из GSAS-II (значения оставлены пустыми вместо подстановки)."
                        ),
                        recommendation=(
                            "Выполните шаг уточнения с положительными масштабами фаз (HAP Scale) "
                            "и проверьте ковариационную матрицу."
                        ),
                    )
                )

        for ph in active_phases:
            if is_p1_large_atom_model(ph.space_group, len(ph.atoms)):
                issues.append(
                    DiagnosticIssue(
                        severity=DiagnosticSeverity.WARNING,
                        code="P1_LARGE_ATOM_MODEL",
                        title=f"Модель в группе P 1 с {len(ph.atoms)} атомами ({ph.name})",
                        explanation=(
                            f"Фаза «{ph.name}» задана в триклинной группе без симметрии ({ph.space_group or 'P 1'}) "
                            f"и содержит {len(ph.atoms)} независимых атомных позиций — это типично для расчётных CIF "
                            "(RASPA, Materials Studio) и создаёт избыточное число параметров при уточнении Ритвельда."
                        ),
                        recommendation=(
                            "Используйте экспериментальный CIF с истинной пространственной группой "
                            "(например, симметризованный через FINDSYM / PLATON), либо не включайте уточнение "
                            "атомных координат XYZ и при необходимости используйте режим Le Bail."
                        ),
                    )
                )

        rwp = current.metrics.rwp
        gof = current.metrics.gof
        if (
            current.mode == "rietveld"
            and not zero_has_error
            and not profile_has_error
            and (
                (rwp is not None and rwp > self.structural_rwp_threshold)
                or (gof is not None and gof > self.structural_gof_threshold)
            )
        ):
            rwp_str = f"{rwp:.2f}%" if rwp is not None else "—"
            gof_str = f"{gof:.2f}" if gof is not None else "—"
            issues.append(
                DiagnosticIssue(
                    severity=DiagnosticSeverity.INFO,
                    code="HIGH_RWP_STRUCTURAL_HINT",
                    title=f"Повышенные R_wp ({rwp_str}) / GOF ({gof_str}) при корректных положениях и профиле",
                    explanation=(
                        "В режиме Ритвельда расхождение остается значимым даже без критических ошибок "
                        "Zero-shift и профиля. Обычно это связано не с профилем, а со структурными "
                        "или фазовыми факторами: неучтенная разупорядоченность, замещение/вакансии, "
                        "гостевые молекулы в полостях структуры, текстура, примесная фаза или аморфное гало."
                    ),
                    recommendation=(
                        "Сравните R_wp с прогоном Le Bail (он показывает предел точности профиля): "
                        "если Le Bail дает значительно меньший R_wp, проверьте разностную кривую на "
                        "наличие неучтенных пиков примеси, текстуры (March–Dollase), дефектов/гостевой "
                        "плотности или добавьте фоновый пик (BackPeak) для аморфной составляющей."
                    ),
                )
            )
        return issues

    def analyze(
        self,
        current: RefinementResult,
        previous: Optional[RefinementResult] = None,
    ) -> list[DiagnosticIssue]:
        """Проводит полный физический аудит шага уточнения через независимые чекеры."""
        issues: list[DiagnosticIssue] = []
        phase_name_map = {ph.phase_id: ph.name for ph in current.phases.values()}
        active_phases = [ph for ph in current.phases.values() if ph.active]

        issues.extend(self._check_non_finite(current))
        issues.extend(self._check_non_poisson(current))
        issues.extend(self._check_rwp_delta(current, previous))

        prof_issues, profile_has_error = self._check_profile_and_phases(current, active_phases)
        issues.extend(prof_issues)

        geom_issues, zero_has_error = self._check_global_geometry(current)
        issues.extend(geom_issues)

        issues.extend(self._check_atoms_and_texture(current, active_phases, zero_has_error, profile_has_error))
        issues.extend(self._check_correlations(current, phase_name_map))
        issues.extend(self._check_convergence(current))
        issues.extend(self._check_qpa_and_structure(current, active_phases, zero_has_error, profile_has_error))

        has_problems = any(
            iss.severity in (DiagnosticSeverity.ERROR, DiagnosticSeverity.WARNING)
            for iss in issues
        )
        if not has_problems:
            issues.append(
                DiagnosticIssue(
                    severity=DiagnosticSeverity.OK,
                    code="STEP_CLEAN",
                    title="Шаг уточнения физически корректен",
                    explanation=(
                        "Нефизичных значений профиля, атомных параметров, критического сдвига нуля "
                        "и сильных корреляций (|r| > 0.85) не обнаружено."
                    ),
                    recommendation="Можно безопасно переходить к следующему шагу уточнения или экспорту результатов.",
                )
            )

        issues.sort(key=lambda item: _SEVERITY_ORDER[item.severity])
        return issues


def analyze_refinement(
    current: RefinementResult,
    previous: Optional[RefinementResult] = None,
) -> list[DiagnosticIssue]:
    """Удобная функция-фасад: запускает полный аудит шага через RietveldCritic."""
    return RietveldCritic().analyze(current=current, previous=previous)


def format_diagnostics_report(issues: list[DiagnosticIssue]) -> str:
    """Форматирует список замечаний «Научного критика» для вывода в консоль или лог."""
    lines: list[str] = []
    for iss in issues:
        lines.append(f"  [{iss.severity.value:7s}] ({iss.code}) {iss.title}")
        lines.append(f"            Пояснение:    {iss.explanation}")
        lines.append(f"            Рекомендация: {iss.recommendation}")
    return "\n".join(lines)
