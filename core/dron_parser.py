"""Парсер экспериментальных данных ДРОН-8Т / .xy / .xye и конвертер FullProf .irf -> GSAS-II .instprm.

Все пути разрешаются относительно корня проекта через pathlib.
Исходные файлы в data/ используются строго в режиме Read-Only;
все сконвертированные файлы сохраняются в workspace/.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from core.version import APP_NAME

# Базовые относительные пути проекта (никаких захардкоженных абсолютных путей)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR: Path = PROJECT_ROOT / "data"
TEST_FIXTURES_SAMPLES_DIR: Path = PROJECT_ROOT / "tests" / "fixtures" / "samples"
DEFAULT_SAMPLES_DIR: Path = TEST_FIXTURES_SAMPLES_DIR
DEFAULT_INSTRUMENTS_DIR: Path = DEFAULT_DATA_DIR / "instruments"
DEFAULT_WORKSPACE_DIR: Path = PROJECT_ROOT / "workspace"

# Математические константы конвертации FullProf (NPROF=7, TCH pV) -> GSAS-II (CW X-ray)
# FullProf U, V, W: FWHM^2 в град^2
# GSAS-II U, V, W: дисперсия sigma^2 в сантиград^2; FWHM^2 = (8 * ln 2) * sigma^2
GAUSS_FP_TO_GSAS: float = 10000.0 / (8.0 * math.log(2.0))
# FullProf X, Y, Z: FWHM_L в градусах; GSAS-II X, Y, Z: в сантиградусах (X и Y поменяны местами!)
LORENTZ_FP_TO_GSAS: float = 100.0
# Безопасный минимум параметра асимметрии SH/L в GSAS-II (при S_L + D_L == 0)
DEFAULT_MIN_SHL: float = 0.002

# Базовые параметры Cu K-alpha на случай отсутствия .irf файла
DEFAULT_CU_KA_LAM1: float = 1.54056
DEFAULT_CU_KA_LAM2: float = 1.54440
DEFAULT_CU_KA_RATIO: float = 0.5

# Пресеты рентгеновского излучения для выбора пользователем в UI
RADIATION_PRESETS: dict[str, Optional["RadiationMetadata"]] = {
    "auto": None,
    "cu_ka": None,
    "co_ka": None,
    "fe_ka": None,
    "mo_ka": None,
    "cr_ka": None,
}
RADIATION_PRESET_LABELS: dict[str, str] = {
    "auto": "Авто: из файла / .irf",
    "cu_ka": "Cu Kα (1.5406 / 1.5444 Å)",
    "co_ka": "Co Kα (1.78897 / 1.79285 Å)",
    "fe_ka": "Fe Kα (1.93604 / 1.93998 Å)",
    "mo_ka": "Mo Kα (0.70930 / 0.71359 Å)",
    "cr_ka": "Cr Kα (2.28970 / 2.29361 Å)",
    "manual": "Вручную (λ₁, λ₂, R)",
}


@dataclass
class RadiationMetadata:
    """Метаданные рентгеновского излучения, извлеченные из экспериментального файла."""

    lambda1: Optional[float] = None
    lambda2: Optional[float] = None
    lambdam: Optional[float] = None
    ratio: Optional[float] = None
    monochromatic: bool = False

    def __post_init__(self) -> None:
        if self.lambda1 is None:
            return
        self.lambda1 = float(self.lambda1)
        if (
            self.monochromatic
            or self.lambda2 is None
            or float(self.lambda2) <= 0.0
            or abs(float(self.lambda2) - self.lambda1) < 1e-6
        ):
            self.monochromatic = True
            self.lambda2 = None
            self.ratio = None
        else:
            self.lambda2 = float(self.lambda2)
            if self.ratio is not None:
                self.ratio = float(self.ratio)

    @property
    def has_wavelengths(self) -> bool:
        return self.lambda1 is not None


RADIATION_PRESETS.update(
    {
        "auto": None,
        "cu_ka": RadiationMetadata(lambda1=1.54060, lambda2=1.54440, ratio=0.5),
        "co_ka": RadiationMetadata(lambda1=1.78897, lambda2=1.79285, ratio=0.5),
        "fe_ka": RadiationMetadata(lambda1=1.93604, lambda2=1.93998, ratio=0.5),
        "mo_ka": RadiationMetadata(lambda1=0.70930, lambda2=0.71359, ratio=0.5),
        "cr_ka": RadiationMetadata(lambda1=2.28970, lambda2=2.29361, ratio=0.5),
    }
)


def estimate_noise_variance_ratio(
    two_theta: np.ndarray,
    intensity: np.ndarray,
) -> tuple[Optional[float], bool]:
    """Оценивает отношение дисперсии шума к интенсивности sigma^2/I методом вторых разностей.

    Не модифицирует пользовательские данные; возвращает (variance_ratio_or_None, is_fractional_counts).
    """
    y = np.asarray(intensity, dtype=np.float64)
    if y.size == 0:
        return None, False
    finite_y = y[np.isfinite(y)]
    if finite_y.size == 0:
        return None, False
    is_fractional = bool(np.any(np.abs(finite_y - np.round(finite_y)) > 1e-4))
    if y.size < 20 or np.asarray(two_theta).size != y.size:
        return None, is_fractional

    pos_y = finite_y[finite_y > 1.0]
    if pos_y.size < 20:
        return None, is_fractional

    # Выбираем фоновые окна (не отдельные точки ниже медианы!), чтобы не обрезать
    # верхнюю половину шумового распределения, но исключить высокие брэгговские пики
    block_size = max(20, min(50, y.size // 20))
    n_blocks = y.size // block_size
    blocks_info: list[tuple[float, np.ndarray]] = []
    for bi in range(n_blocks):
        seg = y[bi * block_size : (bi + 1) * block_size]
        if np.all(np.isfinite(seg)) and float(np.median(seg)) > 1.0:
            blocks_info.append((float(np.median(seg)), seg))

    if len(blocks_info) >= 3:
        block_meds = np.array([b[0] for b in blocks_info], dtype=np.float64)
        med_cut = float(np.percentile(block_meds, 60.0))
        selected_segs = [seg for med, seg in blocks_info if med <= med_cut + 1e-12]
    elif blocks_info:
        selected_segs = [seg for _, seg in blocks_info]
    else:
        selected_segs = [y[np.isfinite(y)]]

    d2_parts: list[np.ndarray] = []
    mid_parts: list[np.ndarray] = []
    for seg in selected_segs:
        if seg.size >= 5:
            d2_parts.append(seg[2:] - 2.0 * seg[1:-1] + seg[:-2])
            mid_parts.append(seg[1:-1])

    if not d2_parts:
        return None, is_fractional

    d2 = np.concatenate(d2_parts)
    mids = np.concatenate(mid_parts)
    if d2.size < 15:
        return None, is_fractional

    med_d2 = float(np.median(d2))
    sigma_est = float(np.median(np.abs(d2 - med_d2))) / (0.67448975 * math.sqrt(6.0))
    med_y = float(np.median(mids))
    if not (math.isfinite(sigma_est) and math.isfinite(med_y) and med_y > 0.0):
        return None, is_fractional
    ratio = (sigma_est * sigma_est) / med_y
    return (float(ratio) if math.isfinite(ratio) else None), is_fractional


@dataclass
class DiffractionData:
    """Считанная порошковая дифрактограмма и метаданные."""

    source_path: Path
    source_format: str  # "dron8t_txt", "dron8t_dat", "dat_gsas_bank", "dat_fullprof_step", "dat_xy", "dat_xye", "xy", "xye"
    encoding: str
    two_theta: np.ndarray
    intensity: np.ndarray
    esd: Optional[np.ndarray] = None
    sample_name: Optional[str] = None
    timestamp: Optional[str] = None
    radiation: RadiationMetadata = field(default_factory=RadiationMetadata)
    converted_path: Optional[Path] = None
    is_fractional_counts: bool = False
    noise_variance_ratio: Optional[float] = None
    nonpositive_intensity_count: int = 0

    def __post_init__(self) -> None:
        arr_y = np.asarray(self.intensity, dtype=np.float64)
        if arr_y.size > 0:
            self.nonpositive_intensity_count = int(np.sum(np.isfinite(arr_y) & (arr_y <= 0.0)))
            if self.noise_variance_ratio is None:
                ratio, is_frac = estimate_noise_variance_ratio(self.two_theta, arr_y)
                self.noise_variance_ratio = ratio
                if is_frac:
                    self.is_fractional_counts = True
            elif not self.is_fractional_counts:
                fin = arr_y[np.isfinite(arr_y)]
                self.is_fractional_counts = bool(fin.size > 0 and np.any(np.abs(fin - np.round(fin)) > 1e-4))

    @property
    def num_points(self) -> int:
        return int(self.two_theta.size)

    @property
    def two_theta_min(self) -> float:
        return float(self.two_theta[0])

    @property
    def two_theta_max(self) -> float:
        return float(self.two_theta[-1])

    @property
    def step_mean(self) -> float:
        if self.two_theta.size < 2:
            return 0.0
        return float(np.mean(np.diff(self.two_theta)))


@dataclass
class FullProfIRF:
    """Параметры функции разрешения прибора из файла FullProf .irf (IRESO=1, NPROF=7)."""

    source_path: Path
    ireso: int
    nprof: int
    lambda1: float
    lambda2: Optional[float]
    ratio: Optional[float]
    cthm: float
    s_l: float
    d_l: float
    u_ins: float
    v_ins: float
    w_ins: float
    x_ins: float
    y_ins: float
    z_ins: float = 0.0
    th_min: Optional[float] = None
    th_step: Optional[float] = None
    th_max: Optional[float] = None
    shape_params: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class GSASInstPrm:
    """Параметры прибора в формате GSAS-II .instprm (CW X-ray, Type:PXC)."""

    inst_type: str = "PXC"
    bank: int = 1
    lam1: float = DEFAULT_CU_KA_LAM1
    lam2: Optional[float] = DEFAULT_CU_KA_LAM2
    ratio: Optional[float] = DEFAULT_CU_KA_RATIO
    monochromatic: bool = False
    zero: float = 0.0
    polariz: float = 0.5
    azimuth: float = 0.0
    U: float = 2.0
    V: float = -2.0
    W: float = 5.0
    X: float = 0.0
    Y: float = 0.0
    Z: float = 0.0
    sh_l: float = DEFAULT_MIN_SHL
    wavelength_source: str = "irf"  # "experiment", "irf", "default"
    geometry_note: str = (
        "DRON-8T parallel beam (Goebel mirror): Zero-shift enabled by default, "
        "Sample displacement disabled"
    )
    output_path: Optional[Path] = None

    def to_gsas_dict(self) -> dict[str, object]:
        """Возвращает словарь ключей в точном именовании GSAS-II .instprm."""
        params: dict[str, object] = {
            "Type": self.inst_type,
            "Bank": self.bank,
        }
        is_mono = (
            self.monochromatic
            or self.lam2 is None
            or self.lam2 <= 0.0
            or abs(self.lam2 - self.lam1) < 1e-6
        )
        if not is_mono:
            params["Lam1"] = self.lam1
            params["Lam2"] = self.lam2
            params["I(L2)/I(L1)"] = self.ratio if self.ratio is not None else 0.5
        else:
            params["Lam"] = self.lam1
        params.update(
            {
                "Zero": self.zero,
                "Polariz.": self.polariz,
                "Azimuth": self.azimuth,
                "U": self.U,
                "V": self.V,
                "W": self.W,
                "X": self.X,
                "Y": self.Y,
                "Z": self.Z,
                "SH/L": self.sh_l,
            }
        )
        return params

    def to_instprm_text(self) -> str:
        """Формирует текст файла .instprm, полностью совместимый с GSASIIfiles.ReadInstprm.

        Важно: ReadInstprm останавливает чтение при встрече символа '#' после начала
        блока параметров, поэтому внутри файла допускается только первая строка-заголовок
        и не допускаются пустые строки.
        """
        lines = ["#GSAS-II instrument parameter file; do not add/delete items!"]
        for key, val in self.to_gsas_dict().items():
            if isinstance(val, float):
                formatted = _format_instprm_float(val)
            else:
                formatted = str(val)
            lines.append(f"{key}:{formatted}")
        return "\n".join(lines) + "\n"


@dataclass
class IRFConversionResult:
    """Полный результат конвертации FullProf .irf -> GSAS-II .instprm."""

    irf: FullProfIRF
    instprm: GSASInstPrm
    output_path: Path
    comparison_rows: list[dict[str, str]]
    warnings: list[str] = field(default_factory=list)


def _format_instprm_float(value: float) -> str:
    """Форматирует float для .instprm с высокой точностью без лишних нулей."""
    if abs(value) < 1e-15:
        return "0.0"
    text = f"{value:.10f}".rstrip("0")
    if text.endswith("."):
        text += "0"
    return text


def _parse_fortran_float(token: str) -> float:
    """Парсит вещественное число с точкой и опциональной фортрановской экспонентой D/d."""
    cleaned = token.strip()
    if "D" in cleaned or "d" in cleaned:
        cleaned = re.sub(r"(?<=\d)[Dd](?=[+-]?\d)", "e", cleaned)
        cleaned = re.sub(r"(?<=\.)[Dd](?=[+-]?\d)", "e", cleaned)
    return float(cleaned)


def _parse_float(token: str) -> float:
    """Парсит вещественное число с точкой/запятой и фортрановской экспонентой D/d."""
    cleaned = token.strip().replace(",", ".")
    return _parse_fortran_float(cleaned)


def _sanitize_filename_stem(name: str) -> str:
    """Делает имя файла безопасным для Windows и ASCII-совместимым для GSAS-II."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_.-")
    if not safe or not re.search(r"[A-Za-z0-9]", safe):
        digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:6]
        return f"spectrum_{digest}"
    return safe


def _is_binary_bytes(raw: bytes, sample_size: int = 8192) -> bool:
    """Определяет бинарные файлы по наличию NUL-байтов или высокой доле управляющих байт."""
    sample = raw[:sample_size]
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    ctrl_count = sum(1 for b in sample if (b < 32 and b not in (9, 10, 12, 13)) or b == 127)
    return ctrl_count > 0 and (ctrl_count / len(sample)) > 0.02


def _strip_inline_comment(line: str) -> str:
    """Удаляет комментарий после '!' или '#', не затрагивая ';' (разделитель колонок)."""
    out = line
    for marker in ("!", "#"):
        if marker in out:
            out = out.split(marker, 1)[0]
    return out


def _finalize_diffraction_arrays(
    two_theta_arr: np.ndarray,
    intensity_arr: np.ndarray,
    esd_arr: Optional[np.ndarray],
    path: Path,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Проверяет массивы 2Theta/I/ESD и разворачивает их при строго убывающем порядке углов."""
    if two_theta_arr.size < 2:
        raise ValueError(f"Слишком мало точек данных ({two_theta_arr.size}) в файле: {path}")
    if not np.all(np.isfinite(two_theta_arr)) or not np.all(np.isfinite(intensity_arr)):
        raise ValueError(f"Обнаружены нечисловые значения (NaN/Inf) в файле: {path}")
    if esd_arr is not None and not np.all(np.isfinite(esd_arr)):
        raise ValueError(f"Обнаружены нечисловые значения ESD (NaN/Inf) в файле: {path}")

    diffs = np.diff(two_theta_arr)
    if np.all(diffs < 0):
        two_theta_arr = two_theta_arr[::-1].copy()
        intensity_arr = intensity_arr[::-1].copy()
        if esd_arr is not None:
            esd_arr = esd_arr[::-1].copy()
    elif np.any(diffs <= 0):
        raise ValueError(f"Значения 2Theta не строго возрастают в файле: {path}")

    return two_theta_arr, intensity_arr, esd_arr


def _extract_radiation_from_lines(lines: list[str]) -> RadiationMetadata:
    """Извлекает опциональные длины волн (WAVE / Lambda1 / Lambda2 / R) из шапки файла."""
    lam1: Optional[float] = None
    lam2: Optional[float] = None
    lamm: Optional[float] = None
    ratio: Optional[float] = None
    re_lam1 = re.compile(r"^Lambda1\s*[=:]\s*([+-]?\d+(?:[.,]\d+)?(?:[eEdD][+-]?\d+)?)", re.IGNORECASE)
    re_lam2 = re.compile(r"^Lambda2\s*[=:]\s*([+-]?\d+(?:[.,]\d+)?(?:[eEdD][+-]?\d+)?)", re.IGNORECASE)
    re_lamm = re.compile(r"^Lambdam\s*[=:]\s*([+-]?\d+(?:[.,]\d+)?(?:[eEdD][+-]?\d+)?)", re.IGNORECASE)
    re_ratio = re.compile(r"^R\s*[=:]\s*([+-]?\d+(?:[.,]\d+)?(?:[eEdD][+-]?\d+)?)", re.IGNORECASE)

    for raw_line in lines:
        cleaned = raw_line.strip().lstrip("!#;' \t")
        if not cleaned:
            continue
        upper = cleaned.upper()
        if upper.startswith("WAVE"):
            tokens = cleaned.split()[1:]
            nums: list[float] = []
            for tok in tokens:
                try:
                    nums.append(_parse_float(tok))
                except ValueError:
                    break
            if len(nums) >= 1 and 0.1 < nums[0] < 10.0:
                lam1 = nums[0]
            if len(nums) >= 2 and 0.1 < nums[1] < 10.0:
                lam2 = nums[1]
            elif len(nums) >= 2 and nums[1] <= 0.0:
                lam2 = 0.0
            if len(nums) >= 3 and 0.0 <= nums[2] <= 2.0:
                ratio = nums[2]
            continue

        if m := re_lam1.match(cleaned):
            lam1 = _parse_float(m.group(1))
        elif m := re_lam2.match(cleaned):
            lam2 = _parse_float(m.group(1))
        elif m := re_lamm.match(cleaned):
            lamm = _parse_float(m.group(1))
        elif m := re_ratio.match(cleaned):
            ratio = _parse_float(m.group(1))

    return RadiationMetadata(lambda1=lam1, lambda2=lam2, lambdam=lamm, ratio=ratio)


def read_text_auto_encoding(file_path: Path) -> tuple[str, str]:
    """Читает текстовый файл с автоопределением кодировки (UTF-8 / Windows-1251).

    Args:
        file_path: Путь к файлу.

    Returns:
        Кортеж (содержимое файла, имя использованной кодировки).
    """
    raw = Path(file_path).read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1"), "latin-1"


def _split_numeric_row(line: str) -> Optional[list[float]]:
    """Пытается разобрать строку в 2 или 3 вещественных числа (2Theta, I[, esd]).

    Поддерживает:
    - табуляцию / пробелы / точку с запятой (включая русскую локаль с запятой: '5,0000\\t323,99');
    - CSV с запятой и точкой в дробной части ('5.0000,409.35').
    """
    stripped = line.strip()
    if not stripped:
        return None

    # Сначала пробуем разбиение по пробелам/табам/точкам с запятой
    tokens = re.split(r"[\s;]+", stripped)
    if len(tokens) in (2, 3):
        try:
            return [_parse_float(tok) for tok in tokens]
        except ValueError:
            pass

    # CSV вида '5.0000,409.35', '10.0, 250.5' или '5.0000,1.25D+02,20.23'
    # Не трогаем одиночный токен с русской запятой вида '24696,26' без точек/пробелов.
    if "," in stripped:
        csv_tokens = [tok.strip() for tok in stripped.split(",") if tok.strip()]
        has_dot_or_spaced_csv = any("." in tok for tok in csv_tokens) or re.search(r",\s+", stripped) is not None
        if len(csv_tokens) in (2, 3) and has_dot_or_spaced_csv:
            try:
                return [_parse_fortran_float(tok) for tok in csv_tokens]
            except ValueError:
                return None

    return None


def _parse_line_floats_general(line: str) -> Optional[list[float]]:
    """Разбирает строку в произвольное число float (для FullProf INS=0, GSAS BANK, XYE)."""
    stripped = _strip_inline_comment(line).strip()
    if not stripped:
        return None

    tokens = re.split(r"[\s;]+", stripped)
    try:
        return [_parse_float(tok) for tok in tokens]
    except ValueError:
        pass

    if "," in stripped:
        csv_tokens = [tok.strip() for tok in stripped.split(",") if tok.strip()]
        has_dot_or_spaced_csv = any("." in tok for tok in csv_tokens) or re.search(r",\s+", stripped) is not None
        if len(csv_tokens) >= 2 and has_dot_or_spaced_csv:
            try:
                return [_parse_fortran_float(tok) for tok in csv_tokens]
            except ValueError:
                return None

    return None


def _is_dron8t_text(text: str) -> bool:
    """Определяет, является ли текст сырым экспортом дифрактометра ДРОН-8Т."""
    head = "\n".join(text.splitlines()[:25])
    markers = ("Result vector", "Lambda1", "Образец:", "2Theta")
    return sum(1 for m in markers if m in head) >= 2


def parse_dron_txt(file_path: Path) -> DiffractionData:
    """Парсит сырой .txt файл с дифрактометра ДРОН-8Т.

    Поддерживает кодировки UTF-8 и Windows-1251, а также дробный разделитель '.' и ','.
    Извлекает метаданные образца и излучения (Lambda1, Lambda2, Lambdam, R).
    """
    path = Path(file_path)
    text, encoding = read_text_auto_encoding(path)
    lines = text.splitlines()

    timestamp: Optional[str] = None
    sample_name: Optional[str] = None
    lam1: Optional[float] = None
    lam2: Optional[float] = None
    lamm: Optional[float] = None
    ratio: Optional[float] = None

    data_start_idx: Optional[int] = None

    re_timestamp = re.compile(r"^\d{4}[.,-]\d{2}[.,-]\d{2}\s+\d{2}:\d{2}:\d{2}")
    re_sample = re.compile(r"^(?:Образец|Sample)\s*:\s*(.+)$", re.IGNORECASE)
    re_lam1 = re.compile(r"^Lambda1\s*=\s*([+-]?\d+(?:[.,]\d+)?(?:[eEdD][+-]?\d+)?)", re.IGNORECASE)
    re_lam2 = re.compile(r"^Lambda2\s*=\s*([+-]?\d+(?:[.,]\d+)?(?:[eEdD][+-]?\d+)?)", re.IGNORECASE)
    re_lamm = re.compile(r"^Lambdam\s*=\s*([+-]?\d+(?:[.,]\d+)?(?:[eEdD][+-]?\d+)?)", re.IGNORECASE)
    re_ratio = re.compile(r"^R\s*=\s*([+-]?\d+(?:[.,]\d+)?(?:[eEdD][+-]?\d+)?)", re.IGNORECASE)

    # Сначала ищем явный маркер "Result vector", чтобы строки шапки с числами (напр. "40 30") не обрывали разбор
    marker_idx: Optional[int] = None
    for idx, raw_line in enumerate(lines):
        if raw_line.strip().rstrip(":").lower() == "result vector":
            marker_idx = idx
            break

    header_end = marker_idx if marker_idx is not None else len(lines)
    for idx in range(header_end):
        stripped = lines[idx].strip()
        if not stripped:
            continue

        if idx == 0 and re_timestamp.match(stripped):
            timestamp = stripped
            continue

        if m := re_sample.match(stripped):
            sample_name = m.group(1).strip()
            continue
        if m := re_lam1.match(stripped):
            lam1 = _parse_float(m.group(1))
            continue
        if m := re_lam2.match(stripped):
            lam2 = _parse_float(m.group(1))
            continue
        if m := re_lamm.match(stripped):
            lamm = _parse_float(m.group(1))
            continue
        if m := re_ratio.match(stripped):
            ratio = _parse_float(m.group(1))
            continue

        # Если маркер "Result vector" отсутствует, определяем начало числовых данных напрямую
        if marker_idx is None and _split_numeric_row(stripped) is not None:
            data_start_idx = idx
            break

    if marker_idx is not None:
        data_start_idx = marker_idx + 1

    radiation = RadiationMetadata(lambda1=lam1, lambda2=lam2, lambdam=lamm, ratio=ratio)

    if data_start_idx is None:
        raise ValueError(f"Не удалось найти табличные данные 2Theta/I в файле ДРОН-8Т: {path}")

    two_theta_list: list[float] = []
    intensity_list: list[float] = []
    esd_list: list[float] = []

    for line_no, raw_line in enumerate(lines[data_start_idx:], start=data_start_idx + 1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        row = _split_numeric_row(stripped)
        if row is None:
            raise ValueError(
                f"Неожиданная строка #{line_no} в блоке данных ДРОН-8Т ({path.name}): {stripped!r}"
            )
        two_theta_list.append(row[0])
        intensity_list.append(row[1])
        if len(row) == 3:
            esd_list.append(row[2])

    if len(two_theta_list) < 2:
        raise ValueError(f"Слишком мало точек данных ({len(two_theta_list)}) в файле: {path}")
    if esd_list and len(esd_list) != len(two_theta_list):
        raise ValueError(
            f"Непостоянное число столбцов (смешаны 2 и 3 колонки) в файле {path.name}: "
            f"строк со столбцом σ={len(esd_list)} из {len(two_theta_list)}."
        )

    two_theta = np.asarray(two_theta_list, dtype=np.float64)
    intensity = np.asarray(intensity_list, dtype=np.float64)
    esd = np.asarray(esd_list, dtype=np.float64) if len(esd_list) == len(two_theta_list) else None

    two_theta, intensity, esd = _finalize_diffraction_arrays(two_theta, intensity, esd, path)

    return DiffractionData(
        source_path=path,
        source_format="dron8t_txt",
        encoding=encoding,
        two_theta=two_theta,
        intensity=intensity,
        esd=esd,
        sample_name=sample_name,
        timestamp=timestamp,
        radiation=radiation,
    )


def parse_xy_xye(file_path: Path) -> DiffractionData:
    """Парсит стандартный порошковый файл .xy (2 столбца) или .xye (3 столбца)."""
    path = Path(file_path)
    text, encoding = read_text_auto_encoding(path)
    lines = text.splitlines()

    header_lines: list[str] = []
    two_theta_list: list[float] = []
    intensity_list: list[float] = []
    esd_list: list[float] = []

    in_c_comment = False
    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        if in_c_comment:
            if "*/" in stripped:
                in_c_comment = False
            continue
        if stripped.startswith("/*"):
            if "*/" not in stripped:
                in_c_comment = True
            continue
        if stripped[0] in ("#", "!", "'", ";"):
            header_lines.append(stripped)
            continue
        if stripped.upper().startswith(("TITLE", "XYDATA")):
            header_lines.append(stripped)
            continue

        row = _split_numeric_row(stripped)
        if row is None:
            if not two_theta_list:
                # Возможная строка заголовка столбцов перед началом данных (например '2theta I')
                header_lines.append(stripped)
                continue
            raise ValueError(
                f"Некорректная строка #{line_no} в файле {path.name}: {stripped!r}"
            )

        two_theta_list.append(row[0])
        intensity_list.append(row[1])
        if len(row) == 3:
            esd_list.append(row[2])

    if len(two_theta_list) < 2:
        raise ValueError(f"Слишком мало точек данных ({len(two_theta_list)}) в файле: {path}")
    if esd_list and len(esd_list) != len(two_theta_list):
        raise ValueError(
            f"Непостоянное число столбцов (смешаны 2 и 3 колонки) в файле {path.name}: "
            f"строк со столбцом σ={len(esd_list)} из {len(two_theta_list)}."
        )

    radiation = _extract_radiation_from_lines(header_lines)
    two_theta = np.asarray(two_theta_list, dtype=np.float64)
    intensity = np.asarray(intensity_list, dtype=np.float64)
    has_esd = len(esd_list) == len(two_theta_list)
    esd = np.asarray(esd_list, dtype=np.float64) if has_esd else None

    two_theta, intensity, esd = _finalize_diffraction_arrays(two_theta, intensity, esd, path)

    return DiffractionData(
        source_path=path,
        source_format="xye" if has_esd else "xy",
        encoding=encoding,
        two_theta=two_theta,
        intensity=intensity,
        esd=esd,
        radiation=radiation,
    )


def _parse_dat_gsas_bank(
    lines: list[str],
    bank_idx: int,
    path: Path,
    encoding: str,
) -> DiffractionData:
    """Парсит диалект GSAS BANK (CONST STD/ESD и FXYE) с переводом сантиградусов в градусы."""
    bank_line = lines[bank_idx].strip()
    tokens = bank_line.split()
    upper_tokens = [tok.upper() for tok in tokens]

    n_chan = 0
    if len(tokens) >= 3:
        try:
            n_chan = int(float(tokens[2]))
        except ValueError:
            n_chan = 0

    radiation = _extract_radiation_from_lines(lines[:bank_idx])

    data_lines: list[str] = []
    raw_data_lines: list[str] = []
    for raw_line in lines[bank_idx + 1 :]:
        if "\x1a" in raw_line:
            break
        stripped = raw_line.strip()
        if not stripped:
            continue
        if re.match(r"^(?:BANK|TIME_MAP)\b", stripped, re.IGNORECASE):
            break
        if stripped[0] in ("#", "!", "'", ";"):
            continue
        data_lines.append(stripped)
        raw_data_lines.append(raw_line.rstrip("\r\n"))

    if "FXYE" in upper_tokens:
        tth_list: list[float] = []
        int_list: list[float] = []
        esd_list: list[float] = []
        for dline in data_lines:
            nums = _parse_line_floats_general(dline)
            if not nums or len(nums) < 3:
                raise ValueError(f"Некорректная строка FXYE в GSAS .dat ({path.name}): {dline!r}")
            tth_list.append(nums[0] / 100.0)
            int_list.append(nums[1])
            esd_list.append(nums[2])
        if n_chan > 0 and len(tth_list) < n_chan:
            raise ValueError(
                f"Усечённый блок GSAS FXYE в {path.name}: заявлено {n_chan} каналов, прочитано {len(tth_list)}."
            )
        if n_chan > 0 and len(tth_list) > n_chan:
            tth_list = tth_list[:n_chan]
            int_list = int_list[:n_chan]
            esd_list = esd_list[:n_chan]
        two_theta, intensity, esd = _finalize_diffraction_arrays(
            np.asarray(tth_list, dtype=np.float64),
            np.asarray(int_list, dtype=np.float64),
            np.asarray(esd_list, dtype=np.float64),
            path,
        )
        return DiffractionData(
            source_path=path,
            source_format="dat_gsas_bank",
            encoding=encoding,
            two_theta=two_theta,
            intensity=intensity,
            esd=esd,
            sample_name=path.stem,
            radiation=radiation,
        )

    if "CONST" in upper_tokens:
        c_idx = upper_tokens.index("CONST")
        if len(tokens) <= c_idx + 2:
            raise ValueError(f"Недостаточно параметров CONST в строке BANK файла {path.name}: {bank_line!r}")
        start_cdeg = _parse_float(tokens[c_idx + 1])
        step_cdeg = _parse_float(tokens[c_idx + 2])
        tail_tokens = upper_tokens[c_idx + 1 :]
        is_esd = "ESD" in tail_tokens

        if is_esd:
            flat_vals: list[float] = []
            for dline in data_lines:
                nums = _parse_line_floats_general(dline)
                if nums is None:
                    raise ValueError(f"Некорректная строка данных GSAS BANK в {path.name}: {dline!r}")
                flat_vals.extend(nums)
            if n_chan > 0 and len(flat_vals) < 2 * n_chan:
                raise ValueError(
                    f"Усечённый блок GSAS ESD в {path.name}: заявлено {n_chan} каналов, "
                    f"прочитано {len(flat_vals) // 2}."
                )
            if n_chan > 0 and len(flat_vals) >= 2 * n_chan:
                flat_vals = flat_vals[: 2 * n_chan]
            if len(flat_vals) < 4 or len(flat_vals) % 2 != 0:
                raise ValueError(f"Нечетное или недостаточное число значений ESD в {path.name}: {len(flat_vals)}")
            intensity_arr = np.asarray(flat_vals[0::2], dtype=np.float64)
            esd_arr: Optional[np.ndarray] = np.asarray(flat_vals[1::2], dtype=np.float64)
        else:
            # Стандарт GSAS CONST STD: 10 фиксированных 8-символьных полей (I2 счетчик/вес + I6 интенсивность)
            std_intensities: list[float] = []
            std_counts: list[int] = []
            for raw_dline in raw_data_lines:
                line_80 = raw_dline[:80]
                for pos in range(0, len(line_80), 8):
                    chunk = line_80[pos : pos + 8]
                    if not chunk.strip():
                        if not line_80[pos:].strip():
                            break
                        continue
                    cnt_raw = chunk[:2].strip()
                    val_raw = chunk[2:8].strip()
                    if not val_raw:
                        raise ValueError(
                            f"Некорректное 8-символьное поле GSAS STD (I2, I6) в {path.name}: {chunk!r} "
                            f"(строка: {raw_dline!r})"
                        )
                    try:
                        ni = int(cnt_raw) if cnt_raw else 1
                    except ValueError as exc:
                        raise ValueError(
                            f"Некорректный счетчик I2 в GSAS STD ({path.name}): {chunk!r}"
                        ) from exc
                    if ni <= 0:
                        ni = 1
                    try:
                        yi = _parse_fortran_float(val_raw)
                    except ValueError as exc:
                        raise ValueError(
                            f"Некорректная интенсивность I6 в GSAS STD ({path.name}): {chunk!r}"
                        ) from exc
                    std_counts.append(ni)
                    std_intensities.append(yi)
                    if n_chan > 0 and len(std_intensities) >= n_chan:
                        break
                if n_chan > 0 and len(std_intensities) >= n_chan:
                    break

            if len(std_intensities) < 2:
                raise ValueError(f"Недостаточно точек данных GSAS STD ({len(std_intensities)}) в {path.name}.")
            if n_chan > 0 and len(std_intensities) < n_chan:
                raise ValueError(
                    f"Усечённый блок GSAS STD в {path.name}: заявлено {n_chan} каналов, "
                    f"прочитано {len(std_intensities)}."
                )
            intensity_arr = np.asarray(std_intensities, dtype=np.float64)
            counts_arr = np.asarray(std_counts, dtype=np.float64)
            if np.any(counts_arr > 1.0):
                esd_arr = np.sqrt(np.where(intensity_arr > 0.0, intensity_arr / counts_arr, 1.0))
            else:
                esd_arr = None

        t0_deg = start_cdeg / 100.0
        step_deg = step_cdeg / 100.0
        two_theta_arr = t0_deg + np.arange(intensity_arr.size, dtype=np.float64) * step_deg
        two_theta, intensity, esd = _finalize_diffraction_arrays(two_theta_arr, intensity_arr, esd_arr, path)
        return DiffractionData(
            source_path=path,
            source_format="dat_gsas_bank",
            encoding=encoding,
            two_theta=two_theta,
            intensity=intensity,
            esd=esd,
            sample_name=path.stem,
            radiation=radiation,
        )

    raise ValueError(
        f"Неподдерживаемый режим GSAS BANK в {path.name}: {bank_line!r}. Поддерживаются CONST и FXYE."
    )


def parse_dat(file_path: Path) -> DiffractionData:
    """Парсит порошковые файлы .dat во всех распространённых диалектах PXRD.

    Поддерживаемые диалекты:
    - ДРОН-8Т с расширением `.dat` (`dron8t_dat`);
    - GSAS `BANK ... CONST / FXYE` (`dat_gsas_bank`);
    - FullProf step-scan `INS=0` / `INS=1` (`dat_fullprof_step`);
    - Табличный 2- или 3-колоночный `2theta I [esd]` (`dat_xy` / `dat_xye`).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл дифрактограммы не найден: {path}")

    raw = path.read_bytes()
    if _is_binary_bytes(raw):
        raise ValueError(
            f"Файл {path.name!r} является бинарным (.dat) и не содержит текстовых табличных данных PXRD. "
            "Экспортируйте дифрактограмму в текстовый формат (.xy, .xye, ASCII .dat или .txt ДРОН-8Т)."
        )

    text, encoding = read_text_auto_encoding(path)

    # Диалект 1: сырой текстовый экспорт ДРОН-8Т с расширением .dat
    if _is_dron8t_text(text):
        data = parse_dron_txt(path)
        data.source_format = "dron8t_dat"
        if not data.sample_name:
            data.sample_name = path.stem
        return data

    lines = text.splitlines()

    # Диалект 2: GSAS BANK ... в первых непустых строках
    nonempty_seen = 0
    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            continue
        nonempty_seen += 1
        if re.match(r"^BANK\b", stripped, re.IGNORECASE):
            return _parse_dat_gsas_bank(lines, idx, path, encoding)
        if nonempty_seen >= 60:
            break

    # Предварительно выделяем шапку и все числовые строки (диалекты 3 и 4)
    header_lines: list[str] = []
    numeric_rows: list[tuple[int, list[float], str]] = []
    in_c_comment = False

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if in_c_comment:
            if "*/" in stripped:
                in_c_comment = False
            continue
        if stripped.startswith("/*"):
            if "*/" not in stripped:
                in_c_comment = True
            continue
        if stripped[0] in ("#", "!", "'", ";"):
            header_lines.append(stripped)
            continue

        row = _parse_line_floats_general(stripped)
        if row is None:
            if not numeric_rows:
                header_lines.append(stripped)
                continue
            raise ValueError(
                f"Некорректная строка #{line_no} в файле {path.name}: {stripped!r}"
            )
        numeric_rows.append((line_no, row, stripped))

    if len(numeric_rows) < 2:
        raise ValueError(f"Не найдено достаточное число числовых точек ({len(numeric_rows)}) в файле: {path}")

    radiation = _extract_radiation_from_lines(header_lines)
    first_row = numeric_rows[0][1]

    # Проверка кандидата в FullProf step-scan (INS=0 / INS=1): (t_start, step_hdr, t_end)
    is_step_candidate = (
        len(first_row) == 3
        and 0.0 < first_row[1] < 2.0
        and first_row[2] > first_row[0]
        and -10.0 <= first_row[0] <= 180.0
        and first_row[2] <= 180.0
    )

    is_monotonic_3col_xye = False
    if is_step_candidate and len(numeric_rows) >= 3 and all(len(r[1]) == 3 for r in numeric_rows):
        first_col = np.asarray([r[1][0] for r in numeric_rows], dtype=np.float64)
        col_diffs = np.diff(first_col)
        if np.all(col_diffs > 0) or np.all(col_diffs < 0):
            is_monotonic_3col_xye = True

    if is_step_candidate and not is_monotonic_3col_xye:
        t_start, step_hdr, t_end = float(first_row[0]), float(first_row[1]), float(first_row[2])
        values: list[float] = []
        for _, r_vals, _ in numeric_rows[1:]:
            values.extend(r_vals)
        if len(values) < 2:
            raise ValueError(f"Слишком мало значений интенсивности ({len(values)}) в step-scan файле: {path}")

        n_expected = int(round((t_end - t_start) / step_hdr)) + 1
        if len(numeric_rows) == 2 and n_expected > 20 and len(values) < 10:
            raise ValueError(
                f"Похоже на усечённый step-scan файл {path.name}: заявлено ~{n_expected} точек "
                f"(2θ={t_start}..{t_end} шаг {step_hdr}), но найдена лишь 1 строка ({len(values)} значений)."
            )
        if len(values) >= 4 and len(values) % 2 == 0 and n_expected >= 2:
            half = len(values) // 2
            if (
                abs(half - n_expected) / max(n_expected, 1) <= 0.05
                and abs(len(values) - n_expected) / max(n_expected, 1) > 0.2
            ):
                raise ValueError(
                    f"Файл {path.name!r} содержит 2 значения на шаг 2θ ({len(values)} значений при "
                    f"ожидаемых {n_expected} точках): подформат FullProf INS=1 (пары N_det, I_avg) "
                    "невозможно однозначно отличить от пар (I, sigma) без явного заголовка. "
                    "Экспортируйте данные в 3-колоночный .xye (2θ I σ) или GSAS BANK (ESD/FXYE)."
                )
        intensity_arr = np.asarray(values, dtype=np.float64)
        esd_arr: Optional[np.ndarray] = None

        n_pts = int(intensity_arr.size)
        step_span = (t_end - t_start) / max(n_pts - 1, 1)
        end_from_step = t_start + (n_pts - 1) * step_hdr
        if abs(step_span - step_hdr) / step_hdr <= 0.02:
            two_theta_arr = np.linspace(t_start, t_end, n_pts, dtype=np.float64)
        elif abs(end_from_step - t_end) > 0.05 * (t_end - t_start):
            two_theta_arr = t_start + np.arange(n_pts, dtype=np.float64) * step_hdr
        else:
            two_theta_arr = np.linspace(t_start, t_end, n_pts, dtype=np.float64)

        two_theta, intensity, esd = _finalize_diffraction_arrays(two_theta_arr, intensity_arr, esd_arr, path)
        return DiffractionData(
            source_path=path,
            source_format="dat_fullprof_step",
            encoding=encoding,
            two_theta=two_theta,
            intensity=intensity,
            esd=esd,
            sample_name=path.stem,
            radiation=radiation,
        )

    # Диалект 4: табличный 2- или 3-колоночный .dat
    two_theta_list: list[float] = []
    intensity_list: list[float] = []
    esd_list: list[float] = []
    for line_no, r_vals, raw_str in numeric_rows:
        if len(r_vals) not in (2, 3):
            raise ValueError(
                f"Ожидалось 2 или 3 числовых столбца в строке #{line_no} файла {path.name}, "
                f"получено {len(r_vals)}: {raw_str!r}"
            )
        two_theta_list.append(r_vals[0])
        intensity_list.append(r_vals[1])
        if len(r_vals) == 3:
            esd_list.append(r_vals[2])

    has_esd = len(esd_list) == len(two_theta_list)
    if esd_list and not has_esd:
        raise ValueError(
            f"Непостоянное число столбцов (2 и 3) в табличном файле {path.name}."
        )

    two_theta_arr = np.asarray(two_theta_list, dtype=np.float64)
    intensity_arr = np.asarray(intensity_list, dtype=np.float64)
    esd_arr = np.asarray(esd_list, dtype=np.float64) if has_esd else None
    two_theta, intensity, esd = _finalize_diffraction_arrays(two_theta_arr, intensity_arr, esd_arr, path)

    return DiffractionData(
        source_path=path,
        source_format="dat_xye" if has_esd else "dat_xy",
        encoding=encoding,
        two_theta=two_theta,
        intensity=intensity,
        esd=esd,
        sample_name=path.stem,
        radiation=radiation,
    )


def save_as_xye(
    data: DiffractionData,
    workspace_dir: Path = DEFAULT_WORKSPACE_DIR,
    output_name: Optional[str] = None,
) -> Path:
    """Сохраняет дифрактограмму в формате .xye, нативно читаемом GSAS-II, внутри workspace/.

    Заголовок записывается строго в ASCII, чтобы избежать ошибок кодировки
    в парсере GSAS-II (G2pwd_xye.py открывает файл без явного encoding='utf-8').
    """
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)

    if output_name is None:
        stem = _sanitize_filename_stem(data.source_path.stem)
        output_path = workspace / f"{stem}.xye"
    else:
        out_name = output_name if output_name.lower().endswith(".xye") else f"{output_name}.xye"
        output_path = workspace / out_name

    header_lines = [
        f"# Converted by {APP_NAME} for GSAS-II",
        f"# SourceFormat: {data.source_format}",
        f"# Points: {data.num_points} | Range: {data.two_theta_min:.4f} - {data.two_theta_max:.4f} deg",
    ]
    if data.radiation.lambda1 is not None:
        lam_info = f"# Wavelengths: Lam1={data.radiation.lambda1:.6f}"
        if data.radiation.lambda2 is not None:
            lam_info += f", Lam2={data.radiation.lambda2:.6f}"
        if data.radiation.ratio is not None:
            lam_info += f", R={data.radiation.ratio:.6f}"
        header_lines.append(lam_info)

    body_lines: list[str] = []
    if data.esd is not None:
        sigma_arr = np.where(data.esd > 0.0, data.esd, np.sqrt(np.maximum(data.intensity, 1.0)))
    else:
        # Пуассоновская статистика счета: sigma = sqrt(max(I, 1.0)) для корректных GOF и ESD в GSAS-II
        sigma_arr = np.sqrt(np.maximum(data.intensity, 1.0))

    for tth, inten, sig in zip(data.two_theta, data.intensity, sigma_arr):
        body_lines.append(f"{float(tth):.12g} {float(inten):.10g} {float(sig):.10g}")

    content = "\n".join(header_lines + body_lines) + "\n"
    output_path.write_text(content, encoding="ascii")
    data.converted_path = output_path
    return output_path


def load_and_convert_diffraction_data(
    file_path: Path,
    workspace_dir: Path = DEFAULT_WORKSPACE_DIR,
    output_name: Optional[str] = None,
) -> DiffractionData:
    """Универсальная точка входа: читает .txt (ДРОН-8Т), .dat, .xy или .xye и сохраняет .xye в workspace/."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл дифрактограммы не найден: {path}")

    suffix = path.suffix.lower()
    if suffix == ".txt":
        text, _ = read_text_auto_encoding(path)
        if _is_dron8t_text(text):
            data = parse_dron_txt(path)
        else:
            data = parse_xy_xye(path)
    elif suffix == ".dat":
        data = parse_dat(path)
    elif suffix in (".xy", ".xye"):
        data = parse_xy_xye(path)
    else:
        raise ValueError(
            f"Неподдерживаемый формат файла {path.suffix!r}. Ожидаются .txt, .dat, .xy или .xye."
        )

    save_as_xye(data, workspace_dir=workspace_dir, output_name=output_name)
    return data


def parse_fullprof_irf(irf_path: Path) -> FullProfIRF:
    """Парсит файл функции разрешения прибора FullProf .irf (IRESO=1, CW NPROF=7 или NPROF=5)."""
    path = Path(irf_path)
    if not path.exists():
        raise FileNotFoundError(f"Приборный файл .irf не найден: {path}")

    text, _ = read_text_auto_encoding(path)
    lines = text.splitlines()

    ireso = 1
    nprof: Optional[int] = None
    shape_params: tuple[float, float, float] = (0.0, 0.0, 0.0)
    lambda1: Optional[float] = None
    lambda2: Optional[float] = None
    ratio: Optional[float] = None
    cthm: float = 1.0
    s_l: float = 0.0
    d_l: float = 0.0
    th_min: Optional[float] = None
    th_step: Optional[float] = None
    th_max: Optional[float] = None
    profile_coeffs: Optional[list[float]] = None
    profile_rows: list[list[float]] = []
    tof_keywords_found: list[str] = []

    re_ireso = re.compile(r"ireso\s*=?\s*(\d+)", re.IGNORECASE)
    tof_keywords = {"D2TOF", "DTT1", "DTT2", "ALFBE", "TOF"}

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue

        # Проверяем заголовок на IRESO
        if stripped.startswith("!"):
            if m := re_ireso.search(stripped):
                ireso = int(m.group(1))
            continue

        # Отбрасываем inline-комментарий после '!'
        active = stripped.split("!", 1)[0].strip()
        if not active:
            continue

        tokens = active.split()
        keyword = tokens[0].upper()

        if keyword in tof_keywords:
            tof_keywords_found.append(keyword)
            continue

        if keyword == "IRESO":
            if len(tokens) >= 2:
                ireso = int(float(tokens[1]))
            continue

        if keyword == "WAVE":
            nums = [_parse_float(tok) for tok in tokens[1:]]
            if len(nums) >= 3:
                lambda1, lambda2, ratio = nums[0], nums[1], nums[2]
            elif len(nums) == 2:
                lambda1, lambda2, ratio = nums[0], nums[1], 0.5
            elif len(nums) == 1:
                lambda1, lambda2, ratio = nums[0], None, None
            else:
                raise ValueError(f"Некорректная строка WAVE в {path.name}: {active!r}")
            if lambda1 is not None and (
                lambda2 is None or lambda2 <= 0.0 or abs(lambda2 - lambda1) < 1e-6
            ):
                lambda2 = None
                ratio = None

        elif keyword == "PROF":
            if len(tokens) < 2:
                raise ValueError(f"Некорректная строка PROF в {path.name}: {active!r}")
            nprof = int(float(tokens[1]))
            shapes = [_parse_float(tok) for tok in tokens[2:5]]
            while len(shapes) < 3:
                shapes.append(0.0)
            shape_params = (shapes[0], shapes[1], shapes[2])

        elif keyword == "CTHM":
            if len(tokens) < 2:
                raise ValueError(f"Некорректная строка CTHM в {path.name}: {active!r}")
            cthm = _parse_float(tokens[1])

        elif keyword == "THRG":
            nums = [_parse_float(tok) for tok in tokens[1:]]
            if len(nums) >= 3:
                th_min, th_step, th_max = nums[0], nums[1], nums[2]

        elif keyword == "ASYM":
            nums = [_parse_float(tok) for tok in tokens[1:]]
            if len(nums) >= 2:
                s_l, d_l = nums[0], nums[1]
            elif len(nums) == 1:
                s_l, d_l = nums[0], 0.0

        else:
            # Строка числовых коэффициентов Uins Vins Wins [Xins Yins Zins]
            try:
                nums = [_parse_float(tok) for tok in tokens]
            except ValueError:
                continue
            if len(nums) in (3, 4, 5, 6):
                padded_row = list(nums) + [0.0] * max(0, 6 - len(nums))
                profile_rows.append(padded_row[:6])
                if profile_coeffs is None:
                    profile_coeffs = nums

    if len(profile_rows) > 1:
        first_row = profile_rows[0]
        for extra_row in profile_rows[1:]:
            if any(abs(a - b) > 1e-6 for a, b in zip(first_row, extra_row)):
                raise ValueError(
                    f"В файле {path.name} задано несколько несовпадающих наборов профильных коэффициентов "
                    f"({len(profile_rows)} строк, например раздельные профили Kα1/Kα2), "
                    "что не может быть однозначно сведено к одному .instprm."
                )

    if s_l < 0.0 or d_l < 0.0 or (s_l + d_l) < 0.0:
        raise ValueError(
            f"Отрицательные параметры асимметрии ASYM в {path.name}: S_L={s_l}, D_L={d_l}."
        )

    if tof_keywords_found or ireso in (5, 6) or nprof in (9, 10, 13, 14):
        raise ValueError(
            f"Времяпролетные (TOF) / импульсно-нейтронные профили не поддерживаются "
            f"(IRESO={ireso}, NPROF={nprof}, маркеры={tof_keywords_found}) в {path.name}. "
            f"{APP_NAME} работает только с монохроматическим CW рентгеновским излучением "
            "(IRESO=1, NPROF=7 или NPROF=5)."
        )
    if ireso != 1:
        raise ValueError(
            f"Табличный/сплайновый формат разрешения FullProf IRESO={ireso} в {path.name} "
            "не поддерживается; ожидается параметрический формат IRESO=1."
        )
    if nprof is not None and nprof not in (5, 7):
        raise ValueError(
            f"Неподдерживаемый тип профиля NPROF={nprof} в {path.name}. "
            "Поддерживаются CW рентгеновские профили NPROF=7 (TCH pseudo-Voigt) и NPROF=5 (pseudo-Voigt)."
        )
    if lambda1 is None:
        raise ValueError(f"В файле {path.name} отсутствует строка WAVE с длиной волны.")
    if profile_coeffs is None:
        raise ValueError(
            f"В файле {path.name} не найдена строка коэффициентов Uins Vins Wins Xins Yins [Zins]."
        )

    padded = list(profile_coeffs) + [0.0] * max(0, 6 - len(profile_coeffs))
    u_ins, v_ins, w_ins, x_ins, y_ins, z_ins = padded[:6]

    return FullProfIRF(
        source_path=path,
        ireso=ireso,
        nprof=nprof if nprof is not None else 7,
        lambda1=lambda1,
        lambda2=lambda2,
        ratio=ratio,
        cthm=cthm,
        s_l=s_l,
        d_l=d_l,
        u_ins=u_ins,
        v_ins=v_ins,
        w_ins=w_ins,
        x_ins=x_ins,
        y_ins=y_ins,
        z_ins=z_ins,
        th_min=th_min,
        th_step=th_step,
        th_max=th_max,
        shape_params=shape_params,
    )


def convert_cthm_to_gsas_polariz(cthm: float) -> float:
    """Переводит коэффициент поляризации FullProf CTHM = cos^2(2*theta_M) в GSAS-II Polariz.

    В FullProf: I_pol ~ (1 + CTHM * cos^2(2theta)) / (1 + CTHM).
    В GSAS-II (Azimuth = 0): I_pol ~ (1 - Polariz.) * cos^2(2theta) + Polariz.
    Отсюда: Polariz. = 1 / (1 + CTHM).
    - CTHM = 1 (неполяризованный рентген) -> Polariz. = 0.5.
    - CTHM = 0 (нейтроны / отсутствие cos^2-члена) -> Polariz. = 1.0.
    """
    if cthm < 0.0:
        raise ValueError(f"Некорректный коэффициент поляризации CTHM = {cthm} (< 0).")
    if abs(cthm) <= 1e-12:
        return 1.0
    return 1.0 / (1.0 + cthm)


def _convert_nprof5_to_gsas_tch(irf: FullProfIRF) -> tuple[float, float, float, float, float, float]:
    """Проецирует профиль FullProf NPROF=5 (pseudo-Voigt) в эквивалентный TCH (GSAS-II)."""
    if abs(irf.shape_params[0]) > 1e-12 or abs(irf.shape_params[1]) > 1e-12:
        eta0, x_eta = irf.shape_params[0], irf.shape_params[1]
    else:
        eta0, x_eta = irf.x_ins, irf.y_ins

    if abs(eta0) < 1e-12 and abs(x_eta) < 1e-12:
        return (
            irf.u_ins * GAUSS_FP_TO_GSAS,
            irf.v_ins * GAUSS_FP_TO_GSAS,
            irf.w_ins * GAUSS_FP_TO_GSAS,
            0.0,
            0.0,
            0.0,
        )

    tth_min = max(float(irf.th_min if irf.th_min is not None else 10.0), 5.0)
    tth_max = min(float(irf.th_max if irf.th_max is not None else 120.0), 135.0)
    if tth_max <= tth_min:
        tth_min, tth_max = 10.0, 120.0

    two_theta = np.linspace(tth_min, tth_max, 200)
    theta_rad = np.radians(0.5 * two_theta)
    tan_th = np.tan(theta_rad)
    sec_th = 1.0 / np.cos(theta_rad)

    h_sq = np.maximum(
        irf.u_ins * (tan_th**2) + irf.v_ins * tan_th + irf.w_ins,
        1.0e-8,
    )
    h_tot = np.sqrt(h_sq)
    eta_vals = np.clip(eta0 + x_eta * two_theta, 0.0, 1.0)

    hg_arr = np.empty_like(h_tot)
    hl_arr = np.empty_like(h_tot)
    for idx, (h_i, eta_i) in enumerate(zip(h_tot, eta_vals)):
        # Обращаем монотонный полином TCH eta(r) = 1.36603*r - 0.47719*r^2 + 0.11116*r^3
        lo_r, hi_r = 0.0, 1.0
        for _ in range(50):
            mid = 0.5 * (lo_r + hi_r)
            eta_mid = 1.36603 * mid - 0.47719 * (mid**2) + 0.11116 * (mid**3)
            if eta_mid < eta_i:
                lo_r = mid
            else:
                hi_r = mid
        r_i = 0.5 * (lo_r + hi_r)

        # Обращаем уравнение TCH 5-й степени для нормированного s = H_G / H
        lo_s, hi_s = 0.0, 1.0
        for _ in range(50):
            mid = 0.5 * (lo_s + hi_s)
            val_s = (
                mid**5
                + 2.69269 * (mid**4) * r_i
                + 2.42843 * (mid**3) * (r_i**2)
                + 4.47163 * (mid**2) * (r_i**3)
                + 0.07842 * mid * (r_i**4)
                + (r_i**5)
            )
            if val_s < 1.0:
                lo_s = mid
            else:
                hi_s = mid
        s_i = 0.5 * (lo_s + hi_s)

        hg_arr[idx] = s_i * h_i
        hl_arr[idx] = r_i * h_i

    a_gauss = np.column_stack([tan_th**2, tan_th, np.ones_like(tan_th)])
    uvw_fp, _, _, _ = np.linalg.lstsq(a_gauss, hg_arr**2, rcond=None)
    u_gsas = float(uvw_fp[0]) * GAUSS_FP_TO_GSAS
    v_gsas = float(uvw_fp[1]) * GAUSS_FP_TO_GSAS
    w_gsas = float(uvw_fp[2]) * GAUSS_FP_TO_GSAS

    a_lor = np.column_stack([sec_th, tan_th, np.ones_like(tan_th)])
    xyz_fp, _, _, _ = np.linalg.lstsq(a_lor, hl_arr, rcond=None)
    x_gsas = float(xyz_fp[0]) * LORENTZ_FP_TO_GSAS
    y_gsas = float(xyz_fp[1]) * LORENTZ_FP_TO_GSAS
    z_gsas = float(xyz_fp[2]) * LORENTZ_FP_TO_GSAS
    return u_gsas, v_gsas, w_gsas, x_gsas, y_gsas, z_gsas


def _evaluate_nprof5_tch_residuals(
    irf: FullProfIRF,
    u_gsas: float,
    v_gsas: float,
    w_gsas: float,
    x_gsas: float,
    y_gsas: float,
    z_gsas: float,
) -> tuple[float, float]:
    """Оценивает максимальные невязки аппроксимации NPROF=5 -> TCH: (max|ΔH| в град, max|Δη|)."""
    if abs(irf.shape_params[0]) > 1e-12 or abs(irf.shape_params[1]) > 1e-12:
        eta0, x_eta = irf.shape_params[0], irf.shape_params[1]
    else:
        eta0, x_eta = irf.x_ins, irf.y_ins
    if abs(eta0) < 1e-12 and abs(x_eta) < 1e-12:
        return 0.0, 0.0

    tth_min = max(float(irf.th_min if irf.th_min is not None else 10.0), 5.0)
    tth_max = min(float(irf.th_max if irf.th_max is not None else 120.0), 135.0)
    if tth_max <= tth_min:
        tth_min, tth_max = 10.0, 120.0
    two_theta = np.linspace(tth_min, tth_max, 200)
    theta_rad = np.radians(0.5 * two_theta)
    tan_th = np.tan(theta_rad)
    sec_th = 1.0 / np.cos(theta_rad)

    h_orig = np.sqrt(np.maximum(irf.u_ins * (tan_th**2) + irf.v_ins * tan_th + irf.w_ins, 1.0e-8))
    eta_orig = np.clip(eta0 + x_eta * two_theta, 0.0, 1.0)

    u_fp = u_gsas / GAUSS_FP_TO_GSAS
    v_fp = v_gsas / GAUSS_FP_TO_GSAS
    w_fp = w_gsas / GAUSS_FP_TO_GSAS
    hg_fit = np.sqrt(np.maximum(u_fp * (tan_th**2) + v_fp * tan_th + w_fp, 0.0))
    hl_fit = np.maximum(
        (x_gsas / LORENTZ_FP_TO_GSAS) * sec_th
        + (y_gsas / LORENTZ_FP_TO_GSAS) * tan_th
        + (z_gsas / LORENTZ_FP_TO_GSAS),
        0.0,
    )
    h_fit = (
        hg_fit**5
        + 2.69269 * (hg_fit**4) * hl_fit
        + 2.42843 * (hg_fit**3) * (hl_fit**2)
        + 4.47163 * (hg_fit**2) * (hl_fit**3)
        + 0.07842 * hg_fit * (hl_fit**4)
        + (hl_fit**5)
    ) ** 0.2
    with np.errstate(divide="ignore", invalid="ignore"):
        r_fit = np.where(h_fit > 1e-12, hl_fit / h_fit, 0.0)
    eta_fit = np.clip(1.36603 * r_fit - 0.47719 * (r_fit**2) + 0.11116 * (r_fit**3), 0.0, 1.0)
    return float(np.max(np.abs(h_fit - h_orig))), float(np.max(np.abs(eta_fit - eta_orig)))


def convert_irf_to_instprm(
    irf_path: Path,
    workspace_dir: Path = DEFAULT_WORKSPACE_DIR,
    radiation_override: Optional[RadiationMetadata] = None,
    output_name: Optional[str] = None,
    data_two_theta_range: Optional[tuple[float, float]] = None,
) -> IRFConversionResult:
    """Конвертирует FullProf .irf (IRESO=1, NPROF=7 или NPROF=5) в GSAS-II .instprm (CW X-ray).

    Если передан `radiation_override` из экспериментального .txt (ДРОН-8Т)
    и в нем указаны Lambda1 / Lambda2 / R, они имеют приоритет над значениями из .irf.
    """
    irf = parse_fullprof_irf(irf_path)
    conv_warnings: list[str] = []

    # Приоритет длин волн: экспериментальный .txt / radiation_override > приборный .irf
    if radiation_override is not None and radiation_override.lambda1 is not None:
        lam1 = float(radiation_override.lambda1)
        is_mono = bool(
            radiation_override.monochromatic
            or radiation_override.lambda2 is None
            or float(radiation_override.lambda2) <= 0.0
            or abs(float(radiation_override.lambda2) - lam1) < 1e-6
        )
        if is_mono:
            lam2 = None
            ratio = None
        else:
            lam2 = float(radiation_override.lambda2)
            ratio = (
                float(radiation_override.ratio)
                if radiation_override.ratio is not None
                else (irf.ratio if irf.ratio is not None else 0.5)
            )
        wavelength_source = "experiment"
    else:
        lam1 = float(irf.lambda1)
        is_mono = bool(
            irf.lambda2 is None
            or float(irf.lambda2) <= 0.0
            or abs(float(irf.lambda2) - lam1) < 1e-6
        )
        if is_mono:
            lam2 = None
            ratio = None
        else:
            lam2 = float(irf.lambda2)
            ratio = float(irf.ratio) if irf.ratio is not None else 0.5
        wavelength_source = "irf"

    if irf.nprof == 7:
        # 1. Гауссовы параметры: град^2 (FWHM^2) -> сантиград^2 (sigma^2)
        u_gsas = irf.u_ins * GAUSS_FP_TO_GSAS
        v_gsas = irf.v_ins * GAUSS_FP_TO_GSAS
        w_gsas = irf.w_ins * GAUSS_FP_TO_GSAS

        # 2. Лоренцевы параметры: X и Y поменяны местами! Перевод из град в сантиград (* 100)
        # FullProf: Gamma_L = X_FP * tan(theta) + Y_FP / cos(theta)
        # GSAS-II:  gamma   = X_GSAS / cos(theta) + Y_GSAS * tan(theta) + Z_GSAS
        x_gsas = irf.y_ins * LORENTZ_FP_TO_GSAS
        y_gsas = irf.x_ins * LORENTZ_FP_TO_GSAS
        z_gsas = irf.z_ins * LORENTZ_FP_TO_GSAS
        note_uvw = ("U_FP * 10000 / (8 ln 2)", "V_FP * 10000 / (8 ln 2)", "W_FP * 10000 / (8 ln 2)")
        note_xyz = ("100 * Y_FP (swap X<->Y!)", "100 * X_FP (swap X<->Y!)", "100 * Z_FP")
    else:
        u_gsas, v_gsas, w_gsas, x_gsas, y_gsas, z_gsas = _convert_nprof5_to_gsas_tch(irf)
        max_dh, max_deta = _evaluate_nprof5_tch_residuals(
            irf, u_gsas, v_gsas, w_gsas, x_gsas, y_gsas, z_gsas
        )
        conv_warnings.append(
            f"Проекция NPROF=5 -> TCH: невязка аппроксимации max|ΔH| = {max_dh:.5f}°, max|Δη| = {max_deta:.4f}."
        )
        note_uvw = ("NPROF=5 TCH projection", "NPROF=5 TCH projection", "NPROF=5 TCH projection")
        note_xyz = ("NPROF=5 TCH projection", "NPROF=5 TCH projection", "NPROF=5 TCH projection")

    # Проверки согласованности длины волны и калибровочного диапазона THRG
    if radiation_override is not None and radiation_override.lambda1 is not None:
        if abs(float(radiation_override.lambda1) - float(irf.lambda1)) > 0.05:
            conv_warnings.append(
                f"Несовпадение длины волны: образец λ₁={float(radiation_override.lambda1):.5f} Å, "
                f"а приборный файл {irf.source_path.name} откалиброван для λ₁={irf.lambda1:.5f} Å."
            )
    if data_two_theta_range is not None:
        d_lo, d_hi = float(data_two_theta_range[0]), float(data_two_theta_range[1])
        if (irf.th_min is not None and d_lo < irf.th_min - 1e-3) or (
            irf.th_max is not None and d_hi > irf.th_max + 1e-3
        ):
            conv_warnings.append(
                f"Диапазон дифрактограммы [{d_lo:.2f}°, {d_hi:.2f}°] выходит за пределы калибровки THRG "
                f"[{irf.th_min if irf.th_min is not None else '?'}°, {irf.th_max if irf.th_max is not None else '?'}°] "
                f"в файле {irf.source_path.name}."
            )
    if abs(irf.cthm) <= 1e-12:
        conv_warnings.append(
            "В файле .irf указано CTHM=0 (нейтронная/неполяризованная съёмка без cos²-фактора -> Polariz.=1.0)."
        )

    # 3. Асимметрия: SH/L = S_L + D_L (при 0.0 -> безопасный малый минимум 0.002)
    raw_shl = irf.s_l + irf.d_l
    sh_l = raw_shl if raw_shl > 0.0 else DEFAULT_MIN_SHL

    # 4. Поляризация: CTHM = 1 -> Polariz. = 0.5
    polariz = convert_cthm_to_gsas_polariz(irf.cthm)

    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)
    if output_name is None:
        stem = _sanitize_filename_stem(irf.source_path.stem)
        output_path = workspace / f"{stem}.instprm"
    else:
        out_name = output_name if output_name.lower().endswith(".instprm") else f"{output_name}.instprm"
        output_path = workspace / out_name

    instprm = GSASInstPrm(
        inst_type="PXC",
        bank=1,
        lam1=lam1,
        lam2=lam2,
        ratio=ratio,
        monochromatic=(lam2 is None),
        zero=0.0,
        polariz=polariz,
        azimuth=0.0,
        U=u_gsas,
        V=v_gsas,
        W=w_gsas,
        X=x_gsas,
        Y=y_gsas,
        Z=z_gsas,
        sh_l=sh_l,
        wavelength_source=wavelength_source,
        output_path=output_path,
    )

    output_path.write_text(instprm.to_instprm_text(), encoding="ascii")

    shl_note = (
        f"S_L + D_L = {raw_shl:.6f} -> min {DEFAULT_MIN_SHL}"
        if raw_shl <= 0.0
        else "S_L + D_L"
    )
    lam_note = (
        "приоритет из эксперимента / настроек излучения"
        if wavelength_source == "experiment"
        else "из .irf"
    )

    comparison_rows = [
        {
            "irf_param": "WAVE Lambda1 (A)",
            "irf_value": f"{irf.lambda1:.6f}",
            "gsas_param": "Lam1 (A)",
            "gsas_value": f"{instprm.lam1:.6f}",
            "note": lam_note,
        },
        {
            "irf_param": "WAVE Lambda2 (A)",
            "irf_value": f"{irf.lambda2:.6f}" if irf.lambda2 is not None else "-",
            "gsas_param": "Lam2 (A)",
            "gsas_value": f"{instprm.lam2:.6f}" if instprm.lam2 is not None else "-",
            "note": lam_note,
        },
        {
            "irf_param": "WAVE Ratio (I2/I1)",
            "irf_value": f"{irf.ratio:.6f}" if irf.ratio is not None else "-",
            "gsas_param": "I(L2)/I(L1)",
            "gsas_value": f"{instprm.ratio:.6f}" if instprm.ratio is not None else "-",
            "note": lam_note,
        },
        {
            "irf_param": "Uins (deg^2 FWHM^2)",
            "irf_value": f"{irf.u_ins:.6f}",
            "gsas_param": "U (cdeg^2 sigma^2)",
            "gsas_value": f"{instprm.U:.6f}",
            "note": note_uvw[0],
        },
        {
            "irf_param": "Vins (deg^2 FWHM^2)",
            "irf_value": f"{irf.v_ins:.6f}",
            "gsas_param": "V (cdeg^2 sigma^2)",
            "gsas_value": f"{instprm.V:.6f}",
            "note": note_uvw[1],
        },
        {
            "irf_param": "Wins (deg^2 FWHM^2)",
            "irf_value": f"{irf.w_ins:.6f}",
            "gsas_param": "W (cdeg^2 sigma^2)",
            "gsas_value": f"{instprm.W:.6f}",
            "note": note_uvw[2],
        },
        {
            "irf_param": "Yins (deg, 1/cos th)" if irf.nprof == 7 else "Eta0 (NPROF=5)",
            "irf_value": f"{irf.y_ins:.6f}" if irf.nprof == 7 else f"{(irf.shape_params[0] if (abs(irf.shape_params[0]) > 1e-12 or abs(irf.shape_params[1]) > 1e-12) else irf.x_ins):.6f}",
            "gsas_param": "X (cdeg, 1/cos th)",
            "gsas_value": f"{instprm.X:.6f}",
            "note": note_xyz[0],
        },
        {
            "irf_param": "Xins (deg, tan th)" if irf.nprof == 7 else "X_eta (NPROF=5)",
            "irf_value": f"{irf.x_ins:.6f}" if irf.nprof == 7 else f"{(irf.shape_params[1] if (abs(irf.shape_params[0]) > 1e-12 or abs(irf.shape_params[1]) > 1e-12) else irf.y_ins):.6f}",
            "gsas_param": "Y (cdeg, tan th)",
            "gsas_value": f"{instprm.Y:.6f}",
            "note": note_xyz[1],
        },
        {
            "irf_param": "Zins (deg)",
            "irf_value": f"{irf.z_ins:.6f}",
            "gsas_param": "Z (cdeg)",
            "gsas_value": f"{instprm.Z:.6f}",
            "note": note_xyz[2],
        },
        {
            "irf_param": "ASYM S_L + D_L",
            "irf_value": f"{irf.s_l:.5f} + {irf.d_l:.5f}",
            "gsas_param": "SH/L",
            "gsas_value": f"{instprm.sh_l:.6f}",
            "note": shl_note,
        },
        {
            "irf_param": "CTHM (cos^2 2th_M)",
            "irf_value": f"{irf.cthm:.6f}",
            "gsas_param": "Polariz.",
            "gsas_value": f"{instprm.polariz:.6f}",
            "note": "1 / (1 + CTHM); CTHM=1 -> 0.5",
        },
    ]

    return IRFConversionResult(
        irf=irf,
        instprm=instprm,
        output_path=output_path,
        comparison_rows=comparison_rows,
        warnings=conv_warnings,
    )


def create_default_instprm(
    workspace_dir: Path = DEFAULT_WORKSPACE_DIR,
    instruments_dir: Path = DEFAULT_INSTRUMENTS_DIR,
    radiation_override: Optional[RadiationMetadata] = None,
    output_name: str = "default_instrument.instprm",
    use_instruments_dir: bool = True,
) -> GSASInstPrm:
    """Создает пресет .instprm по умолчанию из .irf в data/instruments/ или базовый профиль."""
    inst_dir = Path(instruments_dir)
    if use_instruments_dir and inst_dir.exists():
        irf_files = sorted(inst_dir.glob("*.irf"))
        if irf_files:
            result = convert_irf_to_instprm(
                irf_path=irf_files[0],
                workspace_dir=workspace_dir,
                radiation_override=radiation_override,
                output_name=output_name,
            )
            return result.instprm

    if radiation_override and radiation_override.lambda1 is not None:
        lam1 = float(radiation_override.lambda1)
        is_mono = bool(
            radiation_override.monochromatic
            or radiation_override.lambda2 is None
            or float(radiation_override.lambda2) <= 0.0
            or abs(float(radiation_override.lambda2) - lam1) < 1e-6
        )
        if is_mono:
            lam2 = None
            ratio = None
        else:
            lam2 = float(radiation_override.lambda2)
            ratio = (
                float(radiation_override.ratio)
                if radiation_override.ratio is not None
                else DEFAULT_CU_KA_RATIO
            )
        source = "experiment"
    else:
        lam1 = DEFAULT_CU_KA_LAM1
        lam2 = DEFAULT_CU_KA_LAM2
        ratio = DEFAULT_CU_KA_RATIO
        source = "default"

    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)
    output_path = workspace / output_name

    instprm = GSASInstPrm(
        lam1=lam1,
        lam2=lam2,
        ratio=ratio,
        monochromatic=(lam2 is None),
        polariz=0.5,
        U=2.0,
        V=-2.0,
        W=5.0,
        X=0.0,
        Y=0.0,
        Z=0.0,
        sh_l=DEFAULT_MIN_SHL,
        wavelength_source=source,
        output_path=output_path,
    )
    output_path.write_text(instprm.to_instprm_text(), encoding="ascii")
    return instprm


def format_conversion_table(result: IRFConversionResult) -> str:
    """Форматирует наглядную консольную таблицу 'было в .irf -> стало в .instprm'."""
    headers = ("Параметр .irf", "Было (.irf)", "Параметр .instprm", "Стало (.instprm)", "Правило пересчета")
    cols = ("irf_param", "irf_value", "gsas_param", "gsas_value", "note")

    widths = [
        max(len(h), *(len(row[c]) for row in result.comparison_rows))
        for h, c in zip(headers, cols)
    ]

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |"

    lines = [sep, header_line, sep]
    for row in result.comparison_rows:
        lines.append("| " + " | ".join(row[c].ljust(w) for c, w in zip(cols, widths)) + " |")
    lines.append(sep)
    return "\n".join(lines)
