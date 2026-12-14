"""Парсер экспериментальных данных ДРОН-8Т / .xy / .xye и конвертер FullProf .irf -> GSAS-II .instprm.

Все пути разрешаются относительно корня проекта через pathlib.
Исходные файлы в data/ используются строго в режиме Read-Only;
все сконвертированные файлы сохраняются в workspace/.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# Базовые относительные пути проекта (никаких захардкоженных абсолютных путей)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR: Path = PROJECT_ROOT / "data"
DEFAULT_SAMPLES_DIR: Path = DEFAULT_DATA_DIR / "samples"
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


@dataclass
class RadiationMetadata:
    """Метаданные рентгеновского излучения, извлеченные из экспериментального файла."""

    lambda1: Optional[float] = None
    lambda2: Optional[float] = None
    lambdam: Optional[float] = None
    ratio: Optional[float] = None

    @property
    def has_wavelengths(self) -> bool:
        return self.lambda1 is not None


@dataclass
class DiffractionData:
    """Считанная порошковая дифрактограмма и метаданные."""

    source_path: Path
    source_format: str  # "dron8t_txt", "xy", "xye"
    encoding: str
    two_theta: np.ndarray
    intensity: np.ndarray
    esd: Optional[np.ndarray] = None
    sample_name: Optional[str] = None
    timestamp: Optional[str] = None
    radiation: RadiationMetadata = field(default_factory=RadiationMetadata)
    converted_path: Optional[Path] = None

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
        if self.lam2 is not None and self.lam2 > 0:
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


def _format_instprm_float(value: float) -> str:
    """Форматирует float для .instprm с высокой точностью без лишних нулей."""
    if abs(value) < 1e-15:
        return "0.0"
    text = f"{value:.10f}".rstrip("0")
    if text.endswith("."):
        text += "0"
    return text


def _parse_float(token: str) -> float:
    """Парсит вещественное число с точкой или запятой в качестве разделителя."""
    cleaned = token.strip().replace(",", ".")
    return float(cleaned)


def _sanitize_filename_stem(name: str) -> str:
    """Делает имя файла безопасным для Windows и ASCII-совместимым для GSAS-II."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return safe or "spectrum"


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
            return None

    # Если токенов 1, возможно это CSV вида '5.0000,409.35' или '5.0000,409.35,20.23'
    if len(tokens) == 1 and "," in stripped:
        csv_tokens = [tok.strip() for tok in stripped.split(",") if tok.strip()]
        if len(csv_tokens) in (2, 3):
            try:
                return [float(tok) for tok in csv_tokens]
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
    radiation = RadiationMetadata()

    data_start_idx: Optional[int] = None

    re_timestamp = re.compile(r"^\d{4}[.,-]\d{2}[.,-]\d{2}\s+\d{2}:\d{2}:\d{2}")
    re_sample = re.compile(r"^(?:Образец|Sample)\s*:\s*(.+)$", re.IGNORECASE)
    re_lam1 = re.compile(r"^Lambda1\s*=\s*([+-]?\d+(?:[.,]\d+)?)", re.IGNORECASE)
    re_lam2 = re.compile(r"^Lambda2\s*=\s*([+-]?\d+(?:[.,]\d+)?)", re.IGNORECASE)
    re_lamm = re.compile(r"^Lambdam\s*=\s*([+-]?\d+(?:[.,]\d+)?)", re.IGNORECASE)
    re_ratio = re.compile(r"^R\s*=\s*([+-]?\d+(?:[.,]\d+)?)", re.IGNORECASE)

    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            continue

        if stripped.lower() == "result vector":
            data_start_idx = idx + 1
            break

        if idx == 0 and re_timestamp.match(stripped):
            timestamp = stripped
            continue

        if m := re_sample.match(stripped):
            sample_name = m.group(1).strip()
            continue
        if m := re_lam1.match(stripped):
            radiation.lambda1 = _parse_float(m.group(1))
            continue
        if m := re_lam2.match(stripped):
            radiation.lambda2 = _parse_float(m.group(1))
            continue
        if m := re_lamm.match(stripped):
            radiation.lambdam = _parse_float(m.group(1))
            continue
        if m := re_ratio.match(stripped):
            radiation.ratio = _parse_float(m.group(1))
            continue

        # Если маркер "Result vector" отсутствует, определяем начало числовых данных напрямую
        if _split_numeric_row(stripped) is not None:
            data_start_idx = idx
            break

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

    two_theta = np.asarray(two_theta_list, dtype=np.float64)
    intensity = np.asarray(intensity_list, dtype=np.float64)
    esd = np.asarray(esd_list, dtype=np.float64) if len(esd_list) == len(two_theta_list) else None

    if not np.all(np.isfinite(two_theta)) or not np.all(np.isfinite(intensity)):
        raise ValueError(f"Обнаружены нечисловые значения (NaN/Inf) в файле: {path}")
    if np.any(np.diff(two_theta) <= 0):
        raise ValueError(f"Значения 2Theta не строго возрастают в файле: {path}")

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
        if stripped[0] in ("#", "!", "'"):
            continue
        if stripped.upper().startswith(("TITLE", "XYDATA")):
            continue

        row = _split_numeric_row(stripped)
        if row is None:
            if not two_theta_list:
                # Возможная строка заголовка столбцов перед началом данных (например '2theta I')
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

    two_theta = np.asarray(two_theta_list, dtype=np.float64)
    intensity = np.asarray(intensity_list, dtype=np.float64)
    has_esd = len(esd_list) == len(two_theta_list)
    esd = np.asarray(esd_list, dtype=np.float64) if has_esd else None

    if not np.all(np.isfinite(two_theta)) or not np.all(np.isfinite(intensity)):
        raise ValueError(f"Обнаружены нечисловые значения (NaN/Inf) в файле: {path}")
    if np.any(np.diff(two_theta) <= 0):
        raise ValueError(f"Значения 2Theta не строго возрастают в файле: {path}")

    return DiffractionData(
        source_path=path,
        source_format="xye" if has_esd else "xy",
        encoding=encoding,
        two_theta=two_theta,
        intensity=intensity,
        esd=esd,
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
        "# Converted by RietveldPilot for GSAS-II",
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
        body_lines.append(f"{tth:.6f} {inten:.6f} {sig:.6f}")

    content = "\n".join(header_lines + body_lines) + "\n"
    output_path.write_text(content, encoding="ascii")
    data.converted_path = output_path
    return output_path


def load_and_convert_diffraction_data(
    file_path: Path,
    workspace_dir: Path = DEFAULT_WORKSPACE_DIR,
    output_name: Optional[str] = None,
) -> DiffractionData:
    """Универсальная точка входа: читает .txt (ДРОН-8Т), .xy или .xye и сохраняет .xye в workspace/."""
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
    elif suffix in (".xy", ".xye"):
        data = parse_xy_xye(path)
    else:
        raise ValueError(
            f"Неподдерживаемый формат файла {path.suffix!r}. Ожидаются .txt (ДРОН-8Т), .xy или .xye."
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
                profile_coeffs = nums

    if tof_keywords_found or ireso in (5, 6) or nprof in (9, 10, 13, 14):
        raise ValueError(
            f"Времяпролетные (TOF) / импульсно-нейтронные профили не поддерживаются "
            f"(IRESO={ireso}, NPROF={nprof}, маркеры={tof_keywords_found}) в {path.name}. "
            "RietveldPilot работает только с монохроматическим CW рентгеновским излучением "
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
    Для неполяризованного пучка CTHM = 1 -> Polariz. = 0.5 (не 1.0!).
    """
    if cthm <= 0.0:
        return 0.5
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


def convert_irf_to_instprm(
    irf_path: Path,
    workspace_dir: Path = DEFAULT_WORKSPACE_DIR,
    radiation_override: Optional[RadiationMetadata] = None,
    output_name: Optional[str] = None,
) -> IRFConversionResult:
    """Конвертирует FullProf .irf (IRESO=1, NPROF=7 или NPROF=5) в GSAS-II .instprm (CW X-ray).

    Если передан `radiation_override` из экспериментального .txt (ДРОН-8Т)
    и в нем указаны Lambda1 / Lambda2 / R, они имеют приоритет над значениями из .irf.
    """
    irf = parse_fullprof_irf(irf_path)

    # Приоритет длин волн: экспериментальный .txt > приборный .irf
    if radiation_override is not None and radiation_override.lambda1 is not None:
        lam1 = radiation_override.lambda1
        lam2 = (
            radiation_override.lambda2
            if radiation_override.lambda2 is not None
            else irf.lambda2
        )
        ratio = (
            radiation_override.ratio
            if radiation_override.ratio is not None
            else (irf.ratio if irf.ratio is not None else 0.5)
        )
        wavelength_source = "experiment"
    else:
        lam1 = irf.lambda1
        lam2 = irf.lambda2
        ratio = irf.ratio if (lam2 is not None and irf.ratio is not None) else (0.5 if lam2 else None)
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
        note_uvw = ("NPROF=5 TCH projection", "NPROF=5 TCH projection", "NPROF=5 TCH projection")
        note_xyz = ("NPROF=5 TCH projection", "NPROF=5 TCH projection", "NPROF=5 TCH projection")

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
        "приоритет из экспериментального .txt"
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
    )


def create_default_instprm(
    workspace_dir: Path = DEFAULT_WORKSPACE_DIR,
    instruments_dir: Path = DEFAULT_INSTRUMENTS_DIR,
    radiation_override: Optional[RadiationMetadata] = None,
    output_name: str = "default_instrument.instprm",
) -> GSASInstPrm:
    """Создает пресет .instprm по умолчанию из .irf в data/instruments/ или базовый Cu K-alpha."""
    inst_dir = Path(instruments_dir)
    if inst_dir.exists():
        irf_files = sorted(inst_dir.glob("*.irf"))
        if irf_files:
            result = convert_irf_to_instprm(
                irf_path=irf_files[0],
                workspace_dir=workspace_dir,
                radiation_override=radiation_override,
                output_name=output_name,
            )
            return result.instprm

    lam1 = (
        radiation_override.lambda1
        if (radiation_override and radiation_override.lambda1 is not None)
        else DEFAULT_CU_KA_LAM1
    )
    lam2 = (
        radiation_override.lambda2
        if (radiation_override and radiation_override.lambda2 is not None)
        else DEFAULT_CU_KA_LAM2
    )
    ratio = (
        radiation_override.ratio
        if (radiation_override and radiation_override.ratio is not None)
        else DEFAULT_CU_KA_RATIO
    )
    source = "experiment" if (radiation_override and radiation_override.lambda1) else "default"

    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)
    output_path = workspace / output_name

    instprm = GSASInstPrm(
        lam1=lam1,
        lam2=lam2,
        ratio=ratio,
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
