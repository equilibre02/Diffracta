"""Расчетный движок Diffracta поверх официального API GSAS-II (GSASIIscriptable).

Принципы:
- Никакой самописной математики Ритвельда и никаких заглушек.
- Все расчеты ведутся в реальном файле проекта .gpx внутри ./workspace/<session_name>/.
- Строгая защита от вырождения матрицы (Scale vs HAP Phase Fraction при 1 и >= 2 фазах).
- Полные бэкапы .gpx перед каждым шагом (Undo / Rollback) и извлечение ESD/корреляций
  напрямую из ковариационной матрицы GSAS-II.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np

from core.dron_parser import (
    DEFAULT_INSTRUMENTS_DIR,
    DEFAULT_WORKSPACE_DIR,
    DiffractionData,
    IRFConversionResult,
    RadiationMetadata,
    _format_instprm_float,
    convert_irf_to_instprm,
    create_default_instprm,
    load_and_convert_diffraction_data,
    read_text_auto_encoding,
)
from core.version import APP_NAME

# Поддерживаемые геометрии дифрактометра для UI и движка
GEOMETRY_OPTIONS: dict[str, str] = {
    "parallel_beam": "Параллельный пучок (зеркало Гёбеля)",
    "bragg_brentano": "Брэгг–Брентано (фокусирующий)",
    "debye_scherrer": "Дебай–Шеррер (капилляр)",
}

# Константа перевода U_iso -> B_iso (B_iso = 8 * pi^2 * U_iso)
EIGHT_PI_SQ: float = 8.0 * math.pi * math.pi


def are_cell_angles_symmetry_fixed(
    laue: str,
    alpha: float,
    beta: float,
    gamma: float,
    space_group: str = "",
) -> bool:
    """Определяет, зафиксированы ли углы ячейки α, β, γ симметрией (для fallback без ковариации).

    Для кубической, тетрагональной и орторомбической систем углы всегда фиксированы (90°).
    Для тригональной/гексагональной систем углы считаются фиксированными только в гексагональной
    установке (α=β=90°, γ=120°); в ромбоэдрической установке (3R/3mR, 'R ... r' или α=β=γ≠90°)
    углы уточняются.
    """
    laue_norm = str(laue or "").strip().lower().replace("-", "")
    sg_norm = str(space_group or "").strip().lower()

    if laue_norm in (
        "m3",
        "m3m",
        "4/m",
        "4/mmm",
        "mmm",
        "cubic",
        "tetragonal",
        "orthorhombic",
    ):
        return True

    if laue_norm in ("3r", "3mr", "rhombohedral") or sg_norm.endswith(" r"):
        return False

    if laue_norm in ("6/m", "6/mmm", "hexagonal", "3", "3m", "3m1", "31m", "trigonal"):
        if not (math.isfinite(alpha) and math.isfinite(beta) and math.isfinite(gamma)):
            return False
        return (
            abs(alpha - 90.0) < 1e-3
            and abs(beta - 90.0) < 1e-3
            and abs(gamma - 120.0) < 1e-3
        )

    return False

_GSAS_MODULES_CACHE: Optional[tuple[Any, Any]] = None
_GSAS_LOCK: threading.RLock = threading.RLock()


class EngineError(RuntimeError):
    """Базовое исключение расчетного движка GSAS-II."""


class RefinementError(EngineError):
    """Ошибка выполнения уточнения GSAS-II (расходимость, SVD-сбой, ошибка ограничений)."""

    def __init__(self, message: str, gsas_log: str = "") -> None:
        super().__init__(message)
        self.gsas_log = gsas_log


def load_gsasii_scriptable() -> tuple[Any, Any]:
    """Портативно подключает GSASIIscriptable и GSASIIstrMain из текущей conda-среды.

    На Windows автоматически добавляет <sys.prefix>/Library/bin в PATH (для BLAS/LAPACK
    в numpy.linalg) и регистрирует директории нативных DLL GSAS-II через os.add_dll_directory,
    чтобы pyspg и pypowder загружались даже без предварительного `conda activate`.

    Returns:
        Кортеж (GSASIIscriptable, GSASIIstrMain).
    """
    global _GSAS_MODULES_CACHE
    if _GSAS_MODULES_CACHE is not None:
        return _GSAS_MODULES_CACHE

    prefix = Path(sys.prefix)
    gsas_root = prefix / "GSAS-II"
    lib_bin = prefix / "Library" / "bin"

    if os.name == "nt":
        if lib_bin.exists():
            current_path = os.environ.get("PATH", "")
            path_parts = current_path.split(os.pathsep) if current_path else []
            if str(lib_bin) not in path_parts:
                os.environ["PATH"] = str(lib_bin) + os.pathsep + current_path

        if hasattr(os, "add_dll_directory"):
            candidate_dirs = [
                lib_bin,
                prefix / "Library" / "ucrt64" / "bin",
                prefix / "Library" / "mingw-w64" / "bin",
            ]
            bin_root = gsas_root / "GSASII-bin"
            if bin_root.exists():
                candidate_dirs.extend(p for p in bin_root.iterdir() if p.is_dir())
            for dll_dir in candidate_dirs:
                if dll_dir.exists():
                    os.add_dll_directory(str(dll_dir))

    if gsas_root.exists() and str(gsas_root) not in sys.path:
        sys.path.insert(0, str(gsas_root))

    try:
        from GSASII import GSASIIscriptable as G2sc
        from GSASII import GSASIIstrMain as G2strMain
        import pypowder  # noqa: F401
        import pyspg  # noqa: F401
    except Exception as exc:
        raise EngineError(
            f"Не удалось загрузить GSASIIscriptable и нативные бинарники GSAS-II (pyspg/pypowder): {exc}"
        ) from exc

    _GSAS_MODULES_CACHE = (G2sc, G2strMain)
    return _GSAS_MODULES_CACHE


@dataclass
class ParamValue:
    """Значение параметра с погрешностью (ESD) из ковариационной матрицы."""

    value: float
    esd: Optional[float] = None
    refined: bool = False
    var_name: Optional[str] = None


@dataclass
class CellParameters:
    """Параметры элементарной ячейки фазы с погрешностями."""

    a: ParamValue
    b: ParamValue
    c: ParamValue
    alpha: ParamValue
    beta: ParamValue
    gamma: ParamValue
    volume: ParamValue
    space_group: str = ""
    crystal_system: str = ""
    is_refined: bool = False


@dataclass
class AtomInfo:
    """Строка таблицы атомов фазы для UI и управления флагами уточнения."""

    label: str
    element: str
    x: float
    y: float
    z: float
    frac: float
    adp_type: str  # "I" (isotropic) или "A" (anisotropic)
    u_iso: float  # Uiso для "I" или эквивалентный Ueq для "A"
    b_iso: float  # 8 * pi^2 * u_iso
    u_aniso: Optional[list[float]] = None
    mult: int = 1
    refine_flags: str = ""
    x_esd: Optional[float] = None
    y_esd: Optional[float] = None
    z_esd: Optional[float] = None
    frac_esd: Optional[float] = None
    u_iso_esd: Optional[float] = None


@dataclass
class BackgroundPeakInfo:
    """Параметры фонового пика (BackPeak) для описания аморфного гало."""

    index: int
    pos: float
    intensity: float
    sigma: float
    gamma: float
    refine_pos: bool
    refine_int: bool
    refine_sig: bool
    refine_gam: bool


@dataclass
class BraggReflection:
    """Брэгговский рефлекс фазы для штрихов hkl на графике и анализа текстуры."""

    h: int
    k: int
    l: int
    mult: int
    d_spacing: float
    two_theta: float
    f_obs_sq: Optional[float] = None
    f_calc_sq: Optional[float] = None


@dataclass
class PhaseResults:
    """Сводные результаты уточнения для одной кристаллической фазы."""

    name: str
    phase_id: int
    space_group: str
    active: bool
    lebail: bool
    cell: CellParameters
    weight_fraction_pct: Optional[float]
    weight_fraction_esd_pct: Optional[float]
    hap_scale: ParamValue
    size: ParamValue  # мкм (изотропный размер ОКР в GSAS-II)
    mustrain: ParamValue  # 10^-6 (изотропные микродеформации в GSAS-II)
    march_dollase: ParamValue
    march_dollase_hkl: tuple[int, int, int]
    atoms: list[AtomInfo] = field(default_factory=list)
    reflections: list[BraggReflection] = field(default_factory=list)
    rf: Optional[float] = None
    rf2: Optional[float] = None


@dataclass
class CorrelationPair:
    """Пара сильно коррелирующих уточняемых параметров из ковариационной матрицы."""

    var1: str
    var2: str
    correlation: float


@dataclass
class FitMetrics:
    """Метрики качества полнопрофильного уточнения."""

    rwp: Optional[float] = None
    rp: Optional[float] = None
    rexp: Optional[float] = None
    gof: Optional[float] = None
    chi2: Optional[float] = None  # приведенный chi^2 = GOF^2
    chisq_total: Optional[float] = None  # полная сумма w*(Yobs - Ycalc)^2
    n_obs: int = 0
    n_vars: int = 0
    converged: bool = False
    max_shift_esd: Optional[float] = None
    cumulative_shift_esd: Optional[float] = None


@dataclass
class CheckpointRecord:
    """Запись в истории шагов уточнения (Undo / Checkpoints)."""

    step_id: int
    description: str
    gpx_backup_path: Path
    timestamp: str
    rwp: Optional[float] = None
    gof: Optional[float] = None
    varied_params: list[str] = field(default_factory=list)


@dataclass
class RefinementResult:
    """Полный структурированный результат состояния/шага уточнения."""

    step_id: int
    description: str
    mode: str  # "rietveld" или "lebail"
    metrics: FitMetrics
    two_theta: np.ndarray
    y_obs: np.ndarray
    y_calc: np.ndarray
    y_bkg: np.ndarray
    y_diff: np.ndarray
    limits: tuple[float, float]
    zero: ParamValue
    sample_displacement: ParamValue
    sample_displacement_key: str  # "Shift" (Bragg-Brentano) или "DisplaceX" (Debye-Scherrer)
    sh_l: ParamValue
    histogram_scale: ParamValue
    phases: dict[str, PhaseResults] = field(default_factory=dict)
    high_correlations: list[CorrelationPair] = field(default_factory=list)
    all_refined_params: dict[str, ParamValue] = field(default_factory=dict)
    gsas_log: str = ""
    excluded_regions: list[tuple[float, float]] = field(default_factory=list)
    transparency: ParamValue = field(default_factory=lambda: ParamValue(0.0, None, False))
    instrument_profile_flags: dict[str, bool] = field(default_factory=dict)
    damping: float = 0.0
    qpa_error: Optional[str] = None
    y_weight: Optional[np.ndarray] = None
    is_fractional_counts: bool = False
    noise_variance_ratio: Optional[float] = None
    has_explicit_esd: bool = False


_CYRILLIC_TRANSLIT: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D", "Е": "E", "Ё": "Yo",
    "Ж": "Zh", "З": "Z", "И": "I", "Й": "Y", "К": "K", "Л": "L", "М": "M",
    "Н": "N", "О": "O", "П": "P", "Р": "R", "С": "S", "Т": "T", "У": "U",
    "Ф": "F", "Х": "Kh", "Ц": "Ts", "Ч": "Ch", "Ш": "Sh", "Щ": "Shch",
    "Ъ": "", "Ы": "Y", "Ь": "", "Э": "E", "Ю": "Yu", "Я": "Ya",
}


def _sanitize_session_name(name: str) -> str:
    raw = str(name).strip()
    if not raw:
        return "session"
    if re.fullmatch(r"[A-Za-z0-9_-]+", raw):
        return raw
    translit = "".join(_CYRILLIC_TRANSLIT.get(ch, ch) for ch in raw)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", translit).strip("_")
    slug = re.sub(r"_+", "_", slug)[:48].strip("_") or "session"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:6]
    return f"{slug}_{digest}"


def is_p1_large_atom_model(space_group: str, n_atoms: int, threshold: int = 50) -> bool:
    """Возвращает True для моделей в группе P 1 с > threshold атомных позиций."""
    sg_norm = re.sub(r"\s+", "", str(space_group or "")).upper()
    return sg_norm == "P1" and int(n_atoms) > int(threshold)


def _compute_ueq_gradient(cell: dict[str, float]) -> np.ndarray:
    """Возвращает точный градиент dUeq/d[U11, U22, U33, U12, U13, U23] в метрике ячейки."""
    alpha = math.radians(float(cell.get("angle_alpha", 90.0)))
    beta = math.radians(float(cell.get("angle_beta", 90.0)))
    gamma = math.radians(float(cell.get("angle_gamma", 90.0)))

    if (
        abs(math.cos(alpha)) < 1e-6
        and abs(math.cos(beta)) < 1e-6
        and abs(math.cos(gamma)) < 1e-6
    ):
        return np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0], dtype=np.float64)

    a = float(cell.get("length_a", 1.0))
    b = float(cell.get("length_b", 1.0))
    c = float(cell.get("length_c", 1.0))
    ca, cb, cg = math.cos(alpha), math.cos(beta), math.cos(gamma)
    g_mat = np.array(
        [
            [a * a, a * b * cg, a * c * cb],
            [a * b * cg, b * b, b * c * ca],
            [a * c * cb, b * c * ca, c * c],
        ],
        dtype=np.float64,
    )
    g_inv = np.linalg.inv(g_mat)
    a_star = np.sqrt(np.diag(g_inv))
    return np.array(
        [
            (a_star[0] * a_star[0] * g_mat[0, 0]) / 3.0,
            (a_star[1] * a_star[1] * g_mat[1, 1]) / 3.0,
            (a_star[2] * a_star[2] * g_mat[2, 2]) / 3.0,
            (2.0 * a_star[0] * a_star[1] * g_mat[0, 1]) / 3.0,
            (2.0 * a_star[0] * a_star[2] * g_mat[0, 2]) / 3.0,
            (2.0 * a_star[1] * a_star[2] * g_mat[1, 2]) / 3.0,
        ],
        dtype=np.float64,
    )


def compute_ueq_esd_from_covariance(
    cell: dict[str, float],
    u_var_names: list[str],
    vary_list: list[str],
    cov_matrix: Optional[np.ndarray],
    dep_var_names: Optional[set[str]] = None,
) -> Optional[float]:
    """Вычисляет строгое s.u.(Ueq) = sqrt(J * C * J^T) по полной ковариационной матрице Uij.

    Если ковариационная матрица отсутствует или часть ненулевых компонент Uij является
    зависимыми переменными без полной ковариации в cov_matrix, возвращает None (без подмены).
    """
    if cov_matrix is None or cov_matrix.ndim != 2 or not vary_list or len(u_var_names) < 6:
        return None
    n_cov = min(len(vary_list), cov_matrix.shape[0], cov_matrix.shape[1])
    if n_cov <= 0:
        return None

    try:
        grad = _compute_ueq_gradient(cell)
    except Exception:
        return None

    idx_map = {name: idx for idx, name in enumerate(vary_list[:n_cov])}
    dep_set = dep_var_names or set()
    active_grad: list[float] = []
    active_indices: list[int] = []

    for comp_idx in range(6):
        vname = u_var_names[comp_idx]
        g_val = float(grad[comp_idx])
        if abs(g_val) <= 1e-12:
            continue
        if vname in idx_map:
            active_grad.append(g_val)
            active_indices.append(idx_map[vname])
        elif vname in dep_set:
            # Зависимая (симметрийно/ограничением связанная) компонента без явной ковариации в cov_matrix
            return None

    if not active_indices:
        return None

    j_vec = np.asarray(active_grad, dtype=np.float64)
    c_sub = cov_matrix[np.ix_(active_indices, active_indices)]
    if not np.all(np.isfinite(c_sub)):
        return None
    var_ueq = float(j_vec @ c_sub @ j_vec)
    if not math.isfinite(var_ueq) or var_ueq < 0.0:
        return None
    return math.sqrt(var_ueq)


def _compute_ueq(u_aniso: list[float], cell: dict[str, float]) -> float:
    """Вычисляет эквивалентный изотропный фактор Ueq из анизотропного тензора Uij (CIF/GSAS-II)."""
    u11, u22, u33, u12, u13, u23 = [float(v) for v in u_aniso[:6]]
    alpha = math.radians(float(cell.get("angle_alpha", 90.0)))
    beta = math.radians(float(cell.get("angle_beta", 90.0)))
    gamma = math.radians(float(cell.get("angle_gamma", 90.0)))

    # Для ортогональных ячеек (кубическая, тетрагональная, орторомбическая) Ueq = (U11+U22+U33)/3
    if (
        abs(math.cos(alpha)) < 1e-6
        and abs(math.cos(beta)) < 1e-6
        and abs(math.cos(gamma)) < 1e-6
    ):
        return (u11 + u22 + u33) / 3.0

    # Общий триклинный случай: Ueq = (1/3) * sum_i sum_j Uij * ai* * aj* * (ai . aj)
    a = float(cell.get("length_a", 1.0))
    b = float(cell.get("length_b", 1.0))
    c = float(cell.get("length_c", 1.0))
    ca, cb, cg = math.cos(alpha), math.cos(beta), math.cos(gamma)
    g_mat = np.array(
        [
            [a * a, a * b * cg, a * c * cb],
            [a * b * cg, b * b, b * c * ca],
            [a * c * cb, b * c * ca, c * c],
        ],
        dtype=np.float64,
    )
    g_inv = np.linalg.inv(g_mat)
    a_star = np.sqrt(np.diag(g_inv))
    u_mat = np.array([[u11, u12, u13], [u12, u22, u23], [u13, u23, u33]], dtype=np.float64)
    val = 0.0
    for i in range(3):
        for j in range(3):
            val += u_mat[i, j] * a_star[i] * a_star[j] * g_mat[i, j]
    return float(val / 3.0)


def list_saved_sessions(workspace_root: Path = DEFAULT_WORKSPACE_DIR) -> list[str]:
    """Возвращает имена сохраненных в workspace/ сессий с валидным непустым project.gpx."""
    root = Path(workspace_root)
    if not root.exists():
        return []
    found: list[tuple[float, str]] = []
    for sub in root.iterdir():
        if not sub.is_dir() or sub.name.startswith("_"):
            continue
        gpx_file = sub / "project.gpx"
        if gpx_file.is_file() and gpx_file.stat().st_size > 0:
            found.append((gpx_file.stat().st_mtime, sub.name))
    found.sort(key=lambda item: item[0], reverse=True)
    return [name for _, name in found]


class RietveldSession:
    """Объектно-ориентированная обертка над GSASIIscriptable для пошагового уточнения PXRD."""

    _IN_PROGRESS_BACKUP_NAME: str = "_in_progress_backup.gpx"

    def __init__(
        self,
        session_name: str = "default_session",
        workspace_root: Path = DEFAULT_WORKSPACE_DIR,
    ) -> None:
        self._g2sc, self._g2strmain = load_gsasii_scriptable()
        self.session_name: str = _sanitize_session_name(session_name)
        self.workspace_root: Path = Path(workspace_root)
        self.session_dir: Path = self.workspace_root / self.session_name
        self.history_dir: Path = self.session_dir / "history"
        self.history_meta_path: Path = self.history_dir / "history_meta.json"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.history_dir.mkdir(parents=True, exist_ok=True)

        self.gpx_path: Path = self.session_dir / "project.gpx"
        self.gpx: Any = None
        self.hist: Any = None
        self.diffraction_data: Optional[DiffractionData] = None
        self.inst_conversion: Optional[IRFConversionResult] = None
        self.instprm_path: Optional[Path] = None
        self.irf_warnings: list[str] = []
        self.multi_histogram_warning: Optional[str] = None

        self._mode: str = "rietveld"  # "rietveld" или "lebail"
        self._refine_scale: bool = True
        self._damping: float = 0.0
        self._needs_new_lebail_reset: bool = False
        self._step_counter: int = 0
        self._history: list[CheckpointRecord] = []

    @staticmethod
    def list_saved_sessions(workspace_root: Path = DEFAULT_WORKSPACE_DIR) -> list[str]:
        """Возвращает имена сохраненных в workspace/ сессий с валидным непустым project.gpx."""
        return list_saved_sessions(workspace_root=workspace_root)

    # ------------------------------------------------------------------
    # Инициализация проекта, защита от повреждения .gpx и безопасный Controls
    # ------------------------------------------------------------------
    @staticmethod
    def _default_controls_dict() -> dict[str, Any]:
        return {
            "deriv type": "analytic Hessian",
            "min dM/M": 0.001,
            "SVDtol": 1.0e-6,
            "max cyc": 10,
            "shift factor": 1.0,
            "Marquardt": -3.0,
            "ShowCell": False,
            "Author": APP_NAME,
            "Seq Data": [],
            "Copy2Next": False,
            "Reverse Seq": False,
            "newLeBail": False,
            "damping": 0.0,
            "DiffractaRefineScale": True,
        }

    def _get_controls_data(self) -> dict[str, Any]:
        """Безопасно возвращает gpx.data['Controls']['data'], исключая KeyError: 'Controls'."""
        if self.gpx is None:
            raise EngineError("Сессия не инициализирована. Сначала вызовите load_data().")
        controls_block = self.gpx.data.get("Controls")
        if not isinstance(controls_block, dict):
            controls_block = {"data": self._default_controls_dict()}
            self.gpx.data["Controls"] = controls_block
        data = controls_block.get("data")
        if not isinstance(data, dict):
            data = self._default_controls_dict()
            controls_block["data"] = data
        for key, default_val in self._default_controls_dict().items():
            data.setdefault(key, default_val)
        if hasattr(self.gpx, "names") and not any(
            isinstance(entry, list) and entry and entry[0] == "Controls"
            for entry in self.gpx.names
        ):
            self.gpx.names.insert(0, ["Controls"])
        return data

    def _restore_from_backup_file(self, backup_path: Path) -> None:
        """Восстанавливает project.gpx из указанного непустого бэкапа."""
        shutil.copy2(backup_path, self.gpx_path)
        self._invalidate_gsas_gpx_index()
        self.gpx = self._g2sc.G2Project(gpxfile=str(self.gpx_path))
        hists = self.gpx.histograms()
        if not hists:
            raise EngineError(f"В резервной копии {backup_path.name} отсутствует гистограмма.")
        self.hist = hists[0]
        ctrl = self._get_controls_data()
        self._damping = float(ctrl.get("damping", max(0.0, 1.0 - float(ctrl.get("shift factor", 1.0)))))
        if "DiffractaRefineScale" in ctrl:
            self._refine_scale = bool(ctrl["DiffractaRefineScale"])
        else:
            scale_hist_flag = bool(self.hist.SampleParameters.get("Scale", [1.0, True])[1])
            scale_hap_flag = any(
                bool(p.data.get("Histograms", {}).get(self.hist.name, {}).get("Scale", [1.0, False])[1])
                for p in self._hist_phases()
            )
            self._refine_scale = bool(scale_hist_flag or scale_hap_flag)

    def _ensure_project_healthy(self) -> None:
        """Проверяет целостность gpx (защита от 0-байтового файла после прерывания потока)."""
        if self.gpx is None:
            return
        has_hist = (
            isinstance(self.gpx.data, dict)
            and bool(self.gpx.data)
            and bool(self.gpx.histograms())
        )
        if has_hist:
            if self.hist is None:
                self.hist = self.gpx.histogram(0)
            # Если отсутствует только секция Controls — восстанавливаем её на месте, не теряя фазы
            self._get_controls_data()
            return

        # Автовосстановление из последнего валидного непустого бэкапа в history/
        candidates: list[Path] = [
            rec.gpx_backup_path
            for rec in reversed(self._history)
            if rec.gpx_backup_path.exists() and rec.gpx_backup_path.stat().st_size > 0
        ]
        if self.history_dir.exists():
            extra = sorted(
                (
                    p
                    for p in self.history_dir.glob("step_*.gpx")
                    if p.name != self._IN_PROGRESS_BACKUP_NAME
                    and not p.name.startswith("pre_step_")
                    and re.match(r"^step_\d+\.gpx$", p.name)
                    and p.stat().st_size > 0
                ),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for p in extra:
                if p not in candidates:
                    candidates.append(p)

        for cand in candidates:
            try:
                self._restore_from_backup_file(cand)
                return
            except Exception:
                continue

        # Если бэкапов нет, хотя бы гарантируем наличие секции Controls
        self._get_controls_data()

    def _sync_initial_checkpoint(self) -> None:
        """Обновляет стартовый бэкап step_000.gpx, если уточнение еще не запускалось,
        чтобы Undo до шага 0 не удалял загруженные перед расчетом фазы .cif."""
        if len(self._history) == 1 and self._history[0].step_id == 0:
            backup_path = self._history[0].gpx_backup_path
            if self.gpx_path.exists() and self.gpx_path.stat().st_size > 0:
                shutil.copy2(self.gpx_path, backup_path)

    @staticmethod
    def _invalidate_gsas_gpx_index() -> None:
        """Сбрасывает глобальный кэш GSASIIstrIO.gpxSize, исключая коллизии индекса при равном размере .gpx."""
        try:
            from GSASII import GSASIIstrIO as G2stIO

            G2stIO.gpxSize = -1
            G2stIO.gpxIndex = {}
        except Exception:
            pass

    def _safe_save_gpx(self) -> None:
        """Атомарно сохраняет project.gpx (через временный файл + os.replace)."""
        with _GSAS_LOCK:
            self._ensure_project_healthy()
            ctrl = self._get_controls_data()
            ctrl["LastSavedAs"] = str(self.gpx_path.resolve())
            self.gpx.filename = str(self.gpx_path.resolve())

            tmp_path = self.session_dir / "project.tmp.gpx"
            self._g2sc.SaveDictToProjFile(self.gpx.data, self.gpx.names, str(tmp_path))
            if tmp_path.exists() and tmp_path.stat().st_size > 0:
                os.replace(tmp_path, self.gpx_path)
            else:
                self.gpx.save()
            self._invalidate_gsas_gpx_index()

    def save_state(self) -> None:
        """Публичный метод атомарного сохранения текущего состояния проекта .gpx на диск."""
        if self.gpx is not None:
            self._safe_save_gpx()

    def _require_project(self) -> None:
        self._ensure_project_healthy()
        if self.gpx is None or self.hist is None:
            raise EngineError("Сессия не инициализирована. Сначала вызовите load_data().")

    def _apply_radiation_override_to_instprm(
        self,
        instprm_file: Path,
        radiation: RadiationMetadata,
    ) -> None:
        """Обновляет длины волн в скопированном файле .instprm при явном radiation_override."""
        if radiation.lambda1 is None:
            return
        text, _ = read_text_auto_encoding(instprm_file)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        is_g2_fmt = any(
            ln.startswith("#GSAS-II")
            or re.match(r"^(?:Lam|Lam1|Lam2|I\(L2\)/I\(L1\)|Bank|Type):", ln)
            for ln in lines
        )
        if not is_g2_fmt:
            return

        new_rad_lines: list[str] = []
        is_mono = bool(
            radiation.monochromatic
            or radiation.lambda2 is None
            or float(radiation.lambda2) <= 0.0
            or abs(float(radiation.lambda2) - float(radiation.lambda1)) < 1e-6
        )
        if not is_mono:
            ratio_val = radiation.ratio if radiation.ratio is not None else 0.5
            new_rad_lines.extend(
                [
                    f"Lam1:{_format_instprm_float(float(radiation.lambda1))}",
                    f"Lam2:{_format_instprm_float(float(radiation.lambda2))}",
                    f"I(L2)/I(L1):{_format_instprm_float(float(ratio_val))}",
                ]
            )
        else:
            new_rad_lines.append(f"Lam:{_format_instprm_float(float(radiation.lambda1))}")

        out_lines: list[str] = []
        inserted = False
        rad_prefixes = ("Lam:", "Lam1:", "Lam2:", "I(L2)/I(L1):")
        for ln in lines:
            if ln.startswith(rad_prefixes):
                if not inserted:
                    out_lines.extend(new_rad_lines)
                    inserted = True
                continue
            out_lines.append(ln)
        if not inserted:
            out_lines.extend(new_rad_lines)

        instprm_file.write_text("\n".join(out_lines) + "\n", encoding="ascii")

    @staticmethod
    def _read_radiation_from_hist(hist_obj: Any) -> dict[str, Optional[float]]:
        """Считывает фактические параметры излучения из InstrumentParameters гистограммы."""
        inst = hist_obj.InstrumentParameters
        lam1_entry = inst.get("Lam1") or inst.get("Lam")
        lam2_entry = inst.get("Lam2")
        ratio_entry = inst.get("I(L2)/I(L1)")
        lam1 = float(lam1_entry[1]) if lam1_entry is not None else None
        lam2 = float(lam2_entry[1]) if lam2_entry is not None else None
        ratio = float(ratio_entry[1]) if ratio_entry is not None else None
        if lam1 is not None and (lam2 is None or lam2 <= 0.0 or abs(lam2 - lam1) < 1e-6):
            lam2 = None
            ratio = None
        return {
            "lambda1": lam1,
            "lambda2": lam2,
            "ratio": ratio,
        }

    def load_data(
        self,
        data_path: Path,
        irf_path: Optional[Path] = None,
        instprm_path: Optional[Path] = None,
        max_cycles: int = 10,
        radiation_override: Optional[RadiationMetadata] = None,
        use_default_irf: bool = True,
    ) -> DiffractionData:
        """Атомарно загружает экспериментальную дифрактограмму и приборный профиль в проект .gpx.

        Парсинг дифрактограммы, .irf и инициализация гистограммы GSAS-II выполняются во временной
        staging-папке: при любой ошибке существующий проект и состояние сессии остаются нетронутыми.
        """
        data_file = Path(data_path)
        stage_dir = Path(tempfile.mkdtemp(prefix="diffracta_stage_load_"))
        with _GSAS_LOCK:
            try:
                new_data = load_and_convert_diffraction_data(
                    data_file,
                    workspace_dir=stage_dir,
                )
                assert new_data.converted_path is not None

                if radiation_override is not None and radiation_override.lambda1 is not None:
                    is_mono_ovr = bool(
                        radiation_override.monochromatic
                        or radiation_override.lambda2 is None
                        or float(radiation_override.lambda2) <= 0.0
                        or abs(float(radiation_override.lambda2) - float(radiation_override.lambda1)) < 1e-6
                    )
                    effective_rad = RadiationMetadata(
                        lambda1=float(radiation_override.lambda1),
                        lambda2=None if is_mono_ovr else float(radiation_override.lambda2),
                        lambdam=radiation_override.lambdam,
                        ratio=(
                            None
                            if is_mono_ovr
                            else (
                                float(radiation_override.ratio)
                                if radiation_override.ratio is not None
                                else 0.5
                            )
                        ),
                        monochromatic=is_mono_ovr,
                    )
                    new_data.radiation = effective_rad
                else:
                    effective_rad = new_data.radiation

                data_range = (new_data.two_theta_min, new_data.two_theta_max)
                new_inst_conversion: Optional[IRFConversionResult] = None
                new_irf_warnings: list[str] = []
                if instprm_path is not None:
                    src_inst = Path(instprm_path)
                    if not src_inst.exists():
                        raise FileNotFoundError(f"Файл .instprm не найден: {src_inst}")
                    staged_inst = stage_dir / src_inst.name
                    shutil.copy2(src_inst, staged_inst)
                    if radiation_override is not None and radiation_override.lambda1 is not None:
                        self._apply_radiation_override_to_instprm(staged_inst, effective_rad)
                elif irf_path is not None:
                    new_inst_conversion = convert_irf_to_instprm(
                        irf_path=Path(irf_path),
                        workspace_dir=stage_dir,
                        radiation_override=effective_rad,
                        data_two_theta_range=data_range,
                    )
                    staged_inst = new_inst_conversion.output_path
                    new_irf_warnings = list(new_inst_conversion.warnings)
                else:
                    default_prm = create_default_instprm(
                        workspace_dir=stage_dir,
                        instruments_dir=DEFAULT_INSTRUMENTS_DIR,
                        radiation_override=effective_rad,
                        use_instruments_dir=use_default_irf,
                    )
                    assert default_prm.output_path is not None
                    staged_inst = default_prm.output_path

                staged_gpx_path = stage_dir / "project.gpx"
                new_gpx = self._g2sc.G2Project(newgpx=str(staged_gpx_path))
                new_hist = new_gpx.add_powder_histogram(
                    datafile=str(new_data.converted_path),
                    iparams=str(staged_inst),
                )

                # Синхронизируем метаданные излучения с тем, что реально загрузил GSAS-II
                actual_rad = self._read_radiation_from_hist(new_hist)
                if actual_rad.get("lambda1") is not None:
                    new_data.radiation = RadiationMetadata(
                        lambda1=actual_rad.get("lambda1"),
                        lambda2=actual_rad.get("lambda2"),
                        lambdam=new_data.radiation.lambdam,
                        ratio=actual_rad.get("ratio"),
                        monochromatic=(actual_rad.get("lambda2") is None),
                    )

                if int(max_cycles) < 1:
                    raise ValueError("Число циклов уточнения должно быть >= 1.")
                ctrl = new_gpx.data.setdefault("Controls", {}).setdefault("data", {})
                ctrl["max cyc"] = int(max_cycles)
                ctrl["DiffractaGeometry"] = "parallel_beam"
                ctrl["damping"] = 0.0
                ctrl["shift factor"] = 1.0
                ctrl["Marquardt"] = -3.0
                ctrl["DiffractaRefineScale"] = True

                # По умолчанию для ДРОН-8Т (зеркало Гёбеля): Sample displacement и Transparency выключены
                for dk in ("Shift", "DisplaceX"):
                    if dk in new_hist.SampleParameters:
                        new_hist.SampleParameters[dk][1] = False
                if "Transparency" in new_hist.SampleParameters:
                    new_hist.SampleParameters["Transparency"][1] = False
                if "Zero" in new_hist.InstrumentParameters:
                    new_hist.InstrumentParameters["Zero"][2] = False
                new_hist.set_refinements(
                    {
                        "Background": {
                            "type": "chebyschev-1",
                            "no. coeffs": 6,
                            "refine": True,
                        }
                    }
                )
                baseline = float(np.percentile(new_data.intensity, 10))
                if np.isfinite(baseline) and baseline > 0.0:
                    new_hist.Background[0][3] = baseline

                # Все проверки и инициализация GSAS-II прошли — атомарно фиксируем файлы и состояние сессии
                self.session_dir.mkdir(parents=True, exist_ok=True)
                self.history_dir.mkdir(parents=True, exist_ok=True)

                final_xye_path = self.session_dir / new_data.converted_path.name
                shutil.copy2(new_data.converted_path, final_xye_path)
                new_data.converted_path = final_xye_path

                final_inst_path = self.session_dir / staged_inst.name
                shutil.copy2(staged_inst, final_inst_path)
                if new_inst_conversion is not None:
                    new_inst_conversion.output_path = final_inst_path
                    new_inst_conversion.instprm.output_path = final_inst_path

                ctrl["LastSavedAs"] = str(self.gpx_path.resolve())
                new_gpx.filename = str(self.gpx_path.resolve())
                tmp_gpx_path = self.session_dir / "project.tmp.gpx"
                self._g2sc.SaveDictToProjFile(new_gpx.data, new_gpx.names, str(tmp_gpx_path))
                if not (tmp_gpx_path.exists() and tmp_gpx_path.stat().st_size > 0):
                    raise EngineError("Не удалось сохранить инициализированный файл проекта project.gpx.")
                os.replace(tmp_gpx_path, self.gpx_path)
                self._invalidate_gsas_gpx_index()

                for old_bak in self.history_dir.glob("*.gpx"):
                    old_bak.unlink(missing_ok=True)
                if self.history_meta_path.exists():
                    self.history_meta_path.unlink(missing_ok=True)

                self.diffraction_data = new_data
                self.instprm_path = final_inst_path
                self.inst_conversion = new_inst_conversion
                self.irf_warnings = new_irf_warnings
                self.multi_histogram_warning = None
                self.gpx = new_gpx
                self.hist = new_hist
                self._damping = 0.0
                self._mode = "rietveld"
                self._refine_scale = True
                self._needs_new_lebail_reset = False
                self._step_counter = 0
                self._history = []
                self._record_checkpoint(description="Инициализация проекта (исходные данные)")

                return self.diffraction_data
            finally:
                shutil.rmtree(stage_dir, ignore_errors=True)

    def _reconstruct_diffraction_data_from_hist(
        self,
        sample_name_hint: Optional[str] = None,
    ) -> DiffractionData:
        """Восстанавливает DiffractionData из гистограммы загруженного .gpx проекта."""
        x_arr = np.asarray(np.ma.getdata(self.hist.getdata("X")), dtype=np.float64)
        y_arr = np.asarray(np.ma.getdata(self.hist.getdata("Yobs")), dtype=np.float64)
        try:
            yw = np.asarray(np.ma.getdata(self.hist.getdata("Yweight")), dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                esd_arr = np.where(yw > 0.0, 1.0 / np.sqrt(yw), np.nan)
        except Exception:
            esd_arr = np.sqrt(np.maximum(y_arr, 1.0))

        rad_info = self.get_radiation_info()
        radiation = RadiationMetadata(
            lambda1=rad_info.get("lambda1"),
            lambda2=rad_info.get("lambda2"),
            lambdam=None,
            ratio=rad_info.get("ratio"),
            monochromatic=(rad_info.get("lambda1") is not None and rad_info.get("lambda2") is None),
        )
        raw_hist_name = str(getattr(self.hist, "name", "") or "PWDR spectrum")
        clean_name = re.sub(r"^PWDR\s+", "", raw_hist_name).strip()
        inferred_name = re.sub(r"\.(xye|xy|txt|raw|gsas|gsa)$", "", clean_name, flags=re.IGNORECASE)
        sample_label = (sample_name_hint or inferred_name or self.session_name).strip()

        return DiffractionData(
            source_path=self.gpx_path,
            source_format="gpx",
            encoding="binary",
            two_theta=x_arr,
            intensity=y_arr,
            esd=esd_arr,
            sample_name=sample_label,
            radiation=radiation,
            converted_path=self.gpx_path,
        )

    def load_gpx(
        self,
        gpx_path: Path,
        copy_into_session: bool = True,
    ) -> Optional[RefinementResult]:
        """Атомарно загружает существующий проект GSAS-II .gpx с диска и восстанавливает состояние сессии.

        Валидация файла выполняется во временной staging-папке ДО перезаписи project.gpx и history/*.gpx.
        При ошибке чтения существующая сессия на диске и в памяти остаётся нетронутой.
        """
        src = Path(gpx_path)
        if not src.exists() or src.stat().st_size == 0:
            raise FileNotFoundError(f"Файл проекта .gpx не найден или пуст: {src}")

        with _GSAS_LOCK:
            # 1. Staging-валидация нового .gpx до любых деструктивных действий
            stage_dir = Path(tempfile.mkdtemp(prefix="diffracta_stage_gpx_"))
            try:
                staged_gpx = stage_dir / "project.gpx"
                shutil.copy2(src, staged_gpx)
                # Быстрая структурная проверка pickle-потока GPX до вызова GSAS-II IndexGPX
                # (защищает от зависания GSASIIstrIO.IndexGPX на повреждённых файлах)
                from GSASII import GSASIIfiles as G2fil

                found_blocks = 0
                has_pwdr = False
                with staged_gpx.open("rb") as fp:
                    while True:
                        pos_before = fp.tell()
                        try:
                            block = G2fil.GPXpickleLoad(fp)
                        except EOFError:
                            break
                        except Exception as exc:
                            raise EngineError(
                                f"Файл {src.name} повреждён или не является корректным проектом GSAS-II (.gpx): {exc}"
                            ) from exc
                        if fp.tell() <= pos_before:
                            raise EngineError(f"Повреждённая структура потока в файле {src.name}.")
                        if not isinstance(block, list) or not block or not isinstance(block[0], list) or not block[0]:
                            raise EngineError(f"Некорректный формат блока #{found_blocks + 1} в файле {src.name}.")
                        top_key = str(block[0][0])
                        if top_key.startswith("PWDR"):
                            has_pwdr = True
                        found_blocks += 1
                        if found_blocks > 5000:
                            raise EngineError(f"Слишком много блоков в файле {src.name}.")
                if found_blocks == 0 or not has_pwdr:
                    raise EngineError(
                        f"В файле проекта {src.name} отсутствуют корректные порошковые гистограммы GSAS-II."
                    )

                self._invalidate_gsas_gpx_index()
                staged_proj = self._g2sc.G2Project(gpxfile=str(staged_gpx))
                staged_hists = staged_proj.histograms()
                if not staged_hists:
                    raise EngineError(f"В файле проекта {src.name} отсутствуют порошковые гистограммы.")
                staged_hist = staged_hists[0]
                x_probe = np.asarray(np.ma.getdata(staged_hist.getdata("X")), dtype=np.float64)
                y_probe = np.asarray(np.ma.getdata(staged_hist.getdata("Yobs")), dtype=np.float64)
                if x_probe.size == 0 or y_probe.size == 0 or x_probe.size != y_probe.size:
                    raise EngineError(f"Порошковая гистограмма в {src.name} пуста или повреждена.")
            finally:
                self._invalidate_gsas_gpx_index()
                shutil.rmtree(stage_dir, ignore_errors=True)

            # 2. Файл валиден — коммитим в рабочую папку сессии
            self.session_dir.mkdir(parents=True, exist_ok=True)
            self.history_dir.mkdir(parents=True, exist_ok=True)
            self.history_meta_path = self.history_dir / "history_meta.json"

            src_resolved = src.resolve()
            dst_resolved = self.gpx_path.resolve()
            if src_resolved != dst_resolved:
                if copy_into_session:
                    tmp_dst = self.session_dir / "project.tmp.gpx"
                    shutil.copy2(src, tmp_dst)
                    os.replace(tmp_dst, self.gpx_path)
                    for old_bak in self.history_dir.glob("*.gpx"):
                        old_bak.unlink(missing_ok=True)
                    if self.history_meta_path.exists():
                        self.history_meta_path.unlink(missing_ok=True)
                else:
                    self.gpx_path = src

            self._invalidate_gsas_gpx_index()
            self.gpx = self._g2sc.G2Project(gpxfile=str(self.gpx_path))
            hists = self.gpx.histograms()
            if not hists:
                raise EngineError(f"В файле проекта {src.name} отсутствуют порошковые гистограммы.")
            self.hist = hists[0]
            if len(hists) > 1:
                self.multi_histogram_warning = (
                    f"В загруженном проекте .gpx обнаружено {len(hists)} гистограмм; "
                    f"активна первая («{self.hist.name}»). Фазы, не связанные с ней, "
                    "и остальные гистограммы игнорируются."
                )
            else:
                self.multi_histogram_warning = None
            self.irf_warnings = []
            self._needs_new_lebail_reset = False

            ctrl = self._get_controls_data()

            self._damping = float(ctrl.get("damping", max(0.0, 1.0 - float(ctrl.get("shift factor", 1.0)))))
            if not (0.0 <= self._damping <= 0.9):
                self._damping = 0.0

            hist_phases = self._hist_phases()
            any_lebail = any(
                p.data.get("Histograms", {}).get(self.hist.name, {}).get("LeBail", False)
                for p in hist_phases
            )
            self._mode = "lebail" if any_lebail else "rietveld"

            if "DiffractaRefineScale" in ctrl:
                self._refine_scale = bool(ctrl["DiffractaRefineScale"])
            else:
                scale_hist_flag = bool(self.hist.SampleParameters.get("Scale", [1.0, True])[1])
                scale_hap_flag = any(
                    bool(p.data.get("Histograms", {}).get(self.hist.name, {}).get("Scale", [1.0, False])[1])
                    for p in hist_phases
                )
                self._refine_scale = bool(scale_hist_flag or scale_hap_flag)

            sample_hint: Optional[str] = None
            records: list[CheckpointRecord] = []
            seen_ids: set[int] = set()

            if self.history_meta_path.exists():
                try:
                    meta = json.loads(self.history_meta_path.read_text(encoding="utf-8"))
                    sample_hint = meta.get("sample_name") or None
                    for raw_rec in meta.get("records", []):
                        sid = int(raw_rec["step_id"])
                        bak_name = str(raw_rec.get("backup_file", f"step_{sid:03d}.gpx"))
                        bak_path = self.history_dir / bak_name
                        if bak_path.exists() and bak_path.stat().st_size > 0:
                            records.append(
                                CheckpointRecord(
                                    step_id=sid,
                                    description=str(raw_rec.get("description", f"Шаг {sid}")),
                                    gpx_backup_path=bak_path,
                                    timestamp=str(raw_rec.get("timestamp", "")),
                                    rwp=raw_rec.get("rwp"),
                                    gof=raw_rec.get("gof"),
                                    varied_params=list(raw_rec.get("varied_params", [])),
                                )
                            )
                            seen_ids.add(sid)
                except Exception:
                    records = []
                    seen_ids = set()

            for step_file in sorted(self.history_dir.glob("step_*.gpx")):
                if step_file.stat().st_size == 0:
                    continue
                m = re.match(r"^step_(\d+)\.gpx$", step_file.name)
                if not m:
                    continue
                sid = int(m.group(1))
                if sid in seen_ids:
                    continue
                records.append(
                    CheckpointRecord(
                        step_id=sid,
                        description="Начальное состояние" if sid == 0 else f"Восстановленный шаг {sid}",
                        gpx_backup_path=step_file,
                        timestamp=datetime.fromtimestamp(step_file.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    )
                )
                seen_ids.add(sid)

            records.sort(key=lambda r: r.step_id)
            self._history = records
            self._step_counter = (max(r.step_id for r in records) + 1) if records else 0
            self.diffraction_data = self._reconstruct_diffraction_data_from_hist(sample_name_hint=sample_hint)

            residuals = self.hist.residuals or {}
            rvals = self.gpx.data.get("Covariance", {}).get("data", {}).get("Rvals", {})
            has_calc = bool(("wR" in residuals) or rvals)

            if not self._history:
                rwp_init = float(rvals.get("Rwp", residuals.get("wR"))) if has_calc and ("Rwp" in rvals or "wR" in residuals) else None
                gof_init = float(rvals["GOF"]) if ("GOF" in rvals and rvals["GOF"] is not None) else None
                self._record_checkpoint(
                    description="Загруженный проект .gpx",
                    rwp=rwp_init,
                    gof=gof_init,
                )

            if not has_calc:
                return None

            last_rec = self._history[-1]
            return self.get_results(
                step_id=last_rec.step_id,
                description=last_rec.description,
            )

    def load_existing_session(self, session_name: Optional[str] = None) -> Optional[RefinementResult]:
        """Открывает ранее сохраненную сессию из workspace/<session_name>/project.gpx."""
        if session_name is not None:
            self.session_name = _sanitize_session_name(session_name)
            self.session_dir = self.workspace_root / self.session_name
            self.history_dir = self.session_dir / "history"
            self.history_meta_path = self.history_dir / "history_meta.json"
            self.gpx_path = self.session_dir / "project.gpx"

        if not self.gpx_path.exists() or self.gpx_path.stat().st_size == 0:
            raise FileNotFoundError(f"Сохраненный проект сессии {self.session_name!r} не найден: {self.gpx_path}")
        return self.load_gpx(self.gpx_path, copy_into_session=False)
    def set_max_cycles(self, max_cycles: int) -> None:
        """Задает максимальное число итераций Левенберга-Марквардта за один запуск."""
        self._require_project()
        if max_cycles < 1:
            raise ValueError("Число циклов уточнения должно быть >= 1.")
        ctrl = self._get_controls_data()
        ctrl["max cyc"] = int(max_cycles)

    def get_max_cycles(self) -> int:
        """Возвращает текущее максимальное число циклов уточнения."""
        self._require_project()
        ctrl = self._get_controls_data()
        return int(ctrl.get("max cyc", 10))

    def set_damping(self, damping: float) -> None:
        """Задает коэффициент демпфирования МНК (0.0 .. 0.9; 0.0 — без демпфирования).

        Транслируется в GSAS-II `shift factor = 1.0 - damping` и начальный параметр
        демпфирования Левенберга-Марквардта `Marquardt = -3 + 4 * damping`.
        """
        self._require_project()
        d = float(damping)
        if not (0.0 <= d <= 0.9):
            raise ValueError(f"Демпфирование должно лежать в диапазоне [0.0, 0.9], получено: {d}")
        ctrl = self._get_controls_data()
        target_shift = round(max(0.1, 1.0 - d), 4)
        target_marq = round(-3.0 + 4.0 * d, 2)
        if (
            abs(self._damping - d) <= 1e-6
            and "damping" in ctrl
            and abs(float(ctrl["damping"]) - d) <= 1e-6
            and ctrl.get("Marquardt") == target_marq
        ):
            return
        self._damping = d
        ctrl["damping"] = d
        ctrl["shift factor"] = target_shift
        ctrl["Marquardt"] = target_marq

    def get_damping(self) -> float:
        """Возвращает текущий коэффициент демпфирования МНК (0.0 .. 0.9)."""
        self._require_project()
        ctrl = self._get_controls_data()
        if "damping" in ctrl:
            return float(ctrl["damping"])
        return float(self._damping)

    def get_radiation_info(self) -> dict[str, Optional[float]]:
        """Возвращает параметры рентгеновского излучения текущей гистограммы."""
        self._require_project()
        return self._read_radiation_from_hist(self.hist)

    def get_phase_warnings(self, phase_name: str) -> list[str]:
        """Возвращает мягкие неблокирующие предупреждения для загруженной фазы (например, P 1 с >50 атомами)."""
        phase = self._get_phase(phase_name)
        sg_data = phase.data.get("General", {}).get("SGData", {})
        sp_grp = str(sg_data.get("SpGrp", ""))
        n_atoms = len(phase.atoms())
        warnings_out: list[str] = []
        if is_p1_large_atom_model(sp_grp, n_atoms):
            warnings_out.append(
                f"Фаза «{phase.name}» имеет пространственную группу {sp_grp or 'P 1'} и {n_atoms} атомных позиций "
                "(типично для расчётных CIF из RASPA / Materials Studio без симметрии). "
                "Для метода Ритвельда рекомендуется использовать симметризованный экспериментальный CIF "
                "(или режим Le Bail / фиксацию координат атомов)."
            )
        return warnings_out

    def has_calculated_results(self) -> bool:
        """Возвращает True, если в текущем .gpx есть рассчитанные метрики/ковариация."""
        if self.gpx is None or self.hist is None:
            return False
        residuals = self.hist.residuals or {}
        rvals = self.gpx.data.get("Covariance", {}).get("data", {}).get("Rvals", {})
        return bool(("wR" in residuals) or rvals)

    # ------------------------------------------------------------------
    # Управление фазами (многофазность)
    # ------------------------------------------------------------------
    def _phase_has_current_hist(self, phase: Any) -> bool:
        """Проверяет, связана ли фаза с активной гистограммой self.hist."""
        if self.hist is None:
            return False
        hists_dict = phase.data.get("Histograms", {})
        return isinstance(hists_dict, dict) and self.hist.name in hists_dict

    def _hist_phases(self) -> list[Any]:
        """Возвращает фазы проекта, связанные с текущей гистограммой self.hist."""
        if self.gpx is None or self.hist is None:
            return []
        return [p for p in self.gpx.phases() if self._phase_has_current_hist(p)]

    def _get_phase(self, phase_name: str) -> Any:
        self._require_project()
        for p in self._hist_phases():
            if p.name == phase_name:
                return p
        raise EngineError(f"Фаза {phase_name!r} не найдена в текущей гистограмме. Доступны: {self.get_phase_names()}")

    def _resolve_target_phases(self, phase_name: Optional[str]) -> list[Any]:
        self._require_project()
        phases = self._hist_phases()
        if not phases:
            raise EngineError("В проекте еще нет ни одной кристаллической фазы. Добавьте .cif через add_phase().")
        if phase_name is None:
            return list(phases)
        return [self._get_phase(phase_name)]

    def get_phase_names(self, active_only: bool = False) -> list[str]:
        """Возвращает список имен фаз, связанных с текущей гистограммой."""
        self._require_project()
        names: list[str] = []
        for p in self._hist_phases():
            if active_only:
                hap = p.data.get("Histograms", {}).get(self.hist.name, {})
                if not hap.get("Use", True):
                    continue
            names.append(p.name)
        return names

    def add_phase(self, cif_path: Path, name: Optional[str] = None) -> str:
        """Загружает кристаллическую фазу из .cif и связывает ее с текущей гистограммой."""
        self._require_project()
        cif_file = Path(cif_path)
        if not cif_file.exists():
            raise FileNotFoundError(f"Файл структуры .cif не найден: {cif_file}")

        with _GSAS_LOCK:
            existing = {p.name for p in self.gpx.phases()}
            base_name = (name or cif_file.stem).strip() or "Phase"
            phase_name = base_name
            suffix = 2
            while phase_name in existing:
                phase_name = f"{base_name}_{suffix}"
                suffix += 1

            pre_backup = self.session_dir / "_pre_add_phase.gpx"
            self._safe_save_gpx()
            shutil.copy2(self.gpx_path, pre_backup)
            try:
                phase = self.gpx.add_phase(
                    phasefile=str(cif_file),
                    phasename=phase_name,
                    histograms=[self.hist],
                    fmthint="CIF",
                )
                # Синхронизируем режим LeBail для новой фазы и политику масштабирования
                phase.set_refinements({"LeBail": (self._mode == "lebail")})
                self._enforce_scale_policy()
                self._safe_save_gpx()
                self._sync_initial_checkpoint()
                return str(phase.name)
            except BaseException:
                if pre_backup.exists() and pre_backup.stat().st_size > 0:
                    try:
                        self._restore_from_backup_file(pre_backup)
                    except Exception:
                        pass
                raise
            finally:
                pre_backup.unlink(missing_ok=True)

    def remove_phase(self, phase_name: str) -> None:
        """Удаляет фазу из проекта и корректно переиндексирует оставшиеся фазы."""
        self._require_project()
        _ = self._get_phase(phase_name)  # проверяем существование
        self.clear_phase_uiso_constraints(phase_name)

        phases_dict = self.gpx.data.get("Phases", {})
        if phase_name in phases_dict:
            del phases_dict[phase_name]

        for entry in getattr(self.gpx, "names", []):
            if entry and entry[0] == "Phases" and phase_name in entry[1:]:
                entry.remove(phase_name)

        refl_lists = self.hist.data.get("Reflection Lists", {})
        if phase_name in refl_lists:
            del refl_lists[phase_name]

        self.gpx.update_ids()
        self._enforce_scale_policy()
        self._safe_save_gpx()
        self._sync_initial_checkpoint()

    def set_phase_active(self, phase_name: str, active: bool) -> None:
        """Включает или временно отключает участие фазы в расчете (HAP 'Use')."""
        phase = self._get_phase(phase_name)
        cur_active = bool(phase.data.get("Histograms", {}).get(self.hist.name, {}).get("Use", True))
        if cur_active == bool(active):
            return
        phase.set_HAP_refinements({"Use": bool(active)}, histograms=[self.hist])
        self._enforce_scale_policy()
        self._safe_save_gpx()
        self._sync_initial_checkpoint()

    # ------------------------------------------------------------------
    # Критическая политика Scale vs HAP Phase Fraction (без вырождения!)
    # ------------------------------------------------------------------
    def _enforce_scale_policy(self) -> None:
        """Автоматически настраивает флаги Histogram Scale и HAP Phase Fraction.

        - В режиме Le Bail оба масштаба фиксируются (интенсивности извлекаются напрямую).
        - При 1 активной фазе в Ритвельде: уточняется Histogram Scale, HAP Scale = False.
        - При >= 2 активных фазах в Ритвельде: Histogram Scale = False (фиксирован!),
          уточняются HAP Scale активных фаз -> корректный QPA (wt.% ± ESD) без вырождения матрицы.
        """
        if self.gpx is None or self.hist is None:
            return

        phases = self._hist_phases()
        active_phases = [
            p
            for p in phases
            if p.data.get("Histograms", {}).get(self.hist.name, {}).get("Use", True)
        ]

        if self._mode == "lebail" or not active_phases:
            self.hist.SampleParameters["Scale"][1] = False
            for p in phases:
                hap = p.data.get("Histograms", {}).get(self.hist.name)
                if hap is not None:
                    hap["Scale"][1] = False
            return

        if len(active_phases) == 1:
            self.hist.SampleParameters["Scale"][1] = bool(self._refine_scale)
            for p in phases:
                hap = p.data.get("Histograms", {}).get(self.hist.name)
                if hap is not None:
                    hap["Scale"][1] = False
        else:
            # 2+ активных фаз: фиксируем Histogram Scale, варьируем HAP Scale каждой активной фазы
            self.hist.SampleParameters["Scale"][1] = False
            active_names = {p.name for p in active_phases}
            for p in phases:
                hap = p.data.get("Histograms", {}).get(self.hist.name)
                if hap is not None:
                    hap["Scale"][1] = bool(self._refine_scale) if p.name in active_names else False

    def set_scale_refinement(self, refine: bool = True) -> None:
        """Включает или выключает уточнение масштабных факторов с соблюдением политики многофазности."""
        self._require_project()
        self._refine_scale = bool(refine)
        self._get_controls_data()["DiffractaRefineScale"] = self._refine_scale
        self._enforce_scale_policy()

    def get_scale_flags(self) -> dict[str, Any]:
        """Возвращает текущее состояние флагов Histogram Scale и HAP Scale по фазам."""
        self._require_project()
        hap_flags = {}
        for p in self._hist_phases():
            hap = p.data.get("Histograms", {}).get(self.hist.name, {})
            hap_flags[p.name] = bool(hap.get("Scale", [1.0, False])[1])
        return {
            "histogram_scale_refine": bool(self.hist.SampleParameters["Scale"][1]),
            "hap_scale_refine": hap_flags,
        }

    # ------------------------------------------------------------------
    # Режимы уточнения (Le Bail / Rietveld)
    # ------------------------------------------------------------------
    def set_mode(self, mode: str, phase_names: Optional[list[str]] = None) -> None:
        """Переключает режим уточнения: 'lebail' или 'rietveld'."""
        self._require_project()
        normalized = mode.strip().lower().replace(" ", "").replace("-", "").replace("_", "")
        if normalized not in ("lebail", "rietveld"):
            raise ValueError(f"Неизвестный режим уточнения: {mode!r}. Используйте 'lebail' или 'rietveld'.")

        if phase_names is None and normalized == self._mode:
            return

        prev_mode = self._mode
        self._mode = normalized
        is_lebail = normalized == "lebail"
        targets = (
            [self._get_phase(n) for n in phase_names]
            if phase_names is not None
            else self._hist_phases()
        )
        for p in targets:
            if is_lebail:
                self.clear_phase_uiso_constraints(p.name)
            p.set_refinements({"LeBail": is_lebail})

        if is_lebail and (prev_mode != "lebail" or phase_names is not None):
            self._needs_new_lebail_reset = True
        elif not is_lebail:
            self._needs_new_lebail_reset = False

        self._enforce_scale_policy()

    @property
    def mode(self) -> str:
        return self._mode

    # ------------------------------------------------------------------
    # Управление параметрами гистограммы, фона, ячейки, профиля и атомов
    # ------------------------------------------------------------------
    def set_limits(self, two_theta_min: float, two_theta_max: float) -> None:
        """Задает рабочий диапазон 2theta [min, max] в градусах."""
        self._require_project()
        lo = float(two_theta_min)
        hi = float(two_theta_max)
        if lo >= hi:
            raise ValueError(f"Некорректные границы 2theta: min={lo} >= max={hi}.")
        cur_lo = float(self.hist.Limits("lower"))
        cur_hi = float(self.hist.Limits("upper"))
        if abs(cur_lo - lo) <= 1e-6 and abs(cur_hi - hi) <= 1e-6:
            return
        widened = (lo < cur_lo - 1e-6) or (hi > cur_hi + 1e-6)
        self.hist.Limits("lower", lo)
        self.hist.Limits("upper", hi)
        if widened and self._mode == "lebail":
            self._needs_new_lebail_reset = True

    def get_limits_bounds(self) -> tuple[float, float]:
        """Возвращает полный исходный диапазон 2theta (min, max) загруженной гистограммы."""
        self._require_project()
        orig = self.hist.data["Limits"][0]
        return float(orig[0]), float(orig[1])

    def get_excluded_regions(self) -> list[tuple[float, float]]:
        """Возвращает список исключенных из уточнения областей 2theta [(low, high), ...]."""
        self._require_project()
        raw = self.hist.Excluded()
        return [(float(pair[0]), float(pair[1])) for pair in raw if len(pair) == 2]

    def set_excluded_regions(self, regions: list[tuple[float, float]]) -> None:
        """Задает список исключенных интервалов 2theta [(low, high), ...]."""
        self._require_project()
        b_lo, b_hi = self.get_limits_bounds()
        cleaned: list[list[float]] = []
        for lo_raw, hi_raw in regions:
            lo = max(b_lo, min(float(lo_raw), float(hi_raw)))
            hi = min(b_hi, max(float(lo_raw), float(hi_raw)))
            if hi <= lo:
                raise ValueError(f"Некорректная исключенная область: [{lo_raw}, {hi_raw}].")
            cleaned.append([lo, hi])
        self.hist.Excluded(cleaned)

    def add_excluded_region(self, low: float, high: float) -> list[tuple[float, float]]:
        """Добавляет исключенный интервал 2theta [low, high]."""
        current = self.get_excluded_regions()
        current.append((float(low), float(high)))
        self.set_excluded_regions(current)
        return self.get_excluded_regions()

    def remove_excluded_region(self, index: int) -> list[tuple[float, float]]:
        """Удаляет исключенный интервал 2theta по индексу."""
        current = self.get_excluded_regions()
        if not (0 <= index < len(current)):
            raise IndexError(f"Исключенная область #{index} не найдена.")
        del current[index]
        self.set_excluded_regions(current)
        return self.get_excluded_regions()

    def set_background(
        self,
        n_coeffs: int = 6,
        refine: bool = True,
        bkg_type: str = "chebyschev-1",
    ) -> None:
        """Настраивает полиномиальный фон (по умолчанию Чебышева 1-го рода, 3..24 члена)."""
        self._require_project()
        n = int(n_coeffs)
        if not (3 <= n <= 24):
            raise ValueError(f"Число коэффициентов фона должно быть в диапазоне 3..24 (получено {n}).")
        cur_bkg = self.hist.Background[0]
        if str(cur_bkg[0]) == bkg_type and bool(cur_bkg[1]) == bool(refine) and int(cur_bkg[2]) == n:
            return
        self.hist.set_refinements(
            {
                "Background": {
                    "type": bkg_type,
                    "no. coeffs": n,
                    "refine": bool(refine),
                }
            }
        )

    def get_background_settings(self) -> dict[str, Any]:
        """Возвращает текущие настройки полиномиального фона гистограммы."""
        self._require_project()
        bkg = self.hist.Background[0]
        return {
            "type": str(bkg[0]),
            "refine": bool(bkg[1]),
            "n_coeffs": int(bkg[2]),
        }

    def add_background_peak(
        self,
        pos: float,
        intensity: float = 5000.0,
        sigma: float = 5000.0,
        gamma: float = 0.0,
        refine_pos: bool = False,
        refine_int: bool = True,
        refine_sig: bool = False,
        refine_gam: bool = False,
    ) -> int:
        """Добавляет фоновый пик (BackPeak) для описания широкого аморфного гало."""
        self._require_project()
        self.hist.add_back_peak(
            pos=float(pos),
            int=float(intensity),
            sig=float(sigma),
            gam=float(gamma),
            refflags=[bool(refine_pos), bool(refine_int), bool(refine_sig), bool(refine_gam)],
        )
        return len(self.hist.Background[1].get("peaksList", [])) - 1

    def set_background_peak_flags(
        self,
        peak_index: int,
        refine_pos: bool = False,
        refine_int: bool = True,
        refine_sig: bool = False,
        refine_gam: bool = False,
    ) -> None:
        """Включает/выключает уточнение позиции, интенсивности и ширины фонового пика."""
        self._require_project()
        self.hist.ref_back_peak(
            int(peak_index),
            [bool(refine_pos), bool(refine_int), bool(refine_sig), bool(refine_gam)],
        )

    def remove_background_peak(self, peak_index: int) -> None:
        """Удаляет фоновый пик по индексу."""
        self._require_project()
        self.hist.del_back_peak(int(peak_index))

    def get_background_peaks(self) -> list[BackgroundPeakInfo]:
        """Возвращает список всех фоновых пиков гистограммы."""
        self._require_project()
        raw_list = self.hist.Background[1].get("peaksList", [])
        peaks: list[BackgroundPeakInfo] = []
        for idx, bpk in enumerate(raw_list):
            # Формат GSAS-II: [pos, pos_ref, int, int_ref, sig, sig_ref, gam, gam_ref]
            peaks.append(
                BackgroundPeakInfo(
                    index=idx,
                    pos=float(bpk[0]),
                    refine_pos=bool(bpk[1]),
                    intensity=float(bpk[2]),
                    refine_int=bool(bpk[3]),
                    sigma=float(bpk[4]),
                    refine_sig=bool(bpk[5]),
                    gamma=float(bpk[6]),
                    refine_gam=bool(bpk[7]),
                )
            )
        return peaks

    def set_cell_refinement(self, refine: bool, phase_name: Optional[str] = None) -> None:
        """Включает/выключает уточнение параметров элементарной ячейки с учетом симметрии."""
        for phase in self._resolve_target_phases(phase_name):
            phase.set_refinements({"Cell": bool(refine)})

    def set_zero_shift(self, refine: bool, value: Optional[float] = None) -> None:
        """Управляет уточнением нулевого сдвига (Zero, по умолчанию для зеркала Гёбеля ДРОН-8Т)."""
        self._require_project()
        inst = self.hist.InstrumentParameters
        if value is not None:
            inst["Zero"][1] = float(value)
        inst["Zero"][2] = bool(refine)

    def _get_displacement_key(self) -> str:
        """Возвращает активный ключ смещения образца в GSAS-II: 'Shift' (Bragg-Brentano) или 'DisplaceX'."""
        self._require_project()
        geom_type = str(self.hist.SampleParameters.get("Type", "Bragg-Brentano"))
        return "Shift" if "Bragg" in geom_type else "DisplaceX"

    def get_sample_geometry(self) -> str:
        """Возвращает текущую геометрию дифрактометра: 'parallel_beam', 'bragg_brentano' или 'debye_scherrer'."""
        self._require_project()
        ctrl = self._get_controls_data()
        stored = ctrl.get("DiffractaGeometry")
        if isinstance(stored, str) and stored in GEOMETRY_OPTIONS:
            return stored
        sp = self.hist.SampleParameters
        geom_type = str(sp.get("Type", "Bragg-Brentano"))
        if "Debye" in geom_type:
            return "debye_scherrer"
        shift_entry = sp.get("Shift", [0.0, False])
        transp_entry = sp.get("Transparency", [0.0, False])
        if (
            bool(shift_entry[1])
            or abs(float(shift_entry[0])) > 1e-6
            or bool(transp_entry[1])
            or abs(float(transp_entry[0])) > 1e-6
        ):
            return "bragg_brentano"
        return "parallel_beam"

    def set_sample_geometry(self, geometry: str, reset_inactive_values: bool = True) -> None:
        """Задает геометрию дифрактометра и синхронизирует SampleParameters['Type'] в GSAS-II.

        Принимает ключи ('parallel_beam', 'bragg_brentano', 'debye_scherrer'),
        русские подписи из GEOMETRY_OPTIONS или строки GSAS-II ('Bragg-Brentano', 'Debye-Scherrer').
        При `reset_inactive_values=True` обнуляет неактивные для новой геометрии поправки
        (`Shift`/`DisplaceX`/`Transparency`), чтобы они не смещали пики в зафиксированном виде.
        """
        self._require_project()
        raw = str(geometry).strip()
        label_to_key = {v.lower(): k for k, v in GEOMETRY_OPTIONS.items()}
        alias_map = {
            "parallel_beam": "parallel_beam",
            "bragg_brentano": "bragg_brentano",
            "bragg-brentano": "bragg_brentano",
            "debye_scherrer": "debye_scherrer",
            "debye-scherrer": "debye_scherrer",
        }
        target = alias_map.get(raw.lower()) or label_to_key.get(raw.lower())
        if target is None:
            raise ValueError(
                f"Неизвестная геометрия дифрактометра: {geometry!r}. "
                f"Допустимы: {', '.join(GEOMETRY_OPTIONS.keys())}"
            )

        sp = self.hist.SampleParameters
        ctrl = self._get_controls_data()
        expected_gsas_type = "Debye-Scherrer" if target == "debye_scherrer" else "Bragg-Brentano"

        inactive_keys: tuple[str, ...]
        if target == "parallel_beam":
            inactive_keys = ("Shift", "DisplaceX", "Transparency")
        elif target == "bragg_brentano":
            inactive_keys = ("DisplaceX",)
        else:
            inactive_keys = ("Shift", "Transparency")

        has_nonzero_inactive = reset_inactive_values and any(
            k in sp and (bool(sp[k][1]) or abs(float(sp[k][0])) > 1e-12)
            for k in inactive_keys
        )
        if (
            ctrl.get("DiffractaGeometry") == target
            and str(sp.get("Type", "")) == expected_gsas_type
            and not has_nonzero_inactive
        ):
            return

        sp["Type"] = expected_gsas_type
        if target == "parallel_beam":
            for k in ("Shift", "DisplaceX", "Transparency"):
                if k in sp:
                    sp[k][1] = False
                    if reset_inactive_values:
                        sp[k][0] = 0.0
        elif target == "bragg_brentano":
            if "DisplaceX" in sp:
                sp["DisplaceX"][1] = False
                if reset_inactive_values:
                    sp["DisplaceX"][0] = 0.0
            if "Shift" not in sp:
                sp["Shift"] = [0.0, False]
            if "Transparency" not in sp:
                sp["Transparency"] = [0.0, False]
        elif target == "debye_scherrer":
            for k in ("Shift", "Transparency"):
                if k in sp:
                    sp[k][1] = False
                    if reset_inactive_values:
                        sp[k][0] = 0.0
            if "DisplaceX" not in sp:
                sp["DisplaceX"] = [0.0, False]

        ctrl["DiffractaGeometry"] = target
        self._safe_save_gpx()

    def set_sample_displacement(
        self,
        refine: bool,
        value: Optional[float] = None,
        geometry: Optional[str] = None,
    ) -> None:
        """Управляет уточнением смещения образца (по умолчанию выключено для ДРОН-8Т).

        В геометрии Bragg-Brentano GSAS-II использует параметр 'Shift' (мкм),
        в геометрии Debye-Scherrer — 'DisplaceX' (мкм).
        """
        self._require_project()
        sp = self.hist.SampleParameters
        if geometry is not None:
            if geometry not in ("Bragg-Brentano", "Debye-Scherrer"):
                raise ValueError("geometry должна быть 'Bragg-Brentano' или 'Debye-Scherrer'.")
            sp["Type"] = geometry

        active_key = self._get_displacement_key()
        other_key = "DisplaceX" if active_key == "Shift" else "Shift"

        # Гарантируем, что неиспользуемый геометрией ключ всегда выключен
        if other_key in sp:
            sp[other_key][1] = False

        if active_key not in sp:
            sp[active_key] = [0.0, False]
        if value is not None:
            sp[active_key][0] = float(value)
        sp[active_key][1] = bool(refine)

    def set_transparency(self, refine: bool, value: Optional[float] = None) -> None:
        """Управляет уточнением прозрачности образца (Transparency, геометрия Брэгга–Брентано)."""
        self._require_project()
        sp = self.hist.SampleParameters
        if "Transparency" not in sp:
            sp["Transparency"] = [0.0, False]
        if value is not None:
            sp["Transparency"][0] = float(value)
        sp["Transparency"][1] = bool(refine)

    def get_transparency(self) -> ParamValue:
        """Возвращает текущее значение и флаг уточнения Transparency."""
        self._require_project()
        sp = self.hist.SampleParameters
        entry = sp.get("Transparency", [0.0, False])
        return ParamValue(value=float(entry[0]), esd=None, refined=bool(entry[1]), var_name=f":{self.hist.id}:Transparency")

    def get_instrument_profile_flags(self) -> dict[str, bool]:
        """Возвращает флаги уточнения инструментального профиля U, V, W, X, Y."""
        self._require_project()
        inst = self.hist.InstrumentParameters
        return {k: bool(inst[k][2]) for k in ("U", "V", "W", "X", "Y") if k in inst}

    def set_instrument_profile_refinement(self, **flags: bool) -> None:
        """Управляет флагами уточнения инструментальных параметров U, V, W, X, Y.

        Внимание: при наличии откалиброванного .irf эти параметры обычно держат
        зафиксированными; ручное включение предназначено для калибровки прибора
        или работы без эталонного .irf.
        """
        self._require_project()
        inst = self.hist.InstrumentParameters
        allowed = {"U", "V", "W", "X", "Y"}
        for key, flag in flags.items():
            if key not in allowed:
                raise ValueError(f"Неизвестный инструментальный параметр профиля: {key!r}. Допустимы: U, V, W, X, Y.")
            if key in inst:
                inst[key][2] = bool(flag)

    def set_profile_refinement(
        self,
        phase_name: Optional[str] = None,
        refine_size: Optional[bool] = None,
        refine_mustrain: Optional[bool] = None,
        size_value: Optional[float] = None,
        mustrain_value: Optional[float] = None,
        refine_shl: Optional[bool] = None,
        shl_value: Optional[float] = None,
    ) -> None:
        """Управляет профилем образца (Size, Mustrain в HAP) и опционально асимметрией SH/L.

        Инструментальные U, V, W, X, Y из .irf остаются зафиксированными.
        """
        self._require_project()
        if refine_size is not None or size_value is not None or refine_mustrain is not None or mustrain_value is not None:
            for phase in self._resolve_target_phases(phase_name):
                hap = phase.data["Histograms"][self.hist.name]
                if refine_size is not None or size_value is not None:
                    size_cfg: dict[str, Any] = {
                        "type": "isotropic",
                        "refine": bool(refine_size) if refine_size is not None else bool(hap["Size"][2][0]),
                    }
                    if size_value is not None:
                        if size_value <= 0.0:
                            raise ValueError("Начальный размер ОКР (Size) должен быть > 0 мкм.")
                        size_cfg["value"] = float(size_value)
                    phase.set_HAP_refinements({"Size": size_cfg}, histograms=[self.hist])

                if refine_mustrain is not None or mustrain_value is not None:
                    if mustrain_value is not None:
                        if mustrain_value < 0.0:
                            raise ValueError("Микродеформации (Mustrain) должны быть >= 0.")
                        hap["Mustrain"][1][0] = float(mustrain_value)
                    phase.set_HAP_refinements(
                        {
                            "Mustrain": {
                                "type": "isotropic",
                                "refine": bool(refine_mustrain)
                                if refine_mustrain is not None
                                else bool(hap["Mustrain"][2][0]),
                            }
                        },
                        histograms=[self.hist],
                    )

        if shl_value is not None:
            self.hist.InstrumentParameters["SH/L"][1] = float(shl_value)
        if refine_shl is not None:
            self.hist.InstrumentParameters["SH/L"][2] = bool(refine_shl)

    def set_preferred_orientation(
        self,
        phase_name: Optional[str] = None,
        refine: bool = True,
        hkl: Optional[tuple[int, int, int]] = None,
        value: Optional[float] = None,
    ) -> None:
        """Настраивает модель преимущественной ориентации March-Dollase ('MD') для фазы."""
        for phase in self._resolve_target_phases(phase_name):
            hap = phase.data["Histograms"][self.hist.name]
            pref = hap["Pref.Ori."]
            pref[0] = "MD"
            if value is not None:
                if value <= 0.0:
                    raise ValueError("Коэффициент March-Dollase должен быть > 0.")
                pref[1] = float(value)
            if hkl is not None:
                if len(hkl) != 3 or all(int(v) == 0 for v in hkl):
                    raise ValueError(f"Некорректный вектор hkl для March-Dollase: {hkl}")
                pref[3] = [int(hkl[0]), int(hkl[1]), int(hkl[2])]
            pref[2] = bool(refine)

    @staticmethod
    def _ensure_atom_isotropic(atom: Any, cell: dict[str, float]) -> float:
        """Переводит атом в изотропное описание ADP ('I'), сохраняя эквивалентный Ueq."""
        cur_u = float(atom.data[atom.cia + 1])
        if atom.adp_flag == "A":
            ueq = _compute_ueq([float(v) for v in atom.ADP], cell)
            if not math.isfinite(ueq) or ueq <= 0.0:
                ueq = cur_u if cur_u > 0.0 else 0.025
            atom.data[atom.cia] = "I"
            atom.data[atom.cia + 1] = max(float(ueq), 0.002)
        elif not math.isfinite(cur_u) or cur_u <= 0.0:
            atom.data[atom.cia + 1] = 0.025
        return float(atom.data[atom.cia + 1])

    def clear_phase_uiso_constraints(self, phase_name: Optional[str] = None) -> int:
        """Удаляет созданные ограничения эквивалентности Equiv для AUiso указанной фазы."""
        self._require_project()
        constrs_data = self.gpx.data.get("Constraints", {}).get("data", {})
        phase_constrs = constrs_data.get("Phase")
        if not isinstance(phase_constrs, list) or not phase_constrs:
            return 0

        if phase_name is not None:
            target_ran_ids = {self._get_phase(phase_name).ranId}
        else:
            target_ran_ids = {p.ranId for p in self.gpx.phases()}

        kept: list[Any] = []
        removed = 0
        for constr in phase_constrs:
            is_target_auiso_equiv = False
            if isinstance(constr, list) and len(constr) >= 4 and constr[-1] == "e":
                terms = [t for t in constr[:-3] if isinstance(t, list) and len(t) == 2]
                if terms and all(
                    getattr(t[1], "name", "") == "AUiso"
                    and getattr(t[1], "phase", None) in target_ran_ids
                    for t in terms
                ):
                    is_target_auiso_equiv = True
            if is_target_auiso_equiv:
                removed += 1
            else:
                kept.append(constr)

        if removed:
            constrs_data["Phase"] = kept
        return removed

    def has_coupled_uiso_constraint(self, phase_name: str) -> bool:
        """Проверяет, активно ли для фазы связанное ограничение Equiv на U_iso."""
        self._require_project()
        target_ran_id = self._get_phase(phase_name).ranId
        phase_constrs = self.gpx.data.get("Constraints", {}).get("data", {}).get("Phase", [])
        for constr in phase_constrs:
            if isinstance(constr, list) and len(constr) >= 4 and constr[-1] == "e":
                terms = [t for t in constr[:-3] if isinstance(t, list) and len(t) == 2]
                if terms and all(
                    getattr(t[1], "name", "") == "AUiso"
                    and getattr(t[1], "phase", None) == target_ran_id
                    for t in terms
                ):
                    return True
        return False

    def _atom_in_uiso_constraint(self, phase: Any, atom_idx: int, atom: Any) -> bool:
        """Проверяет, входит ли конкретный атом в активное ограничение Equiv на AUiso."""
        phase_constrs = self.gpx.data.get("Constraints", {}).get("data", {}).get("Phase", [])
        if not isinstance(phase_constrs, list) or not phase_constrs:
            return False
        target_ran_id = phase.ranId
        expected_var = f"{int(phase.id)}::AUiso:{int(atom_idx)}"
        atom_ran_id = None
        try:
            atom_ran_id = atom.data[-1]
        except Exception:
            atom_ran_id = None

        for constr in phase_constrs:
            if not (isinstance(constr, list) and len(constr) >= 4 and constr[-1] == "e"):
                continue
            terms = [t for t in constr[:-3] if isinstance(t, list) and len(t) == 2]
            if not terms:
                continue
            for _, var_obj in terms:
                if getattr(var_obj, "name", "") != "AUiso":
                    continue
                if getattr(var_obj, "phase", None) != target_ran_id:
                    continue
                if (atom_ran_id is not None and getattr(var_obj, "atom", None) == atom_ran_id) or (
                    str(var_obj) == expected_var
                ):
                    return True
        return False

    def get_atoms(self, phase_name: Optional[str] = None) -> list[AtomInfo]:
        """Возвращает таблицу атомов фазы (label, element, x, y, z, frac, Uiso, Biso, ESD, флаги)."""
        phases = self._resolve_target_phases(phase_name)
        phase = phases[0]
        _, var_sigs, vary_list, cov_matrix, _ = self._extract_covariance_dicts()
        cov_block = self.gpx.data.get("Covariance", {}).get("data", {})
        dep_var_names = set((cov_block.get("depSigDict") or {}).keys())
        return self._extract_phase_atoms(
            phase,
            var_sigs,
            phase.get_cell(),
            vary_list=vary_list,
            cov_matrix=cov_matrix,
            dep_var_names=dep_var_names,
        )

    def set_atom_refinement(
        self,
        phase_name: str,
        atom_label: str,
        refine_xyz: bool = False,
        refine_u: bool = False,
        refine_frac: bool = False,
        convert_aniso_to_iso: bool = True,
    ) -> None:
        """Устанавливает флаги уточнения ('X', 'U', 'F') для конкретного атома фазы."""
        phase = self._get_phase(phase_name)
        atom_idx = -1
        atom = None
        for idx, cand in enumerate(phase.atoms()):
            if str(cand.label) == str(atom_label):
                atom_idx = idx
                atom = cand
                break
        if atom is None:
            raise EngineError(f"Атом {atom_label!r} не найден в фазе {phase_name!r}.")

        if refine_u and convert_aniso_to_iso and str(atom.adp_flag) == "A":
            self._ensure_atom_isotropic(atom, phase.get_cell())

        if not refine_u and self._atom_in_uiso_constraint(phase, atom_idx, atom):
            self.clear_phase_uiso_constraints(phase_name)

        flags = ""
        if refine_xyz:
            flags += "X"
        if refine_u:
            flags += "U"
        if refine_frac:
            flags += "F"
        atom.refinement_flags = flags if flags else " "

    def set_group_uiso_refinement(
        self,
        phase_name: str,
        refine_u: bool = True,
        elements: Optional[list[str]] = None,
        heavy_only: bool = False,
        coupled: bool = False,
    ) -> int:
        """Групповое включение/выключение флага U для атомов фазы.

        При `coupled=True` (истинный аналог B_overall) переводит выбранные атомы в
        изотропный режим и связывает их `AUiso` в единую переменную через `Equiv`-ограничение.
        """
        light_set = {"H", "D", "LI", "BE", "B", "C", "N", "O", "F"}
        elem_filter = {e.strip().upper() for e in elements} if elements else None

        phase = self._get_phase(phase_name)
        cell = phase.get_cell()
        self.clear_phase_uiso_constraints(phase_name)

        atoms_list = list(phase.atoms())
        matched_indices: list[int] = []
        for idx, atom in enumerate(atoms_list):
            m = re.match(r"^\s*([A-Za-z]{1,2})", str(atom.type or ""))
            elem = m.group(1).upper() if m else ""
            if elem_filter is not None and elem not in elem_filter:
                continue
            if heavy_only and elem in light_set:
                continue

            if refine_u:
                self._ensure_atom_isotropic(atom, cell)

            cur_flags = str(atom.refinement_flags or "").upper()
            has_x = "X" in cur_flags
            has_f = "F" in cur_flags
            new_flags = ("X" if has_x else "") + ("U" if refine_u else "") + ("F" if has_f else "")
            atom.refinement_flags = new_flags if new_flags else " "
            matched_indices.append(idx)

        if refine_u and coupled and len(matched_indices) >= 2:
            u_vals = [float(atoms_list[i].data[atoms_list[i].cia + 1]) for i in matched_indices]
            u_mean = max(float(np.mean(u_vals)), 0.005)
            for idx in matched_indices:
                atoms_list[idx].data[atoms_list[idx].cia + 1] = u_mean

            self._safe_save_gpx()
            varnames = [f"{int(phase.id)}::AUiso:{idx}" for idx in matched_indices]
            self.gpx.add_EquivConstr(varnames)
            self._safe_save_gpx()

        return len(matched_indices)

    def clear_all_atom_refinements(self, phase_name: str) -> None:
        """Снимает все флаги уточнения (X, U, F) и связанные U_iso ограничения выбранной фазы."""
        phase = self._get_phase(phase_name)
        self.clear_phase_uiso_constraints(phase_name)
        for atom in phase.atoms():
            atom.refinement_flags = " "

    # ------------------------------------------------------------------
    # История и откат (Undo / Checkpoints)
    # ------------------------------------------------------------------
    def _save_history_meta(self) -> None:
        """Сохраняет метаданные истории шагов в history/history_meta.json для восстановления сессии."""
        sample_name = (
            self.diffraction_data.sample_name
            if self.diffraction_data is not None
            else None
        )
        payload = {
            "session_name": self.session_name,
            "step_counter": int(self._step_counter),
            "mode": self._mode,
            "damping": float(self._damping),
            "refine_scale": bool(self._refine_scale),
            "sample_name": sample_name,
            "records": [
                {
                    "step_id": int(rec.step_id),
                    "description": rec.description,
                    "backup_file": rec.gpx_backup_path.name,
                    "timestamp": rec.timestamp,
                    "rwp": float(rec.rwp) if rec.rwp is not None else None,
                    "gof": float(rec.gof) if rec.gof is not None else None,
                    "varied_params": list(rec.varied_params),
                }
                for rec in self._history
            ],
        }
        tmp_meta_path = self.history_dir / "history_meta.tmp.json"
        tmp_meta_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_meta_path, self.history_meta_path)

    def _record_checkpoint(
        self,
        description: str,
        rwp: Optional[float] = None,
        gof: Optional[float] = None,
        varied_params: Optional[list[str]] = None,
    ) -> CheckpointRecord:
        """Сохраняет снимок текущего .gpx в history/step_XXX.gpx и добавляет запись в историю."""
        step_id = self._step_counter
        backup_path = self.history_dir / f"step_{step_id:03d}.gpx"
        self._safe_save_gpx()
        shutil.copy2(self.gpx_path, backup_path)

        record = CheckpointRecord(
            step_id=step_id,
            description=description,
            gpx_backup_path=backup_path,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            rwp=rwp,
            gof=gof,
            varied_params=list(varied_params or []),
        )
        self._history.append(record)
        self._step_counter += 1
        self._save_history_meta()
        return record

    def get_history(self) -> list[CheckpointRecord]:
        """Возвращает журнал шагов уточнения."""
        return list(self._history)

    def rollback(self, step_id: int) -> RefinementResult:
        """Восстанавливает проект .gpx из бэкапа step_id и полностью перезагружает состояние."""
        self._require_project()
        target = next((rec for rec in self._history if rec.step_id == step_id), None)
        if target is None:
            available = [rec.step_id for rec in self._history]
            raise EngineError(f"Шаг step_id={step_id} не найден в истории. Доступны: {available}")
        if not target.gpx_backup_path.exists() or target.gpx_backup_path.stat().st_size == 0:
            raise EngineError(f"Файл бэкапа отсутствует или поврежден: {target.gpx_backup_path}")

        self._restore_from_backup_file(target.gpx_backup_path)

        # Синхронизируем внутренний режим с восстановленным проектом
        any_lebail = any(
            p.data.get("Histograms", {}).get(self.hist.name, {}).get("LeBail", False)
            for p in self._hist_phases()
        )
        self._mode = "lebail" if any_lebail else "rietveld"
        self._needs_new_lebail_reset = False

        # Обрезаем историю после точки отката (удаляем будущие бэкапы)
        kept: list[CheckpointRecord] = []
        for rec in self._history:
            if rec.step_id <= step_id:
                kept.append(rec)
            else:
                if rec.gpx_backup_path.exists():
                    rec.gpx_backup_path.unlink(missing_ok=True)
        self._history = kept
        self._step_counter = step_id + 1
        (self.history_dir / self._IN_PROGRESS_BACKUP_NAME).unlink(missing_ok=True)
        for stale_pre in self.history_dir.glob("pre_step_*.gpx"):
            stale_pre.unlink(missing_ok=True)
        self._save_history_meta()

        return self.get_results(
            step_id=target.step_id,
            description=f"Откат к шагу {target.step_id}: {target.description}",
        )

    # ------------------------------------------------------------------
    # Запуск уточнения (GSAS-II)
    # ------------------------------------------------------------------
    def _needs_lebail_init(self) -> bool:
        """Проверяет, есть ли активные фазы в режиме Le Bail без инициализированного RefList или после смены режима/диапазона."""
        refl_lists = self.hist.data.get("Reflection Lists", {})
        has_active_lebail = False
        for p in self._hist_phases():
            hap = p.data.get("Histograms", {}).get(self.hist.name, {})
            if hap.get("Use", True) and hap.get("LeBail", False):
                has_active_lebail = True
                rl = refl_lists.get(p.name, {}).get("RefList")
                if rl is None or len(rl) == 0:
                    return True
        return bool(has_active_lebail and self._needs_new_lebail_reset)

    def extract_lebail_intensities(self, cycles: int = 10, reset_reflist: bool = False) -> str:
        """Выполняет циклы извлечения интенсивностей Le Bail (GSASIIstrMain.DoLeBail)."""
        self._require_project()
        with _GSAS_LOCK:
            ctrl = self._get_controls_data()
            if reset_reflist:
                ctrl["newLeBail"] = True
            self._safe_save_gpx()
            self.gpx.index_ids()

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                ok, info = self._g2strmain.DoLeBail(str(self.gpx_path), cycles=int(cycles))
            log_text = buf.getvalue()
            if not ok:
                raise RefinementError(f"Ошибка извлечения интенсивностей Le Bail: {info}", gsas_log=log_text)
            self.gpx.reload()
            self._get_controls_data()
            return log_text

    def run_refinement(
        self,
        description: str = "Уточнение",
        max_cycles: Optional[int] = None,
        correlation_threshold: float = 0.85,
        lebail_init_cycles: int = 15,
        damping: Optional[float] = None,
    ) -> RefinementResult:
        """Запускает реальный цикл уточнения GSAS-II с защитой бэкапом и проверкой ошибок."""
        self._require_project()
        if not self.get_phase_names(active_only=True):
            raise EngineError("Нет ни одной активной фазы для уточнения.")

        with _GSAS_LOCK:
            if max_cycles is not None:
                self.set_max_cycles(max_cycles)
            if damping is not None:
                self.set_damping(damping)
            else:
                # Переприменяем текущее демпфирование (GSAS-II сбрасывает Marquardt после цикла)
                self.set_damping(self._damping)

            # Строго соблюдаем политику Scale vs Phase Fraction перед каждым запуском
            self._enforce_scale_policy()

            # Сохраняем защитный бэкап текущего .gpx в единый временный файл (удаляется в finally)
            prev_history = list(self._history)
            prev_step_counter = int(self._step_counter)
            target_step_gpx = self.history_dir / f"step_{prev_step_counter:03d}.gpx"
            pre_backup = self.history_dir / self._IN_PROGRESS_BACKUP_NAME
            self._safe_save_gpx()
            shutil.copy2(self.gpx_path, pre_backup)

            combined_log_parts: list[str] = []
            try:
                # Если включен Le Bail, но RefList еще пуст или требуется сброс — инициализируем и извлекаем Fobs
                lebail_initialized = False
                if self._mode == "lebail" and self._needs_lebail_init():
                    combined_log_parts.append(
                        self.extract_lebail_intensities(cycles=lebail_init_cycles, reset_reflist=True)
                    )
                    self._needs_new_lebail_reset = False
                    lebail_initialized = True

                # Выполняем основной прогон GSASIIscriptable
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    self.gpx.do_refinements([{}])
                run_log = buf.getvalue()
                combined_log_parts.append(run_log)

                self._check_gsas_log_for_failure(run_log)

                # После первичной инициализации Le Bail делаем еще один проход извлечения Fobs + уточнения,
                # чтобы фон, ячейка и извлеченные интенсивности пришли в взаимное согласие
                if lebail_initialized:
                    combined_log_parts.append(
                        self.extract_lebail_intensities(cycles=lebail_init_cycles, reset_reflist=False)
                    )
                    buf2 = io.StringIO()
                    with contextlib.redirect_stdout(buf2), contextlib.redirect_stderr(buf2):
                        self.gpx.do_refinements([{}])
                    run_log2 = buf2.getvalue()
                    combined_log_parts.append(run_log2)
                    self._check_gsas_log_for_failure(run_log2)

                # Проверяем целостность файла и структуры проекта после прогона GSAS-II
                if (
                    not self.gpx_path.exists()
                    or self.gpx_path.stat().st_size == 0
                    or "Controls" not in self.gpx.data
                    or not self.gpx.histograms()
                ):
                    raise RefinementError(
                        "После завершения шага файл проекта .gpx оказался неполным; состояние восстановлено из бэкапа.",
                        gsas_log="\n".join(combined_log_parts),
                    )
                self.hist = self.gpx.histogram(0)
                # Сохраняем пользовательский коэффициент демпфирования (GSAS-II сбрасывает Marquardt на -3)
                ctrl = self._get_controls_data()
                ctrl["damping"] = self._damping
                ctrl["DiffractaRefineScale"] = self._refine_scale

                full_log = "\n".join(part for part in combined_log_parts if part)
                result = self.get_results(
                    step_id=self._step_counter,
                    description=description,
                    correlation_threshold=correlation_threshold,
                    gsas_log=full_log,
                )

                # Записываем шаг в историю (сохраняет step_XXX.gpx и history_meta.json атомарно)
                self._record_checkpoint(
                    description=description,
                    rwp=result.metrics.rwp,
                    gof=result.metrics.gof,
                    varied_params=list(result.all_refined_params.keys()),
                )
                return result

            except BaseException as exc:
                # Защита от любых исключений (включая StopException, OSError при записи истории и сбой get_results),
                # чтобы project.gpx и history/ оставались строго консистентными
                self._history = prev_history
                self._step_counter = prev_step_counter
                if target_step_gpx.exists():
                    target_step_gpx.unlink(missing_ok=True)
                if pre_backup.exists() and pre_backup.stat().st_size > 0:
                    try:
                        self._restore_from_backup_file(pre_backup)
                    except Exception:
                        pass
                try:
                    self._save_history_meta()
                except Exception:
                    pass
                if not isinstance(exc, Exception):
                    raise
                if isinstance(exc, RefinementError):
                    raise
                raise RefinementError(
                    f"Сбой уточнения GSAS-II на шаге '{description}': {exc}",
                    gsas_log="\n".join(combined_log_parts),
                ) from exc
            finally:
                pre_backup.unlink(missing_ok=True)

    @staticmethod
    def _check_gsas_log_for_failure(log_text: str) -> None:
        """Проверяет лог GSAS-II на критические ошибки уточнения (SVD, расходимость, NaN)."""
        failure_markers = (
            "**** ERROR: Refinement failed ****",
            "***** Refinement error *****",
            "SVD inversion failure",
            "Constraint error",
            "unable to evaluate initial objective function",
        )
        for marker in failure_markers:
            if marker in log_text:
                raise RefinementError(
                    f"GSAS-II сообщил об ошибке уточнения ({marker}). "
                    "Проверьте начальные значения параметров и отключите конфликтующие флаги.",
                    gsas_log=log_text,
                )

    # ------------------------------------------------------------------
    # Извлечение результатов, штрихов Брэгга, ESD и корреляций
    # ------------------------------------------------------------------
    def _extract_covariance_dicts(
        self,
    ) -> tuple[dict[str, float], dict[str, float], list[str], Optional[np.ndarray], dict[str, Any]]:
        cov_block = self.gpx.data.get("Covariance", {}).get("data", {})
        vary_list = list(cov_block.get("varyList", []) or [])
        raw_vars = cov_block.get("variables", [])
        raw_sigs = cov_block.get("sig", [])

        var_vals: dict[str, float] = {}
        var_sigs: dict[str, float] = {}
        if vary_list and hasattr(raw_vars, "__len__") and len(raw_vars) == len(vary_list):
            for name, val in zip(vary_list, raw_vars):
                var_vals[name] = float(val)
        if vary_list and hasattr(raw_sigs, "__len__") and len(raw_sigs) == len(vary_list):
            for name, sig in zip(vary_list, raw_sigs):
                var_sigs[name] = float(sig)

        dep_sig = cov_block.get("depSigDict", {}) or {}
        for name, pair in dep_sig.items():
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                var_vals.setdefault(name, float(pair[0]))
                var_sigs.setdefault(name, float(pair[1]))

        cov_matrix = cov_block.get("covMatrix")
        if cov_matrix is not None:
            cov_matrix = np.asarray(cov_matrix, dtype=np.float64)

        rvals = dict(cov_block.get("Rvals", {}) or {})
        return var_vals, var_sigs, vary_list, cov_matrix, rvals

    @staticmethod
    def _extract_high_correlations(
        vary_list: list[str],
        cov_matrix: Optional[np.ndarray],
        threshold: float = 0.85,
    ) -> list[CorrelationPair]:
        """Извлекает из ковариационной матрицы пары параметров с |r| > threshold."""
        if cov_matrix is None or cov_matrix.ndim != 2 or len(vary_list) < 2:
            return []
        n = min(len(vary_list), cov_matrix.shape[0], cov_matrix.shape[1])
        sub = cov_matrix[:n, :n]
        diag = np.diag(sub)
        pairs: list[CorrelationPair] = []
        for i in range(n):
            if diag[i] <= 0.0 or not np.isfinite(diag[i]):
                continue
            si = math.sqrt(float(diag[i]))
            for j in range(i + 1, n):
                if diag[j] <= 0.0 or not np.isfinite(diag[j]):
                    continue
                sj = math.sqrt(float(diag[j]))
                r = float(sub[i, j]) / (si * sj)
                if np.isfinite(r) and abs(r) > threshold:
                    pairs.append(CorrelationPair(var1=vary_list[i], var2=vary_list[j], correlation=r))
        pairs.sort(key=lambda item: abs(item.correlation), reverse=True)
        return pairs

    def _extract_phase_atoms(
        self,
        phase: Any,
        var_sigs: dict[str, float],
        cell_dict: Optional[dict[str, float]] = None,
        vary_list: Optional[list[str]] = None,
        cov_matrix: Optional[np.ndarray] = None,
        dep_var_names: Optional[set[str]] = None,
    ) -> list[AtomInfo]:
        cell = cell_dict or phase.get_cell()
        p_id = phase.id
        atoms_out: list[AtomInfo] = []
        for atom_idx, atom in enumerate(phase.atoms()):
            x, y, z = [float(c) for c in atom.coordinates]
            frac = float(atom.occupancy)
            adp_flag = str(atom.adp_flag)
            if adp_flag == "I":
                u_iso = float(atom.ADP)
                u_aniso = None
            else:
                u_aniso = [float(v) for v in atom.ADP]
                u_iso = _compute_ueq(u_aniso, cell)

            pfx = f"{p_id}::"
            u_iso_esd = var_sigs.get(f"{pfx}AUiso:{atom_idx}", var_sigs.get(f"{pfx}A{atom_idx}:Uiso"))
            if u_iso_esd is None and adp_flag == "A" and vary_list and cov_matrix is not None:
                u_var_names = [
                    f"{pfx}AU11:{atom_idx}",
                    f"{pfx}AU22:{atom_idx}",
                    f"{pfx}AU33:{atom_idx}",
                    f"{pfx}AU12:{atom_idx}",
                    f"{pfx}AU13:{atom_idx}",
                    f"{pfx}AU23:{atom_idx}",
                ]
                u_iso_esd = compute_ueq_esd_from_covariance(
                    cell=cell,
                    u_var_names=u_var_names,
                    vary_list=vary_list,
                    cov_matrix=cov_matrix,
                    dep_var_names=dep_var_names,
                )

            atoms_out.append(
                AtomInfo(
                    label=str(atom.label),
                    element=str(atom.type),
                    x=x,
                    y=y,
                    z=z,
                    frac=frac,
                    adp_type=adp_flag,
                    u_iso=u_iso,
                    b_iso=EIGHT_PI_SQ * u_iso,
                    u_aniso=u_aniso,
                    mult=int(atom.mult),
                    refine_flags=str(atom.refinement_flags).strip(),
                    x_esd=var_sigs.get(f"{pfx}dAx:{atom_idx}", var_sigs.get(f"{pfx}A{atom_idx}:x")),
                    y_esd=var_sigs.get(f"{pfx}dAy:{atom_idx}", var_sigs.get(f"{pfx}A{atom_idx}:y")),
                    z_esd=var_sigs.get(f"{pfx}dAz:{atom_idx}", var_sigs.get(f"{pfx}A{atom_idx}:z")),
                    frac_esd=var_sigs.get(f"{pfx}Afrac:{atom_idx}", var_sigs.get(f"{pfx}A{atom_idx}:frac")),
                    u_iso_esd=u_iso_esd,
                )
            )
        return atoms_out

    def _extract_phase_reflections(
        self,
        phase_name: str,
        limits: tuple[float, float],
        lebail: bool = False,
    ) -> list[BraggReflection]:
        refl_dict = self.hist.reflections()
        entry = refl_dict.get(phase_name)
        if not entry:
            return []
        ref_list = entry.get("RefList")
        if ref_list is None or len(ref_list) == 0:
            return []

        im = 1 if entry.get("Super") else 0
        lo, hi = limits
        reflections: list[BraggReflection] = []
        for row in ref_list:
            tth = float(row[5 + im])
            if not np.isfinite(tth) or tth < lo or tth > hi:
                continue
            f_obs_sq = (
                float(row[8 + im])
                if len(row) > 8 + im and np.isfinite(row[8 + im])
                else None
            )
            f_calc_sq = (
                None
                if lebail
                else (
                    float(row[9 + im])
                    if len(row) > 9 + im and np.isfinite(row[9 + im])
                    else None
                )
            )
            reflections.append(
                BraggReflection(
                    h=int(round(float(row[0]))),
                    k=int(round(float(row[1]))),
                    l=int(round(float(row[2]))),
                    mult=abs(int(round(float(row[3 + im])))),
                    d_spacing=float(row[4 + im]),
                    two_theta=tth,
                    f_obs_sq=f_obs_sq,
                    f_calc_sq=f_calc_sq,
                )
            )
        reflections.sort(key=lambda r: r.two_theta)
        return reflections

    def preview_phase_reflections(
        self,
        limits: Optional[tuple[float, float]] = None,
        active_only: bool = True,
    ) -> dict[str, list[BraggReflection]]:
        """Рассчитывает допустимые штрихи Брэгга hkl, d, 2θ для фаз ДО запуска уточнения.

        Не изменяет модель .gpx, не сохраняет файл и не создаёт шаг в истории Undo.
        """
        self._require_project()
        if limits is not None:
            lo, hi = float(limits[0]), float(limits[1])
        else:
            lo = float(self.hist.Limits("lower"))
            hi = float(self.hist.Limits("upper"))

        inst = self.hist.InstrumentParameters
        rad = self.get_radiation_info()
        lam1 = rad.get("lambda1")
        if lam1 is None or lam1 <= 0:
            return {}

        zero_entry = inst.get("Zero")
        zero_val = float(zero_entry[1]) if zero_entry is not None else 0.0

        from GSASII import GSASIIlattice as G2lat
        from GSASII import GSASIIspc as G2spc

        tth_max_eff = min(max(hi + 1.5, 5.0), 178.0)
        dmin = float(lam1) / (2.0 * math.sin(math.radians(tth_max_eff / 2.0)))

        out: dict[str, list[BraggReflection]] = {}
        for phase in self._hist_phases():
            hap = phase.data.get("Histograms", {}).get(self.hist.name, {})
            if active_only and not hap.get("Use", True):
                continue

            general = phase.data.get("General", {})
            cell_raw = general.get("Cell")
            sg_data = general.get("SGData")
            if not cell_raw or not sg_data or len(cell_raw) < 7:
                out[phase.name] = []
                continue

            cell_params = [float(v) for v in cell_raw[1:7]]
            a_tensor = G2lat.cell2A(cell_params)
            hkls = G2lat.GenHLaue(dmin, sg_data, a_tensor)

            reflections: list[BraggReflection] = []
            for row in hkls:
                h_i = int(round(float(row[0])))
                k_i = int(round(float(row[1])))
                l_i = int(round(float(row[2])))
                d_val = float(row[3])
                if d_val <= 0.0 or not math.isfinite(d_val):
                    continue

                ext, mul, _, _ = G2spc.GenHKLf([h_i, k_i, l_i], sg_data)
                if ext:
                    continue
                mult = int(mul) * 2

                pos = float("nan")
                try:
                    pos = float(G2lat.Dsp2pos(inst, d_val))
                except Exception:
                    pos = float("nan")
                if not math.isfinite(pos):
                    s = float(lam1) / (2.0 * d_val)
                    if 0.0 < s < 1.0:
                        pos = float(2.0 * math.degrees(math.asin(s)) + zero_val)

                if math.isfinite(pos) and lo <= pos <= hi:
                    reflections.append(
                        BraggReflection(
                            h=h_i,
                            k=k_i,
                            l=l_i,
                            mult=mult,
                            d_spacing=d_val,
                            two_theta=pos,
                        )
                    )

            reflections.sort(key=lambda r: r.two_theta)
            out[phase.name] = reflections

        return out

    def _compute_weight_fractions_pct(
        self,
        active_phases: list[Any],
    ) -> tuple[dict[str, tuple[Optional[float], Optional[float]]], Optional[str]]:
        """Возвращает ({phase_name: (wt_pct, wt_esd_pct)}, qpa_error).

        Строго честный расчёт QPA:
        - В режиме Le Bail (если хотя бы одна активная фаза в Le Bail) QPA не определён -> (None, None), error=None.
        - При невалидных/неположительных масштабах, отсутствующей массе ячейки или сбое
          ComputeMassFracs() возвращает (None, None) и диагностическую причину (без фабрикации 50/50%).
        """
        if not active_phases:
            return {}, None

        any_lebail = self._mode == "lebail" or any(
            bool(p.data.get("Histograms", {}).get(self.hist.name, {}).get("LeBail", False))
            for p in active_phases
        )
        if any_lebail:
            return {p.name: (None, None) for p in active_phases}, None

        empty_qpa: dict[str, tuple[Optional[float], Optional[float]]] = {
            p.name: (None, None) for p in active_phases
        }

        if len(active_phases) == 1:
            p0 = active_phases[0]
            hap0 = p0.data.get("Histograms", {}).get(self.hist.name, {})
            hap_scale0 = float(hap0.get("Scale", [1.0, False])[0])
            hist_scale0 = float(self.hist.SampleParameters.get("Scale", [1.0, False])[0])
            if not (math.isfinite(hap_scale0) and hap_scale0 > 0.0 and math.isfinite(hist_scale0) and hist_scale0 > 0.0):
                return (
                    empty_qpa,
                    f"Некорректный масштаб единственной фазы «{p0.name}» "
                    f"(HAP Scale={hap_scale0}, Hist Scale={hist_scale0}); расчёт QPA невозможен.",
                )
            return {p0.name: (100.0, 0.0)}, None

        # Многофазный Ритвельд (>= 2 активных фаз): проверяем физичность масштабов и масс ячеек
        total_weighted_mass = 0.0
        for p in active_phases:
            hap = p.data.get("Histograms", {}).get(self.hist.name, {})
            raw_scale = hap.get("Scale", [None, False])[0]
            if raw_scale is None or not math.isfinite(float(raw_scale)) or float(raw_scale) <= 0.0:
                return (
                    empty_qpa,
                    f"Неположительный или неконечный фазовый масштаб (HAP Scale = {raw_scale}) "
                    f"для фазы «{p.name}»; расчёт массовых долей QPA невозможен.",
                )
            raw_mass = p.data.get("General", {}).get("Mass")
            if raw_mass is None or not math.isfinite(float(raw_mass)) or float(raw_mass) <= 0.0:
                return (
                    empty_qpa,
                    f"Отсутствует или некорректна масса элементарной ячейки (General['Mass'] = {raw_mass}) "
                    f"для фазы «{p.name}»; расчёт массовых долей QPA невозможен.",
                )
            total_weighted_mass += float(raw_scale) * float(raw_mass)

        if not math.isfinite(total_weighted_mass) or total_weighted_mass <= 0.0:
            return (
                empty_qpa,
                "Суммарная взвешенная масса активных фаз ≤ 0; расчёт массовых долей QPA невозможен.",
            )

        # Получаем точные массовые доли с ESD через официальный метод GSAS-II
        try:
            mass_fracs = self.hist.ComputeMassFracs()
        except Exception as exc:
            return (
                empty_qpa,
                f"Сбой расчёта массовых долей GSAS-II (ComputeMassFracs): {exc}",
            )

        if not isinstance(mass_fracs, dict) or not mass_fracs:
            return (
                empty_qpa,
                "GSAS-II ComputeMassFracs() не вернул массовые доли фаз (ковариационная матрица не рассчитана или вырождена).",
            )

        parsed: dict[str, tuple[Optional[float], Optional[float]]] = {}
        total_frac = 0.0
        for p in active_phases:
            entry = mass_fracs.get(p.name)
            if not isinstance(entry, (tuple, list)) or len(entry) < 2:
                return (
                    empty_qpa,
                    f"В ответе ComputeMassFracs() отсутствует фаза «{p.name}»; расчёт QPA невозможен.",
                )
            val_f = float(entry[0])
            su_f = float(entry[1])
            if not math.isfinite(val_f) or val_f < 0.0 or val_f > 1.0001:
                return (
                    empty_qpa,
                    f"ComputeMassFracs() вернул невалидную долю ({val_f}) для фазы «{p.name}».",
                )
            if not math.isfinite(su_f) or su_f < 0.0:
                return (
                    empty_qpa,
                    f"ComputeMassFracs() вернул невалидную погрешность ({su_f}) для фазы «{p.name}».",
                )
            total_frac += val_f
            parsed[p.name] = (val_f * 100.0, su_f * 100.0)

        if not math.isfinite(total_frac) or total_frac <= 0.0:
            return (
                empty_qpa,
                "Суммарная массовая доля из ComputeMassFracs() ≤ 0; расчёт QPA невозможен.",
            )
        return parsed, None

    def get_ui_flags_snapshot(self) -> dict[str, Any]:
        """Лёгкий срез текущих флагов и скаляров для UI-сайдбара без тяжёлого get_results().

        Не извлекает кривые, рефлексы, атомы, QPA и ковариационную матрицу O(P^2).
        """
        self._require_project()
        inst = self.hist.InstrumentParameters
        sp = self.hist.SampleParameters

        zero_entry = inst.get("Zero", [0.0, 0.0, False])
        shl_entry = inst.get("SH/L", [0.002, 0.002, False])
        disp_key = self._get_displacement_key()
        disp_entry = sp.get(disp_key, [0.0, False])
        transp_entry = sp.get("Transparency", [0.0, False])

        phases_info: dict[str, dict[str, Any]] = {}
        for p in self._hist_phases():
            hap = p.data.get("Histograms", {}).get(self.hist.name, {})
            size_entry = hap.get("Size", ["isotropic", [1.0, 1.0, 1.0], [False, False, False]])
            ms_entry = hap.get("Mustrain", ["isotropic", [1000.0, 1000.0, 1.0], [False, False, False]])
            pref_entry = hap.get("Pref.Ori.", ["MD", 1.0, False, [0, 0, 1]])
            md_hkl_raw = pref_entry[3] if len(pref_entry) > 3 else [0, 0, 1]
            phases_info[p.name] = {
                "active": bool(hap.get("Use", True)),
                "cell_refined": bool(p.data.get("General", {}).get("Cell", [False])[0]),
                "size_value": float(size_entry[1][0]),
                "size_refined": bool(size_entry[2][0]),
                "mustrain_value": float(ms_entry[1][0]),
                "mustrain_refined": bool(ms_entry[2][0]),
                "march_dollase_value": float(pref_entry[1]),
                "march_dollase_refined": bool(pref_entry[2]),
                "march_dollase_hkl": (int(md_hkl_raw[0]), int(md_hkl_raw[1]), int(md_hkl_raw[2])),
            }

        return {
            "zero": {"value": float(zero_entry[1]), "refined": bool(zero_entry[2])},
            "sample_displacement_key": disp_key,
            "sample_displacement": {"value": float(disp_entry[0]), "refined": bool(disp_entry[1])},
            "transparency": {"value": float(transp_entry[0]), "refined": bool(transp_entry[1])},
            "sh_l": {"value": float(shl_entry[1]), "refined": bool(shl_entry[2])},
            "phases": phases_info,
        }

    def get_results(
        self,
        step_id: Optional[int] = None,
        description: str = "",
        correlation_threshold: float = 0.85,
        gsas_log: str = "",
    ) -> RefinementResult:
        """Извлекает полный набор данных, метрик, ESD, штрихов Брэгга и корреляций из .gpx."""
        self._require_project()

        lo = float(self.hist.Limits("lower"))
        hi = float(self.hist.Limits("upper"))
        limits = (lo, hi)

        x_all = np.asarray(np.ma.getdata(self.hist.getdata("X")), dtype=np.float64)
        y_obs_all = np.asarray(np.ma.getdata(self.hist.getdata("Yobs")), dtype=np.float64)
        y_calc_all = np.asarray(np.ma.getdata(self.hist.getdata("Ycalc")), dtype=np.float64)
        y_bkg_all = np.asarray(np.ma.getdata(self.hist.getdata("Background")), dtype=np.float64)
        try:
            y_weight_all = np.asarray(np.ma.getdata(self.hist.getdata("Yweight")), dtype=np.float64)
        except Exception:
            y_weight_all = None

        mask = (x_all >= lo) & (x_all <= hi)
        two_theta = x_all[mask]
        y_obs = y_obs_all[mask]
        y_calc = y_calc_all[mask]
        y_bkg = y_bkg_all[mask]
        y_diff = y_obs - y_calc
        y_weight = y_weight_all[mask] if (y_weight_all is not None and y_weight_all.size == x_all.size) else None

        var_vals, var_sigs, vary_list, cov_matrix, rvals = self._extract_covariance_dicts()
        cov_block = self.gpx.data.get("Covariance", {}).get("data", {})
        dep_var_names = set((cov_block.get("depSigDict") or {}).keys())
        residuals = self.hist.residuals or {}

        rwp = rvals.get("Rwp", residuals.get("wR"))
        rp = residuals.get("R")
        gof = rvals.get("GOF")
        rexp_raw = residuals.get("wRmin")
        if (
            len(self.gpx.histograms()) == 1
            and rwp is not None
            and gof is not None
            and math.isfinite(float(rwp))
            and math.isfinite(float(gof))
            and float(gof) > 0.0
        ):
            rexp: Optional[float] = float(rwp) / float(gof)
        else:
            rexp = float(rexp_raw) if (rexp_raw is not None and math.isfinite(float(rexp_raw))) else None
        chi2 = (float(gof) ** 2) if gof is not None else None
        chisq_total = rvals.get("chisq")

        max_shift_esd: Optional[float] = None
        last_shifts = rvals.get("lastShifts") or {}
        shift_ratios: list[float] = []
        if isinstance(last_shifts, dict) and var_sigs:
            for v_name, sh_val in last_shifts.items():
                sig_val = var_sigs.get(v_name)
                if (
                    sig_val is not None
                    and math.isfinite(float(sig_val))
                    and float(sig_val) > 0.0
                    and sh_val is not None
                    and math.isfinite(float(sh_val))
                ):
                    shift_ratios.append(abs(float(sh_val)) / float(sig_val))
        if shift_ratios:
            max_shift_esd = float(max(shift_ratios))

        cum_raw = rvals.get("Max shft/sig")
        cumulative_shift_esd = (
            abs(float(cum_raw))
            if (cum_raw is not None and math.isfinite(float(cum_raw)))
            else None
        )

        metrics = FitMetrics(
            rwp=float(rwp) if rwp is not None else None,
            rp=float(rp) if rp is not None else None,
            rexp=float(rexp) if rexp is not None else None,
            gof=float(gof) if gof is not None else None,
            chi2=chi2,
            chisq_total=float(chisq_total) if chisq_total is not None else None,
            n_obs=int(rvals.get("Nobs", two_theta.size)),
            n_vars=int(rvals.get("Nvars", len(vary_list))),
            converged=bool(rvals.get("converged", False)),
            max_shift_esd=max_shift_esd,
            cumulative_shift_esd=cumulative_shift_esd,
        )

        h_id = self.hist.id
        hfx = f":{h_id}:"
        inst = self.hist.InstrumentParameters
        sp = self.hist.SampleParameters

        zero_var = f"{hfx}Zero"
        zero_param = ParamValue(
            value=float(inst["Zero"][1]),
            esd=var_sigs.get(zero_var),
            refined=bool(inst["Zero"][2]),
            var_name=zero_var,
        )

        disp_key = self._get_displacement_key()
        disp_var = f"{hfx}{disp_key}"
        disp_entry = sp.get(disp_key, [0.0, False])
        disp_param = ParamValue(
            value=float(disp_entry[0]),
            esd=var_sigs.get(disp_var),
            refined=bool(disp_entry[1]),
            var_name=disp_var,
        )

        shl_var = f"{hfx}SH/L"
        shl_param = ParamValue(
            value=float(inst["SH/L"][1]),
            esd=var_sigs.get(shl_var),
            refined=bool(inst["SH/L"][2]),
            var_name=shl_var,
        )

        scale_var = f"{hfx}Scale"
        hist_scale_param = ParamValue(
            value=float(sp["Scale"][0]),
            esd=var_sigs.get(scale_var),
            refined=bool(sp["Scale"][1]),
            var_name=scale_var,
        )

        all_phases = self._hist_phases()
        active_phases = [
            p
            for p in all_phases
            if p.data.get("Histograms", {}).get(self.hist.name, {}).get("Use", True)
        ]
        wt_map, qpa_error = self._compute_weight_fractions_pct(active_phases)

        phases_out: dict[str, PhaseResults] = {}
        for p in all_phases:
            hap = p.data.get("Histograms", {}).get(self.hist.name, {})
            p_id = int(p.id)
            phfx = f"{p_id}:{h_id}:"
            active = bool(hap.get("Use", True))
            lebail = bool(hap.get("LeBail", False))
            phase_is_lebail = lebail or (self._mode == "lebail")

            cell_vals, cell_esds = p.get_cell_and_esd()
            cell_refined = bool(p.data["General"]["Cell"][0])
            sg_data = p.data["General"].get("SGData", {})
            sp_grp = str(sg_data.get("SpGrp", ""))
            laue = str(sg_data.get("SGLaue", ""))

            esds_dict = cell_esds if isinstance(cell_esds, dict) else {}
            has_any_cell_esd = any(
                esds_dict.get(k) is not None
                and math.isfinite(float(esds_dict[k]))
                and float(esds_dict[k]) > 0.0
                for k in ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma", "volume")
            )

            def _cell_pv(key: str, fixed_angle_if_no_cov: bool = False) -> ParamValue:
                val = float(cell_vals[key])
                if not cell_refined:
                    return ParamValue(val, None, False)
                raw_esd = esds_dict.get(key)
                if has_any_cell_esd:
                    if raw_esd is not None:
                        esd_f = float(raw_esd)
                        if math.isfinite(esd_f) and esd_f > 0.0:
                            return ParamValue(val, esd_f, True)
                    return ParamValue(val, None, False)
                return ParamValue(val, None, False if fixed_angle_if_no_cov else True)

            ortho_angles_fixed = are_cell_angles_symmetry_fixed(
                laue=laue,
                alpha=float(cell_vals["angle_alpha"]),
                beta=float(cell_vals["angle_beta"]),
                gamma=float(cell_vals["angle_gamma"]),
                space_group=sp_grp,
            )

            cell_params = CellParameters(
                a=_cell_pv("length_a"),
                b=_cell_pv("length_b"),
                c=_cell_pv("length_c"),
                alpha=_cell_pv("angle_alpha", fixed_angle_if_no_cov=ortho_angles_fixed),
                beta=_cell_pv("angle_beta", fixed_angle_if_no_cov=ortho_angles_fixed),
                gamma=_cell_pv("angle_gamma", fixed_angle_if_no_cov=ortho_angles_fixed),
                volume=_cell_pv("volume"),
                space_group=sp_grp,
                crystal_system=laue,
                is_refined=cell_refined,
            )

            hap_scale_var = f"{phfx}Scale"
            hap_scale_entry = hap.get("Scale", [1.0, False])
            hap_scale = ParamValue(
                value=float(hap_scale_entry[0]),
                esd=var_sigs.get(hap_scale_var),
                refined=bool(hap_scale_entry[1]),
                var_name=hap_scale_var,
            )

            size_var = f"{phfx}Size;i"
            size_entry = hap.get("Size", ["isotropic", [1.0, 1.0, 1.0], [False, False, False]])
            size_param = ParamValue(
                value=float(size_entry[1][0]),
                esd=var_sigs.get(size_var),
                refined=bool(size_entry[2][0]),
                var_name=size_var,
            )

            mustrain_var = f"{phfx}Mustrain;i"
            mustrain_entry = hap.get("Mustrain", ["isotropic", [1000.0, 1000.0, 1.0], [False, False, False]])
            mustrain_param = ParamValue(
                value=float(mustrain_entry[1][0]),
                esd=var_sigs.get(mustrain_var),
                refined=bool(mustrain_entry[2][0]),
                var_name=mustrain_var,
            )

            md_var = f"{phfx}MD"
            pref_entry = hap.get("Pref.Ori.", ["MD", 1.0, False, [0, 0, 1]])
            md_hkl_raw = pref_entry[3] if len(pref_entry) > 3 else [0, 0, 1]
            md_param = ParamValue(
                value=float(pref_entry[1]),
                esd=var_sigs.get(md_var),
                refined=bool(pref_entry[2]),
                var_name=md_var,
            )

            wt_val, wt_esd = wt_map.get(p.name, (None, None))
            if phase_is_lebail:
                rf_val = None
                rf2_val = None
            else:
                raw_rf = residuals.get(f"{phfx}Rf")
                raw_rf2 = residuals.get(f"{phfx}Rf^2")
                rf_val = float(raw_rf) if (raw_rf is not None and math.isfinite(float(raw_rf))) else None
                rf2_val = float(raw_rf2) if (raw_rf2 is not None and math.isfinite(float(raw_rf2))) else None
            atoms = self._extract_phase_atoms(
                p,
                var_sigs,
                cell_vals,
                vary_list=vary_list,
                cov_matrix=cov_matrix,
                dep_var_names=dep_var_names,
            )
            reflections = (
                self._extract_phase_reflections(p.name, limits, lebail=phase_is_lebail)
                if active
                else []
            )

            phases_out[p.name] = PhaseResults(
                name=p.name,
                phase_id=p_id,
                space_group=sp_grp,
                active=active,
                lebail=lebail,
                cell=cell_params,
                weight_fraction_pct=wt_val,
                weight_fraction_esd_pct=wt_esd,
                hap_scale=hap_scale,
                size=size_param,
                mustrain=mustrain_param,
                march_dollase=md_param,
                march_dollase_hkl=(int(md_hkl_raw[0]), int(md_hkl_raw[1]), int(md_hkl_raw[2])),
                atoms=atoms,
                reflections=reflections,
                rf=rf_val,
                rf2=rf2_val,
            )

        high_corrs = self._extract_high_correlations(vary_list, cov_matrix, threshold=correlation_threshold)
        all_refined = {
            name: ParamValue(value=var_vals[name], esd=var_sigs.get(name), refined=True, var_name=name)
            for name in vary_list
            if name in var_vals
        }

        transp_var = f"{hfx}Transparency"
        transp_entry = sp.get("Transparency", [0.0, False])
        transp_param = ParamValue(
            value=float(transp_entry[0]),
            esd=var_sigs.get(transp_var),
            refined=bool(transp_entry[1]),
            var_name=transp_var,
        )

        excluded_regions = self.get_excluded_regions()
        inst_prof_flags = self.get_instrument_profile_flags()
        is_frac_counts = bool(self.diffraction_data.is_fractional_counts) if self.diffraction_data is not None else False
        noise_var_ratio = self.diffraction_data.noise_variance_ratio if self.diffraction_data is not None else None
        has_expl_esd = bool(
            self.diffraction_data is not None
            and self.diffraction_data.esd is not None
            and self.diffraction_data.source_format in ("xye", "dat_xye", "dat_gsas_bank")
        )

        return RefinementResult(
            step_id=self._step_counter if step_id is None else int(step_id),
            description=description,
            mode=self._mode,
            metrics=metrics,
            two_theta=two_theta,
            y_obs=y_obs,
            y_calc=y_calc,
            y_bkg=y_bkg,
            y_diff=y_diff,
            limits=limits,
            zero=zero_param,
            sample_displacement=disp_param,
            sample_displacement_key=disp_key,
            sh_l=shl_param,
            histogram_scale=hist_scale_param,
            phases=phases_out,
            high_correlations=high_corrs,
            all_refined_params=all_refined,
            gsas_log=gsas_log,
            excluded_regions=excluded_regions,
            transparency=transp_param,
            instrument_profile_flags=inst_prof_flags,
            damping=self.get_damping(),
            qpa_error=qpa_error,
            y_weight=y_weight,
            is_fractional_counts=is_frac_counts,
            noise_variance_ratio=noise_var_ratio,
            has_explicit_esd=has_expl_esd,
        )

    def export_gpx_path(self, save: bool = False) -> Path:
        """Возвращает путь к текущему реальному проекту .gpx (без принудительной перезаписи, если save=False)."""
        self._require_project()
        if save or not self.gpx_path.exists() or self.gpx_path.stat().st_size == 0:
            self._safe_save_gpx()
        return self.gpx_path


# Удобный псевдоним
RietveldEngine = RietveldSession
