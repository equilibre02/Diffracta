"""Регрессионные тесты Этапа 14 (Волна 1 стабилизации перед v1.1.0).

Проверяют каждый пункт Этапа 14 исключительно в `tmp_path` (без записи в рабочий `workspace/`):
- P0-01: монохроматическое излучение (Cu Kα1, λ₂=0/None/≈λ₁) без подстановки Kα2 + синхронизация отчёта;
- P0-02: строгое разделение Le Bail и Ритвельда (rf=rf2=f_calc_sq=QPA=None, без atoms_*/refined_*.cif);
- P0-03: честный QPA без фабрикации 50/50% при сбое ComputeMassFracs / масштабе <=0 / массе <=0;
- P0-04: защита от рассинхрона результатов (rp_result_stale) и блокировка экспорта до пересчёта;
- P0-05: кириллические имена сессий (транслитерация + SHA-1) и staging-загрузка load_gpx / load_data;
- P0-06: атомарные бэкапы (.tmp_backup + SHA-256) и верификация restore_backup до удаления;
- P0-07: GSAS CONST STD (8-символьные поля I2+I6) и отказ от слепой эвристики FullProf INS=1;
- P0-08: валидация URL (HTTPS + GitHub allowlist), отказ от zipball_url, обязательный SHA-256,
         лимиты скачивания/ZIP-бомб, проверка блокировки файлов, отложенная замена update.bat.new;
- P0-09: атомарный load_data при ошибке .irf и гварды пустых массивов в графиках;
- P1-02: честный max_shift_esd строго по lastShifts / sigma без подмешивания кумулятивного Max shft/sig;
- UX-01: ввод «Начальный SH/L» на Шаге 3 (ui/sidebar.py);
- UX-02: мягкое неблокирующее предупреждение для фаз в группе P 1 с > 50 атомами.
"""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if os.name == "nt":
    _lib_bin = Path(sys.prefix) / "Library" / "bin"
    if _lib_bin.exists():
        _cur_path = os.environ.get("PATH", "")
        if str(_lib_bin) not in _cur_path.split(os.pathsep):
            os.environ["PATH"] = str(_lib_bin) + os.pathsep + _cur_path

from streamlit.testing.v1 import AppTest

import scripts.apply_update as apply_update_mod
from core.diagnostics import DiagnosticSeverity, analyze_refinement
from core.dron_parser import (
    DEFAULT_INSTRUMENTS_DIR,
    DEFAULT_SAMPLES_DIR,
    DiffractionData,
    RadiationMetadata,
    convert_irf_to_instprm,
    create_default_instprm,
    parse_dat,
)
from core.exporter import (
    build_atoms_rows,
    build_export_bundle_artifacts,
    build_publication_figure,
    build_summary_rows,
    export_analysis_report_html,
    export_analysis_report_markdown,
)
from core.gsas_engine import (
    FitMetrics,
    ParamValue,
    RefinementResult,
    RietveldSession,
    _sanitize_session_name,
    is_p1_large_atom_model,
)
from core.updater import check_for_updates, is_allowed_github_url
from ui.plots import build_diffraction_figure, build_raw_diffraction_figure

SI_CIF = """data_Si_stage14
_chemical_formula_sum            'Si'
_space_group_name_H-M_alt        'F d -3 m'
_space_group_IT_number           227
_cell_length_a                   5.4310
_cell_length_b                   5.4310
_cell_length_c                   5.4310
_cell_angle_alpha                90.0
_cell_angle_beta                 90.0
_cell_angle_gamma                90.0
_cell_volume                     160.19
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Si1 Si 0.125 0.125 0.125 1.0 0.006
"""


def _make_p1_large_cif(path: Path, n_atoms: int = 55) -> Path:
    lines = [
        "data_P1_computed",
        "_chemical_formula_sum            'C55'",
        "_space_group_name_H-M_alt        'P 1'",
        "_space_group_IT_number           1",
        "_cell_length_a                   12.0",
        "_cell_length_b                   12.0",
        "_cell_length_c                   12.0",
        "_cell_angle_alpha                90.0",
        "_cell_angle_beta                 90.0",
        "_cell_angle_gamma                90.0",
        "_cell_volume                     1728.0",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
        "_atom_site_U_iso_or_equiv",
    ]
    for idx in range(n_atoms):
        fx = (0.05 + (idx % 5) * 0.18) % 0.95
        fy = (0.07 + ((idx // 5) % 5) * 0.18) % 0.95
        fz = (0.09 + (idx // 25) * 0.25) % 0.95
        lines.append(f"C{idx + 1} C {fx:.4f} {fy:.4f} {fz:.4f} 1.0 0.025")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_mock_install(install_dir: Path, version: str = "1.0.0", env_schema: int = 1) -> dict[str, bytes]:
    (install_dir / "core").mkdir(parents=True, exist_ok=True)
    (install_dir / "ui").mkdir(parents=True, exist_ok=True)
    (install_dir / "env").mkdir(parents=True, exist_ok=True)
    (install_dir / "workspace" / "lab_sess").mkdir(parents=True, exist_ok=True)
    (install_dir / "data").mkdir(parents=True, exist_ok=True)

    (install_dir / "core" / "__init__.py").write_text("", encoding="utf-8")
    (install_dir / "core" / "version.py").write_text(
        f'APP_NAME: str = "Diffracta"\n'
        f'APP_VERSION: str = "{version}"\n'
        f"ENV_SCHEMA_VERSION: int = {env_schema}\n",
        encoding="utf-8",
    )
    (install_dir / "ui" / "__init__.py").write_text("", encoding="utf-8")
    (install_dir / "ui" / "styles.py").write_text(f'VER = "{version}"\n', encoding="utf-8")
    (install_dir / "app.py").write_text('from core.version import APP_VERSION\n', encoding="utf-8")
    (install_dir / "update.bat").write_bytes(b"@echo off\r\necho old update.bat\r\n")

    protected = {
        "env/keep.bin": b"KEEP_ENV",
        "workspace/lab_sess/project.gpx": b"KEEP_GPX",
        "data/lab.irf": b"! keep",
    }
    for rel, raw in protected.items():
        (install_dir / rel).write_bytes(raw)
    return protected


def _make_update_zip(zip_path: Path, version: str = "1.1.0", include_bat: bool = True) -> Path:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("core/__init__.py", "")
        zf.writestr(
            "core/version.py",
            f'APP_NAME: str = "Diffracta"\nAPP_VERSION: str = "{version}"\nENV_SCHEMA_VERSION: int = 1\n',
        )
        zf.writestr("ui/__init__.py", "")
        zf.writestr("ui/styles.py", f'VER = "{version}"\n')
        zf.writestr("app.py", "from core.version import APP_VERSION\n")
        if include_bat:
            zf.writestr("update.bat", "@echo off\r\necho NEW update.bat\r\n")
    return zip_path


class _FakeResp:
    def __init__(self, data: bytes, url: str = "https://github.com/example/diffracta/releases/download/v1.1.0/AppCode.zip", headers: dict[str, str] | None = None) -> None:
        self._buf = io.BytesIO(data)
        self._url = url
        self.headers = headers or {}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def geturl(self) -> str:
        return self._url

    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


# ---------------------------------------------------------------------------
# P0-01: Монохроматическое излучение Cu Kα1
# ---------------------------------------------------------------------------
def test_p0_01_monochromatic_radiation(tmp_path: Path) -> None:
    rad_zero = RadiationMetadata(lambda1=1.54060, lambda2=0.0)
    assert rad_zero.monochromatic is True
    assert rad_zero.lambda2 is None and rad_zero.ratio is None

    rad_same = RadiationMetadata(lambda1=1.54060, lambda2=1.54060, ratio=0.5)
    assert rad_same.monochromatic is True
    assert rad_same.lambda2 is None

    irf_path = DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf"
    conv = convert_irf_to_instprm(
        irf_path=irf_path,
        workspace_dir=tmp_path / "irf_mono",
        radiation_override=RadiationMetadata(lambda1=1.54060, lambda2=None, monochromatic=True),
    )
    inst_txt = conv.output_path.read_text(encoding="ascii")
    assert "Lam:1.5406" in inst_txt
    assert "Lam1:" not in inst_txt
    assert "Lam2:" not in inst_txt
    assert "I(L2)/I(L1):" not in inst_txt

    def_prm = create_default_instprm(
        workspace_dir=tmp_path / "def_mono",
        radiation_override=RadiationMetadata(lambda1=1.54060, lambda2=0.0, monochromatic=True),
        use_instruments_dir=False,
    )
    assert def_prm.output_path is not None
    def_txt = def_prm.output_path.read_text(encoding="ascii")
    assert "Lam:1.5406" in def_txt
    assert "Lam2:" not in def_txt

    # Живая проверка GSAS-II: InstrumentParameters, отчёты HTML/MD и summary
    sess = RietveldSession("p0_01_mono", workspace_root=tmp_path)
    sess.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=irf_path,
        max_cycles=5,
        radiation_override=RadiationMetadata(lambda1=1.54060, lambda2=None, monochromatic=True),
    )
    inst = sess.hist.InstrumentParameters
    assert "Lam" in inst
    assert "Lam2" not in inst
    assert "I(L2)/I(L1)" not in inst

    rad_info = sess.get_radiation_info()
    assert rad_info["lambda1"] is not None and math.isclose(rad_info["lambda1"], 1.54060, abs_tol=1e-5)
    assert rad_info["lambda2"] is None
    assert rad_info["ratio"] is None

    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess.set_background(n_coeffs=6, refine=True)
    sess.set_scale_refinement(True)
    res = sess.run_refinement("Монохроматический тест", max_cycles=5)

    rows = build_summary_rows(res, radiation=sess.diffraction_data.radiation)
    rad_params = {r.parameter for r in rows if r.section == "Излучение"}
    assert "Lambda (монохром.)" in rad_params
    assert "Lambda2" not in rad_params

    rep_md = export_analysis_report_markdown(sess, res)
    assert "монохроматическое" in rep_md
    assert "λ₂" not in rep_md
    rep_html = export_analysis_report_html(sess, res).decode("utf-8")
    assert "монохроматическое" in rep_html
    assert "λ₂" not in rep_html


# ---------------------------------------------------------------------------
# P0-02: Строгое разделение Le Bail и Ритвельда
# ---------------------------------------------------------------------------
def test_p0_02_lebail_strict_separation(tmp_path: Path) -> None:
    sess = RietveldSession("p0_02_lebail", workspace_root=tmp_path)
    sess.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=6,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess.set_mode("lebail")
    sess.set_background(n_coeffs=6, refine=True)
    sess.set_cell_refinement(True)
    res = sess.run_refinement("Le Bail проверка", max_cycles=6)

    assert res.mode == "lebail"
    ph = res.phases["ZIF-8"]
    assert ph.lebail is True
    assert ph.rf is None
    assert ph.rf2 is None
    assert ph.weight_fraction_pct is None
    assert ph.weight_fraction_esd_pct is None
    assert len(ph.reflections) > 0
    assert all(r.f_calc_sq is None for r in ph.reflections)
    assert build_atoms_rows(res) == []

    # Проверка ZIP-пакета: никаких atoms_* и refined_*.cif в Le Bail!
    artifacts = build_export_bundle_artifacts(sess, res)
    assert artifacts["cifs"] == {}
    assert artifacts["atoms_csv"] == b""
    assert artifacts["atoms_tex"] == b""
    with zipfile.ZipFile(io.BytesIO(artifacts["zip"]), "r") as zf:
        names = set(zf.namelist())
    assert "summary.md" in names and "report.html" in names and "project.gpx" in names
    assert not any(n.startswith("atoms_") for n in names), f"Лишние atoms_* в Le Bail ZIP: {names}"
    assert not any(n.endswith(".cif") for n in names), f"Лишние .cif в Le Bail ZIP: {names}"
    assert "Le Bail" in artifacts["md"].decode("utf-8")
    assert "Le Bail" in artifacts["report_html"].decode("utf-8")

    # Смешанный проект: если хотя бы 1 активная фаза в Le Bail -> QPA=None для всех фаз
    si_path = tmp_path / "Si.cif"
    si_path.write_text(SI_CIF, encoding="utf-8")
    sess.set_mode("rietveld")
    sess.add_phase(si_path, name="Si")
    sess.gpx.phases()[0].set_refinements({"LeBail": True})
    mixed_res = sess.get_results()
    assert mixed_res.phases["ZIF-8"].weight_fraction_pct is None
    assert mixed_res.phases["Si"].weight_fraction_pct is None


# ---------------------------------------------------------------------------
# P0-03: Честный QPA без фабрикации 50/50%
# ---------------------------------------------------------------------------
def test_p0_03_honest_qpa_no_fabrication(tmp_path: Path) -> None:
    si_path = tmp_path / "Si.cif"
    si_path.write_text(SI_CIF, encoding="utf-8")

    sess = RietveldSession("p0_03_qpa", workspace_root=tmp_path)
    sess.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=5,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess.add_phase(si_path, name="Si")
    sess.set_background(n_coeffs=6, refine=True)
    sess.run_refinement("2-фазный QPA старт", max_cycles=5)

    # 1) Сбой ComputeMassFracs() -> (None, None) + qpa_error + Критик ERROR QPA_UNAVAILABLE
    with patch.object(sess.hist, "ComputeMassFracs", side_effect=RuntimeError("singular matrix")):
        res_fail = sess.get_results()
    assert res_fail.phases["ZIF-8"].weight_fraction_pct is None
    assert res_fail.phases["Si"].weight_fraction_pct is None
    assert res_fail.qpa_error is not None and "ComputeMassFracs" in res_fail.qpa_error
    issues_fail = analyze_refinement(res_fail)
    assert any(i.code == "QPA_UNAVAILABLE" and i.severity == DiagnosticSeverity.ERROR for i in issues_fail)

    # 2) Нулевой / отрицательный масштаб HAP Scale -> (None, None), никакой фабрикации 50/50%
    p_si = next(p for p in sess.gpx.phases() if p.name == "Si")
    orig_scale = p_si.data["Histograms"][sess.hist.name]["Scale"][0]
    p_si.data["Histograms"][sess.hist.name]["Scale"][0] = 0.0
    res_zero_scale = sess.get_results()
    assert res_zero_scale.phases["ZIF-8"].weight_fraction_pct is None
    assert res_zero_scale.phases["Si"].weight_fraction_pct is None
    assert res_zero_scale.qpa_error is not None
    p_si.data["Histograms"][sess.hist.name]["Scale"][0] = orig_scale

    # 3) Отсутствующая масса ячейки General["Mass"] -> (None, None), без подстановки 1.0
    orig_mass = p_si.data["General"].pop("Mass", None)
    try:
        res_no_mass = sess.get_results()
        assert res_no_mass.phases["ZIF-8"].weight_fraction_pct is None
        assert res_no_mass.phases["Si"].weight_fraction_pct is None
        assert res_no_mass.qpa_error is not None and "Mass" in res_no_mass.qpa_error
    finally:
        if orig_mass is not None:
            p_si.data["General"]["Mass"] = orig_mass


# ---------------------------------------------------------------------------
# P0-04: Защита от рассинхрона результатов и экспорта (rp_result_stale)
# ---------------------------------------------------------------------------
def test_p0_04_stale_result_blocks_export(tmp_path: Path) -> None:
    sess = RietveldSession("p0_04_stale", workspace_root=tmp_path)
    sess.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=5,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess.set_background(n_coeffs=6, refine=True)
    sess.set_scale_refinement(True)
    res = sess.run_refinement("Базовый шаг", max_cycles=5)

    with patch.dict(os.environ, {"DIFFRACTA_GITHUB_REPO": ""}, clear=False):
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
        at.run()
        assert not at.exception

        at.session_state["rp_session"] = sess
        at.session_state["rp_session_name"] = sess.session_name
        at.session_state["rp_result"] = res
        at.session_state["rp_issues"] = analyze_refinement(res)
        at.session_state["rp_result_stale"] = False
        at.session_state["rp_export_cache"] = {"png": b"old", "zip": b"old", "dpi": 300, "svg": b"", "csv": b"", "tex": b"", "gpx": b"", "cifs": {}}
        at.run()
        assert not at.exception
        assert at.session_state["rp_result_stale"] is False

        # Переходим на Шаг 2 и меняем чекбокс Zero-shift -> модель мутирована -> rp_result_stale = True!
        at.sidebar.radio(key="wizard_step").set_value("2. Фазы и ячейка").run()
        assert not at.exception
        v = at.session_state["rp_state_version"]
        at.sidebar.checkbox(key=f"chk_zero_v{v}").set_value(True).run()
        assert not at.exception
        assert at.session_state["rp_result_stale"] is True
        assert at.session_state["rp_export_cache"] is None
        assert at.session_state["rp_quick_report_cache"] is None
        assert any("устарели" in w.value or "изменены" in w.value for w in at.warning)

        # На Шаге 5 кнопка подготовки экспорта заблокирована!
        at.sidebar.radio(key="wizard_step").set_value("5. Экспорт для статьи").run()
        assert not at.exception
        prep_btn = at.sidebar.button(key="btn_prepare_export")
        assert prep_btn.disabled is True

        # После запуска уточнения rp_result_stale сбрасывается в False и экспорт разблокируется!
        at.sidebar.button(key="btn_run_refinement").click().run()
        assert not at.exception
        assert at.session_state["rp_result_stale"] is False
        assert at.sidebar.button(key="btn_prepare_export").disabled is False


# ---------------------------------------------------------------------------
# P0-05: Безопасные кириллические имена сессий и staging-загрузка
# ---------------------------------------------------------------------------
def test_p0_05_cyrillic_session_names_and_staging_load(tmp_path: Path) -> None:
    # 1) Чистые латинские имена не меняются (100% обратная совместимость)
    assert _sanitize_session_name("stage2_rietveld") == "stage2_rietveld"
    assert _sanitize_session_name("ui_session") == "ui_session"
    assert _sanitize_session_name("ZIF-8_31") == "ZIF-8_31"

    # 2) Кириллица транслитерируется + стабильный SHA-1 суффикс без коллизий и идемпотентно
    s_quartz = _sanitize_session_name("Кварц")
    s_gypsum = _sanitize_session_name("Гипс")
    s_sample1 = _sanitize_session_name("Проба 1")
    s_bkg1 = _sanitize_session_name("Фон 1")
    assert s_quartz != s_gypsum
    assert s_sample1 != s_bkg1
    assert s_quartz.isascii() and s_gypsum.isascii()
    assert _sanitize_session_name(s_quartz) == s_quartz
    assert _sanitize_session_name(s_sample1) == s_sample1

    # 3) Staging в load_gpx() и load_data(): битый файл не уничтожает рабочую сессию!
    sess = RietveldSession("Кварц", workspace_root=tmp_path)
    sess.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=5,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess.set_background(n_coeffs=6, refine=True)
    sess.run_refinement("Рабочий шаг", max_cycles=4)

    orig_gpx_bytes = sess.gpx_path.read_bytes()
    orig_hist_files = sorted(p.name for p in sess.history_dir.glob("*.gpx"))
    orig_pts = sess.diffraction_data.num_points
    assert len(orig_hist_files) >= 2

    corrupt_gpx = tmp_path / "corrupt.gpx"
    corrupt_gpx.write_bytes(b"NOT_A_VALID_GPX_BINARY_GARBAGE" * 100)
    with pytest.raises(Exception):
        sess.load_gpx(corrupt_gpx, copy_into_session=True)

    assert sess.gpx_path.read_bytes() == orig_gpx_bytes
    assert sorted(p.name for p in sess.history_dir.glob("*.gpx")) == orig_hist_files
    assert sess.diffraction_data is not None and sess.diffraction_data.num_points == orig_pts
    assert sess.hist is not None

    bad_irf = tmp_path / "bad_prof.irf"
    bad_irf.write_text("! IRESO=1\nWAVE 1.5406 1.5444 0.5\nPROF 12 0 0 0\n0.01 -0.01 0.02\n", encoding="utf-8")
    with pytest.raises(ValueError):
        sess.load_data(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt", irf_path=bad_irf)

    assert sess.gpx_path.read_bytes() == orig_gpx_bytes
    assert sorted(p.name for p in sess.history_dir.glob("*.gpx")) == orig_hist_files
    assert sess.hist is not None


# ---------------------------------------------------------------------------
# P0-06: Атомарные бэкапы и верифицированный restore_backup
# ---------------------------------------------------------------------------
def test_p0_06_atomic_backups_and_verified_restore(tmp_path: Path) -> None:
    install_dir = tmp_path / "Diffracta_P0_06"
    _make_mock_install(install_dir, version="1.0.0")

    bdir = apply_update_mod.create_backup(install_dir, old_version="1.0.0")
    meta = json.loads((bdir / "backup_meta.json").read_text(encoding="utf-8"))
    assert "file_hashes" in meta and "core/version.py" in meta["file_hashes"]
    assert set(apply_update_mod.REQUIRED_BACKUP_MARKERS).issubset(set(meta["required_markers"]))

    # _list_backups игнорирует .tmp_* и неполные каталоги без backup_meta.json / без ui/
    backup_root = install_dir / apply_update_mod.BACKUP_DIR_NAME
    (backup_root / ".tmp_backup_aborted_123").mkdir()
    incomplete = backup_root / "v1.0.0_20990101_000000_000000"
    (incomplete / "core").mkdir(parents=True)
    listed = apply_update_mod._list_backups(install_dir)
    assert listed == [bdir]

    # Сбой во время create_backup() не оставляет новых .tmp_* каталогов
    tmp_before = {p.name for p in backup_root.iterdir() if p.name.startswith(".tmp_")}
    with patch.object(shutil, "copytree", side_effect=OSError("No space left on device")):
        with pytest.raises(OSError):
            apply_update_mod.create_backup(install_dir, old_version="1.0.0")
    tmp_after = {p.name for p in backup_root.iterdir() if p.name.startswith(".tmp_")}
    assert tmp_after == tmp_before

    # Повреждение файла внутри бэкапа -> restore_backup падает ДО удаления целевых core/ и ui/
    target_ver_before = (install_dir / "core" / "version.py").read_bytes()
    target_ui_before = (install_dir / "ui" / "styles.py").read_bytes()
    (bdir / "core" / "version.py").write_text("# CORRUPTED\n", encoding="utf-8")
    with pytest.raises(apply_update_mod.UpdateError, match="SHA-256"):
        apply_update_mod.restore_backup(install_dir, bdir)

    assert (install_dir / "core" / "version.py").read_bytes() == target_ver_before
    assert (install_dir / "ui" / "styles.py").read_bytes() == target_ui_before
    assert (install_dir / "app.py").is_file()


# ---------------------------------------------------------------------------
# P0-07: Парсеры GSAS CONST STD (I2, I6) и отказ от слепого FullProf INS=1
# ---------------------------------------------------------------------------
def test_p0_07_gsas_std_and_fullprof_ins1(tmp_path: Path) -> None:
    # 1) GSAS STD с явными I2=1 и 6-символьными интенсивностями (пример из аудита)
    p_std1 = tmp_path / "gsas_std_i2.dat"
    p_std1.write_text(
        "Title GSAS STD\n"
        "BANK 1  3  1 CONST 1000 5.0 0 0 STD\n"
        " 1  1200 1  1300 1  1400\n",
        encoding="utf-8",
    )
    d1 = parse_dat(p_std1)
    assert d1.source_format == "dat_gsas_bank"
    assert d1.num_points == 3
    assert np.allclose(d1.intensity, [1200.0, 1300.0, 1400.0])
    assert np.allclose(d1.two_theta, [10.0, 10.05, 10.10])
    assert d1.esd is None

    # 2) GSAS STD с весами I2 > 1 -> дисперсия I / N_det
    p_std_w = tmp_path / "gsas_std_weighted.dat"
    p_std_w.write_text(
        "BANK 1  3  1 CONST 1000 5.0 0 0 STD\n"
        " 4  1200 2  1300 1  1400\n",
        encoding="utf-8",
    )
    dw = parse_dat(p_std_w)
    assert dw.num_points == 3
    assert np.allclose(dw.intensity, [1200.0, 1300.0, 1400.0])
    assert dw.esd is not None
    assert np.allclose(dw.esd, [math.sqrt(300.0), math.sqrt(650.0), math.sqrt(1400.0)])

    # 3) GSAS STD с пробельным I2
    p_std_blank = tmp_path / "gsas_std_blank_i2.dat"
    p_std_blank.write_text(
        "BANK 1  5  1 CONST 1000 2.0 0 0 STD\n"
        "     100     120     140     130     110\n",
        encoding="utf-8",
    )
    db = parse_dat(p_std_blank)
    assert db.num_points == 5 and db.esd is None
    assert np.allclose(db.intensity, [100.0, 120.0, 140.0, 130.0, 110.0])

    # 4) FullProf INS=1 (пары N_det, I_avg) НЕ искажает спектр в I=[1,2,3,4], а честно бросает ValueError
    p_ins1 = tmp_path / "fp_ins1.dat"
    p_ins1.write_text(
        "10.00 0.05 10.15\n"
        "1 100  2 120  3 150  4 160\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="INS=1"):
        parse_dat(p_ins1)


# ---------------------------------------------------------------------------
# P0-08: Безопасность апдейтера, zip-bomb, SHA-256 и отложенная замена update.bat
# ---------------------------------------------------------------------------
def test_p0_08_updater_security_and_deferred_bat(tmp_path: Path) -> None:
    # 1) Валидация URL
    assert is_allowed_github_url("https://github.com/equilibre02/Diffracta/releases/tag/v1.0.0") is True
    assert is_allowed_github_url("https://objects.githubusercontent.com/file.zip") is True
    assert is_allowed_github_url("https://release-assets.githubusercontent.com/file.zip") is True
    for bad_url in (
        "http://github.com/equilibre02/Diffracta",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://evil.example/AppCode.zip",
        "https://user:pass@github.com/a.zip",
        "",
    ):
        assert is_allowed_github_url(bad_url) is False, f"URL {bad_url!r} должен быть отклонён!"

    # 2) Отсутствие fallback на zipball_url и отсев опасных URL в check_for_updates()
    evil_payload = {
        "tag_name": "v1.2.0",
        "html_url": "javascript:alert(1)",
        "zipball_url": "https://api.github.com/repos/example/diffracta/zipball/v1.2.0",
        "assets": [
            {"name": "Diffracta-v1.2.0-AppCode.zip", "browser_download_url": "http://evil.example/AppCode.zip"},
            {"name": "SHA256SUMS.txt", "browser_download_url": "file:///etc/passwd"},
        ],
    }
    with patch.object(
        urllib.request,
        "urlopen",
        return_value=_FakeResp(
            json.dumps(evil_payload).encode("utf-8"),
            url="https://api.github.com/repos/example/diffracta/releases/latest",
        ),
    ):
        res_upd = check_for_updates(repo="example/diffracta", current_version="1.0.0")
    assert res_upd.code_asset_url is None
    assert res_upd.checksums_url is None
    assert res_upd.release_url == "https://github.com/example/diffracta/releases/latest"

    # 3) _download_file: запрет не-GitHub URL, запрет редиректа на чужой хост, лимит размера
    with pytest.raises(apply_update_mod.UpdateError):
        apply_update_mod._download_file("file:///etc/passwd", tmp_path / "x", user_agent="test")

    with patch.object(
        urllib.request,
        "urlopen",
        return_value=_FakeResp(b"abc", url="https://evil.example/hijacked.zip"),
    ):
        with pytest.raises(apply_update_mod.UpdateError, match="Редирект"):
            apply_update_mod._download_file(
                "https://github.com/example/diffracta/releases/download/v1.1.0/AppCode.zip",
                tmp_path / "redir.zip",
                user_agent="test",
            )

    with patch.object(
        urllib.request,
        "urlopen",
        return_value=_FakeResp(b"X" * 2048, url="https://objects.githubusercontent.com/big.zip"),
    ):
        with pytest.raises(apply_update_mod.UpdateError, match="размер"):
            apply_update_mod._download_file(
                "https://github.com/example/diffracta/releases/download/v1.1.0/AppCode.zip",
                tmp_path / "big.zip",
                user_agent="test",
                max_bytes=512,
            )

    # 4) Защита от zip-bomb (число файлов и распакованный размер)
    bomb_zip = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("app.py", "a" * 4096)
    with pytest.raises(apply_update_mod.UpdateError, match="zip-бомба"):
        apply_update_mod._safe_extract_zip(bomb_zip, tmp_path / "bomb_out", max_uncompressed_bytes=1024)

    # 5) Сетевой путь main() обязан требовать SHA256SUMS.txt!
    install_dir = tmp_path / "Diffracta_Net"
    _make_mock_install(install_dir, version="1.0.0")
    no_csum_info = apply_update_mod.UpdateCheckResult(
        status="update_available",
        current_version="1.0.0",
        latest_version="1.1.0",
        release_url="https://github.com/example/diffracta/releases/tag/v1.1.0",
        code_asset_url="https://github.com/example/diffracta/releases/download/v1.1.0/Diffracta-v1.1.0-AppCode.zip",
        checksums_url=None,
    )
    with patch.object(apply_update_mod, "check_for_updates", return_value=no_csum_info):
        rc_no_csum = apply_update_mod.main(
            ["--repo", "example/diffracta", "--target-dir", str(install_dir), "--python", sys.executable, "--yes"]
        )
    assert rc_no_csum != 0

    # 6) Отложенная замена update.bat -> update.bat.new при defer_self_bat=True
    upd_zip = _make_update_zip(tmp_path / "Diffracta-v1.1.0-AppCode.zip", version="1.1.0", include_bat=True)
    old_bat_bytes = (install_dir / "update.bat").read_bytes()
    apply_update_mod.apply_update_from_archive(
        archive_path=upd_zip,
        target_dir=install_dir,
        python_exe=Path(sys.executable),
        defer_self_bat=True,
    )
    assert (install_dir / "update.bat").read_bytes() == old_bat_bytes
    assert (install_dir / "update.bat.new").is_file()
    assert b"NEW update.bat" in (install_dir / "update.bat.new").read_bytes()


# ---------------------------------------------------------------------------
# P0-09: Атомарный load_data и гварды пустых массивов
# ---------------------------------------------------------------------------
def test_p0_09_atomic_load_data_and_empty_array_guards(tmp_path: Path) -> None:
    sess = RietveldSession("p0_09_atomic", workspace_root=tmp_path)
    bad_irf = tmp_path / "invalid_prof12.irf"
    bad_irf.write_text("! IRESO=1\nWAVE 1.5406 1.5444 0.5\nPROF 12 0 0 0\n0.01 -0.01 0.02\n", encoding="utf-8")

    with pytest.raises(ValueError):
        sess.load_data(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt", irf_path=bad_irf)

    # Сессия не должна оказаться в полуразрушенном состоянии (diffraction_data != None, hist == None)
    assert sess.diffraction_data is None
    assert sess.gpx is None
    assert sess.hist is None

    # Гварды пустых массивов в Plotly и Matplotlib (ValueError вместо IndexError)
    empty = np.array([], dtype=np.float64)
    p0 = ParamValue(0.0, None, False)
    empty_res = RefinementResult(
        step_id=1,
        description="empty",
        mode="rietveld",
        metrics=FitMetrics(),
        two_theta=empty,
        y_obs=empty,
        y_calc=empty,
        y_bkg=empty,
        y_diff=empty,
        limits=(10.0, 20.0),
        zero=p0,
        sample_displacement=p0,
        sample_displacement_key="Shift",
        sh_l=p0,
        histogram_scale=p0,
    )
    with pytest.raises(ValueError):
        build_diffraction_figure(empty_res)
    with pytest.raises(ValueError):
        build_publication_figure(empty_res)

    empty_raw = DiffractionData(
        source_path=tmp_path / "empty.xy",
        source_format="xy",
        encoding="utf-8",
        two_theta=empty,
        intensity=empty,
    )
    with pytest.raises(ValueError):
        build_raw_diffraction_figure(empty_raw)


# ---------------------------------------------------------------------------
# P1-02: Честный max_shift_esd строго по последнему циклу (lastShifts / sigma)
# ---------------------------------------------------------------------------
def test_p1_02_max_shift_esd_uses_last_cycle_only(tmp_path: Path) -> None:
    sess = RietveldSession("p1_02_shift", workspace_root=tmp_path)
    sess.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=15,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess.set_background(n_coeffs=6, refine=True)
    sess.set_scale_refinement(True)
    res = sess.run_refinement("Сошедшийся шаг 1", max_cycles=15)

    assert res.metrics.converged is True
    assert res.metrics.max_shift_esd is not None
    assert res.metrics.max_shift_esd <= 0.1, (
        f"На сошедшемся шаге max_shift_esd={res.metrics.max_shift_esd} не должен смешиваться "
        f"с кумулятивным cumulative_shift_esd={res.metrics.cumulative_shift_esd}"
    )
    # Кумулятивный сдвиг при этом сохранён отдельно (обычно >> 1 на первом шаге)
    assert res.metrics.cumulative_shift_esd is not None and res.metrics.cumulative_shift_esd > 0.1
    issues = analyze_refinement(res)
    assert not any(i.code == "NOT_CONVERGED" for i in issues)


# ---------------------------------------------------------------------------
# UX-01: Ввод «Начальный SH/L» на Шаге 3
# ---------------------------------------------------------------------------
def test_ux_01_initial_shl_input_and_engine(tmp_path: Path) -> None:
    sess = RietveldSession("ux_01_shl", workspace_root=tmp_path)
    sess.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=5,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")

    with patch.dict(os.environ, {"DIFFRACTA_GITHUB_REPO": ""}, clear=False):
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
        at.run()
        at.session_state["rp_session"] = sess
        at.session_state["rp_session_name"] = sess.session_name
        at.run()

        at.sidebar.radio(key="wizard_step").set_value("3. Профиль пиков").run()
        assert not at.exception
        v = at.session_state["rp_state_version"]
        shl_widget = at.sidebar.number_input(key=f"num_shl_v{v}")
        assert shl_widget.label == "Начальный SH/L"
        shl_widget.set_value(0.0350).run()
        assert not at.exception
        assert math.isclose(float(sess.hist.InstrumentParameters["SH/L"][1]), 0.0350, abs_tol=1e-5)


# ---------------------------------------------------------------------------
# UX-02: Мягкое неблокирующее предупреждение для P 1 с > 50 атомами
# ---------------------------------------------------------------------------
def test_ux_02_p1_large_atom_cif_soft_warning(tmp_path: Path) -> None:
    assert is_p1_large_atom_model("P 1", 55) is True
    assert is_p1_large_atom_model("P1", 51) is True
    assert is_p1_large_atom_model("P 1", 50) is False
    assert is_p1_large_atom_model("I -4 3 m", 120) is False

    p1_cif = _make_p1_large_cif(tmp_path / "raspa_mof_p1.cif", n_atoms=55)
    sess = RietveldSession("ux_02_p1", workspace_root=tmp_path)
    sess.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=3,
    )
    # Загрузка НЕ блокируется
    pname = sess.add_phase(p1_cif, name="RASPA_P1")
    assert pname == "RASPA_P1"
    warns = sess.get_phase_warnings("RASPA_P1")
    assert len(warns) == 1 and "55" in warns[0] and "P 1" in warns[0]

    # Критик выдаёт мягкое предупреждение P1_LARGE_ATOM_MODEL
    issues = analyze_refinement(sess.get_results())
    assert any(
        i.code == "P1_LARGE_ATOM_MODEL" and i.severity == DiagnosticSeverity.WARNING
        for i in issues
    )

    # Нормальный симметричный CIF не вызывает предупреждения
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    assert sess.get_phase_warnings("ZIF-8") == []
