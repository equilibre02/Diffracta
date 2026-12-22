"""Автотест верификации Этапа 7 (Diffracta).

Проверяет на реальном GSASIIscriptable и AppTest:
1. Открытие/восстановление сохраненных сессий (`load_existing_session`, `load_gpx`, `history_meta.json`, Undo).
2. Прозрачность сходимости (`Max shft/sig`), предупреждение `NOT_CONVERGED`, структурные факторы
   `R_F` / `R_F^2`, карточку справочника `max_shift_esd`.
3. Исправленные атомные ESD в `get_atoms()`, экспорт `atoms_*.csv/md/tex` (в т.ч. в ZIP),
   и связанный групповой `U_iso` через механизм `Equiv` ограничений (`add_EquivConstr`).
4. Расширенный парсер `.irf` (`NPROF=5` pseudo-Voigt TCH-проекция + понятные ошибки TOF/неподдерживаемых режимов).
5. Сквозной сценарий UI в `AppTest`: открытие существующей сессии из `workspace/`, пересчет Критика и `Undo`.
"""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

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

from core.diagnostics import DiagnosticSeverity, analyze_refinement, humanize_gsas_param
from core.dron_parser import (
    DEFAULT_INSTRUMENTS_DIR,
    DEFAULT_SAMPLES_DIR,
    convert_irf_to_instprm,
    parse_fullprof_irf,
)
from core.exporter import (
    build_atoms_rows,
    build_summary_rows,
    export_article_bundle,
    export_atoms_csv,
    export_atoms_latex,
    export_atoms_markdown,
)
from core.glossary import get_glossary_entry
from core.gsas_engine import RietveldSession, list_saved_sessions, load_gsasii_scriptable
from ui.sidebar import resolve_workspace_dir


def _check_session_persistence_and_reopen(work_dir: Path) -> None:
    print("\n[1] Проверка сохранения и повторного открытия сессии .gpx + истории Undo:")
    sess_name = "stage7_persist_src"
    sess_dir = work_dir / sess_name
    if sess_dir.exists():
        shutil.rmtree(sess_dir)

    sess = RietveldSession(sess_name, workspace_root=work_dir)
    sess.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=8,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess.set_background(n_coeffs=8, refine=True)
    sess.set_scale_refinement(True)
    r1 = sess.run_refinement("Шаг 1: Фон + Scale", damping=0.2)

    sess.set_cell_refinement(True)
    sess.set_zero_shift(True)
    r2 = sess.run_refinement("Шаг 2: + Ячейка + Zero", damping=0.2)

    assert sess.history_meta_path.exists(), "Не создан history/history_meta.json!"
    meta = json.loads(sess.history_meta_path.read_text(encoding="utf-8"))
    assert len(meta["records"]) == 3
    assert sess_name in list_saved_sessions(work_dir)

    # Повторно открываем сессию в совершенно новом объекте RietveldSession
    reopened = RietveldSession(workspace_root=work_dir)
    res_loaded = reopened.load_existing_session(sess_name)
    assert res_loaded is not None
    assert math.isclose(res_loaded.metrics.rwp, r2.metrics.rwp, abs_tol=1e-6)
    assert reopened.diffraction_data is not None and reopened.diffraction_data.num_points == 5195
    assert abs(reopened.get_damping() - 0.2) < 1e-6

    hist_loaded = reopened.get_history()
    assert len(hist_loaded) == 3
    assert hist_loaded[1].description == "Шаг 1: Фон + Scale"
    assert hist_loaded[2].description == "Шаг 2: + Ячейка + Zero"

    # Откат в восстановленной сессии к Шагу 1
    rolled = reopened.rollback(1)
    assert math.isclose(rolled.metrics.rwp, r1.metrics.rwp, abs_tol=1e-6)
    assert len(reopened.get_history()) == 2

    # Восстанавливаем 2-й шаг в stage7_persist_src для последующего теста AppTest
    sess.load_existing_session(sess_name)  # проверяем импорт копии без history
    ext_dir = work_dir / "stage7_external_import"
    if ext_dir.exists():
        shutil.rmtree(ext_dir)
    ext_sess = RietveldSession("stage7_external_import", workspace_root=work_dir)
    ext_res = ext_sess.load_gpx(r1.step_id and sess.history_dir / "step_001.gpx", copy_into_session=True)
    assert ext_res is not None
    assert len(ext_sess.get_history()) == 1
    assert ext_sess.diffraction_data is not None and ext_sess.diffraction_data.num_points == 5195
    print(f"  OK | Сессия {sess_name!r} повторно открыта (Rwp={res_loaded.metrics.rwp:.2f}%, 3 чекпоинта, Undo/импорт работают).")


def _check_convergence_rf_and_critic(work_dir: Path) -> None:
    print("\n[2] Проверка Max shift/sig, R_F / R_F^2 и предупреждения NOT_CONVERGED:")
    entry = get_glossary_entry("max_shift_esd")
    assert entry.stage == "Управление уточнением"
    assert "ZIF-8" not in entry.physics and "MOF" not in entry.risks_and_correlations

    sess = RietveldSession("stage7_conv_check", workspace_root=work_dir)
    sess.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=1,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess.set_background(n_coeffs=8, refine=True)
    sess.set_scale_refinement(True)
    sess.set_cell_refinement(True)
    sess.set_zero_shift(True)
    sess.set_profile_refinement(refine_size=True, size_value=0.1, refine_mustrain=False)

    # Намеренно даем только 1 цикл -> гарантированно не сойдется по Max shft/sig > 0.1
    res = sess.run_refinement("Недосходимость (1 цикл)", max_cycles=1)
    assert res.metrics.max_shift_esd is not None and res.metrics.max_shift_esd > 0.1
    ph = res.phases["ZIF-8"]
    assert ph.rf is not None and ph.rf > 0.0
    assert ph.rf2 is not None and ph.rf2 > 0.0

    issues = analyze_refinement(res)
    assert any(
        i.code == "NOT_CONVERGED" and i.severity == DiagnosticSeverity.WARNING
        for i in issues
    ), f"Ожидалось WARNING NOT_CONVERGED при Max Δ/σ={res.metrics.max_shift_esd:.2f}"

    summary_rows = build_summary_rows(res)
    param_names = {r.parameter for r in summary_rows}
    assert {"Max shift/ESD", "Сходимость МНК", "R_F (Брэгга)", "R_F^2 (Брэгга)"}.issubset(param_names)
    print(
        f"  OK | Max Δ/σ={res.metrics.max_shift_esd:.2f} -> NOT_CONVERGED пойман; "
        f"R_F={ph.rf:.2f}%, R_F²={ph.rf2:.2f}%."
    )


def _check_atomic_esd_export_and_coupled_uiso(work_dir: Path) -> None:
    print("\n[3] Проверка атомных ESD в get_atoms(), экспорта atoms.* и связанного U_iso (Equiv):")
    sess = RietveldSession("stage7_coupled_uiso", workspace_root=work_dir)
    sess.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=10,
    )
    sess.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    # Пошаговый прогрев (Фон+Scale -> Ячейка+Zero -> Size=0.1) предотвращает коллапс Size -> 0.001 мкм
    # и нестабильность coupled U_iso, из-за которых на холодном старте в GSAS-II срабатывал
    # RuntimeWarning (GSASIIstrMath.py:49: invalid value encountered in arcsin).
    sess.set_background(n_coeffs=8, refine=True)
    sess.set_scale_refinement(True)
    sess.run_refinement("Шаг 1: Фон + Scale")
    sess.set_cell_refinement(True)
    sess.set_zero_shift(True)
    sess.run_refinement("Шаг 2: + Ячейка + Zero")
    sess.set_profile_refinement(refine_size=True, size_value=0.1, refine_mustrain=False)
    sess.run_refinement("Шаг 3: + Size")

    # Включаем связанное групповое уточнение U_iso (Equiv = 1 общая переменная на все 9 атомов)
    n_mod = sess.set_group_uiso_refinement("ZIF-8", refine_u=True, coupled=True)
    assert n_mod == 9
    assert sess.has_coupled_uiso_constraint("ZIF-8") is True

    res = sess.run_refinement("Связанный общий U_iso (Equiv)", max_cycles=5, damping=0.4)
    auiso_vars = [k for k in res.all_refined_params if "::AUiso:" in k]
    assert len(auiso_vars) == 1, f"Ожидалась ровно 1 общая переменная AUiso, найдено: {auiso_vars}"
    assert np.all(np.isfinite(res.y_calc)) and np.all(np.isfinite(res.y_diff))
    cov_mat = np.asarray(sess.gpx.data.get("Covariance", {}).get("data", {}).get("covMatrix", []), dtype=float)
    assert cov_mat.size > 0 and np.all(np.isfinite(cov_mat))

    atoms = sess.get_atoms("ZIF-8")
    assert len(atoms) == 9
    assert all(math.isfinite(a.u_iso) for a in atoms)
    u_vals = {round(a.u_iso, 6) for a in atoms}
    assert len(u_vals) == 1, f"Все атомы при Equiv должны иметь общий U_iso, получено: {u_vals}"
    assert all(a.u_iso_esd is not None and a.u_iso_esd > 0.0 for a in atoms), (
        "После уточнения U_iso get_atoms() обязан возвращать u_iso_esd > 0!"
    )

    # Проверяем экспорт таблицы атомов с ESD и включение в ZIP
    atom_rows = build_atoms_rows(res)
    assert len(atom_rows) == 9
    assert all("(" in r.u_iso_str for r in atom_rows)

    csv_bytes = export_atoms_csv(atom_rows)
    md_text = export_atoms_markdown(atom_rows)
    tex_text = export_atoms_latex(atom_rows)
    assert csv_bytes.startswith(b"\xef\xbb\xbf") and "Zn01" in csv_bytes.decode("utf-8-sig")
    assert "Zn01" in md_text and "(" in md_text
    assert r"\toprule" in tex_text and "Zn01" in tex_text

    zip_bytes = export_article_bundle(sess, res, dpi=300, style="iucr")
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        for expected in ("atoms_ZIF-8.csv", "atoms_ZIF-8.md", "atoms_ZIF-8.tex"):
            assert expected in names, f"В ZIP-пакете отсутствует {expected}!"

    # Очистка флагов обязана удалить Equiv-ограничение
    sess.clear_all_atom_refinements("ZIF-8")
    assert sess.has_coupled_uiso_constraint("ZIF-8") is False
    assert "Тепловой фактор U_iso" in humanize_gsas_param("0::AUiso:0")
    assert "Смещение координаты x" in humanize_gsas_param("0::dAx:2")

    # Дополнительно проверяем координатные ESD на эталоне PbSO4 (если доступен в GSAS-II)
    testinp_dir = Path(sys.prefix) / "GSAS-II" / "tests" / "testinp"
    if (testinp_dir / "PBSO4.XRA").exists() and (testinp_dir / "PbSO4-Wyckoff.cif").exists():
        pb_dir = work_dir / "stage7_pbso4_atoms"
        pb_dir.mkdir(parents=True, exist_ok=True)
        G2sc, _ = load_gsasii_scriptable()
        gpx_pb = G2sc.G2Project(newgpx=str(pb_dir / "pb_atoms.gpx"))
        h1 = gpx_pb.add_powder_histogram(
            str(testinp_dir / "PBSO4.XRA"), str(testinp_dir / "INST_XRY.PRM"), fmthint="GSAS powder"
        )
        ph0 = gpx_pb.add_phase(str(testinp_dir / "PbSO4-Wyckoff.cif"), phasename="PbSO4", histograms=[h1])
        # Пошаговый прогрев PbSO4 (Фон+Scale -> Cell -> XU): одновременное включение всех флагов
        # на холодном старте вызывало расходимость Marquardt (U_iso(O) > 300 Å²) и RuntimeWarning
        # в GSASIIstrMath.py:1275 (overflow encountered in exp для biso = -SQfactor * U_iso).
        h1.set_refinements({"Limits": [16.0, 110.0], "Background": {"no. coeffs": 6, "refine": True}})
        gpx_pb.set_Controls("cycles", 5)
        gpx_pb.do_refinements([{}])
        ph0.set_refinements({"Cell": True})
        gpx_pb.do_refinements([{}])
        ph0.set_refinements({"Atoms": {"all": "XU"}})
        gpx_pb.do_refinements([{}])
        pb_sess = RietveldSession("stage7_pbso4_atoms", workspace_root=work_dir)
        pb_sess.load_gpx(pb_dir / "pb_atoms.gpx", copy_into_session=False)
        pb_res = pb_sess.get_results(step_id=1)
        assert np.all(np.isfinite(pb_res.y_calc)) and np.all(np.isfinite(pb_res.y_diff))
        pb_atoms = pb_sess.get_atoms("PbSO4")
        assert all(math.isfinite(a.u_iso) for a in pb_atoms)
        assert any(a.x_esd is not None and a.x_esd > 0 for a in pb_atoms), (
            "Для PbSO4 с флагами 'XU' в get_atoms() должны быть непустые x_esd!"
        )
        assert any(a.u_iso_esd is not None and a.u_iso_esd > 0 for a in pb_atoms)

    print(
        f"  OK | Связанный U_iso: 1 переменная ({auiso_vars[0]}), U_iso={atoms[0].u_iso:.4f}±{atoms[0].u_iso_esd:.4f}, "
        "экспорт atoms.* и координатные ESD проверены."
    )


def _check_irf_nprof5_and_errors(work_dir: Path) -> None:
    print("\n[4] Проверка парсера .irf для NPROF=5 и диагностики неподдерживаемых профилей:")
    irf_dir = work_dir / "stage7_irf_tests"
    irf_dir.mkdir(parents=True, exist_ok=True)

    # 4.1 NPROF=5 (CW X-ray pseudo-Voigt -> TCH-проекция в GSAS-II)
    nprof5_path = irf_dir / "cw_nprof5.irf"
    nprof5_path.write_text(
        "\n".join(
            [
                "! CW X-ray pseudo-Voigt test ireso 1",
                "WAVE   1.540600  1.544390  0.500",
                "PROF   5         0.35      0.0020    0.0",
                "CTHM   1.0",
                "THRG   10.0      0.02      110.0",
                "ASYM   0.015     0.005",
                " 0.0120   -0.0140   0.0095   0.0   0.0   0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    irf5 = parse_fullprof_irf(nprof5_path)
    assert irf5.nprof == 5
    conv5 = convert_irf_to_instprm(nprof5_path, workspace_dir=irf_dir)
    assert conv5.output_path.exists()
    assert conv5.instprm.W > 0 and conv5.instprm.X > 0 and math.isclose(conv5.instprm.sh_l, 0.02, abs_tol=1e-6)

    # Загружаем сконвертированный NPROF=5 .instprm в реальный GSASIIscriptable проект
    sess5 = RietveldSession("stage7_irf5_gsas", workspace_root=work_dir)
    data5 = sess5.load_data(DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt", irf_path=nprof5_path, max_cycles=2)
    assert data5.num_points == 5195

    # 4.2 TOF (не поддерживается -> понятная ошибка на русском)
    tof_path = irf_dir / "neutron_tof.irf"
    tof_path.write_text(
        "! Neutron TOF ireso 5\nPROF 9 0 0 0\nD2TOF 1.0 2.0 3.0\n",
        encoding="utf-8",
    )
    try:
        parse_fullprof_irf(tof_path)
        raise AssertionError("Для TOF .irf должно возникать исключение ValueError!")
    except ValueError as exc:
        assert "TOF" in str(exc) or "Времяпролет" in str(exc)

    # 4.3 Неподдерживаемый IRESO=2 (табличный/сплайновый)
    tab_path = irf_dir / "spline_ireso2.irf"
    tab_path.write_text("! ireso 2\nWAVE 1.5406\nPROF 7\n0.01 -0.01 0.01 0.0 0.0\n", encoding="utf-8")
    try:
        parse_fullprof_irf(tab_path)
        raise AssertionError("Для IRESO=2 должно возникать исключение ValueError!")
    except ValueError as exc:
        assert "IRESO=2" in str(exc)

    # 4.4 Неподдерживаемый CW-профиль NPROF=12
    p12_path = irf_dir / "bad_nprof12.irf"
    p12_path.write_text("! ireso 1\nWAVE 1.5406\nPROF 12\n0.01 -0.01 0.01 0.0 0.0\n", encoding="utf-8")
    try:
        parse_fullprof_irf(p12_path)
        raise AssertionError("Для NPROF=12 должно возникать исключение ValueError!")
    except ValueError as exc:
        assert "NPROF=12" in str(exc)

    print("  OK | NPROF=5 TCH-конвертация и загрузка в GSAS-II работают; TOF/IRESO!=1 корректно отклоняются.")


def _check_ui_open_existing_session_apptest(work_dir: Path) -> None:
    print("\n[5] Сквозной тест открытия сохраненной сессии через UI (AppTest):")
    # Убеждаемся, что у stage7_persist_src оба шага на месте в изолированном UI-workspace
    ui_ws = resolve_workspace_dir()
    if ui_ws.resolve() == (PROJECT_ROOT / "workspace").resolve():
        ui_ws = work_dir / "_ui_ws"
        ui_ws.mkdir(parents=True, exist_ok=True)
        os.environ["DIFFRACTA_WORKSPACE_DIR"] = str(ui_ws)
    sess_rebuild = RietveldSession("stage7_persist_src", workspace_root=ui_ws)
    sess_rebuild.load_data(
        DEFAULT_SAMPLES_DIR / "ZIF-8 3.1.txt",
        irf_path=DEFAULT_INSTRUMENTS_DIR / "Al2O3_250mkm.irf",
        max_cycles=8,
    )
    sess_rebuild.add_phase(DEFAULT_SAMPLES_DIR / "zif-8.cif", name="ZIF-8")
    sess_rebuild.set_background(n_coeffs=8, refine=True)
    sess_rebuild.set_scale_refinement(True)
    sess_rebuild.run_refinement("Шаг 1: Фон + Scale", damping=0.2)
    sess_rebuild.set_cell_refinement(True)
    sess_rebuild.set_zero_shift(True)
    r2 = sess_rebuild.run_refinement("Шаг 2: + Ячейка + Zero", damping=0.2)

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception, f"Ошибка старта app.py: {at.exception}"

    sel_sess = next(s for s in at.sidebar.selectbox if s.key and s.key.startswith("sel_existing_session_"))
    sel_sess.set_value("stage7_persist_src").run()
    btn_open = next(b for b in at.sidebar.button if b.key == "btn_open_existing_session")
    btn_open.click().run()
    assert not at.exception, f"Ошибка при открытии сессии в UI: {at.exception}"

    assert at.session_state["rp_session_name"] == "stage7_persist_src"
    res_ui = at.session_state["rp_result"]
    assert res_ui is not None and math.isclose(res_ui.metrics.rwp, r2.metrics.rwp, abs_tol=1e-6)
    assert len(at.session_state["rp_issues"]) >= 1
    assert len(at.session_state["rp_session"].get_history()) == 3

    btn_undo = next(b for b in at.sidebar.button if b.key == "btn_undo_step")
    assert btn_undo.disabled is False
    btn_undo.click().run()
    assert not at.exception
    assert len(at.session_state["rp_session"].get_history()) == 2
    print("  OK | Открытие сохраненной сессии из UI, пересчет Критика и последующий Undo работают без ошибок.")


def test_stage7(tmp_path: Path) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 88)
    print("DIFFRACTA — ВЕРИФИКАЦИЯ ЭТАПА 7 (Сессии, R_F, Сходимость, ESD, Equiv, IRF, pytest)")
    print("=" * 88)

    _check_session_persistence_and_reopen(tmp_path)
    _check_convergence_rf_and_critic(tmp_path)
    _check_atomic_esd_export_and_coupled_uiso(tmp_path)
    _check_irf_nprof5_and_errors(tmp_path)
    _check_ui_open_existing_session_apptest(tmp_path)

    print("\n" + "=" * 88)
    print("ВСЕ ПРОВЕРКИ ЭТАПА 7 ПРОЙДЕНЫ УСПЕШНО (0 ОШИБОК)")
    print("=" * 88)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="diffracta_stage7_") as _tmp:
        test_stage7(Path(_tmp))
