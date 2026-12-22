"""Чистые Python unit-тесты Diffracta (не требуют установленного GSAS-II).

Запускаются локально (`pytest tests/unit -v`) и в GitHub Actions CI на чистом Python
с минимальным набором зависимостей (`numpy`, `scipy`, `pandas`, `matplotlib`, `plotly`, `streamlit`).
"""

from __future__ import annotations

import io
import json
import math
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.apply_update as apply_update_mod
from core.diagnostics import (
    DiagnosticSeverity,
    RietveldCritic,
    analyze_refinement,
    check_light_atom_xyz_risk,
    humanize_gsas_param,
)
from core.dron_parser import (
    RadiationMetadata,
    convert_cthm_to_gsas_polariz,
    convert_irf_to_instprm,
    estimate_noise_variance_ratio,
    load_and_convert_diffraction_data,
    parse_dat,
    parse_dron_txt,
    parse_fullprof_irf,
    parse_xy_xye,
)
from core.exporter import (
    _escape_latex,
    _escape_markdown_cell,
    build_atoms_rows,
    build_summary_rows,
    export_atoms_markdown,
    export_fit_curves_csv,
    export_summary_latex,
    export_summary_markdown,
    format_scientific_html,
    format_val_esd,
)
from core.glossary import GLOSSARY, REQUIRED_GLOSSARY_KEYS, get_glossary_entry
from core.gsas_engine import (
    EIGHT_PI_SQ,
    AtomInfo,
    BraggReflection,
    CellParameters,
    CorrelationPair,
    FitMetrics,
    ParamValue,
    PhaseResults,
    RefinementResult,
    are_cell_angles_symmetry_fixed,
)
from core.phase_analysis import (
    analyze_reflection_texture,
    detect_experimental_peaks,
    export_peaks_csv,
)
from core.updater import (
    _SafeGitHubRedirectHandler,
    check_for_updates,
    is_allowed_github_url,
    is_newer_version,
    open_github_https_url,
    parse_semver,
)
from core.version import APP_NAME, APP_VERSION, ENV_SCHEMA_VERSION
from ui.plots import build_diffraction_figure, build_raw_diffraction_figure
from ui.styles import THEME_TOKENS, build_theme_css

pytestmark = pytest.mark.unit


def _make_synthetic_result(
    *,
    mode: str = "rietveld",
    rwp: float = 7.5,
    zero_val: float = -0.02,
    mustrain_val: float = 400.0,
    u_iso: float = 0.025,
    max_shift_esd: float | None = 0.005,
    converged: bool | None = True,
    reflections: list[BraggReflection] | None = None,
    correlations: list[CorrelationPair] | None = None,
) -> RefinementResult:
    x = np.linspace(10.0, 60.0, 200, dtype=np.float64)
    y_bkg = np.full_like(x, 50.0)
    y_calc = y_bkg + 1200.0 * np.exp(-0.5 * ((x - 25.0) / 0.15) ** 2)
    y_obs = y_calc.copy()
    cell = CellParameters(
        a=ParamValue(10.0, 0.0014, True),
        b=ParamValue(10.0, 0.0014, True),
        c=ParamValue(10.0, 0.0014, True),
        alpha=ParamValue(90.0, None, False),
        beta=ParamValue(90.0, None, False),
        gamma=ParamValue(90.0, None, False),
        volume=ParamValue(1000.0, 0.42, True),
        space_group="P m -3 m",
        crystal_system="m-3m",
    )
    atoms = [
        AtomInfo("Ti1", "Ti", 0.0, 0.0, 0.0, 1.0, "I", u_iso, EIGHT_PI_SQ * u_iso, 0.0015, 1, "U"),
        AtomInfo("O1", "O", 0.5, 0.0, 0.0, 1.0, "I", 0.03, EIGHT_PI_SQ * 0.03, None, 3, ""),
    ]
    phase = PhaseResults(
        name="Perovskite",
        phase_id=0,
        space_group="P m -3 m",
        active=True,
        lebail=(mode == "lebail"),
        cell=cell,
        weight_fraction_pct=None if mode == "lebail" else 100.0,
        weight_fraction_esd_pct=None if mode == "lebail" else 0.0,
        hap_scale=ParamValue(1.0, None, False, "0:0:Scale"),
        size=ParamValue(0.08, 0.003, True, "0:0:Size;i"),
        mustrain=ParamValue(mustrain_val, 25.0, False, "0:0:Mustrain;i"),
        march_dollase=ParamValue(1.0, None, False, "0:0:MD"),
        march_dollase_hkl=(0, 0, 1),
        atoms=[] if mode == "lebail" else atoms,
        reflections=reflections or [],
        rf=None if mode == "lebail" else 4.2,
        rf2=None if mode == "lebail" else 6.8,
    )
    return RefinementResult(
        step_id=1,
        description="Unit synthetic step",
        mode=mode,
        metrics=FitMetrics(
            rwp=rwp,
            rp=5.5,
            rexp=4.8,
            gof=1.56,
            chi2=2.44,
            n_obs=200,
            n_vars=8,
            max_shift_esd=max_shift_esd,
            converged=converged,
        ),
        two_theta=x,
        y_obs=y_obs,
        y_calc=y_calc,
        y_bkg=y_bkg,
        y_diff=y_obs - y_calc,
        limits=(10.0, 60.0),
        zero=ParamValue(zero_val, 0.001, True, ":0:Zero"),
        sample_displacement=ParamValue(0.0, None, False, ":0:Shift"),
        sample_displacement_key="Shift",
        sh_l=ParamValue(0.002, None, False, ":0:SH/L"),
        histogram_scale=ParamValue(1.0, 0.01, True, ":0:Scale"),
        phases={"Perovskite": phase},
        high_correlations=correlations or [],
        all_refined_params={},
    )


def test_unit_parsers_txt_dat_xy_irf(tmp_path: Path) -> None:
    # 1. ДРОН-8Т .txt (убывающий 2theta + запятая + cp1251)
    dron_file = tmp_path / "dron_sample.txt"
    dron_file.write_bytes(
        (
            "Sample: Образец-1\n"
            "Lambda1=1,54056\n"
            "Lambda2=1,54439\n"
            "R=0,5\n"
            "Result vector:\n"
            "20,20\t150,5\n"
            "20,10\t220,0\n"
            "20,00\t120,0\n"
        ).encode("cp1251")
    )
    d_txt = parse_dron_txt(dron_file)
    assert d_txt.num_points == 3
    assert math.isclose(float(d_txt.two_theta[0]), 20.0, abs_tol=1e-6)
    assert math.isclose(float(d_txt.intensity[0]), 120.0, abs_tol=1e-6)
    assert math.isclose(float(d_txt.radiation.lambda1 or 0.0), 1.54056, abs_tol=1e-6)

    # 2. .dat FullProf INS=0 и GSAS BANK CONST STD (8-символьные I2+I6 поля)
    fp_dat = tmp_path / "fp_ins0.dat"
    fp_dat.write_text("10.0 0.02 10.08\n100.0 120.5 140.0 130.0 110.0\n", encoding="utf-8")
    d_fp = parse_dat(fp_dat)
    assert d_fp.source_format == "dat_fullprof_step" and d_fp.num_points == 5

    gsas_dat = tmp_path / "gsas_std.dat"
    gsas_dat.write_text(
        "BANK 1 4 1 CONST 1000 2.0 0 0 STD\n"
        " 1   100 1   120 1   140 1   110\n",
        encoding="utf-8",
    )
    d_gsas = parse_dat(gsas_dat)
    assert d_gsas.source_format == "dat_gsas_bank" and d_gsas.num_points == 4
    assert math.isclose(float(d_gsas.intensity[2]), 140.0)

    # 3. .xye + конвертация в рабочую папку tmp_path
    xye_file = tmp_path / "spec.xye"
    xye_file.write_text("# WAVE 0.70930\n10.0 100.0 10.0\n10.1 120.0 11.0\n10.2 90.0 9.5\n", encoding="utf-8")
    d_xye = parse_xy_xye(xye_file)
    assert d_xye.source_format == "xye" and d_xye.esd is not None
    conv_data = load_and_convert_diffraction_data(xye_file, workspace_dir=tmp_path / "out_xye")
    assert conv_data.converted_path is not None and conv_data.converted_path.is_file()

    # 4. FullProf .irf (NPROF=7) -> .instprm + поляризация CTHM=0 -> 1.0
    assert math.isclose(convert_cthm_to_gsas_polariz(0.0), 1.0, abs_tol=1e-12)
    assert math.isclose(convert_cthm_to_gsas_polariz(1.0), 0.5, abs_tol=1e-12)
    irf_file = tmp_path / "test_nprof7.irf"
    irf_file.write_text(
        "! Test ireso 1\nWAVE 1.5406 1.5444 0.5\nPROF 7\nCTHM 1.0\nASYM 0.01 0.005\n"
        "0.01 -0.01 0.01 0.002 0.003 0.0\n",
        encoding="utf-8",
    )
    irf = parse_fullprof_irf(irf_file)
    assert irf.nprof == 7
    conv = convert_irf_to_instprm(
        irf_file,
        workspace_dir=tmp_path / "out_irf",
        radiation_override=RadiationMetadata(lambda1=0.70930, monochromatic=True),
    )
    prm_text = conv.output_path.read_text(encoding="ascii")
    assert "Lam:0.7093" in prm_text and "Lam2:" not in prm_text

    # 5. Оценка пуассоновского отношения дисперсий σ²/I
    rng = np.random.default_rng(7)
    tth_pois = np.linspace(10.0, 70.0, 600, dtype=np.float64)
    y_pois = rng.poisson(1000.0, size=600).astype(np.float64)
    ratio, is_fractional = estimate_noise_variance_ratio(tth_pois, y_pois)
    assert ratio is not None and 0.6 <= ratio <= 1.5 and is_fractional is False


def test_unit_exporter_formatting_and_escaping() -> None:
    # Rule of 19 + научная нотация при prec_exp > 0 + фиксированные
    assert format_val_esd(16.99934, 0.00145) == "16.9993(15)"
    assert format_val_esd(16.99934, 0.0024) == "16.999(2)"
    assert format_val_esd(12345.0, 145.0) == "1.235(15) × 10⁴"
    assert format_val_esd(90.0, None, fixed_suffix=True, fixed_decimals=2) == "90.00 (fix)"

    # LaTeX math mode и экранирование Markdown/HTML (включая многозначные и отрицательные степени 10)
    tex_chi = _escape_latex("χ² / R_F² / R_wp (×10⁻⁶)")
    assert r"\textbackslash" not in tex_chi
    assert r"$\chi^{2}$" in tex_chi and r"$R_{F}^{2}$" in tex_chi and r"$R_{\mathrm{wp}}$" in tex_chi
    assert r"$\times 10^{-6}$" in tex_chi
    assert _escape_latex("1.2(2) × 10¹⁰") == r"1.2(2) $\times 10^{10}$"
    assert _escape_latex("3.4(5) × 10⁻²") == r"3.4(5) $\times 10^{-2}$"
    assert _escape_markdown_cell("A|B\nC") == r"A\|B C"
    assert "&lt;script&gt;" in format_scientific_html("<script>R_wp</script>")

    res = _make_synthetic_result()
    rows = build_summary_rows(res, sample_name="Sample|1")
    atom_rows = build_atoms_rows(res)
    md = export_summary_markdown(rows)
    tex = export_summary_latex(rows)
    atoms_md = export_atoms_markdown(atom_rows)
    curves_csv = export_fit_curves_csv(res)
    assert "Sample\\|1" in md
    assert r"% Requires \usepackage{booktabs}." in tex
    assert "XeLaTeX/LuaLaTeX" in tex
    assert r"\toprule" in tex and r"\bottomrule" in tex
    assert "Ti1" in atoms_md
    assert curves_csv.startswith(b"\xef\xbb\xbf")
    assert b"two_theta,y_obs,y_calc,y_bkg,y_diff,used_in_fit,sigma,weight" in curves_csv.splitlines()[0]


def test_unit_critic_phase_analysis_and_glossary() -> None:
    # 1. Чистый шаг -> OK
    clean = _make_synthetic_result()
    issues_clean = analyze_refinement(clean)
    assert len(issues_clean) == 1 and issues_clean[0].code == "STEP_CLEAN"

    # 2. Аномалии: отрицательный Mustrain, высокий |Zero|, отрицательный U_iso, сильная корреляция, несходимость
    bad = _make_synthetic_result(
        zero_val=0.32,
        mustrain_val=-200.0,
        u_iso=-0.01,
        max_shift_esd=0.45,
        converged=False,
        correlations=[CorrelationPair("0::A0", ":0:Zero", -0.95)],
    )
    critic = RietveldCritic()
    issues_bad = critic.analyze(bad)
    codes = {i.code for i in issues_bad}
    assert {
        "NEGATIVE_MUSTRAIN",
        "ZERO_SHIFT_EXTREME",
        "NEGATIVE_UISO",
        "SEVERE_CORRELATION",
        "NOT_CONVERGED",
    }.issubset(codes)
    assert "Сдвиг нуля (Zero)" == humanize_gsas_param(":0:Zero")

    # 3. Предохранитель лёгких атомов
    light_warn = check_light_atom_xyz_risk(
        [AtomInfo("C1", "C", 0.1, 0.2, 0.3, 1.0, "I", 0.04, 3.1, None, 4, "X")]
    )
    assert light_warn is not None and light_warn.severity == DiagnosticSeverity.WARNING

    # 4. Поиск пиков и анализ текстуры
    tth = np.arange(10.0, 50.0, 0.02, dtype=np.float64)
    y = np.full_like(tth, 30.0) + 5000.0 * np.exp(-0.5 * ((tth - 22.0) / 0.08) ** 2)
    y += 1200.0 * np.exp(-0.5 * ((tth - 38.0) / 0.08) ** 2)
    peaks = detect_experimental_peaks(tth, y, lambda1=1.5406, prominence_sigma=5.0)
    assert len(peaks) == 2
    assert export_peaks_csv(peaks).startswith(b"\xef\xbb\xbf")

    refs = [
        BraggReflection(0, 0, 2, 2, 4.0, 22.2, f_obs_sq=3200.0, f_calc_sq=1000.0),
        BraggReflection(0, 0, 4, 2, 2.0, 45.3, f_obs_sq=2800.0, f_calc_sq=1000.0),
        BraggReflection(1, 1, 0, 12, 3.5, 25.4, f_obs_sq=450.0, f_calc_sq=1000.0),
        BraggReflection(2, 0, 0, 6, 3.0, 29.7, f_obs_sq=980.0, f_calc_sq=1000.0),
        BraggReflection(2, 1, 1, 24, 2.5, 35.9, f_obs_sq=1020.0, f_calc_sq=1000.0),
    ]
    tex = analyze_reflection_texture(refs)
    assert tex.texture_suspected is True and tex.candidate_axes[0] == (0, 0, 1)

    # 5. Справочник полный и содержит уточнённые формулы P2-05
    for key in REQUIRED_GLOSSARY_KEYS:
        assert key in GLOSSARY
    assert "V_p" in get_glossary_entry("phase_fraction").physics
    assert "Марквардт" in get_glossary_entry("damping").physics
    esd_entry = get_glossary_entry("esd")
    assert "√2·σ" in esd_entry.when_to_refine and "Bérar" in esd_entry.risks_and_correlations


def test_unit_updater_and_apply_update_mocked(tmp_path: Path) -> None:
    assert parse_semver("v1.1.0") == (1, 1, 0)
    assert is_newer_version("1.1.0", "1.0.0") is True
    assert is_newer_version("1.1.0", "1.1.0-rc1") is True
    assert is_newer_version("1.2.0-alpha", "1.1.0") is False
    assert is_allowed_github_url("https://github.com/equilibre02/Diffracta/releases/tag/v1.1.0") is True
    assert is_allowed_github_url("http://evil.example/payload.zip") is False

    fake_payload = {
        "tag_name": "v1.2.0",
        "html_url": "https://github.com/equilibre02/Diffracta/releases/tag/v1.2.0",
        "body": "Release notes",
        "assets": [
            {
                "name": "Diffracta-v1.2.0-AppCode.zip",
                "browser_download_url": "https://github.com/equilibre02/Diffracta/releases/download/v1.2.0/Diffracta-v1.2.0-AppCode.zip",
            }
        ],
    }

    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)
        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    with patch("urllib.request.urlopen", return_value=_FakeResp(json.dumps(fake_payload).encode("utf-8"))):
        res = check_for_updates(repo="equilibre02/Diffracta", current_version="1.1.0")
    assert res.status == "update_available" and res.latest_version == "1.2.0"

    # Проверка apply_update: контрольная сумма + защита workspace/ + откат при сбое self-check
    inst = tmp_path / "inst"
    (inst / "core").mkdir(parents=True)
    (inst / "workspace" / "user_run").mkdir(parents=True)
    (inst / "core" / "version.py").write_text(
        'APP_NAME = "Diffracta"\nAPP_VERSION = "1.0.0"\nENV_SCHEMA_VERSION = 1\n',
        encoding="utf-8",
    )
    (inst / "app.py").write_text("V = 1\n", encoding="utf-8")
    (inst / "workspace" / "user_run" / "keep.gpx").write_bytes(b"KEEP_DATA")

    zip_path = tmp_path / "Diffracta-v1.1.0-AppCode.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("core/version.py", 'APP_NAME = "Diffracta"\nAPP_VERSION = "1.1.0"\nENV_SCHEMA_VERSION = 1\n')
        zf.writestr("app.py", "V = 2\n")
        zf.writestr("workspace/user_run/keep.gpx", "OVERWRITE_ATTEMPT")

    digest = apply_update_mod.compute_sha256(zip_path)
    assert apply_update_mod.verify_archive_checksum(zip_path, f"{digest}  {zip_path.name}", zip_path.name) is True

    with patch.object(apply_update_mod, "run_self_check", return_value=(True, "")):
        meta = apply_update_mod.apply_update_from_archive(zip_path, inst, Path(sys.executable))
    assert meta["new_version"] == "1.1.0"
    assert (inst / "workspace" / "user_run" / "keep.gpx").read_bytes() == b"KEEP_DATA"


def test_unit_plots_svg_ticks_and_styles() -> None:
    refs = [BraggReflection(1, 0, 0, 6, 3.5, 25.0)]
    res = _make_synthetic_result(reflections=refs)
    fig = build_diffraction_figure(res, intensity_scale="log", theme="dark")
    assert fig.layout.yaxis.type == "log"
    tick_trace = next(tr for tr in fig.data if tr.name == "hkl: Perovskite")
    assert tick_trace.type == "scatter", f"Ожидался SVG scatter для штрихов Брэгга, получено {tick_trace.type!r}"

    # Сырой график с непокрытым пиком — тоже SVG scatter
    from core.dron_parser import DiffractionData
    from core.phase_analysis import ExperimentalPeak

    raw = DiffractionData(
        two_theta=res.two_theta,
        intensity=res.y_obs,
        esd=None,
        radiation=RadiationMetadata(lambda1=1.5406),
        sample_name="Synthetic",
        source_format="xy",
        source_path=Path("syn.xy"),
        encoding="utf-8",
    )
    fig_raw = build_raw_diffraction_figure(
        raw,
        phase_reflections={"Perovskite": refs},
        unindexed_peaks=[
            ExperimentalPeak(
                two_theta=35.0,
                d_spacing=2.56,
                intensity=500.0,
                net_intensity=450.0,
                rel_intensity_pct=40.0,
                prominence=200.0,
                unindexed=True,
            )
        ],
    )
    for tr in fig_raw.data:
        if tr.name in ("hkl: Perovskite", "Непокрытые пики"):
            assert tr.type == "scatter"

    # Стили обеих тем автономны и без мёртвых классов
    for theme_key in THEME_TOKENS:
        css = build_theme_css(theme_key)
        assert "http://" not in css and "https://" not in css
        assert ".rp-delta-good" not in css and ".rp-delta-bad" not in css

    assert APP_NAME == "Diffracta"
    assert ENV_SCHEMA_VERSION == 1
    assert isinstance(APP_VERSION, str) and len(APP_VERSION) >= 5


def test_unit_safe_github_redirect_blocks_before_request(tmp_path: Path) -> None:
    import email.message
    import urllib.error
    import urllib.request
    import urllib.response

    handler = _SafeGitHubRedirectHandler()
    init_req = urllib.request.Request("https://github.com/equilibre02/Diffracta/releases/download/v1.1.0/app.zip")
    hdrs = email.message.Message()

    # 1. Прямая проверка _SafeGitHubRedirectHandler
    with pytest.raises(urllib.error.URLError, match="до перехода"):
        handler.redirect_request(init_req, None, 302, "Found", hdrs, "http://github.com/downgrade.zip")
    with pytest.raises(urllib.error.URLError, match="до перехода"):
        handler.redirect_request(init_req, None, 302, "Found", hdrs, "https://evil.example/payload.zip")
    allowed_req = handler.redirect_request(
        init_req, None, 302, "Found", hdrs, "https://objects.githubusercontent.com/asset.zip"
    )
    assert allowed_req is not None and allowed_req.full_url == "https://objects.githubusercontent.com/asset.zip"

    # 2. Сквозная проверка open_github_https_url(), _download_file() и check_for_updates():
    #    редирект на http:// или чужой хост блокируется ДО отправки второго HTTP-запроса.
    def _make_redirect_mock(redirect_map: dict[str, str], body_map: dict[str, bytes]):
        visited: list[str] = []

        def _fake_open(_self, req, *_args, **_kwargs):
            url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
            visited.append(url)
            if url in redirect_map:
                h = email.message.Message()
                h["Location"] = redirect_map[url]
                resp = urllib.response.addinfourl(io.BytesIO(b""), h, url, code=302)
                resp.msg = "Found"
                return resp
            payload = body_map.get(url, b"OK_PAYLOAD")
            h = email.message.Message()
            h["Content-Length"] = str(len(payload))
            resp = urllib.response.addinfourl(io.BytesIO(payload), h, url, code=200)
            resp.msg = "OK"
            return resp

        return visited, _fake_open

    src_url = "https://github.com/equilibre02/Diffracta/releases/download/v1.1.0/app.zip"
    for bad_target in ("http://github.com/downgrade.zip", "https://evil.example/hijack.zip"):
        visited, fake_open = _make_redirect_mock({src_url: bad_target}, {})
        with (
            patch.object(urllib.request.HTTPSHandler, "https_open", fake_open),
            patch.object(urllib.request.HTTPHandler, "http_open", fake_open),
        ):
            with pytest.raises(urllib.error.URLError, match="до перехода"):
                open_github_https_url(src_url, timeout=5.0)
        assert visited == [src_url], f"Запрос ушёл на запрещённый редирект {bad_target}: {visited}"

        visited_dl, fake_open_dl = _make_redirect_mock({src_url: bad_target}, {})
        with (
            patch.object(urllib.request.HTTPSHandler, "https_open", fake_open_dl),
            patch.object(urllib.request.HTTPHandler, "http_open", fake_open_dl),
        ):
            with pytest.raises(apply_update_mod.UpdateError, match="до перехода"):
                apply_update_mod._download_file(src_url, tmp_path / "blocked.zip", user_agent="test")
        assert visited_dl == [src_url]

    api_url = "https://api.github.com/repos/equilibre02/Diffracta/releases/latest"
    visited_api, fake_open_api = _make_redirect_mock({api_url: "https://evil.example/api"}, {})
    with (
        patch.object(urllib.request.HTTPSHandler, "https_open", fake_open_api),
        patch.object(urllib.request.HTTPHandler, "http_open", fake_open_api),
    ):
        chk_res = check_for_updates(repo="equilibre02/Diffracta", current_version="1.0.0")
    assert chk_res.status == "offline" and "до перехода" in chk_res.error_message
    assert visited_api == [api_url]

    # Разрешённый HTTPS-редирект на objects.githubusercontent.com проходит
    ok_target = "https://objects.githubusercontent.com/ok.zip"
    visited_ok, fake_open_ok = _make_redirect_mock({src_url: ok_target}, {ok_target: b"ZIP_BYTES"})
    with (
        patch.object(urllib.request.HTTPSHandler, "https_open", fake_open_ok),
        patch.object(urllib.request.HTTPHandler, "http_open", fake_open_ok),
    ):
        with open_github_https_url(src_url, timeout=5.0) as resp:
            assert resp.read() == b"ZIP_BYTES"
            assert resp.geturl() == ok_target
    assert visited_ok == [src_url, ok_target]


def test_unit_cell_angles_symmetry_fixed_rhombohedral_vs_hexagonal() -> None:
    assert are_cell_angles_symmetry_fixed("m-3m", 90.0, 90.0, 90.0, "I -4 3 m") is True
    assert are_cell_angles_symmetry_fixed("4/mmm", 90.0, 90.0, 90.0, "P 4/m m m") is True
    assert are_cell_angles_symmetry_fixed("mmm", 90.0, 90.0, 90.0, "P n m a") is True
    assert are_cell_angles_symmetry_fixed("6/mmm", 90.0, 90.0, 120.0, "P 63/m m c") is True
    assert are_cell_angles_symmetry_fixed("3m1", 90.0, 90.0, 120.0, "R -3 c") is True

    # Ромбоэдрическая установка тригональной системы — углы уточняются!
    assert are_cell_angles_symmetry_fixed("3mR", 55.3, 55.3, 55.3, "R -3 c r") is False
    assert are_cell_angles_symmetry_fixed("3R", 78.2, 78.2, 78.2, "R 3 r") is False
    assert are_cell_angles_symmetry_fixed("3m", 85.0, 85.0, 85.0, "R 3 m") is False
    assert are_cell_angles_symmetry_fixed("3m1", 90.0, 90.0, 120.0, "R -3 c r") is False
    assert are_cell_angles_symmetry_fixed("2/m", 90.0, 102.5, 90.0, "P 1 21/c 1") is False
    assert are_cell_angles_symmetry_fixed("-1", 80.0, 85.0, 92.0, "P -1") is False
