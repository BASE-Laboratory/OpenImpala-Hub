"""Regression suite for `v0.6.0` fixed-seed DLS I12 calibration, 3-phase consistency, and Language Glossary."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import basecoat as bc
import numpy as np
import openimpala as oi
import pytest
from scipy.ndimage import convolve
from skimage.filters import threshold_otsu

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dls_i12_zarr_unified_at_1p30_um_and_duplicate_removed() -> None:
    """Ensure `dls_i12_451kpa.ome.zarr` is calibrated at 1.30 um/px and duplicate 3.20 um/px store is gone."""
    data_dir = REPO_ROOT / "docs_site" / "data"
    assert not (data_dir / "dls_i12_felt_451kpa.ome.zarr").exists()
    vol = bc.read_ome_zarr(data_dir / "dls_i12_451kpa.ome.zarr")
    scales = [float(ax.scale) for ax in vol.axes]
    assert np.allclose(scales, [1.30, 1.30, 1.30], atol=1e-4)
    assert all(ax.unit == "um" for ax in vol.axes)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for JS generator calibration check")
def test_fixed_seed_felt_calibration_and_three_phase_tau_identity() -> None:
    """Verify fixed-seed Carbon Felt matches DLS I12 451 kPa scan REV and cathode satisfies eps / tau == D_eff."""
    # 1. Measure real Z-destriped DLS I12 451 kPa full scan REV (128x192x192 at 1.30 um/px)
    vol = bc.read_ome_zarr(REPO_ROOT / "docs_site" / "data" / "dls_i12_451kpa.ome.zarr")
    raw = np.asarray(vol.data)
    phase_real = (raw > threshold_otsu(raw)).astype(np.int32)
    with oi.Session():
        real_eps = oi.volume_fraction(phase_real, phase=0).fraction
        real_tau_z = oi.tortuosity(phase_real, phase=0, direction="z", voxel_size=1.30e-6).tortuosity
        real_ssa_um = oi.specific_surface_area(phase_real, phase_a=0, phase_b=1, voxel_size=1.30e-6).ssa * 1e-6

    # 2. Evaluate JS generators & solver at fixed seeds
    node_probe = """
import { executePipelineSync } from "./docs_site/js/worker_engine.js";
const runs = {};
for (const kpa of [45, 195, 451]) {
  const r = executePipelineSync({
    genKind: "felt", materialClass: "felt", nz: 64, ny: 64, nx: 64,
    voxUm: 1.30, clampingKpa: kpa, featureUm: 10.6, seed: 42
  });
  runs[`felt_${kpa}`] = {
    porosity: r.porosity, tauZ: r.tau, tauXY: 0.5 * (r.tauX + r.tauY),
    dEff: r.dEff, sigmaZ: r.sigmaZ, bridged: r.solidBridged, ssaInvUm: r.ssaInvUm,
    asrEff: r.vrfb.asrEffectiveOhmCm2
  };
}
const cat = executePipelineSync({
  genKind: "cathode", materialClass: "cathode", nz: 64, ny: 64, nx: 64,
  voxUm: 1.25, porosity: 0.35, binderFrac: 0.12, featureUm: 10.0, seed: 108
});
runs.cathode = { porosity: cat.porosity, cbdFrac: cat.cbdFrac, tauZ: cat.tau, dEff: cat.dEff };

const par = executePipelineSync({
  genKind: "parallel_channels", materialClass: "porous_medium", nz: 48, ny: 48, nx: 48, voxUm: 1.0
});
runs.parallel = { porosity: par.porosity, tauZ: par.tau, dEff: par.dEff, tauX: par.tauX };
console.log(JSON.stringify(runs));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])

    f45, f195, f451 = out["felt_45"], out["felt_195"], out["felt_451"]
    # Strictly monotonic compression physics
    assert f45["porosity"] > f195["porosity"] > f451["porosity"]
    assert f45["tauZ"] < f195["tauZ"] < f451["tauZ"]
    assert f45["sigmaZ"] < f195["sigmaZ"] < f451["sigmaZ"]
    assert f45["bridged"] and f195["bridged"] and f451["bridged"]
    assert f451["tauZ"] > f451["tauXY"]

    # Calibrated 451 kPa synthetic felt matches real DLS I12 451 kPa scan within plan tolerance
    assert abs(f451["porosity"] - real_eps) < 0.020
    assert abs(f451["tauZ"] - real_tau_z) < 0.10
    assert abs(f451["ssaInvUm"] - real_ssa_um) < 0.015

    # 3-phase cathode open-pore tortuosity factor identity: eps / tau_Z == D_eff
    cat = out["cathode"]
    assert abs((cat["porosity"] / cat["tauZ"]) - cat["dEff"]) < 1e-4

    # Analytical parallel Z channels at 50% porosity: exact tau_Z = 1.000, D_eff = 0.500, X blocked
    par = out["parallel"]
    assert abs(par["porosity"] - 0.500) < 1e-4
    assert abs(par["dEff"] - 0.500) < 1e-4
    assert abs(par["tauZ"] - 1.000) < 1e-3
    assert par["tauX"] > 50.0


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for JS SMS solver verification")
def test_sms_js_staggered_mac_analytical_and_fortran_parity() -> None:
    """Verify `docs_site/js/sms_solver.js` matches analytical parallel columns and compiled Fortran `sms`."""
    node_sms = """
import { generateValidationPhantom3D } from "./docs_site/js/generators.js";
import { coarsenPhaseForSms, solveSmsUnconfinedCore, evaluateSmsMechanics3D } from "./docs_site/js/sms_solver.js";
import { executePipelineSync } from "./docs_site/js/worker_engine.js";

// 1. Exact analytical check: 50% parallel vertical Z columns -> E_eff,Z / E_0 = 0.500
const parPhase = generateValidationPhantom3D({ kind: "parallel_channels", nz: 16, ny: 16, nx: 16 });
const parMech = evaluateSmsMechanics3D(parPhase, 16, 16, 16, {
  voxUm: 1.0, materialClass: "porous_medium", maxMechanicsSide: 16
});

// 2. 3D felt & cathode pipeline checks + raw 16^3 phase export for Fortran comparison
const felt = executePipelineSync({
  genKind: "felt", materialClass: "felt", nz: 48, ny: 48, nx: 48,
  voxUm: 1.30, clampingKpa: 195, featureUm: 10.6, seed: 42, computeMechanics: true
});
const cat16 = executePipelineSync({
  genKind: "cathode", materialClass: "cathode", nz: 16, ny: 16, nx: 16,
  voxUm: 2.5, porosity: 0.35, binderFrac: 0.0, featureUm: 10.0, seed: 108, solveAllAxes: false
});
const binPhase = Uint8Array.from(cat16.phase, (v) => (v > 0 ? 1 : 0));
const coarse16 = coarsenPhaseForSms(binPhase, 16, 16, 16, { maxSide: 16 });
const core16 = solveSmsUnconfinedCore(coarse16.fSolidXYZ, 16, 16, 16, {
  dx: 2.5e-6, youngsModulus: 140e9, poissonRatio: 0.28, appliedStrain: -1.0e-3,
  voidContrast: 1.0e-4, rtol: 1.0e-4, maxIter: 1500
});

console.log(JSON.stringify({
  parRel: parMech.relativeStiffness,
  feltAppliedMpa: felt.mechanics.appliedLoadMpa,
  feltPeakMpa: felt.mechanics.peakVonMisesMpa,
  jsEeffPa: core16.eEffPa,
  phaseList: Array.from(binPhase)
}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_sms],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout.strip().splitlines()[-1])

    # Parallel Z columns (50% solid) must give E_eff,Z / E_0 == 0.50 within 1%
    assert abs(res["parRel"] - 0.50) < 0.01
    # VRFB felt at 195 kPa scales stress to 0.195 MPa clamping load (MPa range, never GPa)
    assert abs(res["feltAppliedMpa"] - 0.195) < 1e-6
    assert 0.2 < res["feltPeakMpa"] < 50.0

    # When compiled Fortran `sms` is installed in the test environment, verify < 1% parity!
    try:
        import sms
    except ImportError:
        return

    phase_zyx = np.asarray(res["phaseList"], dtype=np.int32).reshape((16, 16, 16))
    vol_16 = bc.Volume.from_array(phase_zyx, voxel_size_um=2.5)
    e_eff_pa, _ = sms.effective_modulus(
        vol_16,
        direction="z",
        youngs_modulus=140.0e9,
        poisson_ratio=0.28,
        applied_strain=-1.0e-3,
        solid_phase=(1,),
        void_contrast=1.0e-4,
        rtol=1.0e-4,
        max_iter=1500,
        check_converged=False,
    )
    rel_diff_e = abs(res["jsEeffPa"] - float(e_eff_pa)) / max(float(e_eff_pa), 1.0)
    assert rel_diff_e < 0.01, f"JS vs Fortran SMS E_eff mismatch: {res['jsEeffPa']} vs {e_eff_pa}"


def test_banned_glossary_and_broken_api_strings_absent() -> None:
    """Enforce v0.6.0+ Language Glossary and ban deprecated URLs / broken API names across UI source."""
    banned_substrings = [
        "detour factor",
        "pathway tortuosity",
        "cauchy ssa",
        "ring-audited",
        "3d sdf generator",
        "dual flood-fill",
        "contact hotspot",
        "jameslehoux.com",
        "read_tiff_stack",
        "binarize_otsu",
        "dls_i12_felt_451kpa",
        "intersection resin web",
        "meniscus binder",
        "capillary CBD meniscus",
        "solid electrical wiring",
    ]
    targets = [
        REPO_ROOT / "docs_site" / "index.html",
        *sorted((REPO_ROOT / "docs_site" / "js").glob("*.js")),
        REPO_ROOT / "src" / "openimpala_hub" / "app" / "layout.py",
        REPO_ROOT / "src" / "openimpala_hub" / "app" / "callbacks.py",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        low = text.lower()
        for bad in banned_substrings:
            assert bad.lower() not in low, f"Found banned phrase {bad!r} in {path.relative_to(REPO_ROOT)}"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for JS XCT segmentation audit")
def test_v063_curated_real_xct_datasets_and_segmentation_models() -> None:
    """Verify all 5 curated v0.6.3 Real XCT stores, 3-phase NMC Multi-Otsu, GDL pores, I13 zero-noise, and ceramic polarity."""
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    import socket
    import threading

    docs_dir = REPO_ROOT / "docs_site"
    data_dir = docs_dir / "data"
    assert not (data_dir / "nlm25_dendritic_xct.ome.zarr").exists()
    for store_name in [
        "dls_i12_451kpa.ome.zarr",
        "nmc_cathode_nanoct.ome.zarr",
        "gdl_carbon_paper.ome.zarr",
        "dls_i13_zn13x_capillary.ome.zarr",
        "openimpala_ceramic_100.ome.zarr",
    ]:
        assert (data_dir / store_name / "0" / ".zarray").is_file(), f"Missing {store_name}"
        assert (data_dir / store_name / "labels" / "phase" / "0" / ".zarray").is_file(), f"Missing labels/phase in {store_name}"
        lbl_vol = bc.read_ome_zarr(data_dir / store_name, label="phase")
        assert lbl_vol.data.ndim == 3

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    handler = partial(SimpleHTTPRequestHandler, directory=str(docs_dir))
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        node_xct = f"""
import {{ extractXctRoiPhaseVolume, fetchXctSlice, segmentSlicePreview2D }} from "./docs_site/js/zarr_io.js";
const origFetch = globalThis.fetch;
globalThis.fetch = (u, opts) => origFetch(new URL(u, "http://127.0.0.1:{port}/"), opts);

function counts(phase) {{
  let p0 = 0, p1 = 0, p2 = 0;
  for (let i = 0; i < phase.length; i++) {{
    if (phase[i] === 0) p0++;
    else if (phase[i] === 1) p1++;
    else p2++;
  }}
  const n = phase.length;
  return {{ pore: p0 / n, solid: p1 / n, binder: p2 / n }};
}}

const i12 = await extractXctRoiPhaseVolume("dls_i12_451", {{ roiMode: "full2x", segMode: "auto" }});
const nmc = await extractXctRoiPhaseVolume("nmc_cathode_nanoct", {{ roiMode: "full2x", segMode: "auto" }});
const gdl = await extractXctRoiPhaseVolume("gdl_carbon_paper", {{ roiMode: "full2x", segMode: "auto" }});
const i13Full = await extractXctRoiPhaseVolume("dls_i13_zn13x", {{ roiMode: "full2x", segMode: "auto" }});
// Uniform interior Zeolite 13X crystal ROI (previously produced 50/50 salt-and-pepper noise!)
const i13Interior = await extractXctRoiPhaseVolume("dls_i13_zn13x", {{
  cx: 245, cy: 165, cz: 24, roiMode: "64", segMode: "auto"
}});
const cer = await extractXctRoiPhaseVolume("oi_ceramic_100", {{ roiMode: "full2x", segMode: "auto" }});
const slI12Z52 = await fetchXctSlice("dls_i12_451", 52);
const prevI12Z52 = segmentSlicePreview2D(slI12Z52.slice, slI12Z52.ny, slI12Z52.nx, slI12Z52.ds, {{
  segMode: "auto", labelSliceU8: slI12Z52.labelSlice
}});
const slI12Z53 = await fetchXctSlice("dls_i12_451", 53);
const prevI12Z53 = segmentSlicePreview2D(slI12Z53.slice, slI12Z53.ny, slI12Z53.nx, slI12Z53.ds, {{
  segMode: "auto", labelSliceU8: slI12Z53.labelSlice
}});
const slNmc = await fetchXctSlice("nmc_cathode_nanoct", 48);
const prevNmc = segmentSlicePreview2D(slNmc.slice, slNmc.ny, slNmc.nx, slNmc.ds, {{
  segMode: "auto", labelSliceU8: slNmc.labelSlice
}});

console.log(JSON.stringify({{
  i12: counts(i12.phase),
  i12Mode: i12.segModeUsed,
  i12Z52WallSolid: prevI12Z52.phase2d[75 * 192 + 88],
  i12Z52CoreSolid: prevI12Z52.phase2d[78 * 192 + 94],
  i12Z53CoreSolid: prevI12Z53.phase2d[68 * 192 + 90],
  nmc: counts(nmc.phase),
  gdl: counts(gdl.phase),
  i13Full: counts(i13Full.phase),
  i13Interior: counts(i13Interior.phase),
  cer: counts(cer.phase),
  nmcPreviewThresholds: prevNmc.thresholds
}}));
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_xct],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout.strip().splitlines()[-1])

        # 1. DLS I12 451 kPa 3D Tubular Paganin + Top-Hat (labels/phase): ~64.7% 2x pore, razor-straight z=52 & z=53 walls!
        assert res["i12Mode"] == "curated_3d"
        assert res["i12Z52WallSolid"] == 1
        assert res["i12Z52CoreSolid"] == 1
        assert res["i12Z53CoreSolid"] == 1
        assert 0.62 <= res["i12"]["pore"] <= 0.72
        # 2. NMC cathode nano-CT 3D-TV Multi-Otsu: realistic pore (~31.5%), binder (~27.9%), active (~40.5%)
        assert 0.22 <= res["nmc"]["pore"] <= 0.40
        assert 0.16 <= res["nmc"]["binder"] <= 0.38
        assert 0.30 <= res["nmc"]["solid"] <= 0.52
        assert len(res["nmcPreviewThresholds"]) == 2
        # 3. Carbon-paper GDL micro-CT: open macro-pores preserved (~75.6% pore, never filled into solid!)
        assert 0.70 <= res["gdl"]["pore"] <= 0.86
        # 4. DLS I13-2 Zeolite 13X: full 400x400 FOV (~76.5% pore) & interior crystal ROI >96% solid (zero photon-noise static!)
        assert 0.68 <= res["i13Full"]["pore"] <= 0.82
        assert res["i13Interior"]["solid"] >= 0.96
        # 5. OpenImpala 2-phase benchmark 100^3: fixed polarity -> ~60.2% raw / ~57.5% 2x majority-pooled pore
        assert 0.55 <= res["cer"]["pore"] <= 0.66
    finally:
        httpd.shutdown()

