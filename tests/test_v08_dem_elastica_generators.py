"""Verification suite for `OpenImpala-Hub v0.8.0` physics-based DEM / Laguerre / Elastica generators
and provenance-certified `PorousDiff` OME-Zarr staging:

1. Bit-exact `Mulberry32` + Box-Muller PRNG parity between JS (`generators.js`) and Python (`generators.py`).
2. Exact post-pruning solid & CBD mass conservation (`|eps_achieved - eps_expected| <= 0.005` across 5 seeds)
   for Calendered NMC Cathode, Calendered Flake Graphite Anode, and Elastica Carbon Felt in both JS and Python.
3. 5-seed ensemble tortuosity monotonicity, Flake Graphite Anode calendering anisotropy (`tau_Z / tau_XY > 4.5x`),
   and Cross-Runtime JS-vs-Python Statistical Equivalence solved identically with `openimpala 5.4.0`.
4. Zero floating solid / CBD voxels (periodic 6-connectivity), octant homogeneity (`sigma_octant < 0.045`),
   Pseudo-XCT forward attenuation output, and negative-electrode `BPX v1.0` + Python reproduction execution.
5. Strict `PorousDiff` provenance validation (`scripts/stage_porousdiff_gallery.py`), removal of mislabelled
   measured DLS I12 store from `data/porousdiff/`, and zero `kinematic_compress_volume` warping on gallery stores.
"""

from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import openimpala as oi
import pytest
from scipy import ndimage

from openimpala_hub.contracts import MicrostructureSpec
from openimpala_hub.engine.generators import (
    generate_calendered_cathode,
    generate_carbon_felt,
    generate_flake_graphite_anode,
    list_porousdiff_gallery,
    load_or_generate_microstructure,
    make_mulberry32,
    strain_from_clamping_kpa,
    synthesize_pseudo_xct_greyscale,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SEEDS_5 = (108, 208, 308, 408, 508)


def _load_stage_script():
    spec = importlib.util.spec_from_file_location(
        "stage_porousdiff_gallery",
        REPO_ROOT / "scripts" / "stage_porousdiff_gallery.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _count_periodic_6_components(mask: np.ndarray) -> int:
    if not np.any(mask):
        return 0
    comp, n_comp = ndimage.label(mask)
    if n_comp <= 1:
        return int(n_comp)
    parent = np.arange(n_comp + 1, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union_pairs(a: np.ndarray, b: np.ndarray) -> None:
        sel = (a > 0) & (b > 0) & (a != b)
        for u, v in zip(a[sel].ravel(), b[sel].ravel()):
            ru, rv = find(int(u)), find(int(v))
            if ru != rv:
                parent[rv] = ru

    union_pairs(comp[0, :, :], comp[-1, :, :])
    union_pairs(comp[:, 0, :], comp[:, -1, :])
    union_pairs(comp[:, :, 0], comp[:, :, -1])
    roots = {find(i) for i in range(1, n_comp + 1)}
    return len(roots)


def _assert_zero_floating_solid_and_cbd(phase: np.ndarray) -> None:
    solid = phase == 1
    cbd = phase == 2
    assert np.any(solid), "Expected non-empty active/backbone solid phase == 1"
    assert _count_periodic_6_components(solid) == 1, "Found floating disconnected solid component!"
    if np.any(cbd):
        assert _count_periodic_6_components(solid | cbd) == 1, "Found floating unattached CBD voxels!"


def _octant_porosity_std(phase: np.ndarray) -> float:
    nz, ny, nx = phase.shape
    hz, hy, hx = nz // 2, ny // 2, nx // 2
    octs = [
        float(np.mean(phase[z0:z1, y0:y1, x0:x1] == 0))
        for (z0, z1) in ((0, hz), (hz, nz))
        for (y0, y1) in ((0, hy), (hy, ny))
        for (x0, x1) in ((0, hx), (hx, nx))
    ]
    return float(np.std(octs))


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for cross-runtime PRNG parity")
def test_mulberry32_prng_bit_exact_js_vs_python() -> None:
    node_code = """
import { makeRng } from "./docs_site/js/generators.js";
const { unif, randn } = makeRng(108);
const u = [], g = [];
for (let i = 0; i < 64; i++) { u.push(unif()); g.push(randn()); }
console.log(JSON.stringify({ u, g }));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    js_vals = json.loads(proc.stdout.strip().splitlines()[-1])
    unif, randn = make_mulberry32(108)
    py_u, py_g = [], []
    for _ in range(64):
        py_u.append(unif())
        py_g.append(randn())
    assert np.allclose(js_vals["u"], py_u, atol=1e-15, rtol=0.0)
    assert np.allclose(js_vals["g"], py_g, atol=1e-15, rtol=0.0)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for JS/Python mass-conservation check")
def test_post_pruning_mass_conservation_5_seeds_js_and_python() -> None:
    """Verify exact post-pruning solid & CBD mass conservation (within +/-0.5 percentage points) across 5 seeds."""
    strains = [0.00, 0.12, 0.24, 0.32]
    kpas = [45.0, 195.0, 451.0]

    # 1. Python realisations (48^3 across all 5 seeds and all strains/pressures)
    for st in strains:
        exp_eps = 1.0 - 0.50 / (1.0 - st)
        exp_cbd_cat = (0.50 * 0.16) / (1.0 - st)
        exp_cbd_ano = (0.50 * 0.08) / (1.0 - st)
        for sd in SEEDS_5:
            cat = generate_calendered_cathode(
                (48, 48, 48),
                uncalendered_porosity=0.50,
                calender_strain=st,
                binder_solid_share=0.16,
                median_radius_vox=3.1,
                seed=sd,
            )
            _assert_zero_floating_solid_and_cbd(cat)
            assert abs(float(np.mean(cat == 0)) - exp_eps) <= 0.005
            assert abs(float(np.mean(cat == 2)) - exp_cbd_cat) <= 0.005

            ano = generate_flake_graphite_anode(
                (48, 48, 48),
                uncalendered_porosity=0.50,
                calender_strain=st,
                binder_solid_share=0.08,
                median_radius_vox=3.1,
                aspect_ratio=2.8,
                seed=sd,
            )
            _assert_zero_floating_solid_and_cbd(ano)
            assert abs(float(np.mean(ano == 0)) - exp_eps) <= 0.005
            assert abs(float(np.mean(ano == 2)) - exp_cbd_ano) <= 0.005

    for kpa in kpas:
        exp_felt_eps = 1.0 - (1.0 - 0.892) / (1.0 - strain_from_clamping_kpa(kpa))
        for sd in SEEDS_5:
            felt = generate_carbon_felt(
                (64, 64, 64),
                base_porosity=0.892,
                clamping_kpa=kpa,
                fiber_radius_vox=2.865,
                seed=sd,
            )
            _assert_zero_floating_solid_and_cbd(felt)
            assert abs(float(np.mean(felt == 0)) - exp_felt_eps) <= 0.005

    # 2. Node.js realisations across all 5 seeds and all strains/pressures
    node_mass = """
import { generateCarbonFelt3D, generateCalenderedCathode3D, generateFlakeGraphiteAnode3D, strainFromClampingKpa } from "./docs_site/js/generators.js";
const seeds = [108, 208, 308, 408, 508];
const strains = [0.00, 0.12, 0.24, 0.32];
const kpas = [45, 195, 451];
const frac = (arr, v) => { let c = 0; for (let i = 0; i < arr.length; i++) if (arr[i] === v) c++; return c / arr.length; };
const out = { cat: [], ano: [], felt: [] };
for (const st of strains) {
  for (const sd of seeds) {
    const c = generateCalenderedCathode3D({ nz: 48, ny: 48, nx: 48, uncalenderedPorosity: 0.50, calenderStrain: st, binderSolidShare: 0.16, d50Um: 10.0, voxUm: 1.62, wantPseudoXct: false, seed: sd });
    out.cat.push({ st, sd, eps: frac(c, 0), cbd: frac(c, 2) });
    const a = generateFlakeGraphiteAnode3D({ nz: 48, ny: 48, nx: 48, uncalenderedPorosity: 0.50, calenderStrain: st, binderSolidShare: 0.08, d50Um: 12.5, voxUm: 2.02, wantPseudoXct: false, seed: sd });
    out.ano.push({ st, sd, eps: frac(a, 0), cbd: frac(a, 2) });
  }
}
for (const kpa of kpas) {
  const exp = 1.0 - (1.0 - 0.892) / (1.0 - strainFromClampingKpa(kpa));
  for (const sd of seeds) {
    const f = generateCarbonFelt3D({ nz: 64, ny: 64, nx: 64, basePorosity: 0.892, clampingKpa: kpa, fiberDiamUm: 10.6, voxUm: 1.85, wantPseudoXct: false, seed: sd });
    out.felt.push({ kpa, sd, eps: frac(f, 0), exp });
  }
}
console.log(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_mass],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    js_out = json.loads(proc.stdout.strip().splitlines()[-1])
    for rec in js_out["cat"]:
        exp_eps = 1.0 - 0.50 / (1.0 - rec["st"])
        exp_cbd = (0.50 * 0.16) / (1.0 - rec["st"])
        assert abs(rec["eps"] - exp_eps) <= 0.005, f"JS cathode mass drift: {rec}"
        assert abs(rec["cbd"] - exp_cbd) <= 0.005, f"JS cathode CBD drift: {rec}"
    for rec in js_out["ano"]:
        exp_eps = 1.0 - 0.50 / (1.0 - rec["st"])
        exp_cbd = (0.50 * 0.08) / (1.0 - rec["st"])
        assert abs(rec["eps"] - exp_eps) <= 0.005, f"JS anode mass drift: {rec}"
        assert abs(rec["cbd"] - exp_cbd) <= 0.005, f"JS anode CBD drift: {rec}"
    for rec in js_out["felt"]:
        assert abs(rec["eps"] - rec["exp"]) <= 0.005, f"JS felt mass drift: {rec}"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for JS-vs-Python statistical equivalence")
def test_5_seed_tortuosity_monotonicity_anisotropy_and_js_python_equivalence() -> None:
    """Verify 5-seed ensemble tau_Z monotonicity, graphite anisotropy, and JS-vs-Python openimpala equivalence."""
    # Generate raw 64^3 phase volumes in Node.js across 5 seeds and ship base64 bytes to Python
    # so BOTH JS and Python structures are evaluated identically by OpenImpala 5.4.0!
    node_gen = """
import { generateCarbonFelt3D, generateCalenderedCathode3D, generateFlakeGraphiteAnode3D } from "./docs_site/js/generators.js";
const seeds = [108, 208, 308, 408, 508];
const encode = (u8) => Buffer.from(u8.buffer, u8.byteOffset, u8.byteLength).toString("base64");
const payload = { felt195: [], cat_strains: {}, ano0: [], ano26: [] };
for (const st of [0.00, 0.12, 0.24, 0.32]) {
  payload.cat_strains[st.toFixed(2)] = seeds.map((sd) =>
    encode(generateCalenderedCathode3D({
      nz: 64, ny: 64, nx: 64, uncalenderedPorosity: 0.50, calenderStrain: st,
      binderSolidShare: 0.16, d50Um: 10.0, voxUm: 1.65, wantPseudoXct: false, seed: sd
    }))
  );
}
for (const sd of seeds) {
  payload.felt195.push(encode(generateCarbonFelt3D({
    nz: 64, ny: 64, nx: 64, basePorosity: 0.892, clampingKpa: 195.0,
    fiberDiamUm: 10.6, voxUm: 1.85, wantPseudoXct: false, seed: sd
  })));
  payload.ano0.push(encode(generateFlakeGraphiteAnode3D({
    nz: 64, ny: 64, nx: 64, uncalenderedPorosity: 0.50, calenderStrain: 0.00,
    binderSolidShare: 0.08, d50Um: 12.5, voxUm: 2.00, aspectRatio: 2.8, wantPseudoXct: false, seed: sd
  })));
  payload.ano26.push(encode(generateFlakeGraphiteAnode3D({
    nz: 64, ny: 64, nx: 64, uncalenderedPorosity: 0.50, calenderStrain: 0.26,
    binderSolidShare: 0.08, d50Um: 12.5, voxUm: 2.00, aspectRatio: 2.8, wantPseudoXct: false, seed: sd
  })));
}
console.log(JSON.stringify(payload));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_gen],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    js_b64 = json.loads(proc.stdout.strip().splitlines()[-1])

    def decode_vol(b64_str: str) -> np.ndarray:
        raw = base64.b64decode(b64_str)
        return np.frombuffer(raw, dtype=np.uint8).reshape((64, 64, 64)).astype(np.int32)

    def eval_ensemble(vols: list[np.ndarray], vox_m: float, *, max_octant_std: float = 0.045) -> dict[str, float]:
        eps_l, cbd_l, tz_l, tx_l, ty_l, ssa_l = [], [], [], [], [], []
        for v in vols:
            _assert_zero_floating_solid_and_cbd(v)
            assert _octant_porosity_std(v) < max_octant_std
            eps_l.append(float(np.mean(v == 0)))
            cbd_l.append(float(np.mean(v == 2)))
            res = oi.tortuosity_all(v, phase=0, directions=("x", "y", "z"), voxel_size=vox_m, solver="mlmg")
            tz_l.append(float(res["z"].tortuosity))
            tx_l.append(float(res["x"].tortuosity))
            ty_l.append(float(res["y"].tortuosity))
            ssa_l.append(float(oi.specific_surface_area(v, phase_a=0, voxel_size=vox_m).ssa))
        return {
            "eps": float(np.mean(eps_l)),
            "cbd": float(np.mean(cbd_l)),
            "tau_z": float(np.mean(tz_l)),
            "tau_x": float(np.mean(tx_l)),
            "tau_xy": float(0.5 * (np.mean(tx_l) + np.mean(ty_l))),
            "ssa": float(np.mean(ssa_l)),
        }

    with oi.Session():
        # A. Cathode 4-step calendering sweep (JS & Python 5-seed monotonicity + equivalence)
        js_cat_tz: list[float] = []
        py_cat_tz: list[float] = []
        for st in (0.00, 0.12, 0.24, 0.32):
            js_vols = [decode_vol(b) for b in js_b64["cat_strains"][f"{st:.2f}"]]
            py_vols = [
                generate_calendered_cathode(
                    (64, 64, 64),
                    uncalendered_porosity=0.50,
                    calender_strain=st,
                    binder_solid_share=0.16,
                    median_radius_vox=10.0 * 0.5 / 1.65,
                    seed=sd,
                )
                for sd in SEEDS_5
            ]
            m_js = eval_ensemble(js_vols, 1.65e-6)
            m_py = eval_ensemble(py_vols, 1.65e-6)
            js_cat_tz.append(m_js["tau_z"])
            py_cat_tz.append(m_py["tau_z"])

            assert abs(m_js["eps"] - m_py["eps"]) <= 0.003
            assert abs(m_js["cbd"] - m_py["cbd"]) <= 0.003
            assert abs(m_js["tau_z"] - m_py["tau_z"]) / m_py["tau_z"] <= 0.05
            assert abs(m_js["tau_x"] - m_py["tau_x"]) / m_py["tau_x"] <= 0.05
            assert abs(m_js["ssa"] - m_py["ssa"]) / m_py["ssa"] <= 0.05

        assert js_cat_tz[0] < js_cat_tz[1] < js_cat_tz[2] < js_cat_tz[3]
        assert py_cat_tz[0] < py_cat_tz[1] < py_cat_tz[2] < py_cat_tz[3]

        # B. Flake Graphite Anode anisotropy & calendering alignment (JS & Python 5-seed equivalence)
        m_ano0_js = eval_ensemble([decode_vol(b) for b in js_b64["ano0"]], 2.00e-6)
        m_ano0_py = eval_ensemble(
            [
                generate_flake_graphite_anode(
                    (64, 64, 64),
                    uncalendered_porosity=0.50,
                    calender_strain=0.00,
                    binder_solid_share=0.08,
                    median_radius_vox=12.5 * 0.5 / 2.00,
                    aspect_ratio=2.8,
                    seed=sd,
                )
                for sd in SEEDS_5
            ],
            2.00e-6,
        )
        m_ano26_js = eval_ensemble([decode_vol(b) for b in js_b64["ano26"]], 2.00e-6)
        m_ano26_py = eval_ensemble(
            [
                generate_flake_graphite_anode(
                    (64, 64, 64),
                    uncalendered_porosity=0.50,
                    calender_strain=0.26,
                    binder_solid_share=0.08,
                    median_radius_vox=12.5 * 0.5 / 2.00,
                    aspect_ratio=2.8,
                    seed=sd,
                )
                for sd in SEEDS_5
            ],
            2.00e-6,
        )

        aniso0_py = m_ano0_py["tau_z"] / m_ano0_py["tau_xy"]
        aniso26_py = m_ano26_py["tau_z"] / m_ano26_py["tau_xy"]
        aniso0_js = m_ano0_js["tau_z"] / m_ano0_js["tau_xy"]
        aniso26_js = m_ano26_js["tau_z"] / m_ano26_js["tau_xy"]
        assert aniso0_py > 2.2 and aniso0_js > 2.2
        assert aniso26_py > 4.5 and aniso26_js > 4.5
        assert aniso26_py > aniso0_py and aniso26_js > aniso0_js

        for m_j, m_p in ((m_ano0_js, m_ano0_py), (m_ano26_js, m_ano26_py)):
            assert abs(m_j["eps"] - m_p["eps"]) <= 0.003
            assert abs(m_j["cbd"] - m_p["cbd"]) <= 0.003
            assert abs(m_j["tau_z"] - m_p["tau_z"]) / m_p["tau_z"] <= 0.05
            assert abs(m_j["tau_x"] - m_p["tau_x"]) / m_p["tau_x"] <= 0.05
            assert abs(m_j["ssa"] - m_p["ssa"]) / m_p["ssa"] <= 0.05

        # C. Elastica Carbon Felt 195 kPa (JS & Python 5-seed equivalence; 32^3 octants hold ~7 discrete 10.6 um fibres vs I12 oct_std=0.141)
        m_felt_js = eval_ensemble([decode_vol(b) for b in js_b64["felt195"]], 1.85e-6, max_octant_std=0.095)
        m_felt_py = eval_ensemble(
            [
                generate_carbon_felt(
                    (64, 64, 64),
                    base_porosity=0.892,
                    clamping_kpa=195.0,
                    fiber_radius_vox=10.6 * 0.5 / 1.85,
                    seed=sd,
                )
                for sd in SEEDS_5
            ],
            1.85e-6,
            max_octant_std=0.095,
        )
        assert abs(m_felt_js["eps"] - m_felt_py["eps"]) <= 0.003
        assert abs(m_felt_js["tau_z"] - m_felt_py["tau_z"]) / m_felt_py["tau_z"] <= 0.05
        assert abs(m_felt_js["tau_x"] - m_felt_py["tau_x"]) / m_felt_py["tau_x"] <= 0.05
        assert abs(m_felt_js["ssa"] - m_felt_py["ssa"]) / m_felt_py["ssa"] <= 0.05


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for anode BPX & reproduce check")
def test_pseudo_xct_forward_model_and_anode_bpx_reproduce_execution(tmp_path: Path) -> None:
    """Verify Pseudo-XCT 8-bit synthesis and execute exported Flake Graphite Anode BPX + Python script."""
    cat = generate_calendered_cathode((32, 32, 32), uncalendered_porosity=0.50, calender_strain=0.20, seed=108)
    raw_py = synthesize_pseudo_xct_greyscale(cat, seed=108)
    assert raw_py.dtype == np.uint8 and raw_py.shape == (32, 32, 32)
    assert float(raw_py[cat == 1].mean()) > float(raw_py[cat == 2].mean()) > float(raw_py[cat == 0].mean())

    node_anode = """
import { executePipelineSync } from "./docs_site/js/worker_engine.js";
import { buildBpxJson, buildPythonReproduceScript } from "./docs_site/js/python_snippet.js";
const run = executePipelineSync({
  genKind: "anode", materialClass: "anode", nz: 32, ny: 32, nx: 32,
  voxUm: 2.00, uncalenderedPorosity: 0.50, calenderStrain: 0.22,
  binderSolidShare: 0.08, featureUm: 12.5, seed: 208, computeMechanics: true
});
console.log(JSON.stringify({
  hasRawVol: run.rawVol instanceof Uint8Array && run.rawVol.length === 32768,
  genMs: run.genMs,
  solidModGpa: run.mechanics.solidModulusGpa,
  bpx: JSON.parse(buildBpxJson(run)),
  pyScript: buildPythonReproduceScript(run)
}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_anode],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["hasRawVol"] is True
    assert isinstance(res["genMs"], int) and res["genMs"] >= 0
    assert res["solidModGpa"] == pytest.approx(32.0)
    assert "Negative electrode" in res["bpx"]["Parameterisation"]
    assert "Positive electrode" not in res["bpx"]["Parameterisation"]
    assert 'electrode="negative"' in res["pyScript"]

    script_file = tmp_path / "reproduce_anode.py"
    script_file.write_text(res["pyScript"], encoding="utf-8")
    py_run = subprocess.run(
        [sys.executable, str(script_file)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PyBaMM parameter dict:" in py_run.stdout


def test_porousdiff_provenance_staging_and_zero_virtual_compression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify mislabelled measured DLS I12 store is gone from data/porousdiff/ and staged stores never warp."""
    repo_pd = REPO_ROOT / "data" / "porousdiff"
    assert not (repo_pd / "dls_i12_451kpa_phase.ome.zarr").exists()
    assert list_porousdiff_gallery(repo_pd) == []

    stage_mod = _load_stage_script()
    valid_sha = "a" * 64

    # Reject non-generated / measured XCT or missing SHA-256
    with pytest.raises(ValueError, match="is_generated=True"):
        stage_mod.validate_porousdiff_provenance(
            {
                "data_origin": "porousdiff",
                "is_generated": False,
                "not_measured_xct": False,
                "model_name": "PorousDiff-3D-DDPM-UNet",
                "model_version": "0.2.0",
                "checkpoint_name": "ckpt.pth",
                "checkpoint_sha256": valid_sha,
                "sampling_parameters": {"conditioning": {"clamping_kpa": 195.0}},
                "seed": 42,
            }
        )
    with pytest.raises(ValueError, match="64-character hex SHA-256"):
        stage_mod.build_porousdiff_provenance(
            checkpoint_name="ckpt.pth",
            checkpoint_sha256="not_a_sha",
            target_porosity=0.72,
            clamping_kpa=195.0,
        )

    # Stage a certified generated volume via CLI main() and verify zero kinematic_compress_volume warping
    synth_phase = generate_carbon_felt((24, 24, 24), base_porosity=0.892, clamping_kpa=195.0, seed=42).astype(np.uint8)
    expected_porosity = float(np.mean(synth_phase == 0))
    in_npy = tmp_path / "sampled.npy"
    gallery_dir = tmp_path / "gallery"
    np.save(in_npy, synth_phase)

    rc = stage_mod.main(
        [
            "--output-dir",
            str(gallery_dir),
            "--input-npy",
            str(in_npy),
            "--checkpoint-name",
            "porousdiff_v02_felt.pth",
            "--checkpoint-sha256",
            valid_sha,
            "--clamping-kpa",
            "195",
            "--target-porosity",
            f"{expected_porosity:.4f}",
            "--voxel-size-um",
            "1.30",
            "--seed",
            "42",
        ]
    )
    assert rc == 0

    monkeypatch.setenv("OPENIMPALA_HUB_POROUSDIFF_DIR", str(gallery_dir))
    entries = list_porousdiff_gallery()
    assert len(entries) == 1
    assert "Not Measured XCT" in entries[0]["label"]
    assert entries[0]["porousdiff_provenance"]["is_generated"] is True
    assert entries[0]["porousdiff_provenance"]["checkpoint_sha256"] == valid_sha

    # Requesting clamping_kpa=451.0 (+256 kPa higher than staged 195 kPa) MUST NOT apply kinematic_compress_volume!
    vol, origin, precision, _ = load_or_generate_microstructure(
        MicrostructureSpec(source_kind="porousdiff_gallery", shape=(24, 24, 24), clamping_kpa=451.0)
    )
    assert origin == "porousdiff"
    assert "not measured XCT" in precision
    assert "kinematic compression" not in precision
    assert float(np.mean(np.asarray(vol.data) == 0)) == pytest.approx(expected_porosity, abs=1e-6)
    assert vol.provenance["porousdiff_provenance"]["checkpoint_sha256"] == valid_sha
