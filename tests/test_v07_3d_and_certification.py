"""Scientific & engineering verification suite for `OpenImpala-Hub v0.7.0`:

1. Single source of truth for physical voxel size (`1.30 um/px` on DLS I12 Module 4) across
   OME-Zarr `.zattrs`, `manifest.json`, `zarr_io.js`, Python presets/contracts, and `README.md`.
2. Marching Cubes `(Z, Y, X) -> (X, Y, Z)` physical `um` axis order, true aspect ratio on
   shallow anisotropic sheets (MSc Ch. 8.1), cylindrical `r/R` rim cutoff, and binary `.STL` export.
3. 3-category 6-connected pore cluster classification (`Through-connected`, `Boundary-truncated`,
   and `Enclosed internal voids` — ensuring boundary-cut pores are never miscounted as isolated voids).
4. Marching Cubes `SSA_mesh` accuracy on resolved spheres (`4*pi*R^2 / L^3`) and rotational
   invariance on tilted cylinders (`< 3%` variation vs voxel face-counting anisotropy).
5. Converged `Float64` `SGS-PCG` (`|dJ/J| < 0.1%`), unified 6-connected solid conduction, and
   divergence-free `RT0` 3D streamline conservation on non-trivial BCC & pinhole benchmarks
   (plus strict suppression on unconverged potential fields).
6. Analytical `SMS` mechanics check (50% uniaxial columns `E_eff,Z / E_0 = 0.500` & uniform
   `sigma_vM` + Hashin–Shtrikman porous upper bound on load-bearing 3D BCC sphere composite).
7. Headline threshold-band `tau_Z(T)` certification sweep monotonicity & convergence on DLS I12 XCT.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

import basecoat as bc
import numpy as np
import pytest

from openimpala_hub.contracts import MicrostructureSpec
from openimpala_hub.presets import make_carbon_felt_spec

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_verify_script():
    script_path = REPO_ROOT / "scripts" / "verify_nexus_voxel_size.py"
    spec = importlib.util.spec_from_file_location("verify_nexus_voxel_size", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_voxel_scale_single_source_of_truth_and_nexus_inspector(tmp_path: Path) -> None:
    """Verify `1.30 um/px` DLS I12 single source of truth across Python, OME-Zarr, manifest, and JS."""
    mod = _load_verify_script()
    verified = mod.verify_repo_voxel_consistency(REPO_ROOT)
    assert verified["dls_i12_451kpa.ome.zarr"] == pytest.approx(1.30, abs=1e-4)
    assert verified["nmc_cathode_nanoct.ome.zarr"] == pytest.approx(0.26, abs=1e-4)
    assert verified["gdl_carbon_paper.ome.zarr"] == pytest.approx(2.25, abs=1e-4)
    assert verified["dls_i13_zn13x_capillary.ome.zarr"] == pytest.approx(3.25, abs=1e-4)
    assert verified["openimpala_ceramic_100.ome.zarr"] == pytest.approx(1.00, abs=1e-4)

    # Python contracts & carbon felt presets default to calibrated 1.30 um/px (never stale 1.6)
    assert MicrostructureSpec(source_kind="carbon_felt").voxel_size_um == pytest.approx((1.30, 1.30, 1.30), abs=1e-6)
    assert make_carbon_felt_spec().voxel_size_um == pytest.approx((1.30, 1.30, 1.30), abs=1e-6)

    # Ensure README.md, CITATION.cff, and pyproject.toml credit Peter Soar, Ali Humza Butt, Asif Ali & Calum Green
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    citation = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for doc in (readme, citation, pyproject):
        assert "Soar" in doc and "Peter" in doc
        assert "Butt" in doc and "Humza" in doc
        assert "Calum" in doc and "Green" in doc
        assert "Sharif" not in doc
    assert "1.6 µm/px" not in readme and "1.6 um/px" not in readme

    # Verify NeXus inspector handles both raw NXtomo detector headers and Savu process lists
    import h5py

    raw_nxs = tmp_path / "i12_raw_scan.nxs"
    with h5py.File(raw_nxs, "w") as f:
        ds = f.create_dataset("entry1/tomo_entry/instrument/detector/image_pixel_size", data=np.array([1.30e-6]))
        ds.attrs["units"] = "m"
    info_raw = mod.inspect_nexus_voxel_size(raw_nxs)
    assert info_raw["kind"] == "nexus_acquisition"
    assert info_raw["voxel_um"] == pytest.approx(1.30, abs=1e-4)

    savu_nxs = tmp_path / "savu_process_list.nxs"
    with h5py.File(savu_nxs, "w") as f:
        f.create_group("entry/plugin")
        f.create_group("entry/savu_notes")
    info_savu = mod.inspect_nexus_voxel_size(savu_nxs)
    assert info_savu["kind"] == "savu_process_list"
    assert info_savu["voxel_um"] is None


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for 3D geometry & STL tests")
def test_marching_cubes_axis_order_aspect_ratio_rim_mask_and_binary_stl() -> None:
    """Guard against `(Z, Y, X)` axis transposition and unit-cube stretching (MSc Ch. 8.1), plus `.STL` units."""
    node_probe = """
import { extractIsosurface3D, encodeBinaryStl } from "./docs_site/js/marching_cubes.js";

// Shallow anisotropic sheet (nz=20, ny=80, nx=100 at 2.25 um/px -> 225 x 180 x 45 um)
const nz = 20, ny = 80, nx = 100, vox = 2.25;
const vol = new Uint8Array(nz * ny * nx);
for (let z = 2; z < nz - 2; z++) {
  for (let y = 4; y < ny - 4; y++) {
    for (let x = 5; x < nx - 5; x++) {
      vol[(z * ny + y) * nx + x] = 220;
    }
  }
}
const iso = extractIsosurface3D(vol, nz, ny, nx, { threshold: 128, spacingUm: vox });
let minX = Infinity, maxX = -Infinity;
let minY = Infinity, maxY = -Infinity;
let minZ = Infinity, maxZ = -Infinity;
for (let i = 0; i < iso.positions.length; i += 3) {
  const x = iso.positions[i], y = iso.positions[i + 1], z = iso.positions[i + 2];
  if (x < minX) minX = x; if (x > maxX) maxX = x;
  if (y < minY) minY = y; if (y > maxY) maxY = y;
  if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
}

// Cylindrical rim mask test: bright outer wall at r > 0.78*R + interior sphere at centre
const cNz = 24, cNy = 64, cNx = 64, cVox = 3.25;
const capVol = new Uint8Array(cNz * cNy * cNx);
const cxPx = 32, cyPx = 32, Rpx = 28;
for (let z = 2; z < cNz - 2; z++) {
  for (let y = 0; y < cNy; y++) {
    for (let x = 0; x < cNx; x++) {
      const r = Math.hypot(x - cxPx, y - cyPx);
      const r3 = Math.hypot(x - cxPx, y - cyPx, (z - 12));
      if ((r >= 23 && r <= 27) || r3 <= 7.0) {
        capVol[(z * cNy + y) * cNx + x] = 230;
      }
    }
  }
}
const circleUm = { cxUm: cxPx * cVox, cyUm: cyPx * cVox, rUm: Rpx * cVox };
const unmasked = extractIsosurface3D(capVol, cNz, cNy, cNx, { threshold: 128, spacingUm: cVox, rimCutoff: 1.0, circleUm });
const peeled = extractIsosurface3D(capVol, cNz, cNy, cNx, { threshold: 128, spacingUm: cVox, rimCutoff: 0.72, circleUm });
let maxRadPeeled = 0;
for (let i = 0; i < peeled.positions.length; i += 3) {
  const dx = peeled.positions[i] - circleUm.cxUm;
  const dy = peeled.positions[i + 1] - circleUm.cyUm;
  maxRadPeeled = Math.max(maxRadPeeled, Math.hypot(dx, dy));
}

const stlBytes = encodeBinaryStl(iso.positions, iso.indices);
const dv = new DataView(stlBytes.buffer, stlBytes.byteOffset, stlBytes.byteLength);
console.log(JSON.stringify({
  spanX: maxX - minX,
  spanY: maxY - minY,
  spanZ: maxZ - minZ,
  triCount: iso.triangleCount,
  stlByteLen: stlBytes.byteLength,
  stlHeader: new TextDecoder("ascii").decode(stlBytes.subarray(0, 48)),
  stlTriHeader: dv.getUint32(80, true),
  unmaskedTris: unmasked.triangleCount,
  peeledTris: peeled.triangleCount,
  maxRadPeeled,
  rimLimitUm: 0.72 * circleUm.rUm + cVox
}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])

    # Expected slab interior spans: X ~ (100 - 10)*2.25 = 202.5 um, Y ~ (80 - 8)*2.25 = 162 um, Z ~ (20 - 4)*2.25 = 36 um
    assert out["spanX"] == pytest.approx(202.5, abs=3.0)
    assert out["spanY"] == pytest.approx(162.0, abs=3.0)
    assert out["spanZ"] == pytest.approx(36.0, abs=3.0)
    assert out["spanX"] > out["spanY"] > 4.0 * out["spanZ"]

    # Binary STL contract: 80-byte header + 4-byte uint32 count + 50 bytes per triangle
    assert out["stlTriHeader"] == out["triCount"]
    assert out["stlByteLen"] == 84 + 50 * out["triCount"]
    assert "units: um" in out["stlHeader"]

    # Cylindrical rim cutoff removes outer capillary ring while keeping interior sphere
    assert out["unmaskedTris"] > 3 * out["peeledTris"]
    assert out["peeledTris"] > 100
    assert out["maxRadPeeled"] <= out["rimLimitUm"]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for 3-way cluster & connectivity tests")
def test_three_category_pore_clusters_boundary_cut_and_6_connected_diagonal_block() -> None:
    """Verify boundary-cut pores are separated from enclosed voids and diagonal-only touches do not conduct."""
    node_probe = """
import { labelPoreClusters3D, CLUSTER_THROUGH, CLUSTER_BOUNDARY_TRUNCATED, CLUSTER_ENCLOSED_VOID } from "./docs_site/js/marching_cubes.js";
import { solveAxisLaplacePCG, solveSolidBackbonePCG } from "./docs_site/js/pcg_solver.js";

// 1. 48^3 solid block (phase=1) containing:
//    (a) Z-spanning pore channel around (y=24, x=24) -> CLUSTER_THROUGH
//    (b) Spherical pore centred at x=0 boundary (y=24, z=24, R=6) -> CLUSTER_BOUNDARY_TRUNCATED (NOT enclosed void!)
//    (c) Strictly interior spherical void at (x=36, y=12, z=14, R=4.5) -> CLUSTER_ENCLOSED_VOID
const N = 48;
const phase = new Uint8Array(N * N * N).fill(1);
for (let z = 0; z < N; z++) {
  for (let y = 22; y <= 26; y++) {
    for (let x = 22; x <= 26; x++) {
      phase[(z * N + y) * N + x] = 0;
    }
  }
}
for (let z = 0; z < N; z++) {
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      if (Math.hypot(x - 0, y - 24, z - 24) <= 6.0) phase[(z * N + y) * N + x] = 0;
      if (Math.hypot(x - 36, y - 12, z - 14) <= 4.5) phase[(z * N + y) * N + x] = 0;
    }
  }
}
const cl = labelPoreClusters3D(phase, N, N, N, 1.5);

// 2. Unified 6-connected rule check: two chambers / pillars touching ONLY across a 3D corner/edge diagonal
//    must NOT percolate in either pore diffusion or solid conduction!
const M = 16;
const diagPore = new Uint8Array(M * M * M).fill(1);
for (let z = 0; z < 8; z++) diagPore[(z * M + 7) * M + 7] = 0;
for (let z = 8; z < M; z++) diagPore[(z * M + 8) * M + 8] = 0; // 26-neighbor of (7,7,7), NOT 6-neighbor!
const poreRes = solveAxisLaplacePCG(diagPore, M, M, M, "z", { wantFields: false });

const diagSolid = new Uint8Array(M * M * M).fill(0);
for (let z = 0; z < 8; z++) diagSolid[(z * M + 7) * M + 7] = 1;
for (let z = 8; z < M; z++) diagSolid[(z * M + 8) * M + 8] = 1;
const solidRes = solveSolidBackbonePCG(diagSolid, M, M, M);

console.log(JSON.stringify({
  throughCount: cl.throughClusterCount,
  bndCount: cl.boundaryClusterCount,
  encCount: cl.enclosedClusterCount,
  largestEncUm3: cl.largestEnclosedUm3,
  cutLabelAtOrigin: cl.categoryVol[(24 * N + 24) * N + 0],
  encLabelInterior: cl.categoryVol[(14 * N + 12) * N + 36],
  thrLabelChannel: cl.categoryVol[(24 * N + 24) * N + 24],
  CLUSTER_THROUGH, CLUSTER_BOUNDARY_TRUNCATED, CLUSTER_ENCLOSED_VOID,
  diagPoreDeff: poreRes.dEff,
  diagSolidBridged: solidRes.bridged,
  diagSolidSigma: solidRes.sigmaZ
}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout.strip().splitlines()[-1])

    assert res["throughCount"] == 1
    assert res["bndCount"] == 1
    assert res["encCount"] == 1
    assert res["thrLabelChannel"] == res["CLUSTER_THROUGH"]
    assert res["cutLabelAtOrigin"] == res["CLUSTER_BOUNDARY_TRUNCATED"]
    assert res["encLabelInterior"] == res["CLUSTER_ENCLOSED_VOID"]
    # Analytical interior void volume: (4/3)*pi*(4.5*1.5)^3 ~ 1288 um^3
    assert 1050.0 <= res["largestEncUm3"] <= 1550.0

    # Strict 6-connectivity across both pore diffusion and solid conduction
    assert res["diagPoreDeff"] == 0.0
    assert res["diagSolidBridged"] is False
    assert res["diagSolidSigma"] == 0.0


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for Marching Cubes SSA tests")
def test_marching_cubes_ssa_sphere_accuracy_and_rotational_invariance() -> None:
    """Verify Marching Cubes `SSA_mesh` recovers analytical sphere area and eliminates staircase orientation bias."""
    node_probe = """
import { extractIsosurface3D, computeMarchingCubesSsa } from "./docs_site/js/marching_cubes.js";
import { buildSmoothSdfFromPhase } from "./docs_site/js/generators.js";

// 1. Resolved continuous SDF sphere of radius R = 18 um in L = 64 um box
const N = 64, vox = 1.0, R = 18.0;
const sdfSphere = new Float32Array(N * N * N);
const phaseSphere = new Uint8Array(N * N * N);
for (let z = 0; z < N; z++) {
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const d = R - Math.hypot(x + 0.5 - 32.0, y + 0.5 - 32.0, z + 0.5 - 32.0);
      sdfSphere[(z * N + y) * N + x] = d;
      phaseSphere[(z * N + y) * N + x] = d > 0 ? 1 : 0;
    }
  }
}
const isoCont = extractIsosurface3D(sdfSphere, N, N, N, { threshold: 0.0, spacingUm: vox });
const binSmoothSdf = buildSmoothSdfFromPhase(phaseSphere, N, N, N);
const ssaBin = computeMarchingCubesSsa(phaseSphere, N, N, N, vox, binSmoothSdf);

// 2. Capsule rod rotated by 0 deg vs 35 deg in XZ (eliminating staircase 4/pi = +27% bias)
function makeTiltedZRod(tiltRad) {
  const arr = new Float32Array(N * N * N);
  const sx = Math.sin(tiltRad), cz = Math.cos(tiltRad);
  const rc = 10.0, halfLen = 18.0;
  for (let z = 0; z < N; z++) {
    const dz = z + 0.5 - 32.0;
    for (let y = 0; y < N; y++) {
      const dy = y + 0.5 - 32.0;
      for (let x = 0; x < N; x++) {
        const dx = x + 0.5 - 32.0;
        const along = Math.max(-halfLen, Math.min(halfLen, dx * sx + dz * cz));
        const px = dx - along * sx;
        const pz = dz - along * cz;
        arr[(z * N + y) * N + x] = rc - Math.hypot(px, dy, pz);
      }
    }
  }
  return arr;
}
const rod0 = extractIsosurface3D(makeTiltedZRod(0.0), N, N, N, { threshold: 0.0, spacingUm: vox });
const rod35 = extractIsosurface3D(makeTiltedZRod((35.0 * Math.PI) / 180.0), N, N, N, { threshold: 0.0, spacingUm: vox });

console.log(JSON.stringify({
  exactSphereSsa: (4.0 * Math.PI * R * R) / (N * N * N),
  contSphereSsa: isoCont.ssaInvUm,
  binSmoothSsa: ssaBin.ssaMeshInvUm,
  rod0Ssa: rod0.ssaInvUm,
  rod35Ssa: rod35.ssaInvUm
}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])

    assert abs(out["contSphereSsa"] - out["exactSphereSsa"]) / out["exactSphereSsa"] < 0.015
    assert abs(out["binSmoothSsa"] - out["exactSphereSsa"]) / out["exactSphereSsa"] < 0.035

    rel_rot = abs(out["rod35Ssa"] - out["rod0Ssa"]) / out["rod0Ssa"]
    assert rel_rot < 0.015


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for streamline conservation tests")
def test_streamline_solid_impenetrability_flux_conservation_and_convergence_gate() -> None:
    """Test `RT0` streamlines on non-trivial BCC & pinhole geometries + strict unconverged field suppression."""
    node_probe = """
import { executePipelineSync } from "./docs_site/js/worker_engine.js";
import { traceFluxStreamlines3D } from "./docs_site/js/marching_cubes.js";

function auditCase(genKind, porosity = 0.68) {
  const run = executePipelineSync({
    genKind, materialClass: "porous_medium", nz: 48, ny: 48, nx: 48,
    porosity, voxUm: 1.25, solveAllAxes: false
  });
  const sl = traceFluxStreamlines3D(run.phase, run.phi, run.nz, run.ny, run.nx, {
    spacingUm: run.voxUm,
    numSeeds: 80,
    fluxMismatch: run.fluxMismatchZ
  });
  let solidViolations = 0;
  let totalVerts = 0;
  let reachedOutletCount = 0;
  for (const line of sl.streamlines) {
    if (line.reachedOutlet) reachedOutletCount++;
    const pts = line.pointsUm;
    for (let i = 0; i < pts.length; i += 3) {
      totalVerts++;
      const ix = Math.min(run.nx - 1, Math.max(0, Math.floor(pts[i] / run.voxUm)));
      const iy = Math.min(run.ny - 1, Math.max(0, Math.floor(pts[i + 1] / run.voxUm)));
      const iz = Math.min(run.nz - 1, Math.max(0, Math.floor(pts[i + 2] / run.voxUm)));
      if (run.phase[(iz * run.ny + iy) * run.nx + ix] === 1) solidViolations++;
    }
  }
  return {
    fluxMismatchZ: run.fluxMismatchZ,
    unconverged: sl.unconverged,
    lineCount: sl.streamlines.length,
    reachedOutletCount,
    fluxRatioMid: sl.midPlaneFluxRatio,
    solidViolations,
    totalVerts
  };
}

const bcc = auditCase("bcc_spheres", 0.68);
const pinhole = auditCase("pinhole_throat", 0.50);

// Unconverged gate test: artificially pass fluxMismatch = 0.05 (5% > 1.5% gate) -> must refuse to trace!
const dummyRun = executePipelineSync({
  genKind: "pinhole_throat", materialClass: "porous_medium", nz: 32, ny: 32, nx: 32, voxUm: 1.0, solveAllAxes: false
});
const blocked = traceFluxStreamlines3D(dummyRun.phase, dummyRun.phi, 32, 32, 32, {
  spacingUm: 1.0, seedCount: 40, fluxMismatch: 0.05
});

console.log(JSON.stringify({ bcc, pinhole, blockedUnconverged: blocked.unconverged, blockedLen: blocked.streamlines.length }));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])

    for name in ("bcc", "pinhole"):
        c = out[name]
        assert c["fluxMismatchZ"] < 1.0e-3, f"{name} solver unconverged: {c['fluxMismatchZ']}"
        assert c["unconverged"] is False
        assert c["lineCount"] == 80
        assert c["solidViolations"] == 0, f"{name} streamlines entered solid voxels {c['solidViolations']} times"
        assert c["totalVerts"] > 5000
        assert c["reachedOutletCount"] >= 78
        assert 0.97 <= c["fluxRatioMid"] <= 1.03

    assert out["blockedUnconverged"] is True
    assert out["blockedLen"] == 0


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for SMS analytical bounds check")
def test_sms_analytical_uniaxial_uniform_stress_and_hashin_shtrikman_bounds() -> None:
    """Verify uniaxial column modulus + uniform von Mises stress and Hashin–Shtrikman upper bound on BCC composite."""
    node_probe = """
import { executePipelineSync } from "./docs_site/js/worker_engine.js";

const cols = executePipelineSync({
  genKind: "parallel_channels", materialClass: "porous_medium",
  nz: 20, ny: 20, nx: 20, voxUm: 1.0, solveAllAxes: false,
  computeMechanics: true, maxMechanicsSide: 20
});
const vm = cols.mechanics.vmMpa;
let solidCount = 0, meanVm = 0;
for (let i = 0; i < cols.phase.length; i++) {
  if (cols.phase[i] > 0) { solidCount++; meanVm += vm[i]; }
}
meanVm /= Math.max(1, solidCount);
let maxRelDevInterior = 0;
for (let z = 2; z < 18; z++) {
  for (let p = 0; p < 400; p++) {
    const idx = z * 400 + p;
    if (cols.phase[idx] > 0) {
      const rel = Math.abs(vm[idx] - meanVm) / Math.max(1e-9, meanVm);
      if (rel > maxRelDevInterior) maxRelDevInterior = rel;
    }
  }
}

// Overlapping load-bearing 3D BCC sphere skeleton (porosity = 0.22 -> f_solid = 0.78 > 0.680 packing threshold)
const bcc = executePipelineSync({
  genKind: "bcc_spheres", materialClass: "porous_medium",
  nz: 24, ny: 24, nx: 24, porosity: 0.22, voxUm: 1.0, solveAllAxes: false,
  computeMechanics: true, maxMechanicsSide: 24
});
const fSolid = 1.0 - bcc.porosity;
const hsUpper = fSolid / (1.0 + 0.93 * (1.0 - fSolid));

console.log(JSON.stringify({
  colRelE: cols.mechanics.relativeStiffness,
  meanVm,
  maxRelDevInterior,
  bccRelE: bcc.mechanics.relativeStiffness,
  hsUpper,
  voigtUpper: fSolid
}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])

    assert out["colRelE"] == pytest.approx(0.500, abs=0.005)
    assert out["meanVm"] > 0.1
    assert out["maxRelDevInterior"] < 0.03
    assert 0.15 < out["bccRelE"] <= out["hsUpper"] + 0.015 < out["voigtUpper"]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for threshold-band certification test")
def test_headline_threshold_band_tau_sweep_monotonicity_on_dls_i12(tmp_path: Path) -> None:
    """Verify `executeThresholdBandSweepSync` on real DLS I12 451 kPa scan shows monotonic `eps(T)` & `tau_Z(T)`."""
    vol = bc.read_ome_zarr(REPO_ROOT / "docs_site" / "data" / "dls_i12_451kpa.ome.zarr")
    raw_full = np.asarray(vol.data, dtype=np.uint8)
    nz, ny, nx = raw_full.shape
    raw_2x = (
        raw_full.reshape(nz // 2, 2, ny // 2, 2, nx // 2, 2)
        .mean(axis=(1, 3, 5))
        .round()
        .astype(np.uint8)
    )
    bin_path = tmp_path / "dls_i12_2x.bin"
    bin_path.write_bytes(raw_2x.tobytes())

    node_probe = f"""
import fs from "node:fs";
import {{ executeThresholdBandSweepSync }} from "./docs_site/js/worker_engine.js";
const buf = fs.readFileSync({json.dumps(str(bin_path))});
const raw = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
const band = executeThresholdBandSweepSync({{
  rawVol: raw,
  nz: {raw_2x.shape[0]}, ny: {raw_2x.shape[1]}, nx: {raw_2x.shape[2]},
  voxUm: 2.60,
  thresholds: [92, 97, 102, 107, 112],
  invert: false
}});
console.log(JSON.stringify(band));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    band = json.loads(proc.stdout.strip().splitlines()[-1])
    pts = band["points"]
    assert len(pts) == 5
    assert band["allPercolating"] is True

    porosities = [p["porosity"] for p in pts]
    taus = [p["tau"] for p in pts]
    mismatches = [p["fluxMismatch"] for p in pts]

    # As threshold T increases on bright-solid carbon felt (`v > T`), solid shrinks -> porosity increases -> tau_Z decreases!
    assert all(porosities[i] < porosities[i + 1] for i in range(4)), f"Non-monotonic porosity(T): {porosities}"
    assert all(taus[i] > taus[i + 1] for i in range(4)), f"Non-monotonic tau_Z(T): {taus}"
    assert all(m < 1.5e-3 for m in mismatches), f"Unconverged sweep point: {mismatches}"
    assert 0.02 < band["relSpread"] < 0.90
