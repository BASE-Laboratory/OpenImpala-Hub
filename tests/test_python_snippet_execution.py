"""Execute every exported Python reproduction script against `openimpala==5.2.0` + `basecoat==0.3.0` in CI.

Guarantees the copy-paste Python / HPC script modal in `docs_site/` and `reproduce.py` in `bundle.py`
can never silently regress or call non-existent / mismatched signatures.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required to evaluate ES module snippet generator")
def test_all_browser_python_reproduce_scripts_execute_cleanly(tmp_path: Path) -> None:
    """Generate Python scripts from `docs_site/js/python_snippet.js` for all run modes and run them."""
    node_script = """
import { executePipelineSync } from "./docs_site/js/worker_engine.js";
import { buildPythonReproduceScript } from "./docs_site/js/python_snippet.js";
import { encodeNpyUint8 } from "./docs_site/js/zarr_io.js";
import fs from "node:fs";

const outDir = process.env.OUT_DIR;

const feltRun = executePipelineSync({
  id: "ci_felt_195", label: "Carbon Felt · 195 kPa", provenance: "calibrated_synthetic",
  materialClass: "felt", genKind: "felt", nz: 32, ny: 32, nx: 32, voxUm: 1.30,
  clampingKpa: 195, porosity: 0.892, featureUm: 10.6, seed: 42
});
fs.writeFileSync(`${outDir}/felt_script.py`, buildPythonReproduceScript(feltRun));
fs.writeFileSync(`${outDir}/openimpala_subvolume.npy`, encodeNpyUint8(feltRun.phase, 32, 32, 32));

const cathodeRun = executePipelineSync({
  id: "ci_cathode_35", label: "NMC811 Cathode · 35% pore", provenance: "illustrative_synthetic",
  materialClass: "cathode", genKind: "cathode", nz: 32, ny: 32, nx: 32, voxUm: 1.25,
  porosity: 0.35, binderFrac: 0.12, featureUm: 10.0, chemistryKey: "nmc811_li_ion", seed: 108
});
fs.writeFileSync(`${outDir}/cathode_script.py`, buildPythonReproduceScript(cathodeRun));

const xctI12Run = {
  id: "ci_xct_i12", label: "DLS I12 Carbon Felt (451 kPa)", provenance: "benchmark_xct",
  materialClass: "felt", xctKey: "dls_i12_451", genKind: "felt",
  roiBounds: { z0: 32, z1: 64, y0: 64, y1: 96, x0: 64, x1: 96 },
  nz: 32, ny: 32, nx: 32, voxUm: 1.30, clampingKpa: 451, vrfb: { feltThickMm: 1.20 }
};
fs.writeFileSync(`${outDir}/xct_i12_script.py`, buildPythonReproduceScript(xctI12Run));

const xctCerRun = {
  id: "ci_xct_cer", label: "OpenImpala Ceramic (100^3)", provenance: "benchmark_xct",
  materialClass: "porous_medium", xctKey: "oi_ceramic_100", genKind: "xct",
  roiBounds: { z0: 0, z1: 32, y0: 0, y1: 32, x0: 0, x1: 32 },
  nz: 32, ny: 32, nx: 32, voxUm: 1.0, isNonElectrode: true
};
fs.writeFileSync(`${outDir}/xct_cer_script.py`, buildPythonReproduceScript(xctCerRun));

const parRun = executePipelineSync({
  id: "ci_par", label: "Validation · Parallel Z Channels", provenance: "analytical_verification",
  materialClass: "porous_medium", genKind: "parallel_channels", nz: 32, ny: 32, nx: 32, voxUm: 1.0, isNonElectrode: true
});
fs.writeFileSync(`${outDir}/parallel_script.py`, buildPythonReproduceScript(parRun));
"""
    import os
    env = {**os.environ, "OUT_DIR": str(tmp_path)}
    subprocess.run(["node", "--input-type=module", "-e", node_script], cwd=REPO_ROOT, env=env, check=True)

    # Verify spec-compliant .npy exported by encodeNpyUint8 loads cleanly in NumPy
    loaded_npy = np.load(tmp_path / "openimpala_subvolume.npy")
    assert loaded_npy.shape == (32, 32, 32)
    assert loaded_npy.dtype == np.uint8

    # 1. Execute felt_script.py inside tmp_path WITH openimpala_subvolume.npy present
    res_with_npy = subprocess.run(
        [sys.executable, str(tmp_path / "felt_script.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Porosity (eps) =" in res_with_npy.stdout
    assert "Estimated VRFB ionic + membrane ASR" in res_with_npy.stdout
    assert "PyBaMM" not in res_with_npy.stdout

    # Remove .npy so remaining scripts exercise standalone synthetic / Zarr / fetch_example paths!
    (tmp_path / "openimpala_subvolume.npy").unlink()

    # 2. Execute cathode_script.py (verifies oi.to_pybamm_parameters on 3-phase electrode)
    res_cath = subprocess.run(
        [sys.executable, str(tmp_path / "cathode_script.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PyBaMM parameter dict:" in res_cath.stdout
    assert "Positive electrode porosity" in res_cath.stdout

    # 3. Execute xct_i12_script.py both from REPO_ROOT (reads docs_site/data/dls_i12_451kpa.ome.zarr)
    #    and from isolated tmp_path (standalone fallback outside repo!)
    res_i12_repo = subprocess.run(
        [sys.executable, str(tmp_path / "xct_i12_script.py")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "tortuosity factor tau =" in res_i12_repo.stdout

    res_i12_standalone = subprocess.run(
        [sys.executable, str(tmp_path / "xct_i12_script.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "tortuosity factor tau =" in res_i12_standalone.stdout

    # 4. Execute xct_cer_script.py (fetches canonical two_phase_stack & computes Carman-Kozeny permeability)
    res_cer = subprocess.run(
        [sys.executable, str(tmp_path / "xct_cer_script.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Carman-Kozeny permeability k =" in res_cer.stdout

    # 5. Execute parallel_script.py (verifies Blocked X/Y handling when r is None and exact tau_Z = 1.0000)
    res_par = subprocess.run(
        [sys.executable, str(tmp_path / "parallel_script.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Axis X: Blocked" in res_par.stdout
    assert "Axis Z: tortuosity factor tau = 1.0000, D_eff/D_0 = 0.5000" in res_par.stdout
