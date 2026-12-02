/**
 * Reproducible Python (`openimpala` + `basecoat`) HPC script generator & PyBaMM BPX / CSV exporters.
 * Bridges interactive browser exploration directly to full-stack workstation/HPC workflows.
 */

export function buildPythonReproduceScript(run) {
  const voxM = (run.voxUm * 1e-6).toExponential(3);
  let loadBlock = "";

  if (run.provenance === "benchmark_xct" && run.xctKey) {
    const storeMap = {
      dls_i12_451: "docs_site/data/dls_i12_451kpa.ome.zarr",
      oi_ceramic_100: "docs_site/data/openimpala_ceramic_100.ome.zarr",
      dls_i13_zn13x: "docs_site/data/dls_i13_zn13x_capillary.ome.zarr",
      nlm25_dendritic: "docs_site/data/nlm25_dendritic_xct.ome.zarr"
    };
    const storePath = storeMap[run.xctKey] || "docs_site/data/dls_i12_451kpa.ome.zarr";
    const b = run.roiBounds || { z0: 0, z1: run.nz, y0: 0, y1: run.ny, x0: 0, x1: run.nx };
    loadBlock = [
      `# 1. Read calibrated OME-Zarr v0.4 subvolume via basecoat (Layer 1)`,
      `raw_vol = bc.read_ome_zarr("${storePath}")[${b.z0}:${b.z1}, ${b.y0}:${b.y1}, ${b.x0}:${b.x1}]`,
      `phase_arr, thr = oi.binarize_otsu(raw_vol.data, pore_value=0, solid_value=1, dark_is_pore=True)`,
      `vol = bc.Volume(phase_arr, raw_vol.axes, label_names={0: "pore", 1: "solid"})`
    ].join("\n");
  } else if (run.genKind === "spinodal") {
    loadBlock = [
      `# 1. Generate anisotropic bicontinuous porous medium (${run.nz}x${run.ny}x${run.nx} @ ${run.voxUm} um/px)`,
      `arr = oi.synthetic.gaussian_blobs(`,
      `    shape=(${run.nz}, ${run.ny}, ${run.nx}),`,
      `    porosity=${run.porosity.toFixed(3)},`,
      `    blobiness=1.6,`,
      `    pore_value=0, solid_value=1, seed=77,`,
      `)`,
      `vol = bc.Volume.from_array(arr, voxel_size_um=${run.voxUm})`
    ].join("\n");
  } else if (run.genKind === "cathode") {
    loadBlock = [
      `# 1. Generate 3-phase composite battery electrode (0=pore, 1=active NMC, 2=nanoporous CBD)`,
      `arr = oi.synthetic.multiphase_electrode(`,
      `    shape=(${run.nz}, ${run.ny}, ${run.nx}),`,
      `    pore_fraction=${run.porosity.toFixed(3)},`,
      `    active_fraction=${Math.max(0.1, 1 - run.porosity - (run.cbdFrac || 0.12)).toFixed(3)},`,
      `    binder_fraction=${(run.cbdFrac || 0.12).toFixed(3)},`,
      `    seed=108,`,
      `)`,
      `vol = bc.Volume.from_array(arr, voxel_size_um=${run.voxUm})`
    ].join("\n");
  } else {
    loadBlock = [
      `# 1. Load your full-scale 3D .ome.zarr / .tif / .npy tomogram (scales to 1024^3+ on AMReX/MPI)`,
      `vol = bc.read_ome_zarr("docs_site/data/dls_i12_felt_451kpa.ome.zarr")  # or oi.read_tiff_stack("scan.tif")`
    ].join("\n");
  }

  return [
    `"""Reproduce '${run.label}' at full resolution with OpenImpala v5.2 (C++ AMReX/HYPRE)."""`,
    `# pip install "openimpala>=5.2" "git+https://github.com/BASE-Laboratory/basecoat.git@v0.3.0"`,
    `import basecoat as bc`,
    `import openimpala as oi`,
    ``,
    loadBlock,
    ``,
    `# 2. Solve 3-axis steady-state Laplace diffusion (X, Y, Z) directly on calibrated Volume`,
    `eps = oi.volume_fraction(vol, phase=0)`,
    `res = oi.tortuosity_all(vol, phase=0, solver="mlmg")  # AMReX Geometric Multigrid`,
    `ssa_m_inv = oi.specific_surface_area(vol, phase=0)     # SI [m^-1] via voxel spacing (${voxM} m)`,
    ``,
    `print(f"Porosity eps = {eps:.4f}")`,
    `for ax, r in res.items():`,
    `    print(f"Axis {ax.upper()}: tau = {r.tortuosity:.4f}, D_eff/D_0 = {r.effective_diffusivity:.4f}")`,
    `print(f"Specific surface area = {ssa_m_inv:.3e} m^-1")`,
    ``,
    `# 3. Export Faraday Institution BPX / PyBaMM parameter dictionary`,
    `bpx = oi.to_pybamm_parameters(`,
    `    porosity=eps,`,
    `    tortuosity=res["z"].tortuosity,`,
    `    specific_surface_area=ssa_m_inv,`,
    `    electrode="positive",`,
    `)`,
    `print("PyBaMM / BPX parameters:", bpx)`
  ].join("\n");
}

export function buildBpxJson(run) {
  const bruggemanZ = (run.porosity > 0.01 && run.porosity < 0.999 && run.tau < 50)
    ? (1.0 - Math.log(run.dEff) / Math.log(run.porosity))
    : 1.5;
  return JSON.stringify({
    Header: {
      BPX: 1.0,
      Title: `OpenImpala Hub v0.5.0 — ${run.label}`,
      Model: "DFN",
      Provenance: run.provenance
    },
    Parameterisation: {
      Cell: {
        "Ambient temperature [K]": 298.15
      },
      "Positive electrode": {
        "Porosity": Number(run.porosity.toFixed(5)),
        "Active material volume fraction": Number(Math.max(0, 1 - run.porosity - (run.cbdFrac || 0)).toFixed(5)),
        "Carbon-binder domain fraction": Number((run.cbdFrac || 0).toFixed(5)),
        "Tortuosity (Z through-plane)": Number(run.tau.toFixed(4)),
        "Tortuosity (X in-plane)": Number(run.tauX.toFixed(4)),
        "Tortuosity (Y in-plane)": Number(run.tauY.toFixed(4)),
        "Anisotropy ratio (tau_Z / tau_XY)": Number(run.anisotropyRatio.toFixed(4)),
        "Effective diffusivity ratio (D_eff,Z / D_0)": Number(run.dEff.toFixed(5)),
        "Solid effective conductivity ratio (sigma_eff,Z / sigma_0)": Number(run.sigmaZ.toFixed(5)),
        "Bruggeman exponent (Z)": Number(bruggemanZ.toFixed(4)),
        "Specific surface area [m-1]": Math.round((run.ssaInvUm || 0) * 1e6),
        "Thickness [m]": Number((run.nz * run.voxUm * 1e-6).toExponential(4))
      }
    }
  }, null, 2);
}
