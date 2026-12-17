/**
 * Verified Python (`openimpala>=5.4.0` + `basecoat==0.3.0`) reproduction script generator
 * and material-locked JSON exporters (`Faraday BPX v1.0` for Li-ion cathodes; transport + VRFB JSON for felt/XCT).
 *
 * Every branch of `buildPythonReproduceScript(run)` is executed against `openimpala` in CI (`pytest`).
 */

export function buildPythonReproduceScript(run) {
  const voxUm = Number(run.voxUm || 1.30);
  const voxM = (voxUm * 1e-6).toExponential(3);
  const nz = run.nz || 64, ny = run.ny || 64, nx = run.nx || 64;
  const seed = run.seed ?? 42;
  let headerNote = `Reproduce '${run.label}' (${nx}x${ny}x${nz} subvolume @ ${voxUm.toFixed(2)} um/px) with OpenImpala 5.4.0.`;
  let loadBlock = "";

  if (run.provenance === "benchmark_xct" && run.xctKey) {
    const b = run.roiBounds || { z0: 0, z1: nz, y0: 0, y1: ny, x0: 0, x1: nx };
    if (run.xctKey === "oi_ceramic_100") {
      loadBlock = [
        `# 1. Fetch canonical OpenImpala 100^3 two-phase volume and slice active ${nx}x${ny}x${nz} ROI`,
        `#    (Remove [${b.z0}:${b.z1}, ${b.y0}:${b.y1}, ${b.x0}:${b.x1}] to solve the full 100^3 volume)`,
        `full_arr = oi.datasets.fetch_example("two_phase_stack")`,
        `phase_arr = np.where(full_arr[${b.z0}:${b.z1}, ${b.y0}:${b.y1}, ${b.x0}:${b.x1}] > 0, 1, 0).astype(np.int32)`,
        `vol = bc.Volume.from_array(phase_arr, voxel_size_um=${voxUm}, label_names={0: "pore", 1: "solid"})`
      ].join("\n");
    } else {
      const storeMap = {
        dls_i12_451: "docs_site/data/dls_i12_451kpa.ome.zarr",
        nmc_cathode_nanoct: "docs_site/data/nmc_cathode_nanoct.ome.zarr",
        gdl_carbon_paper: "docs_site/data/gdl_carbon_paper.ome.zarr",
        dls_i13_zn13x: "docs_site/data/dls_i13_zn13x_capillary.ome.zarr"
      };
      const storeRel = storeMap[run.xctKey] || "docs_site/data/dls_i12_451kpa.ome.zarr";
      const labelDict = run.materialClass === "cathode"
        ? `{0: "pore", 1: "active", 2: "binder"}`
        : `{0: "pore", 1: "solid"}`;
      loadBlock = [
        `# 1. Load active ${nx}x${ny}x${nz} XCT subvolume (click 'Download current 3D volume (.npy)' in the Hub modal,`,
        `#    or stream canonical OME-Zarr v0.4 labels/phase directly via basecoat.read_ome_zarr(..., label="phase"))`,
        `npy_path = Path("openimpala_subvolume.npy")`,
        `zarr_path = Path("${storeRel}")`,
        `if npy_path.is_file():`,
        `    phase_arr = np.load(npy_path).astype(np.int32)`,
        `elif (zarr_path / "labels" / "phase").exists():`,
        `    phase_arr = np.asarray(bc.read_ome_zarr(zarr_path, label="phase").data)[${b.z0}:${b.z1}, ${b.y0}:${b.y1}, ${b.x0}:${b.x1}].astype(np.int32)`,
        `elif zarr_path.exists():`,
        `    raw = np.asarray(bc.read_ome_zarr(zarr_path).data)[${b.z0}:${b.z1}, ${b.y0}:${b.y1}, ${b.x0}:${b.x1}]`,
        `    hist = np.bincount(raw.ravel(), minlength=256).astype(np.float64)`,
        `    w0 = np.cumsum(hist); w1 = w0[-1] - w0`,
        `    mu0 = np.cumsum(hist * np.arange(256)) / np.maximum(w0, 1.0)`,
        `    mu1 = (np.sum(hist * np.arange(256)) - np.cumsum(hist * np.arange(256))) / np.maximum(w1, 1.0)`,
        `    thr = int(np.argmax(w0 * w1 * (mu0 - mu1) ** 2))`,
        `    phase_arr = (raw > thr).astype(np.int32)`,
        `else:`,
        `    # Standalone fallback when running outside the repo without downloading openimpala_subvolume.npy`,
        `    sample = oi.datasets.fetch_example("two_phase_stack")[:${nz}, :${ny}, :${nx}]`,
        `    phase_arr = np.where(sample > 0, 1, 0).astype(np.int32)`,
        `vol = bc.Volume.from_array(phase_arr, voxel_size_um=${voxUm}, label_names=${labelDict})`
      ].join("\n");
    }
  } else if (run.genKind === "cathode" || run.genKind === "anode") {
    const eps = Number((run.porosity || 0.35).toFixed(3));
    const bnd = Number((run.cbdFrac || (run.genKind === "anode" ? 0.05 : 0.12)).toFixed(3));
    const act = Number(Math.max(0.10, 1.0 - eps - bnd).toFixed(3));
    const activeName = run.genKind === "anode" ? "graphite_active" : "active";
    const roleDesc = run.genKind === "anode" ? "negative-electrode flake graphite anode" : "composite battery cathode";
    loadBlock = [
      `# 1. Load downloaded 3-phase ${roleDesc} (.npy) or generate synthetic 3-phase reference`,
      `#    (0 = pore, 1 = ${activeName}, 2 = binder)`,
      `npy_path = Path("openimpala_subvolume.npy")`,
      `if npy_path.is_file():`,
      `    arr = np.load(npy_path).astype(np.int32)`,
      `else:`,
      `    arr = oi.synthetic.multiphase_electrode(`,
      `        shape=(${nz}, ${ny}, ${nx}),`,
      `        pore_fraction=${eps},`,
      `        active_fraction=${act},`,
      `        binder_fraction=${bnd},`,
      `        seed=${seed},`,
      `    )`,
      `vol = bc.Volume.from_array(arr, voxel_size_um=${voxUm}, label_names={0: "pore", 1: "${activeName}", 2: "binder"})`
    ].join("\n");
  } else if (run.genKind === "felt") {
    const eps = Number((run.porosity || 0.78).toFixed(3));
    const zAniso = Number(Math.max(0.45, Math.min(1.0, 1.0 / Math.max(1.0, run.anisotropyRatio || 1.08))).toFixed(2));
    loadBlock = [
      `# 1. Load downloaded felt subvolume (.npy), generate a 3D compressed porous medium,`,
      `#    or read a full 1024^3+ tomogram via: _, img = oi.read_image("felt_scan.tif", threshold="otsu", voxel_size=${voxM})`,
      `npy_path = Path("openimpala_subvolume.npy")`,
      `if npy_path.is_file():`,
      `    arr = np.load(npy_path).astype(np.int32)`,
      `else:`,
      `    arr = oi.synthetic.gaussian_blobs(`,
      `        shape=(${nz}, ${ny}, ${nx}),`,
      `        porosity=${eps},`,
      `        blobiness=1.4,`,
      `        anisotropy=(${zAniso}, 1.0, 1.0),`,
      `        pore_value=0, solid_value=1, seed=${seed},`,
      `    )`,
      `vol = bc.Volume.from_array(arr, voxel_size_um=${voxUm}, label_names={0: "pore", 1: "carbon_fiber"})`
    ].join("\n");
  } else if (run.genKind === "parallel_channels") {
    loadBlock = [
      `# 1. Analytical straight parallel Z channels (exact porosity = 0.500, D_eff,Z/D_0 = 0.500, tau_Z = 1.000)`,
      `yy, xx = np.meshgrid(np.arange(${ny}), np.arange(${nx}), indexing="ij")`,
      `plane = (((xx * 4) // ${nx} + (yy * 4) // ${ny}) % 2 == 1).astype(np.int32)`,
      `arr = np.broadcast_to(plane[None, :, :], (${nz}, ${ny}, ${nx})).copy()`,
      `vol = bc.Volume.from_array(arr, voxel_size_um=${voxUm}, label_names={0: "pore", 1: "solid"})`
    ].join("\n");
  } else {
    loadBlock = [
      `# 1. Load downloaded 3D volume (.npy) or synthetic benchmark array`,
      `npy_path = Path("openimpala_subvolume.npy")`,
      `if npy_path.is_file():`,
      `    arr = np.load(npy_path).astype(np.int32)`,
      `else:`,
      `    arr = oi.synthetic.overlapping_spheres(shape=(${nz}, ${ny}, ${nx}), porosity=${(run.porosity || 0.68).toFixed(3)}, radius=5.0, seed=${seed})`,
      `vol = bc.Volume.from_array(arr, voxel_size_um=${voxUm}, label_names={0: "pore", 1: "solid"})`
    ].join("\n");
  }

  let downstreamBlock = "";
  if (run.materialClass === "cathode" || run.materialClass === "anode") {
    const electrodeSide = run.materialClass === "anode" ? "negative" : "positive";
    downstreamBlock = [
      `    # 3. Compute Faraday Institution BPX / PyBaMM ${electrodeSide}-electrode parameters directly from 3D volume`,
      `    bpx_params = oi.to_pybamm_parameters(`,
      `        vol,`,
      `        electrolyte_phase=0,`,
      `        solid_phase=1,`,
      `        electrode="${electrodeSide}",`,
      `        direction="z",`,
      `    )`,
      `    print("PyBaMM parameter dict:", bpx_params)`
    ].join("\n");
  } else if (run.materialClass === "felt") {
    const kpa = Math.round(run.clampingKpa || 195);
    const lFeltMm = (run.vrfb?.feltThickMm || 2.1).toFixed(2);
    downstreamBlock = [
      `    # 3. Solve through-plane solid carbon fibre conduction & estimate VRFB flow-electrode ASR (${kpa} kPa, L = ${lFeltMm} mm)`,
      `    sol_res = oi.tortuosity_all(vol, phase=1, directions=("z",), solver="mlmg")`,
      `    sig_rel = sol_res["z"].effective_diffusivity if sol_res["z"] is not None else 0.0`,
      `    d_rel = res["z"].effective_diffusivity if res["z"] is not None else 1e-4`,
      `    l_cm = ${lFeltMm} * 0.1`,
      `    asr_ion = 0.20 + l_cm / (2.0 * 0.28 * max(d_rel, 1e-4))`,
      `    print(f"Solid conductivity ratio sigma_eff,Z/sigma_0 = {sig_rel:.4f}")`,
      `    print(f"Estimated VRFB ionic + membrane ASR = {asr_ion:.3f} Ohm*cm^2")`
    ].join("\n");
  } else {
    downstreamBlock = [
      `    # 3. Estimate Carman-Kozeny hydraulic permeability k [m^2] from 3D tortuosity factor & SSA`,
      `    if res["z"] is not None and ssa.ssa > 0:`,
      `        k_m2 = (res["z"].effective_diffusivity * vf.fraction ** 2) / (5.0 * ssa.ssa ** 2)`,
      `        print(f"Carman-Kozeny permeability k = {k_m2 * 1e12:.2f} um^2")`
    ].join("\n");
  }

  const eBulkGpa = run.materialClass === "felt"
    ? 18.0
    : (run.materialClass === "anode" ? 32.0 : (run.chemistryKey === "lfp_high_rate" ? 115.0 : 140.0));
  const smsSolidPhases = run.cbdFrac > 0.002 ? "(1, 2)" : "(1,)";
  const smsBlock = [
    `# 4. Optional 3D Structural Mechanics (SMS staggered MAC finite-volume linear elasticity)`,
    `if importlib.util.find_spec("sms") is not None:`,
    `    import sms`,
    `    # Coarsen > 24^3 subvolumes for fast interactive SOR demo; remove [::stride] on MPI/HPC`,
    `    stride = max(1, (max(vol.shape) + 23) // 24)`,
    `    arr_sms = np.asarray(vol.data)[::stride, ::stride, ::stride]`,
    `    vol_sms = bc.Volume.from_array(arr_sms, voxel_size_um=${voxUm} * stride)`,
    `    if np.any(np.isin(arr_sms, ${smsSolidPhases})):`,
    `        e_eff_pa, sms_res = sms.effective_modulus(`,
    `            vol_sms,`,
    `            direction="z",`,
    `            youngs_modulus=${eBulkGpa}e9,`,
    `            poisson_ratio=0.28,`,
    `            applied_strain=-1.0e-3,`,
    `            solid_phase=${smsSolidPhases},`,
    `            void_contrast=1.0e-4,`,
    `            rtol=1.0e-3,`,
    `            max_iter=350,`,
    `            check_converged=False,`,
    `        )`,
    `        vm_mpa = np.max(sms_res.vm_stress) * 1.0e-6`,
    `        print(f"SMS 3D elasticity: E_eff,Z/E_0 = {e_eff_pa / ${eBulkGpa}e9:.4f}, peak von Mises = {vm_mpa:.2f} MPa")`
  ].join("\n");

  return [
    `"""${headerNote}"""`,
    `# pip install "openimpala>=5.4.0" "git+https://github.com/BASE-Laboratory/basecoat.git@v0.3.0"`,
    `import importlib.util`,
    `from pathlib import Path`,
    `import numpy as np`,
    `import basecoat as bc`,
    `import openimpala as oi`,
    ``,
    loadBlock,
    ``,
    `# 2. Solve 3-axis steady-state diffusion (X, Y, Z) with AMReX Geometric Multigrid`,
    `with oi.Session():`,
    `    vf = oi.volume_fraction(vol, phase=0)`,
    `    res = oi.tortuosity_all(vol, phase=0, solver="mlmg")`,
    `    ssa = oi.specific_surface_area(vol, phase_a=0, phase_b=1)`,
    ``,
    `    print(f"Porosity (eps) = {vf.fraction:.4f}")`,
    `    for ax, r in res.items():`,
    `        if r is None:`,
    `            print(f"Axis {ax.upper()}: Blocked (non-percolating)")`,
    `        else:`,
    `            print(f"Axis {ax.upper()}: tortuosity factor tau = {r.tortuosity:.4f}, D_eff/D_0 = {r.effective_diffusivity:.4f}")`,
    `    print(f"Specific surface area = {ssa.ssa:.3e} m^-1")`,
    ``,
    downstreamBlock,
    ``,
    smsBlock
  ].join("\n");
}

export function buildBpxJson(run) {
  if (run.materialClass !== "cathode" && run.materialClass !== "anode") {
    return buildTransportMetricsJson(run);
  }
  const electrodeKey = run.materialClass === "anode" ? "Negative electrode" : "Positive electrode";
  const coatThicknessM = run.materialClass === "anode" ? 8.5e-5 : 9.5e-5;
  const bruggemanZ = (run.porosity > 0.01 && run.porosity < 0.999 && run.tau < 50 && run.dEff > 1e-6)
    ? (1.0 - Math.log(run.dEff) / Math.log(run.porosity))
    : 1.5;
  return JSON.stringify({
    Header: {
      BPX: 1.0,
      Title: `OpenImpala Hub 0.8.0 · OpenImpala 5.4.0 — ${run.label}`,
      Model: "DFN",
      Provenance: run.provenance
    },
    Parameterisation: {
      Cell: {
        "Ambient temperature [K]": 298.15
      },
      [electrodeKey]: {
        "Porosity": Number(run.porosity.toFixed(5)),
        "Active material volume fraction": Number(Math.max(0, 1 - run.porosity - (run.cbdFrac || 0)).toFixed(5)),
        "Binder fraction": Number((run.cbdFrac || 0).toFixed(5)),
        "Tortuosity factor (Z through-plane)": Number(run.tau.toFixed(4)),
        "Tortuosity factor (X in-plane)": Number(run.tauX.toFixed(4)),
        "Tortuosity factor (Y in-plane)": Number(run.tauY.toFixed(4)),
        "Anisotropy ratio (tau_Z / tau_XY)": Number(run.anisotropyRatio.toFixed(4)),
        "Effective diffusivity ratio (D_eff,Z / D_0)": Number(run.dEff.toFixed(5)),
        "Solid conductivity ratio (sigma_eff,Z / sigma_0)": Number(run.sigmaZ.toFixed(5)),
        "Bruggeman exponent (Z)": Number(bruggemanZ.toFixed(4)),
        "Specific surface area [m-1]": Math.round((run.ssaInvUm || 0) * 1e6),
        "Coating thickness [m]": coatThicknessM
      }
    }
  }, null, 2);
}

export function buildTransportMetricsJson(run) {
  const payload = {
    schema: "openimpala_hub.transport_summary.v0.8.0",
    openimpala_version: "5.4.0",
    label: run.label,
    material_class: run.materialClass,
    provenance: run.provenance,
    grid_shape_zyx: [run.nz, run.ny, run.nx],
    voxel_size_um: run.voxUm,
    transport: {
      porosity: Number(run.porosity.toFixed(5)),
      connected_pore_fraction: Number(run.openFrac.toFixed(5)),
      through_connected_pore_fraction: Number((run.throughFrac ?? run.openFrac).toFixed(5)),
      boundary_truncated_pore_fraction: Number((run.boundaryTruncatedFrac ?? 0).toFixed(5)),
      enclosed_internal_void_fraction: Number((run.enclosedVoidFrac ?? run.trappedFrac).toFixed(5)),
      enclosed_void_cluster_count: run.enclosedClusterCount ?? 0,
      trapped_pore_fraction: Number(run.trappedFrac.toFixed(5)),
      tortuosity_factor_z: run.tau > 50 ? null : Number(run.tau.toFixed(4)),
      tortuosity_factor_x: run.tauX > 50 ? null : Number(run.tauX.toFixed(4)),
      tortuosity_factor_y: run.tauY > 50 ? null : Number(run.tauY.toFixed(4)),
      anisotropy_ratio_z_xy: Number(run.anisotropyRatio.toFixed(4)),
      effective_diffusivity_ratio_z: Number(run.dEff.toFixed(5)),
      solid_conductivity_ratio_z: Number(run.sigmaZ.toFixed(5)),
      flux_balance_mismatch_z: Number((run.fluxMismatchZ ?? 0).toFixed(6)),
      specific_surface_area_um_inv: Number((run.ssaInvUm || 0).toFixed(5)),
      specific_surface_area_mesh_um_inv: Number((run.ssaMeshInvUm ?? run.ssaInvUm ?? 0).toFixed(5)),
      specific_surface_area_voxel_um_inv: Number((run.ssaVoxelInvUm ?? run.ssaInvUm ?? 0).toFixed(5)),
      specific_surface_area_m_inv: Math.round((run.ssaInvUm || 0) * 1e6),
      permeability_um2: Number((run.permUm2 || 0).toFixed(3))
    }
  };
  if (run.mechanics) {
    payload.structural_mechanics_sms = {
      sms_version: run.mechanics.smsVersion,
      solve_grid_zyx: run.mechanics.solveGrid,
      relative_stiffness_z: Number(run.mechanics.relativeStiffness.toFixed(6)),
      effective_modulus_gpa: run.materialClass === "felt" ? null : Number(run.mechanics.effectiveModulusGpa.toFixed(4)),
      mean_von_mises_mpa: Number(run.mechanics.meanVonMisesMpa.toFixed(4)),
      peak_von_mises_mpa: Number(run.mechanics.peakVonMisesMpa.toFixed(4)),
      stress_concentration_factor: Number(run.mechanics.stressConcentration.toFixed(3))
    };
  }
  if (run.vrfb) {
    payload.vrfb_flow_electrode = {
      clamping_pressure_kpa: run.clampingKpa,
      compressed_thickness_mm: Number(run.vrfb.feltThickMm.toFixed(3)),
      cell_asr_ohm_cm2_at_150mA_cm2: Number(run.vrfb.asrCellOhmCm2.toFixed(4)),
      effective_asr_with_pumping_ohm_cm2: Number(run.vrfb.asrEffectiveOhmCm2.toFixed(4)),
      voltage_efficiency_pct_at_150mA_cm2: Number(run.vrfb.voltEff150Pct.toFixed(2)),
      darcy_pressure_gradient_kpa_per_cm: Number(run.vrfb.darcyKpaPerCm.toFixed(3))
    };
  }
  return JSON.stringify(payload, null, 2);
}
