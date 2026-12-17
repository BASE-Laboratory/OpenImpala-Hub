/**
 * Web Worker entrypoint executing 3D microstructure generation, converged `Float64Array`
 * 3-axis `SGS-PCG` finite-volume solves (`|ΔJ / J| < 0.1%`), unified `6-connected` solid conduction,
 * Marching Cubes `SSA_mesh`, 3-category pore cluster labeling, threshold-band `τ(T)` certification sweeps,
 * and optional 3D `SMS` staggered MAC linear elasticity (`sms_solver.js`) off the main UI thread.
 */

import {
  generateCarbonFelt3D,
  generateCalenderedCathode3D,
  generateFlakeGraphiteAnode3D,
  generateBicontinuousSpinodal3D,
  generateValidationPhantom3D,
  buildSmoothSdfFromPhase
} from "./generators.js?v=0.8.0";
import {
  poolPhase2x,
  solveAxisLaplacePCG,
  solveSolidBackbonePCG,
  computeSpecificSurfaceAreaAndBottleneck
} from "./pcg_solver.js?v=0.8.0";
import {
  computeMarchingCubesSsa,
  labelPoreClusters3D
} from "./marching_cubes.js?v=0.8.0";
import {
  evaluateVrfbFlowElectrode,
  evaluateElectrochemistry,
  computePorousBedEstimates
} from "./electrochem.js?v=0.8.0";
import { evaluateSmsMechanics3D } from "./sms_solver.js?v=0.8.0";

export function executeSmsOnlySync(job, onProgress = null) {
  if (onProgress) onProgress("Solving 3D SMS staggered MAC elasticity...");
  return evaluateSmsMechanics3D(job.phase, job.nz, job.ny, job.nx, {
    voxUm: Number(job.voxUm) || 1.30,
    materialClass: job.materialClass || "porous_medium",
    clampingKpa: job.clampingKpa ?? null,
    chemistryKey: job.chemistryKey || "nmc811_li_ion",
    maxMechanicsSide: job.maxMechanicsSide || 24
  });
}

/**
 * Evaluate transport sensitivity `τ_Z(T)`, `ε(T)`, `SSA_mesh(T)`, and 3-category pore connectivity
 * across a plausible greyscale threshold band `[T_min .. T_max]` for tomogram certification.
 */
export function executeThresholdBandSweepSync(bandJob, onProgress = null) {
  const {
    rawVol,
    nz, ny, nx,
    voxUm = 1.30,
    thresholds = [112, 120, 128, 136, 144],
    invert = false,
    rimCutoff = 1.0,
    circleUm = null
  } = bandJob;

  const xy = ny * nx;
  const nTot = nz * xy;
  const useRim = circleUm && rimCutoff < 0.9999 && circleUm.rUm > 0;
  const rLimSq = useRim ? Math.pow(rimCutoff * circleUm.rUm, 2) : Infinity;

  const rimMask = useRim ? new Uint8Array(xy) : null;
  if (useRim) {
    for (let y = 0; y < ny; y++) {
      const dy = (y + 0.5) * voxUm - circleUm.cyUm;
      for (let x = 0; x < nx; x++) {
        const dx = (x + 0.5) * voxUm - circleUm.cxUm;
        if (dx * dx + dy * dy > rLimSq) rimMask[y * nx + x] = 1;
      }
    }
  }

  const points = [];
  const phaseBuf = new Uint8Array(nTot);

  for (let idx = 0; idx < thresholds.length; idx++) {
    const T = Math.round(thresholds[idx]);
    if (onProgress) onProgress(`Sweeping T = ${T} (${idx + 1}/${thresholds.length})...`);

    for (let z = 0; z < nz; z++) {
      const zOff = z * xy;
      for (let p = 0; p < xy; p++) {
        if (rimMask && rimMask[p]) {
          // Masked outer rim treated as open air outside cylindrical specimen or solid wall?
          // Keep rim-masked exterior excluded from solid (= 0) only for surface visual,
          // or for transport inside specimen keep rim mask consistent:
          phaseBuf[zOff + p] = 1;
        } else {
          const v = rawVol[zOff + p];
          const isSolid = invert ? (v <= T) : (v > T);
          phaseBuf[zOff + p] = isSolid ? 1 : 0;
        }
      }
    }

    const resZ = solveAxisLaplacePCG(phaseBuf, nz, ny, nx, "z", {
      cbdDiffusivity: 0.0,
      wantFields: false,
      fluxBalTol: 1.0e-3
    });
    const { ssaMeshInvUm } = computeMarchingCubesSsa(phaseBuf, nz, ny, nx, voxUm, null);
    const cl = labelPoreClusters3D(phaseBuf, nz, ny, nx, voxUm);

    points.push({
      threshold: T,
      porosity: resZ.porosity,
      dEff: resZ.dEff,
      tau: resZ.tau,
      fluxMismatch: resZ.fluxMismatch,
      percolating: resZ.dEff > 1e-5 && resZ.tau < 90.0,
      ssaMeshInvUm,
      throughFrac: cl.throughFrac,
      boundaryTruncatedFrac: cl.boundaryTruncatedFrac,
      enclosedVoidFrac: cl.enclosedVoidFrac,
      enclosedClusterCount: cl.enclosedClusterCount
    });
  }

  const validTaus = points.filter((p) => p.percolating).map((p) => p.tau);
  const minTau = validTaus.length ? Math.min(...validTaus) : 99.9;
  const maxTau = validTaus.length ? Math.max(...validTaus) : 99.9;
  const midPt = points[Math.floor(points.length / 2)] || points[0];
  const relSpread = (midPt && midPt.percolating && validTaus.length === points.length)
    ? (maxTau - minTau) / Math.max(1.0, midPt.tau)
    : Infinity;

  return {
    points,
    minTau,
    maxTau,
    relSpread,
    allPercolating: validTaus.length === points.length
  };
}

export function executePipelineSync(job, onProgress = null) {
  const t0 = performance.now();
  let { phase, nz, ny, nx } = job;
  const voxUm = Number(job.voxUm) || 1.30;
  const cbdDiffusivity = Number(job.cbdDiffusivity ?? 0.0);

  if (!phase) {
    if (onProgress) onProgress("Generating 3D microstructure...");
    const gen = job.genKind || "felt";
    if (gen === "felt") {
      phase = generateCarbonFelt3D({
        nz, ny, nx,
        basePorosity: job.porosity ?? 0.892,
        clampingKpa: job.clampingKpa ?? 195.0,
        fiberDiamUm: job.featureUm ?? 10.6,
        voxUm,
        inPlaneBias: job.inPlaneBias ?? 0.23,
        binderFrac: job.binderFrac ?? 0.0,
        seed: job.seed ?? 42
      });
    } else if (gen === "cathode") {
      phase = generateCalenderedCathode3D({
        nz, ny, nx,
        porosity: job.porosity ?? null,
        uncalenderedPorosity: job.uncalenderedPorosity ?? null,
        binderFrac: job.binderFrac ?? null,
        binderSolidShare: job.binderSolidShare ?? null,
        d50Um: job.featureUm ?? 10.0,
        voxUm,
        calenderStrain: job.calenderStrain ?? 0.18,
        seed: job.seed ?? 108
      });
    } else if (gen === "anode") {
      phase = generateFlakeGraphiteAnode3D({
        nz, ny, nx,
        porosity: job.porosity ?? null,
        uncalenderedPorosity: job.uncalenderedPorosity ?? 0.50,
        binderFrac: job.binderFrac ?? null,
        binderSolidShare: job.binderSolidShare ?? 0.08,
        d50Um: job.featureUm ?? 12.5,
        voxUm,
        calenderStrain: job.calenderStrain ?? 0.22,
        aspectRatio: job.aspectRatio ?? 2.8,
        seed: job.seed ?? 208
      });
    } else if (gen === "spinodal") {
      phase = generateBicontinuousSpinodal3D({
        nz, ny, nx,
        porosity: job.porosity ?? 0.48,
        lengthScaleUm: job.featureUm ?? 6.5,
        voxUm,
        zStretch: job.zStretch ?? 1.0,
        coatFrac: job.binderFrac ?? 0.0,
        seed: job.seed ?? 77
      });
    } else {
      phase = generateValidationPhantom3D({
        kind: gen,
        nz, ny, nx,
        porosity: job.porosity ?? 0.50
      });
    }
  }

  const isRectilinearPhantom = (
    job.genKind === "parallel_channels" ||
    job.genKind === "pinhole_throat" ||
    job.genKind === "cube"
  );
  const sdf = phase.sdf || (!isRectilinearPhantom ? buildSmoothSdfFromPhase(phase, nz, ny, nx) : null);
  const sdfActive = phase.sdfActive || null;
  const rawVol = phase.rawVol || job.rawVol || null;
  const genMs = phase.genMs ?? null;
  // Never call `delete` on a TypedArray in V8 (forces dictionary-mode slow indexed access);
  // wrap the underlying ArrayBuffer in a clean monomorphic Uint8Array view instead.
  phase = new Uint8Array(phase.buffer, phase.byteOffset, phase.byteLength);

  if (onProgress) onProgress("Solving 3D Z-axis transport & flux field (SGS-PCG)...");
  const resZ = solveAxisLaplacePCG(phase, nz, ny, nx, "z", {
    cbdDiffusivity,
    wantFields: true,
    fluxBalTol: 8.0e-4
  });

  let resX = resZ, resY = resZ;
  if (job.solveAllAxes !== false) {
    if (onProgress) onProgress("Solving X & Y directional anisotropy...");
    if (nz > 80 && ny > 80 && nx > 80 && (nz % 2 === 0) && (ny % 2 === 0) && (nx % 2 === 0)) {
      const p2 = poolPhase2x(phase, nz, ny, nx);
      resX = solveAxisLaplacePCG(p2.phase, p2.nz, p2.ny, p2.nx, "x", { cbdDiffusivity, wantFields: false, fluxBalTol: 2.5e-3 });
      resY = solveAxisLaplacePCG(p2.phase, p2.nz, p2.ny, p2.nx, "y", { cbdDiffusivity, wantFields: false, fluxBalTol: 2.5e-3 });
    } else {
      resX = solveAxisLaplacePCG(phase, nz, ny, nx, "x", { cbdDiffusivity, wantFields: false, fluxBalTol: 2.5e-3 });
      resY = solveAxisLaplacePCG(phase, nz, ny, nx, "y", { cbdDiffusivity, wantFields: false, fluxBalTol: 2.5e-3 });
    }
  }

  if (onProgress) onProgress("Evaluating 6-connected solid conduction, SSA_mesh & clusters...");
  const solidRes = solveSolidBackbonePCG(phase, nz, ny, nx);
  const { ssaInvUm, ssaMeshInvUm, ssaVoxelInvUm, zoomRoi } = computeSpecificSurfaceAreaAndBottleneck(
    phase, resZ.flux, nz, ny, nx, voxUm, cbdDiffusivity, sdf
  );
  const clusterStats = labelPoreClusters3D(phase, nz, ny, nx, voxUm);

  const materialClass = job.materialClass || (job.isNonElectrode ? "porous_medium" : "felt");
  const isNonElectrode = materialClass === "porous_medium";

  let vrfb = null;
  let echem = null;
  let rCell = null;
  const bedEst = computePorousBedEstimates({
    porosity: resZ.porosity,
    dEffZ: resZ.dEff,
    ssaInvUm
  });

  if (materialClass === "felt") {
    vrfb = evaluateVrfbFlowElectrode({
      porosity: resZ.porosity,
      dEffZ: resZ.dEff,
      sigmaEffZ: solidRes.sigmaZ,
      ssaInvUm,
      clampingKpa: job.clampingKpa ?? 195.0
    });
    rCell = vrfb.asrEffectiveOhmCm2;
  } else if (materialClass === "cathode") {
    echem = evaluateElectrochemistry({
      porosity: resZ.porosity,
      dEffZ: resZ.dEff,
      sigmaEffZ: solidRes.sigmaZ,
      ssaInvUm,
      chemistryKey: job.chemistryKey || "nmc811_li_ion",
      thicknessUm: job.thicknessUm || 95.0
    });
    const c1 = echem.curves.find((c) => Math.abs(c.cRate - 1.0) < 0.05) || echem.curves[0];
    rCell = c1
      ? ((c1.etaIonicMv + c1.etaElectronicMv + c1.etaKineticMv + c1.etaConcentrationMv) / Math.max(0.1, c1.currentMaCm2))
      : null;
  }

  let mechanics = null;
  if (job.computeMechanics) {
    if (onProgress) onProgress("Solving 3D SMS staggered MAC elasticity...");
    mechanics = evaluateSmsMechanics3D(phase, nz, ny, nx, {
      voxUm,
      materialClass,
      clampingKpa: job.clampingKpa ?? null,
      chemistryKey: job.chemistryKey || "nmc811_li_ion",
      maxMechanicsSide: job.maxMechanicsSide || 24
    });
  }

  const tauXY = 0.5 * (resX.tau + resY.tau);
  const anisotropyRatio = (resZ.tau < 50 && tauXY < 50 && tauXY > 1e-6) ? (resZ.tau / tauXY) : 1.0;
  const solveMs = Math.max(1, Math.round(performance.now() - t0));

  return {
    id: job.id || `run_${Date.now().toString(36)}`,
    label: job.label || "3D Microstructure",
    provenance: job.provenance || "synthetic",
    materialClass,
    genKind: job.genKind || "custom",
    xctKey: job.xctKey || null,
    roiBounds: job.roiBounds || null,
    thresholdUsed: job.thresholdUsed ?? null,
    featureUm: job.featureUm ?? null,
    seed: job.seed ?? 42,
    nz, ny, nx, voxUm,
    clampingKpa: job.clampingKpa ?? null,
    calenderStrain: job.calenderStrain ?? null,
    uncalenderedPorosity: job.uncalenderedPorosity ?? null,
    chemistryKey: job.chemistryKey || "nmc811_li_ion",
    cbdDiffusivity,
    isNonElectrode,
    porosity: resZ.porosity,
    cbdFrac: resZ.cbdFrac,
    openFrac: resZ.openFrac,
    trappedFrac: resZ.trappedFrac,
    throughFrac: clusterStats.throughFrac,
    boundaryTruncatedFrac: clusterStats.boundaryTruncatedFrac,
    enclosedVoidFrac: clusterStats.enclosedVoidFrac,
    enclosedClusterCount: clusterStats.enclosedClusterCount,
    boundaryClusterCount: clusterStats.boundaryClusterCount,
    largestEnclosedUm3: clusterStats.largestEnclosedUm3,
    dEff: resZ.dEff,
    dEffX: resX.dEff,
    dEffY: resY.dEff,
    tau: resZ.tau,
    tauX: resX.tau,
    tauY: resY.tau,
    anisotropyRatio,
    pcgItersZ: resZ.iters,
    fluxMismatchZ: resZ.fluxMismatch,
    sigmaZ: solidRes.sigmaZ,
    solidBridged: solidRes.bridged,
    ssaInvUm,
    ssaMeshInvUm,
    ssaVoxelInvUm,
    zoomRoi,
    permUm2: vrfb ? vrfb.permUm2 : bedEst.permUm2,
    permDarcy: bedEst.permDarcy,
    vrfb,
    echem,
    mechanics,
    cLim: echem ? echem.limitingCRate : null,
    rCell,
    genMs,
    solveMs,
    phase,
    rawVol,
    sdf,
    sdfActive,
    phi: resZ.phi,
    flux: resZ.flux,
    zPorosity: resZ.zPorosity,
    zFlux: resZ.zFlux
  };
}

if (typeof self !== "undefined" && typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  self.onmessage = (ev) => {
    const { reqId, smsOnly, bandOnly, job } = ev.data || {};
    try {
      if (smsOnly) {
        const mechanics = executeSmsOnlySync(job, (stage) => {
          self.postMessage({ reqId, type: "progress", stage });
        });
        const transfer = mechanics.vmMpa?.buffer ? [mechanics.vmMpa.buffer] : [];
        self.postMessage({ reqId, type: "done", result: mechanics }, transfer);
        return;
      }
      if (bandOnly) {
        const bandRes = executeThresholdBandSweepSync(job, (stage) => {
          self.postMessage({ reqId, type: "progress", stage });
        });
        self.postMessage({ reqId, type: "done", result: bandRes });
        return;
      }
      const result = executePipelineSync(job, (stage) => {
        self.postMessage({ reqId, type: "progress", stage });
      });
      const transfer = [
        result.phase.buffer,
        result.phi.buffer,
        result.flux.buffer,
        result.zPorosity.buffer,
        result.zFlux.buffer
      ];
      if (result.rawVol?.buffer) transfer.push(result.rawVol.buffer);
      if (result.sdf?.buffer) transfer.push(result.sdf.buffer);
      if (result.sdfActive?.buffer && result.sdfActive.buffer !== result.sdf?.buffer) transfer.push(result.sdfActive.buffer);
      if (result.mechanics?.vmMpa?.buffer) transfer.push(result.mechanics.vmMpa.buffer);
      self.postMessage({ reqId, type: "done", result }, transfer);
    } catch (err) {
      self.postMessage({ reqId, type: "error", message: err?.message || String(err) });
    }
  };
  self.postMessage({ type: "ready" });
}
