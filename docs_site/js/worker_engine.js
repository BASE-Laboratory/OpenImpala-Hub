/**
 * Web Worker entrypoint executing 3D microstructure generation, 3-axis sparse PCG solves,
 * 26-connected solid conduction, Cauchy SSA + 3D Bottleneck ROI, and coupled electrochemistry
 * off the main browser UI thread.
 */

import {
  generateCarbonFelt3D,
  generateCalenderedCathode3D,
  generateBicontinuousSpinodal3D,
  generateValidationPhantom3D,
  strainFromClampingKpa
} from "./generators.js";
import {
  poolPhase2x,
  solveAxisLaplacePCG,
  solveSolidBackbonePCG,
  computeSpecificSurfaceAreaAndBottleneck
} from "./pcg_solver.js";
import {
  evaluateElectrochemistry,
  computePorousBedEstimates,
  computeCellResistance
} from "./electrochem.js";

export function executePipelineSync(job, onProgress = null) {
  const t0 = performance.now();
  let { phase, nz, ny, nx } = job;
  const voxUm = Number(job.voxUm) || 1.6;
  const defaultCbdD = job.genKind === "cathode" ? 0.18 : 0.0;
  const cbdDiffusivity = Number(job.cbdDiffusivity ?? defaultCbdD);

  if (!phase) {
    if (onProgress) onProgress("Synthesising 3D SDF microstructure...");
    const gen = job.genKind || "felt";
    if (gen === "felt") {
      phase = generateCarbonFelt3D({
        nz, ny, nx,
        basePorosity: job.porosity ?? 0.86,
        clampingKpa: job.clampingKpa ?? 180.0,
        fiberDiamUm: job.featureUm ?? 9.6,
        voxUm,
        inPlaneBias: job.inPlaneBias ?? 0.20,
        binderFrac: job.binderFrac ?? 0.045,
        seed: job.seed ?? 42
      });
    } else if (gen === "cathode") {
      phase = generateCalenderedCathode3D({
        nz, ny, nx,
        porosity: job.porosity ?? 0.35,
        binderFrac: job.binderFrac ?? 0.12,
        d50Um: job.featureUm ?? 10.5,
        voxUm,
        calenderStrain: job.calenderStrain ?? 0.12,
        seed: job.seed ?? 108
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
        porosity: job.porosity ?? 0.68
      });
    }
  }

  if (onProgress) onProgress("Solving 3D Z-axis transport & flux field...");
  const resZ = solveAxisLaplacePCG(phase, nz, ny, nx, "z", { cbdDiffusivity, wantFields: true });

  let resX = resZ, resY = resZ;
  if (job.solveAllAxes !== false) {
    if (onProgress) onProgress("Solving X & Y directional anisotropy...");
    if (nz >= 64 && ny >= 64 && nx >= 64 && (nz % 2 === 0) && (ny % 2 === 0) && (nx % 2 === 0)) {
      const p2 = poolPhase2x(phase, nz, ny, nx);
      resX = solveAxisLaplacePCG(p2.phase, p2.nz, p2.ny, p2.nx, "x", { cbdDiffusivity, wantFields: false });
      resY = solveAxisLaplacePCG(p2.phase, p2.nz, p2.ny, p2.nx, "y", { cbdDiffusivity, wantFields: false });
    } else {
      resX = solveAxisLaplacePCG(phase, nz, ny, nx, "x", { cbdDiffusivity, wantFields: false });
      resY = solveAxisLaplacePCG(phase, nz, ny, nx, "y", { cbdDiffusivity, wantFields: false });
    }
  }

  if (onProgress) onProgress("Solving 26-connected solid backbone & bottlenecks...");
  const solidRes = solveSolidBackbonePCG(phase, nz, ny, nx);
  const { ssaInvUm, zoomRoi } = computeSpecificSurfaceAreaAndBottleneck(phase, resZ.flux, nz, ny, nx, voxUm);

  const isNonElectrode = Boolean(job.isNonElectrode);
  const chemKey = job.chemistryKey || (job.genKind === "felt" ? "vanadium_flow_felt" : "nmc811_li_ion");
  const slabThickUm = nz * voxUm;
  const echem = evaluateElectrochemistry({
    porosity: resZ.porosity,
    dEffZ: resZ.dEff,
    ssaInvUm,
    sigmaEffZ: solidRes.sigmaZ,
    thicknessUm: slabThickUm,
    chemistryKey: chemKey
  });

  const solidYoungs = job.genKind === "felt" ? 18.0 : 95.0;
  const bedEst = computePorousBedEstimates({
    porosity: resZ.porosity,
    dEffZ: resZ.dEff,
    ssaInvUm,
    solidYoungsGpa: solidYoungs
  });

  const strain = job.clampingKpa !== undefined ? strainFromClampingKpa(job.clampingKpa) : 0.0;
  const thicknessRatio = Math.max(0.30, 1.0 - strain);
  const rCell = computeCellResistance({
    dEffZ: resZ.dEff,
    sigmaEffZ: solidRes.sigmaZ,
    ssaInvUm,
    thicknessRatio
  });

  const tauXY = 0.5 * (resX.tau + resY.tau);
  const anisotropyRatio = (resZ.tau < 50 && tauXY < 50 && tauXY > 1e-6) ? (resZ.tau / tauXY) : 1.0;
  const solveMs = Math.max(1, Math.round(performance.now() - t0));

  return {
    id: job.id || `run_${Date.now().toString(36)}`,
    label: job.label || "3D Microstructure",
    provenance: job.provenance || "synthetic",
    genKind: job.genKind || "custom",
    nz, ny, nx, voxUm,
    clampingKpa: job.clampingKpa ?? null,
    cbdDiffusivity,
    isNonElectrode,
    porosity: resZ.porosity,
    cbdFrac: resZ.cbdFrac,
    openFrac: resZ.openFrac,
    trappedFrac: resZ.trappedFrac,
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
    zoomRoi,
    eGpa: bedEst.eGpa,
    permUm2: bedEst.permUm2,
    permDarcy: bedEst.permDarcy,
    echem,
    cLim: echem.limitingCRate,
    rCell,
    solveMs,
    phase,
    phi: resZ.phi,
    flux: resZ.flux,
    zPorosity: resZ.zPorosity,
    zFlux: resZ.zFlux
  };
}

if (typeof self !== "undefined" && typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  self.onmessage = (ev) => {
    const { reqId, job } = ev.data || {};
    try {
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
      self.postMessage({ reqId, type: "done", result }, transfer);
    } catch (err) {
      self.postMessage({ reqId, type: "error", message: err?.message || String(err) });
    }
  };
  self.postMessage({ type: "ready" });
}
