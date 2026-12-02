/**
 * Web Worker entrypoint executing 3D microstructure generation, 3-axis finite-volume solves,
 * 26-connected solid conduction, specific surface area + 3D bottleneck ROI, optional 3D `SMS`
 * staggered MAC linear elasticity (`sms_solver.js`), and material-locked electrochemistry
 * off the main browser UI thread.
 */

import {
  generateCarbonFelt3D,
  generateCalenderedCathode3D,
  generateBicontinuousSpinodal3D,
  generateValidationPhantom3D,
  buildSmoothSdfFromPhase
} from "./generators.js?v=0.6.6";
import {
  poolPhase2x,
  solveAxisLaplacePCG,
  solveSolidBackbonePCG,
  computeSpecificSurfaceAreaAndBottleneck
} from "./pcg_solver.js?v=0.6.6";
import {
  evaluateVrfbFlowElectrode,
  evaluateElectrochemistry,
  computePorousBedEstimates
} from "./electrochem.js?v=0.6.6";
import { evaluateSmsMechanics3D } from "./sms_solver.js?v=0.6.6";

export function executeSmsOnlySync(job, onProgress = null) {
  if (onProgress) onProgress("Solving 3D SMS staggered MAC elasticity...");
  return evaluateSmsMechanics3D(job.phase, job.nz, job.ny, job.nx, {
    voxUm: Number(job.voxUm) || 1.65,
    materialClass: job.materialClass || "porous_medium",
    clampingKpa: job.clampingKpa ?? null,
    chemistryKey: job.chemistryKey || "nmc811_li_ion",
    maxMechanicsSide: job.maxMechanicsSide || 24
  });
}

export function executePipelineSync(job, onProgress = null) {
  const t0 = performance.now();
  let { phase, nz, ny, nx } = job;
  const voxUm = Number(job.voxUm) || 1.30;
  // Default binder electrolyte diffusivity = 0.0 so tau = eps_pore / (D_eff/D_0) holds identically
  // and agrees 1-for-1 with standard `openimpala.tortuosity_all(vol, phase=0)`.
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
        porosity: job.porosity ?? 0.35,
        binderFrac: job.binderFrac ?? 0.12,
        d50Um: job.featureUm ?? 10.0,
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
        porosity: job.porosity ?? 0.50
      });
    }
  }

  if (onProgress) onProgress("Solving 3D Z-axis transport & flux field...");
  const resZ = solveAxisLaplacePCG(phase, nz, ny, nx, "z", { cbdDiffusivity, wantFields: true });

  let resX = resZ, resY = resZ;
  if (job.solveAllAxes !== false) {
    if (onProgress) onProgress("Solving X & Y directional anisotropy...");
    if (nz > 80 && ny > 80 && nx > 80 && (nz % 2 === 0) && (ny % 2 === 0) && (nx % 2 === 0)) {
      const p2 = poolPhase2x(phase, nz, ny, nx);
      resX = solveAxisLaplacePCG(p2.phase, p2.nz, p2.ny, p2.nx, "x", { cbdDiffusivity, wantFields: false });
      resY = solveAxisLaplacePCG(p2.phase, p2.nz, p2.ny, p2.nx, "y", { cbdDiffusivity, wantFields: false });
    } else {
      resX = solveAxisLaplacePCG(phase, nz, ny, nx, "x", { cbdDiffusivity, wantFields: false });
      resY = solveAxisLaplacePCG(phase, nz, ny, nx, "y", { cbdDiffusivity, wantFields: false });
    }
  }

  if (onProgress) onProgress("Evaluating solid conduction & surface area...");
  const solidRes = solveSolidBackbonePCG(phase, nz, ny, nx);
  const { ssaInvUm, zoomRoi } = computeSpecificSurfaceAreaAndBottleneck(
    phase, resZ.flux, nz, ny, nx, voxUm, cbdDiffusivity
  );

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

  const isRectilinearPhantom = (
    job.genKind === "parallel_channels" ||
    job.genKind === "pinhole_throat" ||
    job.genKind === "cube"
  );
  const sdf = phase.sdf || (!isRectilinearPhantom ? buildSmoothSdfFromPhase(phase, nz, ny, nx) : null);
  const sdfActive = phase.sdfActive || null;
  if (phase.sdf) delete phase.sdf;
  if (phase.sdfActive) delete phase.sdfActive;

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
    featureUm: job.featureUm ?? null,
    seed: job.seed ?? 42,
    nz, ny, nx, voxUm,
    clampingKpa: job.clampingKpa ?? null,
    chemistryKey: job.chemistryKey || "nmc811_li_ion",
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
    permUm2: vrfb ? vrfb.permUm2 : bedEst.permUm2,
    permDarcy: bedEst.permDarcy,
    vrfb,
    echem,
    mechanics,
    cLim: echem ? echem.limitingCRate : null,
    rCell,
    solveMs,
    phase,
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
    const { reqId, smsOnly, job } = ev.data || {};
    try {
      if (smsOnly) {
        const mechanics = executeSmsOnlySync(job, (stage) => {
          self.postMessage({ reqId, type: "progress", stage });
        });
        const transfer = mechanics.vmMpa?.buffer ? [mechanics.vmMpa.buffer] : [];
        self.postMessage({ reqId, type: "done", result: mechanics }, transfer);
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
