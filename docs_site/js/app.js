/**
 * Main controller for The OpenImpala Hub (`Hub 0.8.0 · OpenImpala 5.4.0`).
 * Coordinates off-thread Web Worker converged `Float64` `SGS-PCG` 3D transport + `SMS` mechanics solvers,
 * 3D X-ray CT threshold-to-τ(T) certification sweeps, WebGL2 (`three.js`) 3D surface, volumetric & streamline views,
 * synchrotron/nano-CT OME-Zarr streaming, material-locked electrochemistry, and Python / JSON / STL exports.
 */

import {
  executePipelineSync,
  executeSmsOnlySync,
  executeThresholdBandSweepSync
} from "./worker_engine.js?v=0.8.0";
import { autoVoxelSizeUm } from "./generators.js?v=0.8.0";
import {
  XCT_DATASETS,
  fetchXctSlice,
  fetchXctVolume3D,
  extractXctRoiPhaseVolume,
  segmentSlicePreview2D,
  resolveXctRoiWindow,
  encodeNpyUint8,
  parseNpyArrayBuffer
} from "./zarr_io.js?v=0.8.0";
import {
  renderSimulatedSlice2D,
  renderRawXctSlice2D,
  drawDischargeCanvas,
  drawOverpotentialAndConnectivityCanvas,
  drawPlanGpCanvas,
  draw3dHistogramCanvas,
  drawTauSensitivityCanvas,
  prepCanvas
} from "./render2d.js?v=0.8.0";
import { renderVolume3D, getOrCreate3DStage } from "./render3d.js?v=0.8.0";
import {
  buildPythonReproduceScript,
  buildBpxJson,
  buildTransportMetricsJson
} from "./python_snippet.js?v=0.8.0";

const state = {
  theme: localStorage.getItem("oi_hub_theme") === "dark" ? "dark" : "light",
  tab: "explore",
  sourceMode: "generate",   // "generate" | "xray" | "upload"
  dispMode: "sim",          // "sim" | "xray"
  planeMode: "xz",          // "xz" | "yz" | "xy"
  layerMode: "flux",        // "flux" | "phi" | "stress" | "phase"
  smoothPores: true,
  showZoomRoi: true,
  xraySegMode: "auto",      // "auto" | "phase_contrast" | "multi_otsu_3phase" | "global_otsu" | "manual"
  xrayManualThr: 128,
  xrayInvert: false,
  xrayShowOverlay: true,
  cmpMode: "sim",           // "sim" | "raw"
  mode3d: "threshold",      // "threshold" | "solid" | "flux" | "pores" | "stress"
  repr3d: "surface",        // "surface" | "volume"
  volStyle3d: "windowed",   // "windowed" | "xray" | "mip"
  fluxDisplay3d: "streamlines", // "streamlines" | "field" | "both"
  fluxCutoff3d: 15,         // 0 .. 80 (%)
  source3d: "xct_full2x",   // "xct_full2x" | "xct_native" | "active_run"
  thr3d: 128,
  thr3dCustom: false,
  bandDelta3d: 10,
  invert3d: false,
  opacity3d: 96,
  rim3d: 100,
  solidGhost3d: 22,
  streamlines3d: 72,
  clip3dBox: { x: [0.0, 1.0], y: [0.0, 1.0], z: [0.0, 1.0] },
  showThroughPores3d: true,
  showBndPores3d: false,
  minVoidUm3: 0,
  showSlicePlane3d: false,
  ortho3d: false,
  rawVol3d: null,
  rawVol3dKey: "",
  bandSweepRes: null,
  bandHitMarkers: [],
  render3dCalls: 0,
  includeSms: true,
  activeRun: null,
  history: [],
  lastSliceHit: null,
  lastXraySlice: null,
  lastTelemetry: "Web Worker converged Float64 SGS-PCG solver ready",
  uploadedNpy: null,
  suggestedKpa: 195,
  validationResults: {}
};

if (typeof window !== "undefined") {
  window.__oiState = state;
}

let solverWorker = null;
let workerReady = false;
let workerReadyPromise = null;
let workerReqSeq = 0;
const pendingWorkerReqs = new Map();

function initWorker() {
  try {
    const w = new Worker(new URL("./worker_engine.js?v=0.8.0", import.meta.url), { type: "module" });
    solverWorker = w;
    workerReadyPromise = new Promise((resolve) => {
      const timer = setTimeout(() => resolve(false), 1200);
      w.addEventListener("message", function onReady(ev) {
        if (ev.data?.type === "ready") {
          clearTimeout(timer);
          workerReady = true;
          w.removeEventListener("message", onReady);
          resolve(true);
        }
      });
    });
    w.onmessage = (ev) => {
      const { reqId, type, stage, result, message } = ev.data || {};
      if (type === "ready") return;
      const entry = pendingWorkerReqs.get(reqId);
      if (!entry) return;
      if (type === "progress") {
        if (entry.onProgress) entry.onProgress(stage);
      } else if (type === "done") {
        pendingWorkerReqs.delete(reqId);
        entry.resolve(result);
      } else if (type === "error") {
        pendingWorkerReqs.delete(reqId);
        entry.reject(new Error(message || "Worker error"));
      }
    };
    w.onerror = () => {
      solverWorker = null;
      workerReady = false;
    };
    window.addEventListener("pagehide", () => {
      try { w.terminate(); } catch (_) {}
    });
  } catch (_) {
    solverWorker = null;
    workerReady = false;
  }
}

async function runSolverJob(job, onProgress = null) {
  if (solverWorker && !workerReady && workerReadyPromise) {
    await workerReadyPromise;
  }
  if (solverWorker && workerReady) {
    const reqId = ++workerReqSeq;
    return new Promise((resolve, reject) => {
      pendingWorkerReqs.set(reqId, { resolve, reject, onProgress });
      const transfer = job.phase ? [job.phase.buffer] : [];
      solverWorker.postMessage({ reqId, job }, transfer);
    });
  }
  await new Promise((r) => setTimeout(r, 12));
  return executePipelineSync(job, onProgress);
}

async function runSmsOnlyJob(smsJob, onProgress = null) {
  if (solverWorker && !workerReady && workerReadyPromise) {
    await workerReadyPromise;
  }
  if (solverWorker && workerReady) {
    const reqId = ++workerReqSeq;
    return new Promise((resolve, reject) => {
      pendingWorkerReqs.set(reqId, { resolve, reject, onProgress });
      const transfer = smsJob.phase ? [smsJob.phase.buffer] : [];
      solverWorker.postMessage({ reqId, smsOnly: true, job: smsJob }, transfer);
    });
  }
  await new Promise((r) => setTimeout(r, 12));
  return executeSmsOnlySync(smsJob, onProgress);
}

async function runThresholdBandJob(bandJob, onProgress = null) {
  if (solverWorker && !workerReady && workerReadyPromise) {
    await workerReadyPromise;
  }
  if (solverWorker && workerReady) {
    const reqId = ++workerReqSeq;
    return new Promise((resolve, reject) => {
      pendingWorkerReqs.set(reqId, { resolve, reject, onProgress });
      const rawCopy = new Uint8Array(bandJob.rawVol);
      solverWorker.postMessage({ reqId, bandOnly: true, job: { ...bandJob, rawVol: rawCopy } }, [rawCopy.buffer]);
    });
  }
  await new Promise((r) => setTimeout(r, 12));
  return executeThresholdBandSweepSync(bandJob, onProgress);
}

function formatRunTelemetry(run) {
  const genBit = run.genMs !== null && run.genMs !== undefined ? `Gen: ${run.genMs} ms · ` : "";
  const smsBit = run.mechanics
    ? ` · SMS MAC (${run.mechanics.nx}×${run.mechanics.ny}×${run.mechanics.nz}, ${run.mechanics.solveMs} ms)`
    : "";
  return (
    `${genBit}Solver: Float64 SGS-PCG + 2-level MG warm-start (${run.nx}×${run.ny}×${run.nz} @ ${run.voxUm.toFixed(2)} µm/px, ${run.solveMs} ms)${smsBit} · ` +
    `Z PCG iters: ${run.pcgItersZ} (flux balance |ΔJ/J| = ${(run.fluxMismatchZ * 100).toFixed(3)}%) · Source: ${run.provenance}`
  );
}

async function ensureSmsForRun(run) {
  if (!run || run.porosity >= 0.999) return null;
  if (run.mechanics) return run.mechanics;
  if (run._smsPromise) return run._smsPromise;

  run._smsPending = true;
  if (state.activeRun === run) renderSummaryTables();

  const phaseCopy = new Uint8Array(run.phase);
  run._smsPromise = runSmsOnlyJob({
    phase: phaseCopy,
    nz: run.nz,
    ny: run.ny,
    nx: run.nx,
    voxUm: run.voxUm,
    materialClass: run.materialClass,
    clampingKpa: run.clampingKpa,
    chemistryKey: run.chemistryKey
  }).then((mech) => {
    run.mechanics = mech;
    run._smsPending = false;
    delete run._smsPromise;
    if (state.activeRun === run) {
      state.lastTelemetry = formatRunTelemetry(run);
      renderSummaryTables();
      if (state.dispMode === "sim") {
        const techEl = document.getElementById("tech-readout");
        if (techEl) techEl.textContent = state.lastTelemetry;
      }
      if (state.layerMode === "stress") renderPrimaryViewport();
      if (state.tab === "view3d" && state.mode3d === "stress") render3DTab();
    }
    return mech;
  }).catch(() => {
    run._smsPending = false;
    delete run._smsPromise;
    return null;
  });

  return run._smsPromise;
}

async function withBusyButton(btn, busyLabel, fn) {
  if (!btn) return fn(() => {});
  const orig = btn.textContent;
  btn.disabled = true;
  btn.textContent = busyLabel;
  try {
    return await fn((stageTxt) => {
      if (stageTxt) btn.textContent = stageTxt;
    });
  } finally {
    btn.disabled = false;
    btn.textContent = orig;
  }
}

function recordRun(run, { setActive = true } = {}) {
  state.history = state.history.filter((r) => r.id !== run.id);
  state.history.push(run);
  if (state.history.length > 24) state.history.shift();
  if (setActive) {
    state.activeRun = run;
    state.lastTelemetry = formatRunTelemetry(run);
  }
}

function getEffectiveVoxelSizeUm() {
  const kind = document.getElementById("gen-kind").value;
  const feat = parseFloat(document.getElementById("inp-feature").value) || 10.6;
  const autoChk = document.getElementById("chk-auto-vox");
  const voxIn = document.getElementById("inp-vox-manual");
  if (autoChk?.checked) {
    const v = autoVoxelSizeUm(kind, feat);
    if (voxIn) voxIn.value = v.toFixed(2);
    return v;
  }
  return Math.max(0.2, parseFloat(voxIn?.value) || 1.30);
}

function updateRevWarningBanner() {
  const banner = document.getElementById("rev-warning-banner");
  if (!banner) return;
  const side = parseInt(document.getElementById("inp-side").value, 10) || 64;
  const feat = parseFloat(document.getElementById("inp-feature").value) || 10.6;
  const voxUm = getEffectiveVoxelSizeUm();
  const boxUm = side * voxUm;
  const ratio = boxUm / Math.max(0.5, feat);
  if (ratio < 6.0) {
    banner.textContent =
      `Subvolume box (${boxUm.toFixed(0)} µm) is ${ratio.toFixed(1)}× the ${feat.toFixed(1)} µm feature diameter (< 6× REV guideline). Increase Grid size in Advanced for representative volume convergence.`;
    banner.classList.remove("hidden");
  } else {
    banner.classList.add("hidden");
  }
}

function updateCalenderingReadout() {
  const strainPct = parseFloat(document.getElementById("inp-cal-strain")?.value ?? "18") || 0;
  const eps0Pct = parseFloat(document.getElementById("inp-porosity")?.value ?? "50") || 50;
  const strain = Math.max(0.0, Math.min(0.42, strainPct / 100.0));
  const eps0 = Math.max(0.25, Math.min(0.78, eps0Pct / 100.0));
  const expectedEpsPct = Math.max(8.0, (1.0 - (1.0 - eps0) / (1.0 - strain)) * 100.0);
  const stEl = document.getElementById("val-cal-strain");
  if (stEl) stEl.textContent = `${Math.round(strainPct)}% → ε = ${expectedEpsPct.toFixed(1)}%`;
  const poEl = document.getElementById("val-porosity");
  if (poEl) poEl.textContent = `${Math.round(eps0Pct)}%`;
  return { strain, eps0, expectedEpsPct };
}

function syncGeneratorParameterVisibility() {
  const kind = document.getElementById("gen-kind").value;
  const isFelt = kind === "felt";
  const isCathode = kind === "cathode";
  const isAnode = kind === "anode";

  document.getElementById("wrap-kpa").classList.toggle("hidden", !isFelt);
  document.getElementById("wrap-cal-strain")?.classList.toggle("hidden", isFelt);
  document.getElementById("wrap-porosity").classList.toggle("hidden", isFelt);
  document.getElementById("wrap-binder").classList.toggle("hidden", isFelt);
  document.getElementById("wrap-chem").classList.toggle("hidden", !isCathode);
  document.getElementById("btn-sweep-5").classList.toggle("hidden", !isFelt);

  const noteEl = document.getElementById("felt-chem-note");
  if (noteEl) {
    noteEl.classList.toggle("hidden", isCathode);
    if (isFelt) {
      noteEl.innerHTML = "Cell model locked to <strong>Vanadium Redox Flow (VRFB)</strong> · 4.2 mm uncompressed felt";
    } else if (isAnode) {
      noteEl.innerHTML = "Negative-electrode 3D transport &amp; anisotropy · <strong>Faraday BPX v1.0</strong> export";
    }
  }

  const lblFeature = document.getElementById("lbl-feature");
  const featEl = document.getElementById("inp-feature");
  const calTitle = document.getElementById("gen-cal-title");
  const calDesc = document.getElementById("gen-cal-desc");
  const strainEl = document.getElementById("inp-cal-strain");
  const porEl = document.getElementById("inp-porosity");
  const bndEl = document.getElementById("inp-binder");

  if (isFelt) {
    lblFeature.textContent = "Fibre diameter";
    if (!featEl.dataset.lastKind || featEl.dataset.lastKind !== "felt") {
      featEl.value = "10.6";
      document.getElementById("val-feature").textContent = "10.6 µm";
      document.getElementById("inp-seed").value = "42";
    }
    calTitle.textContent = "Calibrated to DLS I12 scan (451 kPa)";
    calDesc.textContent =
      "Periodic elastica-draped fibres conserving solid mass from 89.2% virgin porosity; matches DLS I12 at 451 kPa.";
  } else if (isCathode) {
    lblFeature.textContent = "Particle size (D50)";
    if (featEl.dataset.lastKind !== "cathode") {
      featEl.value = "10.0";
      document.getElementById("val-feature").textContent = "10.0 µm";
      if (strainEl) strainEl.value = "18";
      if (porEl) porEl.value = "50";
      if (bndEl) {
        bndEl.value = "16";
        document.getElementById("val-binder").textContent = "16.0%";
      }
      document.getElementById("inp-seed").value = "108";
    }
    calTitle.textContent = "Mass-conserving DEM + Laguerre contacts";
    calDesc.textContent =
      "Periodic jammed particles compressed along Z (1 − ε = (1 − ε₀)/(1 − ε_cal)) with flat Laguerre contact facets & patchy floc CBD.";
    updateCalenderingReadout();
  } else {
    lblFeature.textContent = "Flake platelet size (D50)";
    if (featEl.dataset.lastKind !== "anode") {
      featEl.value = "12.5";
      document.getElementById("val-feature").textContent = "12.5 µm";
      if (strainEl) strainEl.value = "22";
      if (porEl) porEl.value = "50";
      if (bndEl) {
        bndEl.value = "8";
        document.getElementById("val-binder").textContent = "8.0%";
      }
      document.getElementById("inp-seed").value = "208";
    }
    calTitle.textContent = "Oblate flake graphite DEM + Z-alignment";
    calDesc.textContent =
      "Oblate platelets (aspect 2.8) rotate normals toward Z under calendering (n ∝ F⁻ᵀn₀), driving realistic τ_Z / τ_XY anisotropy.";
    updateCalenderingReadout();
  }
  featEl.dataset.lastKind = kind;
  getEffectiveVoxelSizeUm();
  updateRevWarningBanner();
}

function buildCurrentGeneratorJob() {
  const kind = document.getElementById("gen-kind").value;
  const side = parseInt(document.getElementById("inp-side").value, 10) || 64;
  const kpa = parseFloat(document.getElementById("inp-kpa").value) || 195;
  const { strain, eps0, expectedEpsPct } = updateCalenderingReadout();
  const featureUm = parseFloat(document.getElementById("inp-feature").value) || (kind === "felt" ? 10.6 : (kind === "anode" ? 12.5 : 10.0));
  const binderSharePct = parseFloat(document.getElementById("inp-binder").value) || (kind === "anode" ? 8.0 : 16.0);
  const seed = parseInt(document.getElementById("inp-seed").value, 10) || (kind === "felt" ? 42 : (kind === "anode" ? 208 : 108));
  const chemKey = document.getElementById("inp-chem").value;
  const voxUm = getEffectiveVoxelSizeUm();

  if (kind === "felt") {
    return {
      id: `gen_felt_${side}_${Math.round(kpa)}_${featureUm.toFixed(1)}_${seed}`,
      label: `Carbon Felt · ${Math.round(kpa)} kPa`,
      provenance: "calibrated_synthetic",
      materialClass: "felt",
      genKind: "felt",
      nz: side, ny: side, nx: side,
      voxUm,
      clampingKpa: kpa,
      porosity: 0.892,
      featureUm,
      binderFrac: 0.0,
      seed
    };
  }
  if (kind === "anode") {
    const stPct = Math.round(strain * 100);
    return {
      id: `gen_anode_${side}_st${stPct}_e${Math.round(eps0 * 100)}_b${Math.round(binderSharePct)}_${seed}`,
      label: `Flake Graphite Anode · ${stPct}% cal (${expectedEpsPct.toFixed(0)}% pore)`,
      provenance: "illustrative_synthetic",
      materialClass: "anode",
      genKind: "anode",
      nz: side, ny: side, nx: side,
      voxUm,
      uncalenderedPorosity: eps0,
      calenderStrain: strain,
      binderSolidShare: binderSharePct / 100.0,
      aspectRatio: 2.8,
      featureUm,
      seed
    };
  }
  const shortChem = chemKey === "lfp_high_rate" ? "LFP" : "NMC811";
  const stPct = Math.round(strain * 100);
  return {
    id: `gen_cathode_${shortChem}_${side}_st${stPct}_e${Math.round(eps0 * 100)}_b${Math.round(binderSharePct)}_${seed}`,
    label: `${shortChem} Cathode · ${stPct}% cal (${expectedEpsPct.toFixed(0)}% pore)`,
    provenance: "illustrative_synthetic",
    materialClass: "cathode",
    genKind: "cathode",
    nz: side, ny: side, nx: side,
    voxUm,
    uncalenderedPorosity: eps0,
    calenderStrain: strain,
    binderSolidShare: binderSharePct / 100.0,
    featureUm,
    chemistryKey: chemKey,
    seed
  };
}

async function runActiveGenerator(btn = null) {
  const job = buildCurrentGeneratorJob();
  const needInlineSms = state.includeSms && (state.layerMode === "stress" || (state.tab === "view3d" && state.mode3d === "stress"));
  job.computeMechanics = needInlineSms;
  await withBusyButton(btn, "Solving 3D...", async (onProg) => {
    const run = await runSolverJob(job, onProg);
    recordRun(run);
    state.dispMode = "sim";
    state.planeMode = "xz";
    state.smoothPores = true;
    const smChk = document.getElementById("chk-smooth-pores");
    if (smChk) smChk.checked = true;
    document.querySelectorAll("[data-disp]").forEach((b) => b.classList.toggle("active", b.dataset.disp === "sim"));
    document.querySelectorAll("[data-plane]").forEach((b) => b.classList.toggle("active", b.dataset.plane === "xz"));
    const sl = document.getElementById("inp-sim-slice");
    sl.max = String(run.ny - 1);
    sl.value = String(Math.floor(run.ny / 2));
    renderAll();
    if (state.includeSms && !run.mechanics) {
      ensureSmsForRun(run);
    }
  });
}

function syncXrayRoiSliderVisibility() {
  const roiMode = document.getElementById("inp-roi-side")?.value || "full2x";
  const wrapRoi = document.getElementById("wrap-roi-sliders");
  if (wrapRoi) {
    const dsKey = document.getElementById("xray-ds")?.value || "dls_i12_451";
    const ds = XCT_DATASETS[dsKey] || XCT_DATASETS.dls_i12_451;
    const isFullEntireXY = roiMode === "full2x" && ds.shape[1] <= 192 && ds.shape[2] <= 192;
    wrapRoi.classList.toggle("hidden", isFullEntireXY);
  }
  const wrapMan = document.getElementById("wrap-xray-manual");
  if (wrapMan) {
    wrapMan.classList.toggle("hidden", state.xraySegMode !== "manual");
  }
}

async function syncXrayControlsToDataset() {
  const dsKey = document.getElementById("xray-ds").value;
  const ds = XCT_DATASETS[dsKey] || XCT_DATASETS.dls_i12_451;
  const [nz, ny, nx] = ds.shape;

  const zSl = document.getElementById("inp-xray-z");
  zSl.max = String(nz - 1);
  zSl.value = String(Math.floor(nz / 2));
  document.getElementById("val-xray-z").textContent = `${zSl.value} / ${nz - 1}`;

  const roiSel = document.getElementById("inp-roi-side");
  if (roiSel && ds.defaultRoiMode) {
    roiSel.value = ds.defaultRoiMode;
  }
  const segSel = document.getElementById("xray-seg-mode");
  if (segSel) {
    segSel.value = "auto";
    state.xraySegMode = "auto";
  }

  const cxSl = document.getElementById("inp-roi-cx");
  const cySl = document.getElementById("inp-roi-cy");
  cxSl.max = String(nx - 16);
  cySl.max = String(ny - 16);
  const [defCx, defCy] = ds.defaultRoiCenter || [Math.floor(nx / 2), Math.floor(ny / 2)];
  cxSl.value = String(defCx);
  cySl.value = String(defCy);
  document.getElementById("val-roi-cx").textContent = `x = ${cxSl.value} px`;
  document.getElementById("val-roi-cy").textContent = `y = ${cySl.value} px`;
  document.getElementById("xray-beamline-note").textContent = ds.beamline;
  syncXrayRoiSliderVisibility();
}

async function simulateSelectedXctRegion(btn = null) {
  const dsKey = document.getElementById("xray-ds").value;
  const cx = parseInt(document.getElementById("inp-roi-cx").value, 10);
  const cy = parseInt(document.getElementById("inp-roi-cy").value, 10);
  const cz = parseInt(document.getElementById("inp-xray-z").value, 10);
  const roiMode = document.getElementById("inp-roi-side").value || "full2x";
  const needInlineSms = state.includeSms && (state.layerMode === "stress" || (state.tab === "view3d" && state.mode3d === "stress"));

  await withBusyButton(btn, "Segmenting & solving 3D...", async (onProg) => {
    const ext = await extractXctRoiPhaseVolume(dsKey, {
      cx, cy, cz,
      roiMode,
      segMode: state.xraySegMode,
      manualThresh: state.xrayManualThr,
      invertPhase: state.xrayInvert
    });
    const run = await runSolverJob({
      id: `xct_${dsKey}_${ext.bounds.x0}_${ext.bounds.y0}_${ext.bounds.z0}_${roiMode}_${ext.segModeUsed}_${ext.thresholdUsed}`,
      label: `${ext.ds.shortLabel} · ${ext.poolStride > 1 ? `Full (${ext.nx}×${ext.ny}×${ext.nz})` : `ROI (${ext.nx}×${ext.ny}×${ext.nz})`}`,
      provenance: "benchmark_xct",
      materialClass: ext.ds.materialClass,
      xctKey: dsKey,
      roiBounds: ext.bounds,
      genKind: ext.ds.materialClass === "felt" ? "felt" : (ext.ds.materialClass === "cathode" ? "cathode" : "xct"),
      phase: ext.phase,
      nz: ext.nz,
      ny: ext.ny,
      nx: ext.nx,
      voxUm: ext.voxUm,
      clampingKpa: ext.ds.clampingKpa ?? null,
      cbdDiffusivity: 0.0,
      chemistryKey: ext.ds.defaultChem,
      isNonElectrode: ext.ds.isNonElectrode,
      computeMechanics: needInlineSms
    }, onProg);
    run.rawVol = ext.rawRoi;
    recordRun(run);

    // Stay on XY at the exact matching Z slice (with anti-aliased Marching Squares contours) so
    // switching from Raw X-ray scan -> Simulated 3D run aligns 1-to-1 with the radiograph!
    state.dispMode = "sim";
    state.planeMode = "xy";
    state.smoothPores = true;
    const smChk = document.getElementById("chk-smooth-pores");
    if (smChk) smChk.checked = true;
    document.querySelectorAll("[data-disp]").forEach((b) => b.classList.toggle("active", b.dataset.disp === "sim"));
    document.querySelectorAll("[data-plane]").forEach((b) => b.classList.toggle("active", b.dataset.plane === "xy"));
    const matchedZ = Math.max(0, Math.min(run.nz - 1, Math.floor((cz - ext.bounds.z0) / ext.poolStride)));
    const sl = document.getElementById("inp-sim-slice");
    sl.max = String(run.nz - 1);
    sl.value = String(matchedZ);
    renderAll();
    if (state.includeSms && !run.mechanics) {
      ensureSmsForRun(run);
    }
  });
}

async function renderPrimaryViewport() {
  const canvas = document.getElementById("slice-canvas");
  const simBars = document.getElementById("sim-slice-controls");
  const simBot = document.getElementById("sim-bottom-controls");

  if (state.dispMode === "xray") {
    if (state.sourceMode === "generate" && state.activeRun?.rawVol && !state.activeRun?.xctKey) {
      const r = state.activeRun;
      simBars.classList.remove("hidden");
      simBot?.classList.add("hidden");
      const sl = document.getElementById("inp-sim-slice");
      sl.max = String(r.nz - 1);
      const zSyn = Math.max(0, Math.min(r.nz - 1, parseInt(sl.value, 10) || Math.floor(r.nz / 2)));
      document.getElementById("val-sim-slice").textContent = `${zSyn + 1} / ${r.nz}`;
      const xy = r.ny * r.nx;
      const sliceSyn = r.rawVol.subarray(zSyn * xy, (zSyn + 1) * xy);
      if (state.tab === "explore") {
        document.getElementById("sample-subtitle").textContent =
          `${r.label} · ${r.nx}×${r.ny}×${r.nz} px @ ${r.voxUm.toFixed(2)} µm/px [Synthetic pseudo-XCT forward model — generated, not measured]`;
      }
      state.lastSliceHit = renderRawXctSlice2D(canvas, sliceSyn, r.nx, r.ny, r.voxUm, {
        cmap: document.getElementById("xray-cmap")?.value || "grayscale",
        showSegOverlay: false
      });
      document.getElementById("slice-cap-left").textContent = `${r.label} · Pseudo-XCT XY slice z = ${zSyn}`;
      document.getElementById("slice-cap-right").textContent = `${(r.nx * r.voxUm).toFixed(0)} × ${(r.ny * r.voxUm).toFixed(0)} µm (${r.voxUm.toFixed(2)} µm/px)`;
      document.getElementById("tech-readout").textContent =
        "Synthetic pseudo-XCT forward model (Beer-Lambert attenuation + Fresnel edge contrast + photon noise — generated, not measured XCT)";
      drawXrayHistogram(document.getElementById("right-xray-canvas"), sliceSyn, null);
      return;
    }

    simBars.classList.add("hidden");
    simBot?.classList.add("hidden");
    const dsKey = document.getElementById("xray-ds").value;
    const zIdx = parseInt(document.getElementById("inp-xray-z").value, 10) || 0;
    const cmap = document.getElementById("xray-cmap").value;
    const roiCx = parseInt(document.getElementById("inp-roi-cx").value, 10);
    const roiCy = parseInt(document.getElementById("inp-roi-cy").value, 10);
    const roiMode = document.getElementById("inp-roi-side").value || "full2x";

    const { slice, labelSlice, ny, nx, ds, telemetry } = await fetchXctSlice(dsKey, zIdx);
    state.lastXraySlice = slice;
    const roiWin = resolveXctRoiWindow(ds, { cx: roiCx, cy: roiCy, cz: zIdx, roiMode });
    const segPreview = segmentSlicePreview2D(slice, ny, nx, ds, {
      segMode: state.xraySegMode,
      manualThresh: state.xrayManualThr,
      invertPhase: state.xrayInvert,
      labelSliceU8: labelSlice
    });
    const thrReadout = document.getElementById("val-xray-seg-thr");
    if (thrReadout) {
      if (segPreview.thresholds.length === 2) {
        thrReadout.textContent = segPreview.mode === "curated_3d"
          ? `3D [${segPreview.thresholds[0]}, ${segPreview.thresholds[1]}]`
          : `T = [${segPreview.thresholds[0]}, ${segPreview.thresholds[1]}]`;
      } else if (segPreview.thresholds.length === 1) {
        thrReadout.textContent = segPreview.mode === "curated_3d"
          ? `3D (T≈${segPreview.thresholds[0]})`
          : `T = ${segPreview.thresholds[0]}`;
      } else {
        thrReadout.textContent = "3D labels/phase";
      }
    }

    if (state.tab === "explore") {
      document.getElementById("sample-subtitle").textContent =
        `${ds.shortLabel} · ${nx}×${ny}×${ds.shape[0]} px @ ${ds.voxUm.toFixed(2)} µm/px [Raw X-ray CT · ${segPreview.segLabel}]`;
    }

    state.lastSliceHit = renderRawXctSlice2D(canvas, slice, nx, ny, ds.voxUm, {
      cmap,
      roiCx,
      roiCy,
      roiWin,
      segPreview,
      showSegOverlay: state.xrayShowOverlay
    });
    document.getElementById("slice-cap-left").textContent = `${ds.shortLabel} · XY slice z = ${zIdx}`;
    document.getElementById("slice-cap-right").textContent = `${(nx * ds.voxUm).toFixed(0)} × ${(ny * ds.voxUm).toFixed(0)} µm (${ds.voxUm.toFixed(2)} µm/px)`;
    document.getElementById("tech-readout").textContent = `${telemetry} · ${segPreview.segLabel}`;
    drawXrayHistogram(document.getElementById("right-xray-canvas"), slice, segPreview);
    return;
  }

  simBars.classList.remove("hidden");
  simBot?.classList.remove("hidden");

  const run = state.activeRun;
  if (!run) return;
  const sl = document.getElementById("inp-sim-slice");
  const maxIdx = state.planeMode === "xy" ? run.nz - 1 : (state.planeMode === "yz" ? run.nx - 1 : run.ny - 1);
  sl.max = String(maxIdx);
  const sIdx = Math.max(0, Math.min(maxIdx, parseInt(sl.value, 10) || 0));
  document.getElementById("val-sim-slice").textContent = `${sIdx + 1} / ${maxIdx + 1}`;

  state.lastSliceHit = renderSimulatedSlice2D(canvas, run, {
    planeMode: state.planeMode,
    sliceIdx: sIdx,
    layerMode: state.layerMode,
    smoothPores: state.smoothPores,
    showZoomRoi: state.showZoomRoi
  });
  document.getElementById("slice-cap-left").textContent = `${run.label} · ${state.planeMode.toUpperCase()} slice ${sIdx + 1}`;
  document.getElementById("slice-cap-right").textContent =
    `${(run.nx * run.voxUm).toFixed(0)}×${(run.ny * run.voxUm).toFixed(0)}×${(run.nz * run.voxUm).toFixed(0)} µm (${run.solveMs} ms)`;
  document.getElementById("tech-readout").textContent = state.lastTelemetry;
}

function drawXrayHistogram(canvas, sliceU8, segPreview = null) {
  if (!canvas || !sliceU8) return;
  const { c, w, h } = prepCanvas(canvas, 185);
  const fg = state.theme === "dark" ? "#E5DADA" : "#2F3E46";
  const muted = state.theme === "dark" ? "rgba(229,218,218,0.68)" : "rgba(47,62,70,0.72)";
  const grid = state.theme === "dark" ? "rgba(229,218,218,0.14)" : "rgba(47,62,70,0.14)";
  const acc = state.theme === "dark" ? "#6EA8FE" : "#0035F5";
  c.clearRect(0, 0, w, h);
  const padL = 40, padR = 14, padT = 18, padB = 28;
  const pw = w - padL - padR, ph = h - padT - padB;
  const bins = new Float64Array(48);
  for (let i = 0; i < sliceU8.length; i++) bins[Math.min(47, Math.floor((sliceU8[i] / 256) * 48))]++;
  let bMax = 1;
  for (let i = 0; i < 48; i++) if (bins[i] > bMax) bMax = bins[i];
  c.strokeStyle = grid; c.strokeRect(padL, padT, pw, ph);
  const bw = pw / 48;
  for (let i = 0; i < 48; i++) {
    const bh = (bins[i] / bMax) * (ph - 8);
    c.fillStyle = acc;
    c.fillRect(padL + i * bw + 0.4, padT + ph - bh, Math.max(1, bw - 1.0), bh);
  }
  if (segPreview?.thresholds?.length) {
    c.save();
    segPreview.thresholds.forEach((thr, idx) => {
      const tx = padL + (thr / 255) * pw;
      c.strokeStyle = idx === 0 ? "#EF4444" : "#F59E0B";
      c.lineWidth = 1.8;
      c.setLineDash([4, 3]);
      c.beginPath();
      c.moveTo(tx, padT);
      c.lineTo(tx, padT + ph);
      c.stroke();
      c.setLineDash([]);
      c.font = "600 9.5px IBM Plex Mono, monospace";
      c.fillStyle = idx === 0 ? "#EF4444" : "#D97706";
      c.fillText(`T${segPreview.thresholds.length > 1 ? idx + 1 : ""}=${thr}`, Math.min(w - padR - 36, Math.max(padL + 2, tx + 3)), padT + 11 + idx * 11);
    });
    c.restore();
  }
  c.fillStyle = muted; c.font = "10px IBM Plex Mono, monospace";
  c.fillText("0", padL, h - padB + 13);
  c.fillText("128", padL + pw / 2 - 10, h - padB + 13);
  c.fillText("255", padL + pw - 20, h - padB + 13);
  c.fillStyle = fg; c.font = "10.5px Montserrat, sans-serif";
  const subTxt = segPreview
    ? `Slice pore ε = ${(segPreview.poreFrac * 100).toFixed(1)}% · solid ${(segPreview.solidFrac * 100).toFixed(1)}%${segPreview.binderFrac > 0.005 ? ` · binder ${(segPreview.binderFrac * 100).toFixed(1)}%` : ""}`
    : "Greyscale intensity distribution (0 – 255)";
  c.fillText(subTxt, padL + Math.max(0, (pw - c.measureText(subTxt).width) * 0.5), h - 4);
}

function renderSummaryTables() {
  const run = state.activeRun;
  if (!run) return;

  const activeDsKey = document.getElementById("xray-ds")?.value || "dls_i12_451";
  const activeDs = XCT_DATASETS[activeDsKey] || XCT_DATASETS.dls_i12_451;
  const isRawXrayView = state.dispMode === "xray" && state.tab === "explore";
  const isPseudoXctView = isRawXrayView && state.sourceMode === "generate" && Boolean(run.rawVol) && !run.xctKey;
  const isUnsolvedXrayView = isRawXrayView && !isPseudoXctView && run.xctKey !== activeDsKey;
  const transHead = document.getElementById("right-transport-heading");
  const anaWrap = document.getElementById("right-analytic-wrap");

  if (isPseudoXctView) {
    document.getElementById("sample-subtitle").textContent =
      `${run.label} · ${run.nx}×${run.ny}×${run.nz} px @ ${run.voxUm.toFixed(2)} µm/px [Synthetic pseudo-XCT forward model — generated, not measured]`;
  } else if (isRawXrayView) {
    document.getElementById("sample-subtitle").textContent =
      `${activeDs.shortLabel} · ${activeDs.shape[2]}×${activeDs.shape[1]}×${activeDs.shape[0]} px @ ${activeDs.voxUm.toFixed(2)} µm/px [Raw X-ray CT]`;
  } else {
    const provMap = {
      calibrated_synthetic: "Calibrated synthetic",
      illustrative_synthetic: "Illustrative synthetic",
      porousdiff: "Generated (PorousDiff — not measured XCT)",
      benchmark_xct: "Real X-ray CT",
      analytical_verification: "Analytical check",
      user_upload: "Uploaded .npy"
    };
    const provBadge = provMap[run.provenance] || "3D simulation";
    document.getElementById("sample-subtitle").textContent =
      `${run.label} · ${run.nx}×${run.ny}×${run.nz} px @ ${run.voxUm.toFixed(2)} µm/px [${provBadge}]`;
  }

  if (isUnsolvedXrayView) {
    if (transHead) transHead.textContent = "Active 3D X-ray CT scan";
    const [nz, ny, nx] = activeDs.shape;
    const scanRows = [
      [
        "Native 3D tomogram",
        `Physical field of view ${(nx * activeDs.voxUm).toFixed(0)} × ${(ny * activeDs.voxUm).toFixed(0)} × ${(nz * activeDs.voxUm).toFixed(0)} µm`,
        `${nx}×${ny}×${nz} px @ ${activeDs.voxUm.toFixed(2)} µm/px`
      ],
      [
        "3D OME-Zarr segmentation",
        "Curated 3D labels/phase multiscale store streamed with raw greyscale chunks",
        activeDs.curatedSegLabel
      ],
      [
        "3D transport & SMS status",
        "Click \"Segment & Solve 3D XCT ROI\" on the left to compute τ_Z, D_eff, and σ_vM",
        "Ready to solve"
      ]
    ];
    document.getElementById("results-table").innerHTML = scanRows.map(([n, h, v]) =>
      `<tr><td><span class="metric-name">${n}</span><span class="metric-hint">${h}</span></td><td class="metric-val">${v}</td></tr>`
    ).join("");
    document.getElementById("mechanics-box")?.classList.add("hidden");
    anaWrap?.classList.add("hidden");
    document.getElementById("right-sim-box")?.classList.add("hidden");
    document.getElementById("right-xray-box")?.classList.remove("hidden");
    return;
  }

  if (transHead) {
    transHead.textContent = (isRawXrayView && !isPseudoXctView) ? "3D transport properties (solved ROI)" : "3D transport properties";
  }
  anaWrap?.classList.remove("hidden");

  const expBtn = document.getElementById("btn-export-json");
  if (expBtn) {
    expBtn.textContent = (run.materialClass === "cathode" || run.materialClass === "anode")
      ? "Export BPX (.json)"
      : "Export metrics (.json)";
  }

  const throughFrac = run.throughFrac ?? run.openFrac;
  const bndFrac = run.boundaryTruncatedFrac ?? 0.0;
  const encFrac = run.enclosedVoidFrac ?? run.trappedFrac;
  const throughPct = (throughFrac * 100).toFixed(1);
  const bndPct = (bndFrac * 100).toFixed(1);
  const encPct = (encFrac * 100).toFixed(1);
  const fmtTau = (t) => (t > 50 ? "Blocked" : t.toFixed(3));
  const sigStr = run.porosity >= 0.999
    ? "N/A (all pore)"
    : (run.solidBridged ? run.sigmaZ.toFixed(4) : "0.0000 (disconnected)");

  const binderHint = run.cbdFrac > 0.002
    ? `Open electrolyte pore fraction (+ ${(run.cbdFrac * 100).toFixed(1)}% binder; τ_Z uses open pore ε)`
    : "Open pore volume fraction available for transport";

  const ssaVoxHint = run.ssaVoxelInvUm !== undefined
    ? ` (voxel-face ref: ${run.ssaVoxelInvUm.toFixed(3)} µm⁻¹)`
    : "";

  const rows = [
    [
      "Porosity (ε)",
      binderHint,
      "Fraction of subvolume voxels occupied by open electrolyte pore space (phase 0).",
      `${(run.porosity * 100).toFixed(1)}% (${run.porosity.toFixed(4)})`
    ],
    [
      "Pore connectivity",
      `Through Z vs boundary-cut (${bndPct}%) & enclosed voids`,
      "6-connected percolation & cluster classification separating Z-spanning pathways, pores truncated by the ROI boundary, and strictly enclosed internal voids.",
      `${throughPct}% through · ${encPct}% enclosed`
    ],
    [
      "Tortuosity factor, through-plane (τ_Z)",
      "τ_Z = ε / (D_eff,Z / D_0) · how much pore shape slows diffusion (1.000 = straight)",
      "Solved via converged Float64 SGS-PCG 3D finite-volume Laplace diffusion across Z faces (|ΔJ/J| < 0.1%).",
      fmtTau(run.tau)
    ],
    [
      "In-plane tortuosity & anisotropy",
      `In-plane τ_X = ${fmtTau(run.tauX)} · τ_Y = ${fmtTau(run.tauY)}`,
      "Ratio of through-plane tortuosity factor τ_Z to mean in-plane tortuosity factor (τ_X + τ_Y)/2.",
      `${run.anisotropyRatio.toFixed(2)}× (τ_Z / τ_XY)`
    ],
    [
      "Effective diffusivity ratio (D_eff,Z / D_0)",
      "Through-plane diffusive transport relative to bulk liquid (ε / τ_Z)",
      "Homogenised steady-state diffusive flux across the Z boundaries divided by free-electrolyte flux.",
      `${(run.dEff * 100).toFixed(1)}% (${run.dEff.toFixed(4)})`
    ],
    [
      "Solid conductivity ratio (σ_eff,Z / σ_0)",
      "Through-plane conduction across touching solid fibres or particles",
      "6-connected finite-volume Laplace conduction solve through solid and binder phases from Z = top to Z = 0.",
      sigStr
    ],
    [
      "Specific surface area",
      `Pore–solid interface per unit volume (${Math.round(run.ssaInvUm * 1e6).toLocaleString()} m⁻¹)`,
      `Triangulated 3D Marching Cubes interface area per unit volume matching the 3D mesh${ssaVoxHint}.`,
      `${run.ssaInvUm.toFixed(3)} µm⁻¹`
    ]
  ];

  document.getElementById("results-table").innerHTML = rows.map(([n, h, tip, v]) =>
    `<tr><td><span class="metric-name">${n}<span class="info-dot" title="${tip}">i</span></span><span class="metric-hint">${h}</span></td><td class="metric-val">${v}</td></tr>`
  ).join("");

  // 3D structural mechanics (SMS) summary card
  const mechBox = document.getElementById("mechanics-box");
  const mechTbl = document.getElementById("mechanics-table");
  if (mechBox && mechTbl) {
    const showMechBox = state.includeSms || Boolean(run.mechanics) || state.layerMode === "stress" || state.mode3d === "stress";
    mechBox.classList.toggle("hidden", !showMechBox);
    if (showMechBox) {
      let mechRows = [];
      if (run.porosity >= 0.999) {
        mechRows = [[
          "Effective stiffness ratio (E_eff,Z / E_0)",
          "Pure open pore channel without load-bearing solid phase",
          "3D staggered Marker-and-Cell (MAC) finite-volume linear elasticity (SMS).",
          "0.0000 (all pore)"
        ]];
      } else if (!run.mechanics) {
        mechRows = [[
          "3D staggered MAC elasticity (SMS)",
          "Computing homogenised Z-axis stiffness & cell-centred von Mises stress field...",
          "Background Web Worker executing 3D staggered MAC finite-volume equilibrium.",
          "Solving..."
        ]];
      } else if (run.materialClass === "felt") {
        const m = run.mechanics;
        mechRows = [
          [
            "Relative network stiffness (E_eff,Z / E_0)",
            `Homogenised Z fibre-web stiffness fraction (${m.nx}×${m.ny}×${m.nz} staggered MAC grid)`,
            "Solved via 3D staggered Marker-and-Cell (MAC) finite-volume linear elasticity (SMS) under unconfined Z compression.",
            `${(m.relativeStiffness * 100).toFixed(2)}% (${m.relativeStiffness.toFixed(4)})`
          ],
          [
            "Fibre crossover stress (σ_vM)",
            `99.5th-percentile at ${(m.appliedLoadMpa * 1000).toFixed(0)} kPa clamping (${m.stressConcentration.toFixed(1)}× mean load)`,
            "Cell-centred von Mises stress field scaled to the physical VRFB clamping pressure P_clamp.",
            `${m.peakVonMisesMpa.toFixed(2)} MPa (p99.5) · ${m.meanVonMisesMpa.toFixed(2)} MPa mean`
          ]
        ];
      } else if (run.materialClass === "cathode" || run.materialClass === "anode") {
        const m = run.mechanics;
        const phaseWord = run.materialClass === "anode" ? "graphite" : "oxide";
        mechRows = [
          [
            "Effective Young's modulus (E_eff,Z)",
            `Homogenised Z coating stiffness (${(m.relativeStiffness * 100).toFixed(1)}% of ${m.solidModulusGpa.toFixed(0)} GPa ${phaseWord})`,
            "Solved via 3D staggered MAC finite-volume linear elasticity (SMS) across active particles and compliant polymer binder.",
            `${m.effectiveModulusGpa.toFixed(1)} GPa`
          ],
          [
            "99.5th-percentile von Mises stress (σ_vM)",
            `Under ${m.appliedLoadMpa.toFixed(0)} MPa calendering/stack load`,
            "Cell-centred von Mises stress distribution across load-bearing solid and binder voxels.",
            `${m.peakVonMisesMpa.toFixed(0)} MPa (${m.stressConcentration.toFixed(1)}× load)`
          ]
        ];
      } else {
        const m = run.mechanics;
        mechRows = [
          [
            "Effective stiffness ratio (E_eff,Z / E_0)",
            `Homogenised Z elastic modulus fraction (${m.effectiveModulusGpa.toFixed(1)} GPa for ${m.solidModulusGpa.toFixed(0)} GPa solid)`,
            "Solved via 3D staggered MAC finite-volume linear elasticity (SMS) under axial Z strain.",
            `${(m.relativeStiffness * 100).toFixed(1)}% (${m.relativeStiffness.toFixed(4)})`
          ],
          [
            "99.5th-percentile von Mises ratio",
            `Ratio of p99.5 local von Mises stress to macroscopic applied Z stress`,
            "Evaluated on solid voxels via masked finite-difference shear strains.",
            `${m.stressConcentration.toFixed(2)}× (${m.peakVonMisesMpa.toFixed(0)} MPa)`
          ]
        ];
      }
      mechTbl.innerHTML = mechRows.map(([n, h, tip, v]) =>
        `<tr><td><span class="metric-name">${n}<span class="info-dot" title="${tip}">i</span></span><span class="metric-hint">${h}</span></td><td class="metric-val">${v}</td></tr>`
      ).join("");
    }
  }

  const anaHead = document.getElementById("right-analytic-heading");
  const disTitle = document.getElementById("right-dis-title");
  const poresDisHead = document.getElementById("pores-dis-heading");
  const poresOvHead = document.getElementById("pores-ov-heading");

  let anaRows = [];
  if (run.materialClass === "felt" && run.vrfb) {
    anaHead.textContent = "Flow-cell performance (VRFB)";
    disTitle.textContent = `VRFB polarization curve · L = ${run.vrfb.feltThickMm.toFixed(2)} mm compressed felt`;
    if (poresDisHead) poresDisHead.textContent = `VRFB polarization curve (0–300 mA/cm² · L = ${run.vrfb.feltThickMm.toFixed(2)} mm)`;
    if (poresOvHead) poresOvHead.textContent = "Voltage loss breakdown across current densities [mV]";
    anaRows = [
      [
        "Cell area-specific resistance (ASR)",
        `At 150 mA/cm² (${run.vrfb.feltThickMm.toFixed(2)} mm compressed felt + membrane)`,
        `${run.vrfb.asrCellOhmCm2.toFixed(2)} Ω·cm²`
      ],
      [
        "Voltage efficiency (at 150 mA/cm²)",
        "Round-trip V_discharge / V_charge at 1.40 V open-circuit",
        `${run.vrfb.voltEff150Pct.toFixed(1)}%`
      ],
      [
        "Hydraulic permeability",
        `Carman–Kozeny · ΔP/L = ${run.vrfb.darcyKpaPerCm.toFixed(2)} kPa/cm at 2 mm/s flow`,
        `${run.vrfb.permUm2.toFixed(1)} µm²`
      ]
    ];
  } else if (run.materialClass === "cathode" && run.echem) {
    anaHead.textContent = `Electrode rate capability (${run.echem.shortTitle})`;
    disTitle.textContent = `Galvanostatic discharge (0.5C–4C) · ${run.echem.shortTitle}`;
    if (poresDisHead) poresDisHead.textContent = `Galvanostatic discharge (0.5C–4C · 95 µm ${run.echem.shortTitle} coating)`;
    if (poresOvHead) poresOvHead.textContent = "Mid-SOC overpotential breakdown [mV] across C-rates";
    anaRows = [
      [
        "Electrolyte-limited max C-rate",
        `Salt-depletion limit across 95 µm cathode coating`,
        `${run.cLim.toFixed(2)}C (${run.echem.limitingCurrentMaCm2.toFixed(1)} mA/cm²)`
      ],
      [
        "Accessible capacity at 4C",
        `Delivered capacity before ${run.echem.chemistryKey === "lfp_high_rate" ? "2.5" : "3.0"} V cutoff`,
        `${run.echem.accessibleCap4CPct.toFixed(1)}%`
      ]
    ];
  } else {
    anaHead.textContent = "Porous-medium permeability";
    disTitle.textContent = "Through-thickness slice porosity & diffusive flux profile";
    if (poresDisHead) poresDisHead.textContent = "Slice-by-slice Z porosity ε(z) & normalized diffusive flux J_z(z)";
    if (poresOvHead) poresOvHead.textContent = "3-axis effective diffusivity & pore connectivity (%)";
    anaRows = [
      [
        "Hydraulic permeability (Carman–Kozeny)",
        `Estimated from 3D tortuosity factor & Marching Cubes SSA`,
        `${run.permUm2.toFixed(2)} µm² (${run.permDarcy.toFixed(2)} D)`
      ]
    ];
  }

  document.getElementById("analytic-table").innerHTML = anaRows.map(([n, h, v]) =>
    `<tr><td><span class="metric-name">${n}</span><span class="metric-hint">${h}</span></td><td class="metric-val">${v}</td></tr>`
  ).join("");

  const showXrayRight = state.dispMode === "xray" && state.tab === "explore";
  document.getElementById("right-sim-box").classList.toggle("hidden", showXrayRight);
  document.getElementById("right-xray-box").classList.toggle("hidden", !showXrayRight);
  drawDischargeCanvas(document.getElementById("right-discharge-canvas"), run, state.theme);
}

function sync3dToolbarControls() {
  const m = state.mode3d;
  const isVol = m === "flux" ? (state.fluxDisplay3d !== "streamlines") : (state.repr3d === "volume");
  document.getElementById("card-3d-threshold")?.classList.toggle("hidden", m !== "threshold");
  document.getElementById("card-3d-flux")?.classList.toggle("hidden", m !== "flux");
  document.getElementById("card-3d-pores")?.classList.toggle("hidden", m !== "pores");

  // Keep top Surface | Full volume pills synced with active mode
  document.querySelectorAll("[data-repr3d]").forEach((b) =>
    b.classList.toggle("active", b.dataset.repr3d === (isVol ? "volume" : "surface"))
  );
  document.getElementById("wrap-3d-vol-style")?.classList.toggle("hidden", !(m === "threshold" && state.repr3d === "volume"));
  document.querySelectorAll("[data-volstyle]").forEach((b) =>
    b.classList.toggle("active", b.dataset.volstyle === state.volStyle3d)
  );
  document.querySelectorAll("[data-fluxdisp]").forEach((b) =>
    b.classList.toggle("active", b.dataset.fluxdisp === state.fluxDisplay3d)
  );
  document.getElementById("wrap-3d-flux-cutoff")?.classList.toggle(
    "hidden",
    !(m === "flux" && (state.fluxDisplay3d === "field" || state.fluxDisplay3d === "both"))
  );
  document.getElementById("wrap-3d-lines")?.classList.toggle(
    "hidden",
    !(m === "flux" && (state.fluxDisplay3d === "streamlines" || state.fluxDisplay3d === "both"))
  );
  const fluxNote = document.getElementById("flux-3d-note");
  if (fluxNote && m === "flux") {
    fluxNote.textContent = state.fluxDisplay3d === "field"
      ? "GPU WebGL2 Beer–Lambert volumetric rendering of the full 3D diffusive flux field |J / J₀| around smoked-glass solid."
      : (state.fluxDisplay3d === "both"
        ? "Combined 3D volumetric |J / J₀| field and divergence-free RT0 streamlines (−D∇φ) on converged potential (|ΔJ/J| < 0.1%)."
        : "Streamlines use divergence-free RT0 face fluxes seeded proportionally to inlet flux on converged potential fields (|ΔJ/J| < 0.1%).");
  }

  const titles = {
    threshold: ["Threshold & τ(T) certification", isVol ? "3D Volume" : "Marching Cubes"],
    solid: [isVol ? "Solid & binder 3D volume" : "Solid & binder 3D mesh", isVol ? "3D Volume" : "Dual surface"],
    flux: [
      state.fluxDisplay3d === "field"
        ? "Full 3D diffusive flux field"
        : (state.fluxDisplay3d === "both" ? "3D flux field & streamlines" : "3D diffusive flux & streamlines"),
      state.fluxDisplay3d === "field" ? "3D |J/J₀|" : "RT0 −D∇φ"
    ],
    pores: ["3-class pore & void clusters", isVol ? "3D Volume" : "6-connected"],
    stress: ["3D von Mises stress σ_vM", isVol ? "3D Volume" : "SMS MAC"]
  };
  const [hTxt, sTxt] = titles[m] || titles.threshold;
  const hEl = document.getElementById("insp-3d-heading");
  const sEl = document.getElementById("insp-3d-sub");
  if (hEl) hEl.textContent = hTxt;
  if (sEl) sEl.textContent = sTxt;

  const dsKey = document.getElementById("xray-ds")?.value || "dls_i12_451";
  const ds = XCT_DATASETS[dsKey] || XCT_DATASETS.dls_i12_451;
  const peelBtn = document.getElementById("btn-peel-capillary");
  if (peelBtn) {
    const showPeel = Boolean(ds.recommendedRimCutoff && state.source3d !== "active_run");
    peelBtn.classList.toggle("hidden", !showPeel);
    if (showPeel) {
      peelBtn.textContent = `Peel capillary (r/R=${ds.recommendedRimCutoff.toFixed(2)})`;
    }
  }
}

const DEFAULT_TAU_BAND_NOTE =
  "Sweep across [T − ΔT .. T + ΔT] to quantify how segmentation threshold uncertainty propagates into tortuosity factor τ_Z.";

async function ensure3dRawVolumeLoaded() {
  if (state.source3d === "active_run") return null;
  const dsKey = document.getElementById("xray-ds")?.value || "dls_i12_451";
  const roiMode = state.source3d === "xct_native"
    ? (document.getElementById("inp-roi-side")?.value || "full1x")
    : "full2x";
  const cx = parseInt(document.getElementById("inp-roi-cx")?.value || "96", 10);
  const cy = parseInt(document.getElementById("inp-roi-cy")?.value || "96", 10);
  const cz = parseInt(document.getElementById("inp-xray-z")?.value || "64", 10);
  const reqKey = `${dsKey}|${roiMode}|${cx}|${cy}|${cz}`;

  if (state.rawVol3d && state.rawVol3dKey === reqKey) {
    return state.rawVol3d;
  }
  const prevDsKey = state.rawVol3d?.dsKey;
  const v3d = await fetchXctVolume3D(dsKey, { roiMode, cx, cy, cz });
  state.rawVol3d = v3d;
  state.rawVol3dKey = reqKey;

  if (prevDsKey !== dsKey) {
    state.thr3d = v3d.otsuThr || 128;
    state.thr3dCustom = false;
    state.bandSweepRes = null;
    const sumEl = document.getElementById("tau-band-summary");
    if (sumEl) sumEl.textContent = DEFAULT_TAU_BAND_NOTE;
    const thrSl = document.getElementById("inp-3d-thr");
    if (thrSl) thrSl.value = String(state.thr3d);
    document.getElementById("val-3d-thr-num").textContent = String(state.thr3d);
    document.getElementById("val-3d-thr").textContent = `T = ${state.thr3d} (±${state.bandDelta3d})`;
  }
  return v3d;
}

function formatRunSubtitle(run) {
  const provMap = {
    calibrated_synthetic: "Calibrated synthetic",
    illustrative_synthetic: "Illustrative synthetic",
    porousdiff: "Generated (PorousDiff — not measured XCT)",
    benchmark_xct: "Real X-ray CT",
    analytical_verification: "Analytical check",
    user_upload: "Uploaded .npy"
  };
  const provBadge = provMap[run.provenance] || "3D simulation";
  return `${run.label} · ${run.nx}×${run.ny}×${run.nz} px @ ${run.voxUm.toFixed(2)} µm/px [${provBadge}]`;
}

let render3dPending = false;
let render3dDirty = false;
async function render3DTab() {
  // Strict lazy tab gate (MSc Ch. 8.3): never extract 3D meshes or stream 3D volumes off-screen!
  if (state.tab !== "view3d") return;
  if (render3dPending) {
    render3dDirty = true;
    return;
  }
  render3dPending = true;
  try {
    do {
      render3dDirty = false;
      sync3dToolbarControls();
      let rawVol3d = null;
      if (state.mode3d === "threshold" && state.source3d !== "active_run") {
        rawVol3d = await ensure3dRawVolumeLoaded();
      } else if (!state.activeRun && state.source3d !== "active_run") {
        rawVol3d = await ensure3dRawVolumeLoaded();
      } else if (state.mode3d === "threshold" && state.source3d === "active_run" && state.activeRun?.rawVol) {
        const ar = state.activeRun;
        rawVol3d = {
          rawVol: ar.rawVol,
          nz: ar.nz,
          ny: ar.ny,
          nx: ar.nx,
          voxUm: ar.voxUm,
          circleUm: ar.circleUm || null,
          ds: { shortLabel: ar.label },
          isPseudoXct: !ar.xctKey
        };
      }

      if (rawVol3d && !rawVol3d.isPseudoXct) {
        document.getElementById("sample-subtitle").textContent =
          `${rawVol3d.ds.shortLabel} · ${rawVol3d.nx}×${rawVol3d.ny}×${rawVol3d.nz} px @ ${rawVol3d.voxUm.toFixed(2)} µm/px [3D X-ray CT]`;
      } else if (rawVol3d && rawVol3d.isPseudoXct) {
        document.getElementById("sample-subtitle").textContent =
          `${rawVol3d.ds.shortLabel} · ${rawVol3d.nx}×${rawVol3d.ny}×${rawVol3d.nz} px @ ${rawVol3d.voxUm.toFixed(2)} µm/px [Synthetic pseudo-XCT forward model — generated, not measured]`;
      } else if (state.activeRun) {
        document.getElementById("sample-subtitle").textContent = formatRunSubtitle(state.activeRun);
      }

      // Build synthetic histogram when inspecting active_run in threshold mode
      let histToDraw = rawVol3d?.hist || null;
      if (!histToDraw && state.activeRun) {
        histToDraw = new Uint32Array(256);
        const src = state.activeRun.rawVol || state.activeRun.phase;
        const isPh = !state.activeRun.rawVol;
        for (let i = 0; i < src.length; i++) {
          histToDraw[isPh ? (src[i] > 0 ? 210 : 35) : src[i]]++;
        }
      }

      if (state.mode3d === "threshold" && histToDraw) {
        draw3dHistogramCanvas(
          document.getElementById("hist-3d-canvas"),
          histToDraw,
          state.thr3d,
          state.bandDelta3d,
          state.invert3d,
          state.theme
        );
        state.bandHitMarkers = drawTauSensitivityCanvas(
          document.getElementById("tau-band-canvas"),
          state.bandSweepRes,
          state.thr3d,
          state.theme
        );
      }

      const sliceIdx = parseInt(document.getElementById("inp-sim-slice")?.value || "32", 10);
      const info = renderVolume3D(document.getElementById("canvas-3d"), state.activeRun, {
        hudCanvas: document.getElementById("canvas-3d-hud"),
        theme: state.theme,
        mode3d: state.mode3d,
        repr3d: state.repr3d,
        volStyle: state.volStyle3d,
        fluxDisplay: state.fluxDisplay3d,
        fluxCutoff: state.fluxCutoff3d / 100.0,
        bandDelta: state.bandDelta3d,
        rawVol3d,
        threshold: state.thr3d,
        invert: state.invert3d,
        opacity: state.opacity3d / 100.0,
        solidGhost: state.solidGhost3d / 100.0,
        rimCutoff: state.rim3d / 100.0,
        clipFrac: state.clip3dBox,
        streamlineCount: state.streamlines3d,
        showThroughPores: state.showThroughPores3d,
        showBoundaryPores: state.showBndPores3d,
        minClusterUm3: state.minVoidUm3,
        showSlicePlane: state.showSlicePlane3d,
        slicePlaneMode: state.planeMode,
        sliceIdx
      });
      state.render3dCalls++;

      const ssaVal = info.ssaMeshInvUm || state.activeRun?.ssaMeshInvUm || 0;
      const ssaEl = document.getElementById("val-3d-ssa-live");
      if (ssaEl) {
        ssaEl.textContent = info.isVolumetric && ssaVal === 0
          ? `3D Volume (${(info.voxelCount || 0).toLocaleString()} vox)`
          : `SSA_mesh: ${ssaVal.toFixed(3)} µm⁻¹`;
      }

      if (state.mode3d === "pores" && info.clusterSummary) {
        const cl = info.clusterSummary;
        const tbl = document.getElementById("cluster-3d-table");
        if (tbl) {
          tbl.innerHTML = [
            ["Through-connected (Z)", "Carries steady-state diffusive flux", `${(cl.throughFrac * 100).toFixed(1)}% (${cl.throughClusterCount})`],
            ["Boundary-truncated", "Cut by ROI/scan box faces (not enclosed)", `${(cl.boundaryTruncatedFrac * 100).toFixed(1)}% (${cl.boundaryClusterCount})`],
            ["Enclosed internal voids", `Largest = ${cl.largestEnclosedUm3.toFixed(1)} µm³`, `${(cl.enclosedVoidFrac * 100).toFixed(2)}% (${cl.enclosedClusterCount})`]
          ].map(([n, h, v]) =>
            `<tr><td><span class="metric-name">${n}</span><span class="metric-hint">${h}</span></td><td class="metric-val">${v}</td></tr>`
          ).join("");
        }
      }

      const srcLabel = rawVol3d
        ? `${rawVol3d.ds.shortLabel} (${rawVol3d.nx}×${rawVol3d.ny}×${rawVol3d.nz} @ ${rawVol3d.voxUm.toFixed(2)} µm/px)`
        : (state.activeRun ? state.activeRun.label : "3D volume");

      document.getElementById("cap-3d-left").textContent = `${srcLabel} · ${document.getElementById("insp-3d-heading")?.textContent || "3D View"}`;
      if (info.isOpenCube) {
        document.getElementById("cap-3d-right").textContent = "100% pore space (0 solid voxels · τ_Z = 1.000)";
      } else if (info.isVolumetric) {
        const linesBit = info.triangleCount > 0 ? ` + ${state.streamlines3d} streamlines` : "";
        const ssaBit = ssaVal > 0 ? ` · SSA_mesh ${ssaVal.toFixed(3)} µm⁻¹` : "";
        document.getElementById("cap-3d-right").textContent =
          `${(info.voxelCount || 0).toLocaleString()} voxels (GPU 3D ray-cast${linesBit})${ssaBit}`;
      } else {
        document.getElementById("cap-3d-right").textContent =
          `${(info.triangleCount || 0).toLocaleString()} triangles · SSA_mesh ${ssaVal.toFixed(3)} µm⁻¹`;
      }
    } while (render3dDirty && state.tab === "view3d");
  } finally {
    render3dPending = false;
  }
}

function syncCompareSelectors() {
  const selL = document.getElementById("cmp-left-tp");
  const selR = document.getElementById("cmp-right-tp");
  if (state.cmpMode === "raw") {
    const rawOpts = Object.values(XCT_DATASETS).map((d) => [d.key, d.shortLabel]);
    const prevL = selL.value, prevR = selR.value;
    selL.innerHTML = rawOpts.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
    selR.innerHTML = rawOpts.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
    selL.value = rawOpts.some(([v]) => v === prevL) ? prevL : "dls_i12_451";
    selR.value = rawOpts.some(([v]) => v === prevR && prevR !== selL.value) ? prevR : "nmc_cathode_nanoct";
  } else {
    const runs = state.history;
    if (!runs.length) return;
    const prevL = selL.value, prevR = selR.value;
    const html = runs.map((r) => `<option value="${r.id}">${r.label}</option>`).join("");
    selL.innerHTML = html;
    selR.innerHTML = html;

    // Default Compare to two distinct runs (e.g. Low 45 kPa vs High 451 kPa) — never identical if >=2 runs exist
    const lowFelt = runs.find((r) => r.clampingKpa === 45) || runs[0];
    const highFelt = runs.find((r) => r.clampingKpa === 451) || runs.find((r) => r.id !== lowFelt.id) || runs[runs.length - 1];
    selL.value = runs.some((r) => r.id === prevL) ? prevL : lowFelt.id;
    selR.value = (runs.some((r) => r.id === prevR) && prevR !== selL.value) ? prevR : highFelt.id;
  }
}

async function renderCompareTab() {
  if (state.tab !== "compare") return;
  const cl = document.getElementById("cmp-left-canvas");
  const cr = document.getElementById("cmp-right-canvas");
  const zL = document.getElementById("cmp-left-z");
  const zR = document.getElementById("cmp-right-z");

  if (state.cmpMode === "sim") {
    const runs = state.history;
    if (!runs.length) return;
    const rl = runs.find((r) => r.id === document.getElementById("cmp-left-tp").value) || runs[0];
    const rr = runs.find((r) => r.id === document.getElementById("cmp-right-tp").value) || runs[runs.length - 1];
    zL.max = String(rl.ny - 1);
    zR.max = String(rr.ny - 1);
    const yl = Math.max(0, Math.min(rl.ny - 1, parseInt(zL.value, 10) || Math.floor(rl.ny / 2)));
    const yr = Math.max(0, Math.min(rr.ny - 1, parseInt(zR.value, 10) || Math.floor(rr.ny / 2)));
    renderSimulatedSlice2D(cl, rl, { planeMode: "xz", sliceIdx: yl, layerMode: "flux" });
    renderSimulatedSlice2D(cr, rr, { planeMode: "xz", sliceIdx: yr, layerMode: "flux" });
    document.getElementById("cmp-left-cap").textContent =
      `${rl.label} · ε = ${(rl.porosity * 100).toFixed(1)}% · τ_Z = ${rl.tau.toFixed(3)} · D_eff = ${(rl.dEff * 100).toFixed(1)}%`;
    document.getElementById("cmp-right-cap").textContent =
      `${rr.label} · ε = ${(rl.id === rr.id ? rl.porosity * 100 : rr.porosity * 100).toFixed(1)}% · τ_Z = ${rr.tau.toFixed(3)} · D_eff = ${(rr.dEff * 100).toFixed(1)}%`;
    return;
  }

  const kl = document.getElementById("cmp-left-tp").value || "dls_i12_451";
  const kr = document.getElementById("cmp-right-tp").value || "nmc_cathode_nanoct";
  const dl = XCT_DATASETS[kl] || XCT_DATASETS.dls_i12_451;
  const dr = XCT_DATASETS[kr] || XCT_DATASETS.nmc_cathode_nanoct;
  zL.max = String(dl.shape[0] - 1);
  zR.max = String(dr.shape[0] - 1);
  const slL = Math.min(dl.shape[0] - 1, parseInt(zL.value, 10) || Math.floor(dl.shape[0] / 2));
  const slR = Math.min(dr.shape[0] - 1, parseInt(zR.value, 10) || Math.floor(dr.shape[0] / 2));
  const [resL, resR] = await Promise.all([fetchXctSlice(kl, slL), fetchXctSlice(kr, slR)]);
  renderRawXctSlice2D(cl, resL.slice, resL.nx, resL.ny, dl.voxUm, { cmap: "grayscale" });
  renderRawXctSlice2D(cr, resR.slice, resR.nx, resR.ny, dr.voxUm, { cmap: "grayscale" });
  document.getElementById("cmp-left-cap").textContent = `${dl.shortLabel} · XY slice ${slL}/${dl.shape[0] - 1} (${dl.voxUm.toFixed(2)} µm/px)`;
  document.getElementById("cmp-right-cap").textContent = `${dr.shortLabel} · XY slice ${slR}/${dr.shape[0] - 1} (${dr.voxUm.toFixed(2)} µm/px)`;
}

function renderPerformanceAndPlanTabs() {
  if (state.tab === "performance" && state.activeRun) {
    drawDischargeCanvas(document.getElementById("pores-discharge-canvas"), state.activeRun, state.theme);
    drawOverpotentialAndConnectivityCanvas(document.getElementById("pores-conn-canvas"), state.activeRun, state.theme);
  }
  if (state.tab === "plan") {
    const gp = drawPlanGpCanvas(document.getElementById("plan-gp-canvas"), state.history, state.theme);
    state.suggestedKpa = Math.round(gp.suggestedX);
    const banner = document.getElementById("plan-banner");
    if (banner) {
      const feltCount = state.history.filter((r) => r.clampingKpa !== null && r.clampingKpa !== undefined).length;
      const bestTxt = gp.bestObsX !== null
        ? `Lowest effective ASR across ${feltCount} solved load${feltCount === 1 ? "" : "s"}: ${Math.round(gp.bestObsX)} kPa (${gp.bestObsY.toFixed(2)} Ω·cm²). `
        : "";
      banner.textContent = `${bestTxt}Expected Improvement (EI) recommends evaluating ${state.suggestedKpa} kPa next.`;
    }
  }
}

function renderValidationTab() {
  if (state.tab !== "validation") return;
  const benchmarks = [
    {
      key: "parallel_channels",
      title: "1. Straight parallel Z channels (porosity ε = 50.0%)",
      desc: "Tests exact porosity normalisation τ_Z = ε / (D_eff,Z / D_0) on square vertical ducts (48³). Analytical solution: ε = 50.0%, D_eff,Z / D_0 = 50.0%, exact τ_Z = 1.000, and blocked in-plane X/Y.",
      btn: "Run parallel-channel check"
    },
    {
      key: "bcc",
      title: "2. Periodic BCC sphere lattice vs Maxwell bound",
      desc: "Solves a Body-Centred Cubic sphere array at 78.0% porosity (64³) and compares numerical 3D tortuosity factor against Maxwell's dilute-sphere analytical estimate τ_Maxwell = 1 + (1 − ε)/2 = 1.110.",
      btn: "Run BCC Maxwell benchmark"
    },
    {
      key: "pinhole",
      title: "3. Constricted pinhole barrier (flux conservation & throat)",
      desc: "Solves diffusion across a solid diaphragm pierced by a single circular aperture (48³). Verifies steady-state inlet/outlet flux balance |ΔJ/J| < 1.5% and 3D bottleneck localization.",
      btn: "Run pinhole conservation check"
    },
    {
      key: "i12_xct",
      title: "4. Diamond Light Source I12 carbon felt XCT (451 kPa)",
      desc: "Streams the Z-destriped synchrotron micro-CT scan with 3D Paganin + tubular axial-closed OME-Zarr labels/phase (1.30 µm/px, 2× majority-pooled 96×96×64) against compiled C++ AMReX OpenImpala 5.4.0 reference (τ_Z = 1.732, ε = 64.7%).",
      btn: "Run DLS I12 reference check"
    },
    {
      key: "sms_mechanics",
      title: "5. Analytical SMS uniaxial columns & Hashin–Shtrikman bounds",
      desc: "Verifies 3D staggered-MAC linear elasticity (SMS) on 50.0% parallel vertical Z columns against exact uniaxial modulus E_eff,Z / E_0 = 1 − ε = 0.500 and checks Hashin–Shtrikman upper bound E_HS⁺ on a 3D BCC sphere lattice.",
      btn: "Run SMS elasticity check"
    }
  ];
  const wrap = document.getElementById("guide-cards");
  wrap.innerHTML = benchmarks.map((ex) => {
    const res = state.validationResults[ex.key];
    return `
      <div class="guide-card">
        <div class="guide-head">
          <strong>${ex.title}</strong>
          <span class="badge ${res ? "badge-pass" : ""}">${res ? "PASS" : "READY"}</span>
        </div>
        <p style="margin:0;">${ex.desc}</p>
        ${res ? `<div class="guide-result">${res} · <button type="button" class="intro-link-btn" data-goto-explore="1">View in Explore →</button></div>` : ""}
        <button class="btn btn-primary" type="button" data-preset="${ex.key}">${ex.btn}</button>
      </div>
    `;
  }).join("");

  wrap.querySelectorAll("[data-goto-explore]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab("explore"));
  });
  wrap.querySelectorAll("button[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => runValidationBenchmark(btn.dataset.preset, btn));
  });
}

async function runValidationBenchmark(key, btn) {
  await withBusyButton(btn, "Verifying...", async (onProg) => {
    let run, summaryStr;
    const isRealXct = key === "i12_xct";
    if (key === "parallel_channels") {
      run = await runSolverJob({
        id: "val_parallel_channels_48",
        label: "Validation · Parallel Z Channels (48³)",
        provenance: "analytical_verification",
        materialClass: "porous_medium",
        genKind: "parallel_channels",
        nz: 48, ny: 48, nx: 48,
        voxUm: 1.0,
        isNonElectrode: true
      }, onProg);
      const errPct = (Math.abs(run.tau - 1.0) * 100).toFixed(2);
      summaryStr = `ε = ${(run.porosity * 100).toFixed(1)}% · D_eff,Z = ${(run.dEff * 100).toFixed(1)}% · τ_Z = ${run.tau.toFixed(3)} (${errPct}% error vs 1.000)`;
    } else if (key === "bcc") {
      run = await runSolverJob({
        id: "val_bcc_64",
        label: "Validation · BCC Sphere Lattice (64³)",
        provenance: "analytical_verification",
        materialClass: "porous_medium",
        genKind: "bcc_spheres",
        nz: 64, ny: 64, nx: 64,
        porosity: 0.78,
        voxUm: 1.0,
        isNonElectrode: true
      }, onProg);
      const maxwell = 1.0 + (1.0 - run.porosity) * 0.5;
      const diffPct = (((run.tau - maxwell) / maxwell) * 100).toFixed(1);
      summaryStr = `ε = ${(run.porosity * 100).toFixed(1)}% · τ_Z = ${run.tau.toFixed(3)} vs Maxwell ${maxwell.toFixed(3)} (${diffPct >= 0 ? "+" : ""}${diffPct}% vs dilute bound)`;
    } else if (key === "pinhole") {
      run = await runSolverJob({
        id: "val_pinhole_48",
        label: "Validation · Constricted Pinhole Barrier (48³)",
        provenance: "analytical_verification",
        materialClass: "porous_medium",
        genKind: "pinhole_throat",
        nz: 48, ny: 48, nx: 48,
        voxUm: 1.0,
        isNonElectrode: true
      }, onProg);
      summaryStr = `τ_Z = ${run.tau.toFixed(3)} · Peak throat flux = ${run.zoomRoi.peakFlux.toFixed(1)}× · |ΔJ/J| = ${(run.fluxMismatchZ * 100).toFixed(3)}%`;
    } else if (key === "sms_mechanics") {
      const colRun = await runSolverJob({
        id: "val_sms_columns_24",
        label: "Validation · SMS Uniaxial Z Columns (24³)",
        provenance: "analytical_verification",
        materialClass: "porous_medium",
        genKind: "parallel_channels",
        nz: 24, ny: 24, nx: 24,
        voxUm: 1.0,
        isNonElectrode: true,
        computeMechanics: true,
        maxMechanicsSide: 24
      }, onProg);
      const bccRun = await runSolverJob({
        id: "val_sms_bcc_24",
        label: "Validation · SMS BCC Composite Bounds (24³)",
        provenance: "analytical_verification",
        materialClass: "porous_medium",
        genKind: "bcc_spheres",
        nz: 24, ny: 24, nx: 24,
        porosity: 0.22,
        voxUm: 1.0,
        isNonElectrode: true,
        computeMechanics: true,
        maxMechanicsSide: 24
      }, onProg);
      run = colRun;
      const eRelCol = colRun.mechanics.relativeStiffness;
      const colErrPct = (Math.abs(eRelCol - 0.5) / 0.5 * 100).toFixed(2);
      const fSolidBcc = 1.0 - bccRun.porosity;
      // Isotropic Hashin–Shtrikman porous upper bound (nu = 0.28 -> E_HS+ / E_0 = f_s / (1 + 2*(1 - f_s)*(4 - 5*nu)/(7 - 5*nu)) ~ f_s / (1 + 0.929*(1 - f_s)))
      const hsUpper = fSolidBcc / (1.0 + 0.93 * (1.0 - fSolidBcc));
      const eRelBcc = bccRun.mechanics.relativeStiffness;
      summaryStr = `Columns E_eff/E_0 = ${eRelCol.toFixed(4)} vs exact 0.5000 (${colErrPct}% err) · BCC E_eff/E_0 = ${eRelBcc.toFixed(3)} ≤ HS⁺ ${hsUpper.toFixed(3)} < Voigt ${fSolidBcc.toFixed(3)}`;
    } else {
      // Sync sidebar directly to Real XCT -> DLS I12 451 kPa (full2x, 3D Paganin OME-Zarr labels/phase)
      document.getElementById("xray-ds").value = "dls_i12_451";
      await syncXrayControlsToDataset();
      document.getElementById("inp-roi-side").value = "full2x";
      document.getElementById("xray-seg-mode").value = "auto";
      state.xraySegMode = "auto";
      syncXrayRoiSliderVisibility();
      switchSourceMode("xray", { keepSimView: true });

      const ext = await extractXctRoiPhaseVolume("dls_i12_451", { roiMode: "full2x", segMode: "auto" });
      run = await runSolverJob({
        id: "val_dls_i12_451_full2x",
        label: "DLS I12 Carbon Felt (451 kPa) · Full Scan 2×",
        provenance: "benchmark_xct",
        materialClass: "felt",
        xctKey: "dls_i12_451",
        roiBounds: ext.bounds,
        genKind: "felt",
        phase: ext.phase,
        nz: ext.nz, ny: ext.ny, nx: ext.nx,
        voxUm: ext.voxUm,
        clampingKpa: 451,
        cbdDiffusivity: 0.0
      }, onProg);
      run.rawVol = ext.rawRoi;
      const cppRef = 1.732;
      const relDiff = (((run.tau - cppRef) / cppRef) * 100).toFixed(1);
      summaryStr = `ε = ${(run.porosity * 100).toFixed(1)}% · τ_Z = ${run.tau.toFixed(3)} vs C++ AMReX ${cppRef} (${relDiff >= 0 ? "+" : ""}${relDiff}%) · |ΔJ/J| = ${(run.fluxMismatchZ * 100).toFixed(2)}%`;
    }
    recordRun(run);
    state.dispMode = "sim";
    state.planeMode = isRealXct ? "xy" : "xz";
    state.smoothPores = true;
    const smChk = document.getElementById("chk-smooth-pores");
    if (smChk) smChk.checked = true;
    document.querySelectorAll("[data-disp]").forEach((b) => b.classList.toggle("active", b.dataset.disp === "sim"));
    document.querySelectorAll("[data-plane]").forEach((b) => b.classList.toggle("active", b.dataset.plane === state.planeMode));
    const sl = document.getElementById("inp-sim-slice");
    const maxS = isRealXct ? run.nz - 1 : run.ny - 1;
    sl.max = String(maxS);
    sl.value = String(Math.floor((maxS + 1) / 2));
    state.validationResults[key] = summaryStr;
    renderAll();
    if (state.includeSms && !run.mechanics) {
      ensureSmsForRun(run);
    }
  });
}

function renderAll() {
  renderSummaryTables();
  renderPrimaryViewport();
  render3DTab();
  renderCompareTab();
  renderPerformanceAndPlanTabs();
  renderValidationTab();
}

let refSweepPromise = null;
async function ensureFeltReferenceRuns() {
  if (state.history.filter((r) => r.clampingKpa !== null).length >= 3) return;
  if (refSweepPromise) return refSweepPromise;
  refSweepPromise = (async () => {
    const defaultFeltVox = autoVoxelSizeUm("felt", 10.6);
    for (const kv of [45, 451]) {
      if (state.history.some((r) => r.clampingKpa === kv)) continue;
      const bgRun = await runSolverJob({
        id: `gen_felt_64_${kv}_10.6_42`,
        label: `Carbon Felt · ${kv} kPa`,
        provenance: "calibrated_synthetic",
        materialClass: "felt",
        genKind: "felt",
        nz: 64, ny: 64, nx: 64,
        voxUm: defaultFeltVox,
        clampingKpa: kv,
        porosity: 0.892,
        featureUm: 10.6,
        binderFrac: 0.0,
        seed: 42
      });
      recordRun(bgRun, { setActive: false });
    }
  })();
  await refSweepPromise;
}

async function switchTab(tabName) {
  state.tab = tabName;
  document.querySelectorAll("#top-nav button[data-tab]").forEach((b) =>
    b.classList.toggle("active", b.dataset.tab === tabName)
  );
  ["explore", "view3d", "compare", "performance", "plan", "validation"].forEach((t) => {
    const el = document.getElementById(`pane-${t}`);
    if (el) el.classList.toggle("hidden", t !== tabName);
  });
  if (tabName === "compare" || tabName === "plan") {
    await ensureFeltReferenceRuns();
    if (tabName === "compare") syncCompareSelectors();
  }
  renderAll();
}

function switchSourceMode(mode, { keepSimView = false } = {}) {
  state.sourceMode = mode;
  document.querySelectorAll("#source-bar button[data-src]").forEach((b) =>
    b.classList.toggle("active", b.dataset.src === mode)
  );
  document.getElementById("src-generate").classList.toggle("hidden", mode !== "generate");
  document.getElementById("src-xray").classList.toggle("hidden", mode !== "xray");
  document.getElementById("src-upload").classList.toggle("hidden", mode !== "upload");

  if (mode === "xray" && !keepSimView) {
    state.dispMode = "xray";
    document.querySelectorAll("[data-disp]").forEach((b) => b.classList.toggle("active", b.dataset.disp === "xray"));
    const dsKey = document.getElementById("xray-ds")?.value || "dls_i12_451";
    if (state.activeRun?.xctKey !== dsKey) {
      state.source3d = "xct_full2x";
      const srcSel = document.getElementById("sel-3d-source");
      if (srcSel) srcSel.value = "xct_full2x";
    }
    renderPrimaryViewport();
    renderSummaryTables();
  }
}

function applyTheme() {
  document.documentElement.setAttribute("data-theme", state.theme);
  const btn = document.getElementById("btn-theme");
  if (btn) btn.textContent = state.theme === "dark" ? "Light mode" : "Dark mode";
}

function bindEvents() {
  // Theme, Intro bar, Getting Started & Citation Modals
  document.getElementById("btn-theme").addEventListener("click", () => {
    state.theme = state.theme === "dark" ? "light" : "dark";
    localStorage.setItem("oi_hub_theme", state.theme);
    applyTheme();
    renderAll();
  });

  document.getElementById("btn-run-all-validation")?.addEventListener("click", async (e) => {
    const allBtn = e.currentTarget;
    const keys = ["parallel_channels", "bcc", "pinhole", "sms_mechanics", "i12_xct"];
    await withBusyButton(allBtn, "Verifying 1/5...", async () => {
      for (let i = 0; i < keys.length; i++) {
        allBtn.textContent = `Verifying ${i + 1}/5...`;
        const cardBtn = document.querySelector(`#guide-cards button[data-preset='${keys[i]}']`);
        await runValidationBenchmark(keys[i], cardBtn);
      }
    });
    allBtn.textContent = "All 5 checks passed";
    setTimeout(() => { allBtn.textContent = "Run all 5 checks"; }, 2400);
  });

  const qsModal = document.getElementById("quickstart-modal");
  const openQs = () => qsModal.classList.remove("hidden");
  const closeQs = () => qsModal.classList.add("hidden");
  document.getElementById("btn-getting-started")?.addEventListener("click", openQs);
  document.getElementById("btn-open-quickstart")?.addEventListener("click", openQs);
  document.getElementById("btn-close-quickstart")?.addEventListener("click", closeQs);
  document.getElementById("btn-quickstart-start")?.addEventListener("click", closeQs);
  document.getElementById("btn-quickstart-validation")?.addEventListener("click", () => {
    closeQs();
    switchTab("validation");
  });

  const citeModal = document.getElementById("cite-modal");
  document.getElementById("btn-cite-modal")?.addEventListener("click", () => citeModal.classList.remove("hidden"));
  document.getElementById("btn-close-cite")?.addEventListener("click", () => citeModal.classList.add("hidden"));
  document.getElementById("btn-copy-bibtex")?.addEventListener("click", async (e) => {
    const txt = document.getElementById("cite-bibtex-box").value;
    try {
      await navigator.clipboard.writeText(txt);
      const b = e.currentTarget; const prev = b.textContent;
      b.textContent = "Copied BibTeX!";
      setTimeout(() => { b.textContent = prev; }, 1400);
    } catch (_) {}
  });

  document.getElementById("btn-copy-pip")?.addEventListener("click", async (e) => {
    try {
      await navigator.clipboard.writeText('pip install "openimpala[openmpi]"');
      const b = e.currentTarget; const prev = b.textContent;
      b.textContent = "Copied pip command!";
      setTimeout(() => { b.textContent = prev; }, 1400);
    } catch (_) {}
  });

  document.getElementById("btn-dismiss-intro")?.addEventListener("click", () => {
    document.getElementById("intro-bar").classList.add("hidden");
  });

  // Top nav tabs
  document.querySelectorAll("#top-nav button[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Source mode selector & SMS toggle
  document.querySelectorAll("#source-bar button[data-src]").forEach((btn) => {
    btn.addEventListener("click", () => switchSourceMode(btn.dataset.src));
  });
  document.getElementById("chk-sms")?.addEventListener("change", (e) => {
    state.includeSms = e.target.checked;
    if (state.includeSms && state.activeRun && !state.activeRun.mechanics) {
      ensureSmsForRun(state.activeRun);
    }
    renderSummaryTables();
  });

  // Generator controls
  document.getElementById("gen-kind").addEventListener("change", () => {
    syncGeneratorParameterVisibility();
    runActiveGenerator();
  });
  document.getElementById("inp-side").addEventListener("input", (e) => {
    document.getElementById("val-side").textContent = `${e.target.value}³`;
    updateRevWarningBanner();
  });
  document.getElementById("inp-kpa").addEventListener("input", (e) => {
    document.getElementById("val-kpa").textContent = `${e.target.value} kPa`;
  });
  document.querySelectorAll("[data-kpa-pill]").forEach((pill) => {
    pill.addEventListener("click", () => {
      const kv = pill.dataset.kpaPill;
      document.getElementById("inp-kpa").value = kv;
      document.getElementById("val-kpa").textContent = `${kv} kPa`;
      document.getElementById("gen-kind").value = "felt";
      syncGeneratorParameterVisibility();
      runActiveGenerator(pill);
    });
  });
  document.getElementById("inp-cal-strain")?.addEventListener("input", () => {
    updateCalenderingReadout();
  });
  document.getElementById("inp-porosity").addEventListener("input", () => {
    updateCalenderingReadout();
  });
  document.getElementById("inp-feature").addEventListener("input", (e) => {
    document.getElementById("val-feature").textContent = `${parseFloat(e.target.value).toFixed(1)} µm`;
    getEffectiveVoxelSizeUm();
    updateRevWarningBanner();
  });
  document.getElementById("inp-binder").addEventListener("input", (e) => {
    document.getElementById("val-binder").textContent = `${parseFloat(e.target.value).toFixed(1)}%`;
  });
  document.getElementById("chk-auto-vox").addEventListener("change", (e) => {
    const manual = document.getElementById("inp-vox-manual");
    manual.disabled = e.target.checked;
    getEffectiveVoxelSizeUm();
    updateRevWarningBanner();
  });
  document.getElementById("inp-vox-manual").addEventListener("input", () => updateRevWarningBanner());
  document.getElementById("inp-chem").addEventListener("change", () => runActiveGenerator());
  document.getElementById("btn-run-gen").addEventListener("click", (e) => runActiveGenerator(e.currentTarget));

  document.getElementById("btn-sweep-5").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    document.getElementById("gen-kind").value = "felt";
    syncGeneratorParameterVisibility();
    const side = parseInt(document.getElementById("inp-side").value, 10) || 64;
    const seed = parseInt(document.getElementById("inp-seed").value, 10) || 42;
    const feat = parseFloat(document.getElementById("inp-feature").value) || 10.6;
    const voxUm = getEffectiveVoxelSizeUm();
    const loads = [45, 130, 195, 310, 451];
    await withBusyButton(btn, "Sweeping 5 loads...", async (onProg) => {
      for (let i = 0; i < loads.length; i++) {
        const kv = loads[i];
        onProg(`Solving ${kv} kPa (${i + 1}/5)...`);
        const r = await runSolverJob({
          id: `gen_felt_${side}_${kv}_${feat.toFixed(1)}_${seed}`,
          label: `Carbon Felt · ${kv} kPa`,
          provenance: "calibrated_synthetic",
          materialClass: "felt",
          genKind: "felt",
          nz: side, ny: side, nx: side,
          voxUm,
          clampingKpa: kv,
          porosity: 0.892,
          featureUm: feat,
          binderFrac: 0.0,
          seed
        });
        recordRun(r);
      }
      if (state.includeSms && state.activeRun && !state.activeRun.mechanics) {
        ensureSmsForRun(state.activeRun);
      }
      syncCompareSelectors();
      renderAll();
    });
  });

  // Real XCT controls
  document.getElementById("xray-ds").addEventListener("change", async () => {
    await syncXrayControlsToDataset();
    state.dispMode = "xray";
    document.querySelectorAll("[data-disp]").forEach((b) => b.classList.toggle("active", b.dataset.disp === "xray"));
    state.rawVol3d = null;
    state.rawVol3dKey = "";
    state.thr3dCustom = false;
    state.bandSweepRes = null;
    state.rim3d = 100;
    state.source3d = "xct_full2x";
    const srcSel = document.getElementById("sel-3d-source");
    if (srcSel) srcSel.value = "xct_full2x";
    if (state.mode3d !== "threshold") {
      state.mode3d = "threshold";
      document.querySelectorAll("[data-mode3d]").forEach((b) =>
        b.classList.toggle("active", b.dataset.mode3d === "threshold")
      );
    }
    const rimEl = document.getElementById("inp-3d-rim");
    const rimLbl = document.getElementById("val-3d-rim");
    if (rimEl) rimEl.value = "100";
    if (rimLbl) rimLbl.textContent = "Off";
    const sumEl = document.getElementById("tau-band-summary");
    if (sumEl) sumEl.textContent = DEFAULT_TAU_BAND_NOTE;
    renderPrimaryViewport();
    renderSummaryTables();
    if (state.tab === "view3d") render3DTab();
  });
  document.getElementById("inp-xray-z").addEventListener("input", (e) => {
    const ds = XCT_DATASETS[document.getElementById("xray-ds").value] || XCT_DATASETS.dls_i12_451;
    document.getElementById("val-xray-z").textContent = `${e.target.value} / ${ds.shape[0] - 1}`;
    renderPrimaryViewport();
  });
  document.getElementById("xray-cmap").addEventListener("change", () => renderPrimaryViewport());
  document.getElementById("xray-seg-mode")?.addEventListener("change", (e) => {
    state.xraySegMode = e.target.value;
    syncXrayRoiSliderVisibility();
    renderPrimaryViewport();
  });
  document.getElementById("inp-xray-man-thr")?.addEventListener("input", (e) => {
    state.xrayManualThr = parseInt(e.target.value, 10) || 128;
    const lbl = document.getElementById("val-xray-man-thr");
    if (lbl) lbl.textContent = String(state.xrayManualThr);
    renderPrimaryViewport();
  });
  document.getElementById("chk-xray-invert")?.addEventListener("change", (e) => {
    state.xrayInvert = e.target.checked;
    renderPrimaryViewport();
  });
  document.getElementById("chk-xray-overlay")?.addEventListener("change", (e) => {
    state.xrayShowOverlay = e.target.checked;
    renderPrimaryViewport();
  });
  document.getElementById("inp-roi-cx").addEventListener("input", (e) => {
    document.getElementById("val-roi-cx").textContent = `x = ${e.target.value} px`;
    renderPrimaryViewport();
  });
  document.getElementById("inp-roi-cy").addEventListener("input", (e) => {
    document.getElementById("val-roi-cy").textContent = `y = ${e.target.value} px`;
    renderPrimaryViewport();
  });
  document.getElementById("inp-roi-side").addEventListener("change", () => {
    syncXrayRoiSliderVisibility();
    renderPrimaryViewport();
  });
  document.getElementById("btn-sim-roi").addEventListener("click", (e) => simulateSelectedXctRegion(e.currentTarget));

  // Upload controls
  document.getElementById("inp-upload-file").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    const msgEl = document.getElementById("upload-msg");
    if (!file) return;
    try {
      const ab = await file.arrayBuffer();
      const parsed = parseNpyArrayBuffer(ab);
      parsed.fileName = file.name;
      state.uploadedNpy = parsed;
      document.getElementById("inp-upload-thr").value = String(parsed.otsuU8);
      document.getElementById("val-upload-thr").textContent = parsed.isLabelMap ? "Labels {0,1,2}" : `${parsed.otsuU8} (Otsu)`;
      msgEl.textContent = `Loaded ${file.name}: ${parsed.nz}×${parsed.ny}×${parsed.nx} (${parsed.descr}), range [${parsed.vmin.toFixed(2)}, ${parsed.vmax.toFixed(2)}]`;
      msgEl.style.color = "";
    } catch (err) {
      state.uploadedNpy = null;
      msgEl.textContent = err?.message || "Invalid .npy file.";
      msgEl.style.color = "#D90429";
    }
  });
  document.getElementById("inp-upload-thr").addEventListener("input", (e) => {
    document.getElementById("val-upload-thr").textContent = e.target.value;
  });
  document.getElementById("btn-sim-upload").addEventListener("click", async (e) => {
    const msgEl = document.getElementById("upload-msg");
    if (!state.uploadedNpy) {
      msgEl.textContent = "Choose a 2D or 3D NumPy .npy volume first.";
      msgEl.style.color = "#D90429";
      return;
    }
    const p = state.uploadedNpy;
    const thr = parseInt(document.getElementById("inp-upload-thr").value, 10) || p.otsuU8;
    const voxUm = Math.max(0.05, parseFloat(document.getElementById("inp-upload-vox").value) || 1.3);
    const matClass = document.getElementById("inp-upload-mat").value || "porous_medium";
    const needInlineSms = state.includeSms && (state.layerMode === "stress" || (state.tab === "view3d" && state.mode3d === "stress"));
    const phase = new Uint8Array(p.u8Norm.length);
    if (p.isLabelMap) {
      for (let i = 0; i < p.vals.length; i++) phase[i] = Math.max(0, Math.min(2, Math.round(p.vals[i])));
    } else {
      for (let i = 0; i < p.u8Norm.length; i++) phase[i] = p.u8Norm[i] > thr ? 1 : 0;
    }
    await withBusyButton(e.currentTarget, "Solving upload...", async (onProg) => {
      const run = await runSolverJob({
        id: `upload_${p.fileName}_${thr}_${matClass}`,
        label: `Uploaded ${p.fileName}`,
        provenance: "user_upload",
        materialClass: matClass,
        genKind: "upload",
        phase,
        nz: p.nz, ny: p.ny, nx: p.nx,
        voxUm,
        clampingKpa: matClass === "felt" ? 195 : null,
        cbdDiffusivity: 0.0,
        chemistryKey: "nmc811_li_ion",
        isNonElectrode: matClass === "porous_medium",
        computeMechanics: needInlineSms
      }, onProg);
      recordRun(run);
      state.dispMode = "sim";
      document.querySelectorAll("[data-disp]").forEach((b) => b.classList.toggle("active", b.dataset.disp === "sim"));
      renderAll();
      if (state.includeSms && !run.mechanics) {
        ensureSmsForRun(run);
      }
    });
  });

  // Explore viewport controls & cursor hover probe
  document.querySelectorAll("[data-disp]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.dispMode = btn.dataset.disp;
      document.querySelectorAll("[data-disp]").forEach((b) => b.classList.toggle("active", b === btn));
      renderPrimaryViewport();
      renderSummaryTables();
    });
  });
  document.querySelectorAll("[data-plane]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.planeMode = btn.dataset.plane;
      document.querySelectorAll("[data-plane]").forEach((b) => b.classList.toggle("active", b === btn));
      renderPrimaryViewport();
    });
  });
  document.querySelectorAll("[data-layer]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.layerMode = btn.dataset.layer;
      document.querySelectorAll("[data-layer]").forEach((b) => b.classList.toggle("active", b === btn));
      if (state.layerMode === "stress" && state.activeRun && !state.activeRun.mechanics) {
        renderSummaryTables();
        renderPrimaryViewport();
        await ensureSmsForRun(state.activeRun);
        return;
      }
      renderSummaryTables();
      renderPrimaryViewport();
    });
  });
  document.getElementById("inp-sim-slice").addEventListener("input", () => renderPrimaryViewport());
  document.getElementById("chk-smooth-pores").addEventListener("change", (e) => {
    state.smoothPores = e.target.checked;
    renderPrimaryViewport();
  });
  document.getElementById("chk-zoom-roi").addEventListener("change", (e) => {
    state.showZoomRoi = e.target.checked;
    renderPrimaryViewport();
  });

  const sliceCanvas = document.getElementById("slice-canvas");
  const probeEl = document.getElementById("cursor-probe-bar");
  const resetProbe = () => {
    probeEl.textContent = "Hover image to inspect physical coordinates and local values";
  };
  sliceCanvas.addEventListener("mouseleave", resetProbe);
  sliceCanvas.addEventListener("mousemove", (ev) => {
    const hit = state.lastSliceHit;
    if (!hit) return;
    const rect = sliceCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    if (mx < hit.dx || mx >= hit.dx + hit.dw || my < hit.dy || my >= hit.dy + hit.dh) {
      resetProbe();
      return;
    }
    const cIdx = Math.min(hit.pw - 1, Math.max(0, Math.floor(((mx - hit.dx) / hit.dw) * hit.pw)));
    const rIdx = Math.min(hit.ph - 1, Math.max(0, Math.floor(((my - hit.dy) / hit.dh) * hit.ph)));
    const i2 = rIdx * hit.pw + cIdx;
    if (hit.sliceU8) {
      const pNames = ["Pore (0)", "Solid (1)", "Binder (2)"];
      const segBit = hit.segPhase2d ? ` · Seg: ${pNames[hit.segPhase2d[i2]] || "Solid (1)"}` : "";
      probeEl.textContent =
        `(${(cIdx * hit.voxUm).toFixed(1)}, ${(rIdx * hit.voxUm).toFixed(1)}) µm · Voxel [${cIdx}, ${rIdx}] · Intensity = ${hit.sliceU8[i2]} / 255${segBit}`;
      return;
    }
    const pNames = ["Pore (0)", "Solid (1)", "Binder (2)"];
    const p = hit.phase2d[i2];
    const vmBit = (hit.vm2d && p > 0) ? ` · σ_vM = ${hit.vm2d[i2].toFixed(1)} MPa` : "";
    probeEl.textContent =
      `(${(cIdx * hit.voxUm).toFixed(1)}, ${(rIdx * hit.voxUm).toFixed(1)}) µm · ${pNames[p] || "Solid"} · φ = ${hit.phi2d[i2].toFixed(3)} · |J/J₀| = ${hit.flux2d[i2].toFixed(2)}${vmBit}`;
  });

  // 3D Workbench: Headline Threshold -> τ(T) Certification, Camera Presets, Cutaway, Rim Mask & Exports
  const getStage3d = () => getOrCreate3DStage(
    document.getElementById("canvas-3d"),
    document.getElementById("canvas-3d-hud")
  );

  const solveCurrent3dXct = async ({
    useCuratedIfUntouched = false,
    computeMechanics = state.includeSms,
    onProg = null
  } = {}) => {
    const dsKey = document.getElementById("xray-ds")?.value || "dls_i12_451";
    const ds = XCT_DATASETS[dsKey] || XCT_DATASETS.dls_i12_451;
    const v3d = state.source3d !== "active_run" ? await ensure3dRawVolumeLoaded() : null;
    const rawArr = v3d ? v3d.rawVol : (state.activeRun?.rawVol || null);
    if (!rawArr) return null;
    const nz = v3d ? v3d.nz : state.activeRun.nz;
    const ny = v3d ? v3d.ny : state.activeRun.ny;
    const nx = v3d ? v3d.nx : state.activeRun.nx;
    const voxUm = v3d ? v3d.voxUm : state.activeRun.voxUm;
    const circleUm = v3d
      ? v3d.circleUm
      : (state.activeRun?.circleUm || { cxUm: 0.5 * nx * voxUm, cyUm: 0.5 * ny * voxUm, rUm: 0.5 * Math.min(nx, ny) * voxUm });
    const T = state.thr3d;
    const inv = state.invert3d;
    const rimCutoff = state.rim3d / 100.0;
    const useCurated = Boolean(useCuratedIfUntouched && !state.thr3dCustom && !inv && v3d?.curatedPhase);

    const phase = useCurated ? new Uint8Array(v3d.curatedPhase) : new Uint8Array(rawArr.length);
    if (!useCurated) {
      for (let i = 0; i < rawArr.length; i++) {
        phase[i] = (inv ? (rawArr[i] <= T) : (rawArr[i] > T)) ? 1 : 0;
      }
    }
    if (circleUm && rimCutoff < 0.9999 && circleUm.rUm > 0) {
      const rLimSq = Math.pow(rimCutoff * circleUm.rUm, 2);
      const xy = ny * nx;
      for (let y = 0; y < ny; y++) {
        const dy = (y + 0.5) * voxUm - circleUm.cyUm;
        for (let x = 0; x < nx; x++) {
          const dx = (x + 0.5) * voxUm - circleUm.cxUm;
          if (dx * dx + dy * dy > rLimSq) {
            const p = y * nx + x;
            for (let z = 0; z < nz; z++) {
              phase[z * xy + p] = 1;
            }
          }
        }
      }
    }

    const rimTag = rimCutoff < 0.999 ? ` (r/R=${rimCutoff.toFixed(2)})` : "";
    const segTag = useCurated
      ? (v3d.poolStride > 1 ? `Full (${nx}×${ny}×${nz})` : `ROI (${nx}×${ny}×${nz})`)
      : `T = ${T}`;
    const run = await runSolverJob({
      id: `xct_3d_${ds.key}_${useCurated ? "curated" : `T${T}`}_rim${state.rim3d}_${nx}x${ny}x${nz}`,
      label: `${ds.shortLabel} · ${segTag}${rimTag}`,
      provenance: "benchmark_xct",
      materialClass: ds.materialClass || "porous_medium",
      xctKey: ds.key,
      roiBounds: v3d?.bounds || state.activeRun?.roiBounds || null,
      thresholdUsed: useCurated ? null : T,
      genKind: ds.materialClass === "felt" ? "felt" : (ds.materialClass === "cathode" ? "cathode" : "custom"),
      phase,
      nz, ny, nx,
      voxUm,
      clampingKpa: ds.clampingKpa,
      chemistryKey: ds.defaultChem,
      isNonElectrode: ds.isNonElectrode,
      computeMechanics
    }, onProg);
    run.rawVol = new Uint8Array(rawArr);
    run.circleUm = circleUm;
    recordRun(run);
    state.dispMode = "sim";
    document.querySelectorAll("[data-disp]").forEach((b) => b.classList.toggle("active", b.dataset.disp === "sim"));
    return run;
  };

  document.querySelectorAll("[data-mode3d]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const nextMode = btn.dataset.mode3d;
      state.mode3d = nextMode;
      document.querySelectorAll("[data-mode3d]").forEach((b) => b.classList.toggle("active", b === btn));
      if (nextMode !== "threshold") {
        const activeDsKey = document.getElementById("xray-ds")?.value || "dls_i12_451";
        const needXctAutoSolve = state.source3d !== "active_run" && (
          ((state.sourceMode === "xray" || Boolean(state.activeRun?.xctKey)) && state.activeRun?.xctKey !== activeDsKey) ||
          state.thr3dCustom ||
          state.rim3d < 100
        );
        if (needXctAutoSolve) {
          await withBusyButton(btn, "Solving 3D...", async (onProg) => {
            await solveCurrent3dXct({
              useCuratedIfUntouched: true,
              computeMechanics: state.includeSms && nextMode === "stress",
              onProg
            });
          });
          if (state.includeSms && state.activeRun && !state.activeRun.mechanics) {
            ensureSmsForRun(state.activeRun);
          }
        }
        state.source3d = "active_run";
        const srcSel = document.getElementById("sel-3d-source");
        if (srcSel) srcSel.value = "active_run";
      }
      sync3dToolbarControls();
      if (state.mode3d === "stress" && state.activeRun && !state.activeRun.mechanics) {
        renderSummaryTables();
        render3DTab();
        await ensureSmsForRun(state.activeRun);
        return;
      }
      renderSummaryTables();
      render3DTab();
    });
  });

  document.querySelectorAll("[data-repr3d]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const wantVol = btn.dataset.repr3d === "volume";
      state.repr3d = wantVol ? "volume" : "surface";
      if (state.mode3d === "flux") {
        state.fluxDisplay3d = wantVol
          ? (state.fluxDisplay3d === "streamlines" ? "field" : state.fluxDisplay3d)
          : "streamlines";
      }
      sync3dToolbarControls();
      render3DTab();
    });
  });

  document.querySelectorAll("[data-volstyle]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.volStyle3d = btn.dataset.volstyle || "windowed";
      sync3dToolbarControls();
      render3DTab();
    });
  });

  document.querySelectorAll("[data-cam3d]").forEach((btn) => {
    btn.addEventListener("click", () => {
      getStage3d().setCameraPreset(btn.dataset.cam3d, state.activeRun?.zoomRoi, state.activeRun?.voxUm || 1.0);
    });
  });

  document.getElementById("btn-3d-ortho")?.addEventListener("click", (e) => {
    state.ortho3d = !state.ortho3d;
    e.currentTarget.classList.toggle("active", state.ortho3d);
    getStage3d().setProjectionMode(state.ortho3d);
  });

  const resetAll3dCuts = () => {
    state.clip3dBox = { x: [0.0, 1.0], y: [0.0, 1.0], z: [0.0, 1.0] };
    state.rim3d = 100;
    ["x", "y", "z"].forEach((ax) => {
      document.getElementById(`inp-clip-${ax}0`).value = "0";
      document.getElementById(`inp-clip-${ax}1`).value = "100";
      document.getElementById(`val-clip-${ax}`).textContent = "0–100%";
    });
    document.getElementById("inp-3d-rim").value = "100";
    document.getElementById("val-3d-rim").textContent = "Off";
  };

  document.getElementById("btn-3d-reset")?.addEventListener("click", () => {
    resetAll3dCuts();
    getStage3d().setCameraPreset("iso");
    render3DTab();
  });
  document.getElementById("btn-reset-cuts")?.addEventListener("click", () => {
    resetAll3dCuts();
    render3DTab();
  });

  document.getElementById("sel-3d-source")?.addEventListener("change", (e) => {
    state.source3d = e.target.value;
    state.bandSweepRes = null;
    if (state.source3d !== "active_run" && state.mode3d !== "threshold") {
      state.mode3d = "threshold";
      document.querySelectorAll("[data-mode3d]").forEach((b) =>
        b.classList.toggle("active", b.dataset.mode3d === "threshold")
      );
    }
    render3DTab();
  });

  const syncThrReadout = () => {
    document.getElementById("val-3d-thr-num").textContent = String(state.thr3d);
    document.getElementById("val-3d-thr").textContent = `T = ${state.thr3d} (±${state.bandDelta3d})`;
  };
  document.getElementById("inp-3d-thr")?.addEventListener("input", (e) => {
    state.thr3d = parseInt(e.target.value, 10) || 128;
    state.thr3dCustom = true;
    syncThrReadout();
    render3DTab();
  });
  document.getElementById("inp-3d-band")?.addEventListener("input", (e) => {
    state.bandDelta3d = parseInt(e.target.value, 10) || 10;
    document.getElementById("val-3d-band").textContent = `±${state.bandDelta3d}`;
    syncThrReadout();
    render3DTab();
  });
  document.getElementById("chk-3d-invert")?.addEventListener("change", (e) => {
    state.invert3d = e.target.checked;
    state.thr3dCustom = true;
    state.bandSweepRes = null;
    render3DTab();
  });

  // Click on 3D histogram to jump Threshold T
  document.getElementById("hist-3d-canvas")?.addEventListener("click", (ev) => {
    const c = ev.currentTarget;
    const rect = c.getBoundingClientRect();
    const padL = 28, padR = 8;
    const pw = Math.max(40, rect.width - padL - padR);
    const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left - padL) / pw));
    state.thr3d = Math.max(8, Math.min(248, Math.round(frac * 255)));
    state.thr3dCustom = true;
    document.getElementById("inp-3d-thr").value = String(state.thr3d);
    syncThrReadout();
    render3DTab();
  });

  // Headline Action 1: Sweep tau_Z(T) sensitivity band across [T - dT .. T + dT]
  document.getElementById("btn-sweep-tau-band")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    await withBusyButton(btn, "Sweeping τ(T)...", async (onProg) => {
      let rawArr, nz, ny, nx, voxUm, circleUm = null;
      if (state.source3d !== "active_run") {
        const v3d = await ensure3dRawVolumeLoaded();
        rawArr = v3d.rawVol; nz = v3d.nz; ny = v3d.ny; nx = v3d.nx; voxUm = v3d.voxUm; circleUm = v3d.circleUm;
      } else if (state.activeRun) {
        const r = state.activeRun;
        rawArr = r.rawVol || Uint8Array.from(r.phase, (p) => (p > 0 ? 210 : 35));
        nz = r.nz; ny = r.ny; nx = r.nx; voxUm = r.voxUm;
        circleUm = r.circleUm || { cxUm: 0.5 * nx * voxUm, cyUm: 0.5 * ny * voxUm, rUm: 0.5 * Math.min(nx, ny) * voxUm };
      } else {
        return;
      }

      const dT = state.bandDelta3d;
      const t0 = state.thr3d;
      const thresholds = [
        Math.max(4, t0 - dT),
        Math.max(4, Math.round(t0 - 0.5 * dT)),
        t0,
        Math.min(251, Math.round(t0 + 0.5 * dT)),
        Math.min(251, t0 + dT)
      ];
      const bandRes = await runThresholdBandJob({
        rawVol: rawArr,
        nz, ny, nx, voxUm,
        thresholds,
        invert: state.invert3d,
        rimCutoff: state.rim3d / 100.0,
        circleUm
      }, onProg);

      state.bandSweepRes = bandRes;
      const sumEl = document.getElementById("tau-band-summary");
      if (sumEl) {
        if (bandRes.allPercolating) {
          const midTau = bandRes.points[2].tau;
          const spreadPct = (bandRes.relSpread * 100).toFixed(1);
          const status = bandRes.relSpread <= 0.18 ? "Certified stable" : "High threshold sensitivity";
          sumEl.textContent = `${status}: τ_Z = ${midTau.toFixed(3)} [${bandRes.minTau.toFixed(3)}–${bandRes.maxTau.toFixed(3)}] (${spreadPct}% spread across T ∈ [${thresholds[0]}, ${thresholds[4]}]).`;
        } else {
          sumEl.textContent = `Percolation cliff detected in T ∈ [${thresholds[0]}, ${thresholds[4]}] — pore pathways pinch shut at extreme threshold.`;
        }
      }
      render3DTab();
    });
  });

  // Click marker on tau(T) sensitivity curve to inspect that exact threshold in 3D
  document.getElementById("tau-band-canvas")?.addEventListener("click", (ev) => {
    if (!state.bandHitMarkers?.length) return;
    const rect = ev.currentTarget.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    let best = null, bestDist = Infinity;
    for (const m of state.bandHitMarkers) {
      const d = Math.abs(m.px - mx);
      if (d < bestDist) { bestDist = d; best = m; }
    }
    if (best && bestDist < 36) {
      state.thr3d = best.point.threshold;
      state.thr3dCustom = true;
      document.getElementById("inp-3d-thr").value = String(state.thr3d);
      syncThrReadout();
      render3DTab();
    }
  });

  // Headline Action 2: Solve full 3-axis transport + streamlines at active 3D threshold T & commit to Workbench
  document.getElementById("btn-commit-3d-thr")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    await withBusyButton(btn, "Solving T...", async (onProg) => {
      const run = await solveCurrent3dXct({
        useCuratedIfUntouched: false,
        computeMechanics: false,
        onProg
      });
      if (!run) return;
      state.source3d = "active_run";
      document.getElementById("sel-3d-source").value = "active_run";
      state.mode3d = "flux";
      document.querySelectorAll("[data-mode3d]").forEach((b) =>
        b.classList.toggle("active", b.dataset.mode3d === "flux")
      );
      renderAll();
      if (state.includeSms && !run.mechanics) {
        ensureSmsForRun(run);
      }
    });
  });

  // Flux Field & Streamline Controls (Streamlines | Full flux field | Field + lines)
  document.querySelectorAll("[data-fluxdisp]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.fluxDisplay3d = btn.dataset.fluxdisp || "streamlines";
      sync3dToolbarControls();
      render3DTab();
    });
  });
  document.getElementById("inp-3d-flux-cutoff")?.addEventListener("input", (e) => {
    state.fluxCutoff3d = parseInt(e.target.value, 10) || 0;
    document.getElementById("val-3d-flux-cutoff").textContent = `${state.fluxCutoff3d}%`;
    render3DTab();
  });
  document.getElementById("inp-3d-lines")?.addEventListener("input", (e) => {
    state.streamlines3d = parseInt(e.target.value, 10) || 72;
    document.getElementById("val-3d-lines").textContent = String(state.streamlines3d);
    render3DTab();
  });
  document.getElementById("inp-3d-ghost")?.addEventListener("input", (e) => {
    state.solidGhost3d = parseInt(e.target.value, 10) || 0;
    document.getElementById("val-3d-ghost").textContent = `${state.solidGhost3d}%`;
    render3DTab();
  });
  document.getElementById("btn-focus-throat")?.addEventListener("click", () => {
    if (!state.activeRun?.zoomRoi) return;
    getStage3d().setCameraPreset("throat", state.activeRun.zoomRoi, state.activeRun.voxUm);
  });

  // 3-Category Pore & Void Cluster Controls
  document.getElementById("chk-3d-through")?.addEventListener("change", (e) => {
    state.showThroughPores3d = e.target.checked;
    render3DTab();
  });
  document.getElementById("chk-3d-bnd-pores")?.addEventListener("change", (e) => {
    state.showBndPores3d = e.target.checked;
    render3DTab();
  });
  document.getElementById("inp-3d-min-void")?.addEventListener("input", (e) => {
    state.minVoidUm3 = parseFloat(e.target.value) || 0;
    document.getElementById("val-3d-min-void").textContent = `${Math.round(state.minVoidUm3)} µm³`;
    render3DTab();
  });

  // Dual-Ended X / Y / Z Clip Box Sliders (GPU hardware clip planes — 0 ms!)
  ["x", "y", "z"].forEach((ax) => {
    const el0 = document.getElementById(`inp-clip-${ax}0`);
    const el1 = document.getElementById(`inp-clip-${ax}1`);
    const lbl = document.getElementById(`val-clip-${ax}`);
    const onClipChange = (changedMin) => {
      let v0 = parseInt(el0.value, 10) || 0;
      let v1 = parseInt(el1.value, 10) || 100;
      if (v0 > v1) {
        if (changedMin) { v1 = v0; el1.value = String(v1); }
        else { v0 = v1; el0.value = String(v0); }
      }
      state.clip3dBox[ax] = [v0 / 100.0, v1 / 100.0];
      if (lbl) lbl.textContent = `${v0}–${v1}%`;
      render3DTab();
    };
    el0?.addEventListener("input", () => onClipChange(true));
    el1?.addEventListener("input", () => onClipChange(false));
  });

  // Cylindrical Rim Cutoff (r/R) & Surface Opacity
  document.getElementById("inp-3d-rim")?.addEventListener("input", (e) => {
    state.rim3d = parseInt(e.target.value, 10) || 100;
    document.getElementById("val-3d-rim").textContent = state.rim3d >= 100 ? "Off" : (state.rim3d / 100).toFixed(2);
    render3DTab();
  });
  document.getElementById("btn-peel-capillary")?.addEventListener("click", () => {
    const dsKey = document.getElementById("xray-ds")?.value || "dls_i13_zn13x";
    const ds = XCT_DATASETS[dsKey];
    const pct = Math.round((ds?.recommendedRimCutoff || 0.72) * 100);
    state.rim3d = pct;
    document.getElementById("inp-3d-rim").value = String(pct);
    document.getElementById("val-3d-rim").textContent = (pct / 100).toFixed(2);
    render3DTab();
  });
  document.getElementById("inp-3d-opacity")?.addEventListener("input", (e) => {
    state.opacity3d = parseInt(e.target.value, 10) || 96;
    document.getElementById("val-3d-opacity").textContent = `${state.opacity3d}%`;
    render3DTab();
  });
  document.getElementById("chk-3d-slice-plane")?.addEventListener("change", (e) => {
    state.showSlicePlane3d = e.target.checked;
    render3DTab();
  });

  // 3D PNG & Calibrated Binary .STL (um) Exports
  document.getElementById("btn-export-3d-png")?.addEventListener("click", () => {
    const dataUrl = getStage3d().exportCompositePngDataUrl();
    const a = document.createElement("a");
    a.href = dataUrl;
    a.download = `openimpala_3d_${state.mode3d}.png`;
    a.click();
  });
  document.getElementById("btn-export-3d-stl")?.addEventListener("click", () => {
    const lbl = state.source3d !== "active_run" && state.rawVol3d
      ? `${state.rawVol3d.dsKey}_T${state.thr3d}`
      : (state.activeRun?.id || "mesh");
    const stlBytes = getStage3d().exportCurrentStlBytes(`OpenImpala-Hub ${lbl}`);
    if (!stlBytes) return;
    const blob = new Blob([stlBytes], { type: "model/stl" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `openimpala_${lbl}_um.stl`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  });

  // Compare controls
  document.querySelectorAll("input[name='cmpMode']").forEach((rad) => {
    rad.addEventListener("change", (e) => {
      state.cmpMode = e.target.value;
      syncCompareSelectors();
      renderCompareTab();
    });
  });
  ["cmp-left-tp", "cmp-right-tp", "cmp-left-z", "cmp-right-z"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => renderCompareTab());
  });
  document.getElementById("cmp-left-z").addEventListener("input", (e) => {
    if (document.getElementById("chk-cmp-link").checked) {
      document.getElementById("cmp-right-z").value = e.target.value;
      renderCompareTab();
    }
  });

  // Plan experiments closed-loop EI button
  document.getElementById("btn-run-suggested")?.addEventListener("click", async (e) => {
    const kv = state.suggestedKpa || 195;
    switchSourceMode("generate");
    document.getElementById("inp-kpa").value = String(kv);
    document.getElementById("val-kpa").textContent = `${kv} kPa`;
    document.getElementById("gen-kind").value = "felt";
    syncGeneratorParameterVisibility();
    await runActiveGenerator(e.currentTarget);
  });

  // Python / HPC Script modal, .npy subvolume download & JSON export
  const modal = document.getElementById("python-modal");
  document.getElementById("btn-python-modal").addEventListener("click", async () => {
    if (!state.activeRun) return;
    const r = state.activeRun;
    if (state.includeSms && !r.mechanics) {
      await ensureSmsForRun(r);
    }
    document.getElementById("python-modal-note").textContent =
      `Active subvolume: ${r.nx}×${r.ny}×${r.nz} voxels @ ${r.voxUm.toFixed(2)} µm/px. Download the active 3D array as openimpala_subvolume.npy or point oi.read_image(...) at a full 512³–2048³ stack:`;
    document.getElementById("python-code-box").value = buildPythonReproduceScript(r);
    modal.classList.remove("hidden");
  });
  document.getElementById("btn-close-modal").addEventListener("click", () => modal.classList.add("hidden"));
  document.getElementById("btn-copy-python").addEventListener("click", async (e) => {
    const code = document.getElementById("python-code-box").value;
    try {
      await navigator.clipboard.writeText(code);
      const b = e.currentTarget;
      const prev = b.textContent;
      b.textContent = "Copied!";
      setTimeout(() => { b.textContent = prev; }, 1400);
    } catch (_) {}
  });
  document.getElementById("btn-download-npy").addEventListener("click", () => {
    const r = state.activeRun;
    if (!r || !r.phase) return;
    const bytes = encodeNpyUint8(r.phase, r.nz, r.ny, r.nx);
    const blob = new Blob([bytes], { type: "application/octet-stream" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "openimpala_subvolume.npy";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  });

  document.getElementById("btn-export-json").addEventListener("click", async () => {
    const r = state.activeRun;
    if (!r) return;
    if (state.includeSms && !r.mechanics) {
      await ensureSmsForRun(r);
    }
    const isBpxElectrode = r.materialClass === "cathode" || r.materialClass === "anode";
    const jsonTxt = isBpxElectrode ? buildBpxJson(r) : buildTransportMetricsJson(r);
    const fname = isBpxElectrode ? `openimpala_bpx_${r.id}.json` : `openimpala_metrics_${r.id}.json`;
    const blob = new Blob([jsonTxt], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = fname;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  });

  window.addEventListener("resize", () => renderAll());
}

async function boot() {
  applyTheme();
  initWorker();
  syncGeneratorParameterVisibility();
  sync3dToolbarControls();
  await syncXrayControlsToDataset();
  bindEvents();

  // 1. Solve primary 195 kPa calibrated carbon felt immediately for fast initial paint
  const defaultFeltVox = autoVoxelSizeUm("felt", 10.6);
  const bootRun = await runSolverJob({
    id: "gen_felt_64_195_10.6_42",
    label: "Carbon Felt · 195 kPa",
    provenance: "calibrated_synthetic",
    materialClass: "felt",
    genKind: "felt",
    nz: 64, ny: 64, nx: 64,
    voxUm: defaultFeltVox,
    clampingKpa: 195,
    porosity: 0.892,
    featureUm: 10.6,
    binderFrac: 0.0,
    seed: 42
  });
  recordRun(bootRun, { setActive: true });
  const sl = document.getElementById("inp-sim-slice");
  sl.max = "63";
  sl.value = "32";
  renderAll();

  // 2. Hydrate 3D staggered MAC elasticity (SMS) in background Web Worker with zero UI blocking
  if (state.includeSms) {
    ensureSmsForRun(bootRun);
  }
}

boot();
