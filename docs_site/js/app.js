/**
 * Main controller for The OpenImpala Hub (`v0.5.0` — Modular Research Workbench).
 * Coordinates the off-thread Web Worker 3D solver, ring-audited OME-Zarr streaming,
 * retina 2D slice/chart renderers, interactive 3D DDA ray-caster, and Python/BPX export.
 */

import { executePipelineSync } from "./worker_engine.js";
import {
  XCT_DATASETS,
  fetchXctSlice,
  extractXctRoiPhaseVolume,
  loadSegmentedFelt451Store,
  parseNpyArrayBuffer
} from "./zarr_io.js";
import {
  renderSimulatedSlice2D,
  renderRawXctSlice2D,
  drawDischargeCanvas,
  drawOverpotentialAndConnectivityCanvas,
  drawPlanGpCanvas,
  prepCanvas,
  cmapRGB
} from "./render2d.js";
import { renderVolume3D } from "./render3d.js";
import { buildPythonReproduceScript, buildBpxJson } from "./python_snippet.js";

const state = {
  theme: localStorage.getItem("oi_hub_theme") === "dark" ? "dark" : "light",
  tab: "slices",
  sourceMode: "generate",   // "generate" | "xray" | "upload"
  dispMode: "sim",          // "sim" | "xray"
  planeMode: "xz",          // "xz" | "yz" | "xy"
  layerMode: "flux",        // "flux" | "phi" | "phase"
  smoothPores: true,
  showZoomRoi: true,
  cmpMode: "sim",           // "sim" | "raw"
  mode3d: "solid",          // "solid" | "flux" | "pores"
  az3d: 38,
  el3d: 26,
  zoom3d: 1.0,
  clip3d: 82,
  dragging3d: false,
  dragLastX: 0,
  dragLastY: 0,
  activeRun: null,
  history: [],
  lastSliceHit: null,
  lastXraySlice: null,
  lastTelemetry: "Web Worker 3D FV engine ready",
  uploadedNpy: null,
  suggestedKpa: 195,
  guideDone: {}
};

// Spawn dedicated module Web Worker (with transparent sync fallback if blocked by file:// CSP)
let solverWorker = null;
let workerReady = false;
let workerReadyPromise = null;
let workerReqSeq = 0;
const pendingWorkerReqs = new Map();

function initWorker() {
  try {
    const w = new Worker(new URL("./worker_engine.js", import.meta.url), { type: "module" });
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

function recordRun(run) {
  state.activeRun = run;
  state.history = state.history.filter((r) => r.id !== run.id);
  state.history.push(run);
  if (state.history.length > 24) state.history.shift();
  state.lastTelemetry =
    `Engine: 3D FV Red–Black SOR (${run.nx}×${run.ny}×${run.nz} @ ${run.voxUm.toFixed(2)} µm/px, ${run.solveMs} ms) · ` +
    `Z iters: ${run.pcgItersZ} (|ΔJ/J| = ${(run.fluxMismatchZ * 100).toFixed(2)}%) · Provenance: ${run.provenance}`;
}

function syncGeneratorParameterVisibility() {
  const kind = document.getElementById("gen-kind").value;
  const wrapKpa = document.getElementById("wrap-kpa");
  const wrapPorosity = document.getElementById("wrap-porosity");
  const wrapFeature = document.getElementById("wrap-feature");
  const wrapBinder = document.getElementById("wrap-binder");
  const lblFeature = document.getElementById("lbl-feature");
  const lblBinder = document.getElementById("lbl-binder");

  wrapKpa.classList.toggle("hidden", kind !== "felt");
  wrapPorosity.classList.toggle("hidden", kind === "cube" || kind === "pinhole_throat" || kind === "felt");
  wrapFeature.classList.toggle("hidden", kind === "cube" || kind === "bcc_spheres" || kind === "pinhole_throat");
  wrapBinder.classList.toggle("hidden", kind === "cube" || kind === "bcc_spheres" || kind === "pinhole_throat");

  if (kind === "felt") {
    lblFeature.textContent = "PAN fibre diameter";
    lblBinder.textContent = "Intersection resin web";
    const chemSel = document.getElementById("inp-chem");
    if (chemSel && chemSel.value !== "vanadium_flow_felt") chemSel.value = "vanadium_flow_felt";
  } else if (kind === "cathode") {
    lblFeature.textContent = "Active particle D50";
    lblBinder.textContent = "Capillary CBD meniscus";
    const bEl = document.getElementById("inp-binder");
    if (bEl && parseFloat(bEl.value) < 8.0) {
      bEl.value = "12";
      document.getElementById("val-binder").textContent = "12.0%";
    }
    const chemSel = document.getElementById("inp-chem");
    if (chemSel && chemSel.value === "vanadium_flow_felt") chemSel.value = "nmc811_li_ion";
  } else if (kind === "spinodal") {
    lblFeature.textContent = "Ligament scale L_c";
    lblBinder.textContent = "Interfacial coating";
  }
}

function buildCurrentGeneratorJob() {
  const kind = document.getElementById("gen-kind").value;
  const side = parseInt(document.getElementById("inp-side").value, 10) || 64;
  const kpa = parseFloat(document.getElementById("inp-kpa").value) || 195;
  const porosityPct = parseFloat(document.getElementById("inp-porosity").value) || 35;
  const featureUm = parseFloat(document.getElementById("inp-feature").value) || 9.6;
  const binderPct = parseFloat(document.getElementById("inp-binder").value) || 6.0;
  const seed = parseInt(document.getElementById("inp-seed").value, 10) || 42;
  const chemKey = document.getElementById("inp-chem").value;

  const titles = {
    felt: `PAN Carbon Felt (${Math.round(kpa)} kPa, 3D SDF)`,
    cathode: `Calendered NMC + CBD Cathode (${Math.round(porosityPct)}% pore)`,
    spinodal: `Bicontinuous Spinodal Cermet (${Math.round(porosityPct)}% pore)`,
    bcc_spheres: `Analytical BCC Sphere Lattice (${Math.round(porosityPct)}% pore)`,
    pinhole_throat: `Constricted Pinhole Barrier (${side}³)`,
    cube: `Straight-Channel Test Cube (${side}³)`
  };
  const voxMap = { felt: 2.0, cathode: 1.0, spinodal: 1.2, bcc_spheres: 1.0, pinhole_throat: 1.0, cube: 1.0 };

  return {
    id: `gen_${kind}_${side}_${Math.round(kpa)}_${Math.round(porosityPct)}_${seed}`,
    label: titles[kind] || kind,
    provenance: "synthetic_3d_sdf",
    genKind: kind,
    nz: side,
    ny: side,
    nx: side,
    voxUm: voxMap[kind] || 1.0,
    clampingKpa: kind === "felt" ? kpa : null,
    porosity: kind === "felt" ? 0.86 : porosityPct / 100.0,
    featureUm,
    binderFrac: binderPct / 100.0,
    chemistryKey: chemKey,
    isNonElectrode: kind === "spinodal",
    seed
  };
}

async function runActiveGenerator(btn = null) {
  const job = buildCurrentGeneratorJob();
  await withBusyButton(btn, "Solving 3D...", async (onProg) => {
    const run = await runSolverJob(job, onProg);
    recordRun(run);
    state.dispMode = "sim";
    document.querySelectorAll("[data-disp]").forEach((b) => b.classList.toggle("active", b.dataset.disp === "sim"));
    const sl = document.getElementById("inp-sim-slice");
    sl.max = String(run.ny - 1);
    sl.value = String(Math.floor(run.ny / 2));
    renderAll();
  });
}

async function syncXrayControlsToDataset() {
  const dsKey = document.getElementById("xray-ds").value;
  const ds = XCT_DATASETS[dsKey] || XCT_DATASETS.dls_i12_451;
  const [nz, ny, nx] = ds.shape;

  const zSl = document.getElementById("inp-xray-z");
  zSl.max = String(nz - 1);
  zSl.value = String(Math.floor(nz / 2));
  document.getElementById("val-xray-z").textContent = `${zSl.value} / ${nz - 1}`;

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
}

async function simulateSelectedXctRegion(btn = null) {
  const dsKey = document.getElementById("xray-ds").value;
  const cx = parseInt(document.getElementById("inp-roi-cx").value, 10);
  const cy = parseInt(document.getElementById("inp-roi-cy").value, 10);
  const cz = parseInt(document.getElementById("inp-xray-z").value, 10);
  const side = parseInt(document.getElementById("inp-roi-side").value, 10) || 64;

  await withBusyButton(btn, "Streaming Zarr ROI...", async (onProg) => {
    const ext = await extractXctRoiPhaseVolume(dsKey, { cx, cy, cz, sideXY: side, sideZ: side });
    const run = await runSolverJob({
      id: `xct_${dsKey}_${ext.bounds.x0}_${ext.bounds.y0}_${ext.bounds.z0}_${side}`,
      label: `${ext.ds.shortLabel} · XCT ROI (${ext.nx}×${ext.ny}×${ext.nz})`,
      provenance: "benchmark_xct",
      xctKey: dsKey,
      roiBounds: ext.bounds,
      genKind: dsKey === "dls_i12_451" ? "felt" : "xct",
      phase: ext.phase,
      nz: ext.nz,
      ny: ext.ny,
      nx: ext.nx,
      voxUm: ext.ds.voxUm,
      clampingKpa: dsKey === "dls_i12_451" ? 451 : null,
      cbdDiffusivity: 0.0,
      chemistryKey: ext.ds.defaultChem,
      isNonElectrode: ext.ds.isNonElectrode
    }, onProg);
    recordRun(run);
    state.dispMode = "sim";
    document.querySelectorAll("[data-disp]").forEach((b) => b.classList.toggle("active", b.dataset.disp === "sim"));
    const sl = document.getElementById("inp-sim-slice");
    sl.max = String(run.ny - 1);
    sl.value = String(Math.floor(run.ny / 2));
    renderAll();
  });
}

async function renderPrimaryViewport() {
  const canvas = document.getElementById("slice-canvas");
  const simBars = document.getElementById("sim-slice-controls");
  const simBot = document.getElementById("sim-bottom-controls");

  if (state.dispMode === "xray") {
    simBars.classList.add("hidden");
    simBot?.classList.add("hidden");
    const dsKey = document.getElementById("xray-ds").value;
    const zIdx = parseInt(document.getElementById("inp-xray-z").value, 10) || 0;
    const cmap = document.getElementById("xray-cmap").value;
    const roiCx = parseInt(document.getElementById("inp-roi-cx").value, 10);
    const roiCy = parseInt(document.getElementById("inp-roi-cy").value, 10);
    const roiSide = parseInt(document.getElementById("inp-roi-side").value, 10) || 64;

    const { slice, ny, nx, ds, telemetry } = await fetchXctSlice(dsKey, zIdx);
    state.lastXraySlice = slice;
    state.lastSliceHit = renderRawXctSlice2D(canvas, slice, nx, ny, ds.voxUm, {
      cmap, roiCx, roiCy, roiSide
    });
    document.getElementById("slice-cap-left").textContent = `${ds.shortLabel} · XY slice z = ${zIdx}`;
    document.getElementById("slice-cap-right").textContent = `${(nx * ds.voxUm).toFixed(0)} × ${(ny * ds.voxUm).toFixed(0)} µm · OME-Zarr v0.4`;
    document.getElementById("tech-readout").textContent = telemetry;
    drawXrayHistogram(document.getElementById("right-xray-canvas"), slice);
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

function drawXrayHistogram(canvas, sliceU8) {
  if (!canvas || !sliceU8) return;
  const { c, w, h } = prepCanvas(canvas, 185);
  const fg = state.theme === "dark" ? "#E5DADA" : "#2F3E46";
  const muted = state.theme === "dark" ? "rgba(229,218,218,0.68)" : "rgba(47,62,70,0.72)";
  const grid = state.theme === "dark" ? "rgba(229,218,218,0.14)" : "rgba(47,62,70,0.14)";
  const acc = state.theme === "dark" ? "#6EA8FE" : "#0035F5";
  c.clearRect(0, 0, w, h);
  const padL = 40, padR = 14, padT = 16, padB = 28;
  const pw = w - padL - padR, ph = h - padT - padB;
  const bins = new Float64Array(32);
  for (let i = 0; i < sliceU8.length; i++) bins[Math.min(31, sliceU8[i] >> 3)]++;
  let bMax = 1;
  for (let i = 0; i < 32; i++) if (bins[i] > bMax) bMax = bins[i];
  c.strokeStyle = grid; c.strokeRect(padL, padT, pw, ph);
  const bw = pw / 32;
  for (let i = 0; i < 32; i++) {
    const bh = (bins[i] / bMax) * (ph - 6);
    c.fillStyle = acc;
    c.fillRect(padL + i * bw + 0.5, padT + ph - bh, Math.max(1, bw - 1.2), bh);
  }
  c.fillStyle = muted; c.font = "10px IBM Plex Mono, monospace";
  c.fillText("0", padL, h - padB + 13);
  c.fillText("128", padL + pw / 2 - 10, h - padB + 13);
  c.fillText("255", padL + pw - 20, h - padB + 13);
  c.fillStyle = fg; c.font = "10.5px Montserrat, sans-serif";
  c.fillText("Greyscale intensity distribution (0 – 255)", padL + Math.max(0, pw / 2 - 96), h - 4);
}

function renderSummaryTables() {
  const run = state.activeRun;
  if (!run) return;
  const provBadge = run.provenance === "benchmark_xct"
    ? "Real XCT"
    : (run.provenance === "user_upload" ? "Uploaded .npy" : "3D SDF Generator");
  document.getElementById("sample-subtitle").textContent =
    `${run.label} · ${run.nx}×${run.ny}×${run.nz} px @ ${run.voxUm.toFixed(2)} µm/px [${provBadge}]`;

  const openPct = (run.openFrac * 100).toFixed(1);
  const trapPct = (run.trappedFrac * 100).toFixed(1);
  const fmtTau = (t) => (t > 50 ? "Blocked" : t.toFixed(3));
  const sigLabel = run.isNonElectrode ? "Solid matrix connectivity" : "Solid electrical wiring";
  const sigStr = run.porosity >= 0.999
    ? "N/A (all pore)"
    : (run.solidBridged ? run.sigmaZ.toFixed(4) : "0.0000 (unbridged)");

  const rows = [
    ["Open pore space (ε)", `3D pore fraction${run.cbdFrac > 0.002 ? ` (+ ${(run.cbdFrac * 100).toFixed(1)}% binder)` : ""}`, `${(run.porosity * 100).toFixed(1)}% (${run.porosity.toFixed(4)})`],
    ["Connected vs trapped pores", "3D 6-connected dual flood-fill", `${openPct}% open · ${trapPct}% trapped`],
    ["Pathway tortuosity (τ_Z)", "3D through-plane detour factor (1.000 = straight)", fmtTau(run.tau)],
    ["In-plane & anisotropy", `τ_X = ${fmtTau(run.tauX)} · τ_Y = ${fmtTau(run.tauY)}`, `${run.anisotropyRatio.toFixed(2)}× (τ_Z / τ_XY)`],
    ["Effective diffusivity", "3D-solved D_eff,Z / D_0 across Z faces", `${(run.dEff * 100).toFixed(1)}% (${run.dEff.toFixed(4)})`],
    [sigLabel, "3D 26-connected Laplace σ_eff,Z / σ_0", sigStr],
    ["Interfacial SSA & choke ROI", `Cauchy SSA · Peak crowding in Zoom-ROI #1`, `${run.ssaInvUm.toFixed(3)} µm⁻¹ · ${run.zoomRoi.peakFlux.toFixed(1)}×`]
  ];
  document.getElementById("results-table").innerHTML = rows.map(([n, h, v]) =>
    `<tr><td><span class="metric-name">${n}</span><span class="metric-hint">${h}</span></td><td class="metric-val">${v}</td></tr>`
  ).join("");

  const anaHead = document.getElementById("right-analytic-heading");
  anaHead.textContent = run.isNonElectrode ? "Analytic porous-bed estimates" : "Coupled cell & mechanical estimates";

  const effThick = Math.round(run.echem.effectiveThicknessUm);
  const anaRows = run.isNonElectrode
    ? [
        ["Est. stiffness (Gibson–Ashby)", "Cellular solid scaling from solid fraction", `${run.eGpa.toFixed(2)} GPa`],
        ["Est. permeability (Carman–Kozeny)", `From 3D SSA (${run.ssaInvUm.toFixed(3)} µm⁻¹) & D_eff,Z`, `${run.permUm2.toFixed(2)} µm² (${run.permDarcy.toFixed(2)} D)`]
      ]
    : [
        ["Est. stiffness (Gibson–Ashby)", "Cellular solid scaling from solid fraction", run.porosity >= 0.999 ? "0.00 GPa (all pore)" : `${run.eGpa.toFixed(2)} GPa`],
        ["Salt-depletion fast-charge limit", `${run.echem.shortTitle} (${effThick} µm slab)`, `${run.cLim.toFixed(2)}C (${run.echem.limitingCurrentMaCm2.toFixed(1)} mA/cm²)`]
      ];
  document.getElementById("analytic-table").innerHTML = anaRows.map(([n, h, v]) =>
    `<tr><td><span class="metric-name">${n}</span><span class="metric-hint">${h}</span></td><td class="metric-val">${v}</td></tr>`
  ).join("");

  const disTitle = document.getElementById("right-dis-title");
  const poresDisHead = document.getElementById("pores-dis-heading");
  const poresOvHead = document.getElementById("pores-ov-heading");
  if (run.isNonElectrode) {
    disTitle.textContent = "Through-thickness Z porosity & flux profile";
    if (poresDisHead) poresDisHead.textContent = "Slice-by-slice Z porosity ε(z) & normalized diffusive flux J_z(z)";
    if (poresOvHead) poresOvHead.textContent = "3-axis diffusivity & pore volume breakdown";
  } else {
    disTitle.textContent = `Coupled Newman + Butler–Volmer · ${run.echem.shortTitle}`;
    if (poresDisHead) poresDisHead.textContent = `Galvanostatic rate capability (0.5C–4C) · ${run.echem.shortTitle}`;
    if (poresOvHead) poresOvHead.textContent = "Mid-SOC overpotential waterfall (mV) across C-rates";
  }

  const showXrayRight = state.dispMode === "xray" && state.tab === "slices";
  document.getElementById("right-sim-box").classList.toggle("hidden", showXrayRight);
  document.getElementById("right-xray-box").classList.toggle("hidden", !showXrayRight);
  drawDischargeCanvas(document.getElementById("right-discharge-canvas"), run, state.theme);
}

function render3DTab() {
  if (state.tab !== "view3d" || !state.activeRun) return;
  const info = renderVolume3D(document.getElementById("canvas-3d"), state.activeRun, {
    azDeg: state.az3d,
    elDeg: state.el3d,
    zoom: state.zoom3d,
    clipPct: state.clip3d,
    mode3d: state.mode3d,
    interactiveDrag: state.dragging3d
  });
  document.getElementById("cap-3d-left").textContent = info.isOpenCube
    ? "Analytical open pore channel · straight Z streamlines"
    : `${state.activeRun.label} · 3D DDA ray-cast cutaway`;
  document.getElementById("cap-3d-right").textContent = info.isOpenCube
    ? "100% pore space (0 solid voxels · τ = 1.000)"
    : `${info.voxelCount.toLocaleString()} solid/binder voxels · Az ${Math.round(state.az3d)}° El ${Math.round(state.el3d)}°`;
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
    selR.value = rawOpts.some(([v]) => v === prevR) ? prevR : "oi_ceramic_100";
  } else {
    const runs = state.history;
    if (!runs.length) return;
    const prevL = selL.value, prevR = selR.value;
    const html = runs.map((r) => `<option value="${r.id}">${r.label}</option>`).join("");
    selL.innerHTML = html;
    selR.innerHTML = html;
    selL.value = runs.some((r) => r.id === prevL) ? prevL : runs[0].id;
    selR.value = runs.some((r) => r.id === prevR) ? prevR : runs[runs.length - 1].id;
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
      `${rl.label} · ε = ${(rl.porosity * 100).toFixed(1)}% · τ = ${rl.tau.toFixed(3)} (τ_XY = ${(0.5 * (rl.tauX + rl.tauY)).toFixed(2)}) · D_eff = ${(rl.dEff * 100).toFixed(1)}%`;
    document.getElementById("cmp-right-cap").textContent =
      `${rr.label} · ε = ${(rr.porosity * 100).toFixed(1)}% · τ = ${rr.tau.toFixed(3)} (τ_XY = ${(0.5 * (rr.tauX + rr.tauY)).toFixed(2)}) · D_eff = ${(rr.dEff * 100).toFixed(1)}%`;
    return;
  }

  const kl = document.getElementById("cmp-left-tp").value || "dls_i12_451";
  const kr = document.getElementById("cmp-right-tp").value || "oi_ceramic_100";
  const dl = XCT_DATASETS[kl] || XCT_DATASETS.dls_i12_451;
  const dr = XCT_DATASETS[kr] || XCT_DATASETS.oi_ceramic_100;
  zL.max = String(dl.shape[0] - 1);
  zR.max = String(dr.shape[0] - 1);
  const slL = Math.min(dl.shape[0] - 1, parseInt(zL.value, 10) || Math.floor(dl.shape[0] / 2));
  const slR = Math.min(dr.shape[0] - 1, parseInt(zR.value, 10) || Math.floor(dr.shape[0] / 2));
  const [resL, resR] = await Promise.all([fetchXctSlice(kl, slL), fetchXctSlice(kr, slR)]);
  renderRawXctSlice2D(cl, resL.slice, resL.nx, resL.ny, dl.voxUm, { cmap: "grayscale" });
  renderRawXctSlice2D(cr, resR.slice, resR.nx, resR.ny, dr.voxUm, { cmap: "grayscale" });
  document.getElementById("cmp-left-cap").textContent = `${dl.shortLabel} · XY slice ${slL}/${dl.shape[0] - 1} (${dl.voxUm} µm/px)`;
  document.getElementById("cmp-right-cap").textContent = `${dr.shortLabel} · XY slice ${slR}/${dr.shape[0] - 1} (${dr.voxUm} µm/px)`;
}

function renderPoresAndPlanTabs() {
  if (state.tab === "pores" && state.activeRun) {
    drawDischargeCanvas(document.getElementById("pores-discharge-canvas"), state.activeRun, state.theme);
    drawOverpotentialAndConnectivityCanvas(document.getElementById("pores-conn-canvas"), state.activeRun, state.theme);
  }
  if (state.tab === "plan") {
    const gp = drawPlanGpCanvas(document.getElementById("plan-gp-canvas"), state.history, state.theme);
    state.suggestedKpa = Math.round(gp.suggestedX);
    const banner = document.getElementById("plan-banner");
    if (banner) {
      const bestTxt = gp.bestObsX !== null ? `Current best run: ${Math.round(gp.bestObsX)} kPa (R_cell = ${gp.bestObsY.toFixed(2)}). ` : "";
      banner.textContent = `${bestTxt}Expected Improvement (EI) acquisition recommends scanning/simulating ${state.suggestedKpa} kPa next.`;
    }
  }
}

function renderGuideTab() {
  if (state.tab !== "guide") return;
  const exercises = [
    {
      key: "cube",
      title: "1. Exact solver sanity check: straight-channel open cube",
      desc: "Verifies finite-volume Laplace solver conservation on a 100% open pore cube (32³). Must yield porosity ε = 100.0%, tortuosity τ_X = τ_Y = τ_Z = 1.000, and D_eff = 100.0%.",
      btn: "Run straight-channel check"
    },
    {
      key: "bcc",
      title: "2. Analytical sphere lattice vs Maxwell bound",
      desc: "Generates a periodic Body-Centred Cubic (BCC) sphere array at 78% porosity (64³) and benchmarks numerical 3D tortuosity against Maxwell's dilute-sphere relation τ ≈ 1 + (1 − ε)/2 = 1.11.",
      btn: "Run BCC Maxwell benchmark"
    },
    {
      key: "cathode",
      title: "3. Calendered 3-phase NMC811 + CBD battery cathode",
      desc: "Synthesises a contact-jammed polydisperse NMC811 granular cathode (35% pore, 12% capillary-meniscus nanoporous CBD with D_CBD = 0.18 D_0) and computes Newman + Butler–Volmer overpotentials.",
      btn: "Run 3-phase cathode"
    },
    {
      key: "i12_xct",
      title: "4. Real Diamond Light Source I12 carbon felt XCT (451 kPa)",
      desc: "Streams the polar-deringed synchrotron micro-CT subvolume of compressed PAN carbon felt (64³ @ 3.2 µm/px, ring R² = 0.034) and solves 3-axis anisotropy (τ_Z > τ_XY).",
      btn: "Run real DLS I12 XCT"
    }
  ];
  const wrap = document.getElementById("guide-cards");
  wrap.innerHTML = exercises.map((ex) => {
    const done = state.guideDone[ex.key];
    return `
      <div class="guide-card">
        <div class="guide-head">
          <strong>${ex.title}</strong>
          <span class="badge ${done ? "badge-done" : ""}">${done ? "DONE" : "READY"}</span>
        </div>
        <p>${ex.desc}</p>
        ${done ? `<div class="guide-result">${done} · <a href="#" data-goto-slices="1">Inspect in Slices →</a></div>` : ""}
        <button class="btn btn-primary" data-preset="${ex.key}">${ex.btn}</button>
      </div>
    `;
  }).join("");

  wrap.querySelectorAll("[data-goto-slices]").forEach((a) => {
    a.addEventListener("click", (e) => {
      e.preventDefault();
      switchTab("slices");
    });
  });
  wrap.querySelectorAll("button[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => runGuidePreset(btn.dataset.preset, btn));
  });
}

async function runGuidePreset(key, btn) {
  await withBusyButton(btn, "Solving...", async (onProg) => {
    let run;
    if (key === "cube") {
      document.getElementById("gen-kind").value = "cube";
      document.getElementById("inp-side").value = "32";
      document.getElementById("val-side").textContent = "32³";
      syncGeneratorParameterVisibility();
      run = await runSolverJob({
        id: "preset_cube_32",
        label: "Straight-Channel Test Cube (32³)",
        provenance: "analytical_verification",
        genKind: "cube",
        nz: 32, ny: 32, nx: 32,
        voxUm: 1.0
      }, onProg);
    } else if (key === "bcc") {
      document.getElementById("gen-kind").value = "bcc_spheres";
      document.getElementById("inp-side").value = "64";
      document.getElementById("val-side").textContent = "64³";
      document.getElementById("inp-porosity").value = "78";
      document.getElementById("val-porosity").textContent = "78%";
      syncGeneratorParameterVisibility();
      run = await runSolverJob({
        id: "preset_bcc_64",
        label: "Analytical BCC Sphere Lattice (64³)",
        provenance: "analytical_verification",
        genKind: "bcc_spheres",
        nz: 64, ny: 64, nx: 64,
        porosity: 0.78,
        voxUm: 1.0
      }, onProg);
    } else if (key === "cathode") {
      document.getElementById("gen-kind").value = "cathode";
      document.getElementById("inp-side").value = "64";
      document.getElementById("val-side").textContent = "64³";
      document.getElementById("inp-porosity").value = "35";
      document.getElementById("val-porosity").textContent = "35%";
      document.getElementById("inp-binder").value = "12";
      document.getElementById("val-binder").textContent = "12%";
      document.getElementById("inp-chem").value = "nmc811_li_ion";
      syncGeneratorParameterVisibility();
      run = await runSolverJob({
        id: "preset_cathode_64",
        label: "Calendered NMC + CBD Cathode (64³)",
        provenance: "synthetic_3d_sdf",
        genKind: "cathode",
        nz: 64, ny: 64, nx: 64,
        porosity: 0.35,
        binderFrac: 0.12,
        featureUm: 10.5,
        voxUm: 1.0,
        chemistryKey: "nmc811_li_ion",
        seed: 108
      }, onProg);
    } else {
      const seg = await loadSegmentedFelt451Store();
      run = await runSolverJob({
        id: "preset_i12_451_xct",
        label: "DLS I12 PAN Carbon Felt · 451 kPa XCT (64³)",
        provenance: "benchmark_xct",
        xctKey: "dls_i12_451",
        genKind: "felt",
        phase: seg.phase,
        nz: seg.nz, ny: seg.ny, nx: seg.nx,
        voxUm: seg.voxUm,
        clampingKpa: 451,
        cbdDiffusivity: 0.0,
        chemistryKey: "vanadium_flow_felt"
      }, onProg);
    }
    recordRun(run);
    state.guideDone[key] =
      `ε = ${(run.porosity * 100).toFixed(1)}% · τ = ${run.tau.toFixed(3)} · D_eff = ${(run.dEff * 100).toFixed(1)}% (${run.solveMs} ms)`;
    renderAll();
  });
}

function renderAll() {
  renderSummaryTables();
  renderPrimaryViewport();
  render3DTab();
  renderCompareTab();
  renderPoresAndPlanTabs();
  renderGuideTab();
}

function switchTab(tabName) {
  state.tab = tabName;
  document.querySelectorAll("#top-nav button[data-tab]").forEach((b) =>
    b.classList.toggle("active", b.dataset.tab === tabName)
  );
  ["slices", "view3d", "compare", "pores", "plan", "guide"].forEach((t) => {
    const el = document.getElementById(`pane-${t}`);
    if (el) el.classList.toggle("hidden", t !== tabName);
  });
  if (tabName === "compare") syncCompareSelectors();
  renderAll();
}

function switchSourceMode(mode) {
  state.sourceMode = mode;
  document.querySelectorAll("#source-bar button[data-src]").forEach((b) =>
    b.classList.toggle("active", b.dataset.src === mode)
  );
  document.getElementById("src-generate").classList.toggle("hidden", mode !== "generate");
  document.getElementById("src-xray").classList.toggle("hidden", mode !== "xray");
  document.getElementById("src-upload").classList.toggle("hidden", mode !== "upload");

  if (mode === "xray") {
    state.dispMode = "xray";
    document.querySelectorAll("[data-disp]").forEach((b) => b.classList.toggle("active", b.dataset.disp === "xray"));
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
  // Theme & Intro bar
  document.getElementById("btn-theme").addEventListener("click", () => {
    state.theme = state.theme === "dark" ? "light" : "dark";
    localStorage.setItem("oi_hub_theme", state.theme);
    applyTheme();
    renderAll();
  });
  document.getElementById("btn-open-guide")?.addEventListener("click", () => switchTab("guide"));
  document.getElementById("btn-dismiss-intro")?.addEventListener("click", () => {
    document.getElementById("intro-bar").classList.add("hidden");
  });

  // Top nav tabs
  document.querySelectorAll("#top-nav button[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Source mode selector
  document.querySelectorAll("#source-bar button[data-src]").forEach((btn) => {
    btn.addEventListener("click", () => switchSourceMode(btn.dataset.src));
  });

  // Generator controls
  document.getElementById("gen-kind").addEventListener("change", () => {
    syncGeneratorParameterVisibility();
    runActiveGenerator();
  });
  document.getElementById("inp-side").addEventListener("input", (e) => {
    document.getElementById("val-side").textContent = `${e.target.value}³`;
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
  document.getElementById("inp-porosity").addEventListener("input", (e) => {
    document.getElementById("val-porosity").textContent = `${e.target.value}%`;
  });
  document.getElementById("inp-feature").addEventListener("input", (e) => {
    document.getElementById("val-feature").textContent = `${parseFloat(e.target.value).toFixed(1)} µm`;
  });
  document.getElementById("inp-binder").addEventListener("input", (e) => {
    document.getElementById("val-binder").textContent = `${parseFloat(e.target.value).toFixed(1)}%`;
  });
  document.getElementById("inp-chem").addEventListener("change", () => runActiveGenerator());
  document.getElementById("btn-run-gen").addEventListener("click", (e) => runActiveGenerator(e.currentTarget));

  document.getElementById("btn-sweep-5").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    document.getElementById("gen-kind").value = "felt";
    syncGeneratorParameterVisibility();
    const side = parseInt(document.getElementById("inp-side").value, 10) || 64;
    const seed = parseInt(document.getElementById("inp-seed").value, 10) || 42;
    const loads = [45, 130, 195, 310, 451];
    await withBusyButton(btn, "Sweeping 5 loads...", async (onProg) => {
      for (let i = 0; i < loads.length; i++) {
        const kv = loads[i];
        onProg(`Solving ${kv} kPa (${i + 1}/5)...`);
        const r = await runSolverJob({
          id: `sweep_felt_${side}_${kv}_${seed}`,
          label: `PAN Carbon Felt (${kv} kPa, 3D SDF)`,
          provenance: "synthetic_3d_sdf",
          genKind: "felt",
          nz: side, ny: side, nx: side,
          voxUm: 2.0,
          clampingKpa: kv,
          porosity: 0.86,
          featureUm: parseFloat(document.getElementById("inp-feature").value) || 9.6,
          binderFrac: (parseFloat(document.getElementById("inp-binder").value) || 4.5) / 100.0,
          chemistryKey: "vanadium_flow_felt",
          seed
        });
        recordRun(r);
      }
      renderAll();
    });
  });

  // Real XCT controls
  document.getElementById("xray-ds").addEventListener("change", async () => {
    await syncXrayControlsToDataset();
    state.dispMode = "xray";
    document.querySelectorAll("[data-disp]").forEach((b) => b.classList.toggle("active", b.dataset.disp === "xray"));
    renderPrimaryViewport();
    renderSummaryTables();
  });
  document.getElementById("inp-xray-z").addEventListener("input", (e) => {
    const ds = XCT_DATASETS[document.getElementById("xray-ds").value] || XCT_DATASETS.dls_i12_451;
    document.getElementById("val-xray-z").textContent = `${e.target.value} / ${ds.shape[0] - 1}`;
    renderPrimaryViewport();
  });
  document.getElementById("xray-cmap").addEventListener("change", () => renderPrimaryViewport());
  document.getElementById("inp-roi-cx").addEventListener("input", (e) => {
    document.getElementById("val-roi-cx").textContent = `x = ${e.target.value} px`;
    renderPrimaryViewport();
  });
  document.getElementById("inp-roi-cy").addEventListener("input", (e) => {
    document.getElementById("val-roi-cy").textContent = `y = ${e.target.value} px`;
    renderPrimaryViewport();
  });
  document.getElementById("inp-roi-side").addEventListener("change", () => renderPrimaryViewport());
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
    const voxUm = Math.max(0.05, parseFloat(document.getElementById("inp-upload-vox").value) || 1.5);
    const phase = new Uint8Array(p.u8Norm.length);
    if (p.isLabelMap) {
      for (let i = 0; i < p.vals.length; i++) phase[i] = Math.max(0, Math.min(2, Math.round(p.vals[i])));
    } else {
      for (let i = 0; i < p.u8Norm.length; i++) phase[i] = p.u8Norm[i] > thr ? 1 : 0;
    }
    await withBusyButton(e.currentTarget, "Solving upload...", async (onProg) => {
      const run = await runSolverJob({
        id: `upload_${p.fileName}_${thr}`,
        label: `Uploaded ${p.fileName}`,
        provenance: "user_upload",
        genKind: "upload",
        phase,
        nz: p.nz, ny: p.ny, nx: p.nx,
        voxUm,
        cbdDiffusivity: p.isLabelMap ? 0.18 : 0.0,
        chemistryKey: document.getElementById("inp-chem").value
      }, onProg);
      recordRun(run);
      state.dispMode = "sim";
      document.querySelectorAll("[data-disp]").forEach((b) => b.classList.toggle("active", b.dataset.disp === "sim"));
      renderAll();
    });
  });

  // Slices viewport controls & cursor hover probe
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
    btn.addEventListener("click", () => {
      state.layerMode = btn.dataset.layer;
      document.querySelectorAll("[data-layer]").forEach((b) => b.classList.toggle("active", b === btn));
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
  sliceCanvas.addEventListener("mousemove", (ev) => {
    const hit = state.lastSliceHit;
    if (!hit) return;
    const rect = sliceCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    if (mx < hit.dx || mx >= hit.dx + hit.dw || my < hit.dy || my >= hit.dy + hit.dh) {
      probeEl.textContent = "Hover micrograph to inspect physical coordinates & local PDE values";
      return;
    }
    const cIdx = Math.min(hit.pw - 1, Math.max(0, Math.floor(((mx - hit.dx) / hit.dw) * hit.pw)));
    const rIdx = Math.min(hit.ph - 1, Math.max(0, Math.floor(((my - hit.dy) / hit.dh) * hit.ph)));
    const i2 = rIdx * hit.pw + cIdx;
    if (hit.sliceU8) {
      probeEl.textContent =
        `(${(cIdx * hit.voxUm).toFixed(1)}, ${(rIdx * hit.voxUm).toFixed(1)}) µm · Voxel [${cIdx}, ${rIdx}] · Intensity = ${hit.sliceU8[i2]} / 255`;
      return;
    }
    const pNames = ["Pore (0)", "Solid (1)", "Binder/Coating (2)"];
    const p = hit.phase2d[i2];
    probeEl.textContent =
      `(${(cIdx * hit.voxUm).toFixed(1)}, ${(rIdx * hit.voxUm).toFixed(1)}) µm · ${pNames[p] || "Solid"} · φ = ${hit.phi2d[i2].toFixed(3)} · |J/J₀| = ${hit.flux2d[i2].toFixed(2)}`;
  });

  // 3D View interactive mouse orbit + zoom + cutaway controls
  const c3d = document.getElementById("canvas-3d");
  c3d.addEventListener("pointerdown", (ev) => {
    state.dragging3d = true;
    state.dragLastX = ev.clientX;
    state.dragLastY = ev.clientY;
    c3d.setPointerCapture(ev.pointerId);
  });
  c3d.addEventListener("pointermove", (ev) => {
    if (!state.dragging3d) return;
    const dx = ev.clientX - state.dragLastX;
    const dy = ev.clientY - state.dragLastY;
    state.dragLastX = ev.clientX;
    state.dragLastY = ev.clientY;
    state.az3d = (state.az3d - dx * 0.55 + 360) % 360;
    state.el3d = Math.max(-70, Math.min(70, state.el3d + dy * 0.45));
    document.getElementById("inp-3d-angle").value = String(Math.round(state.az3d));
    document.getElementById("val-3d-angle").textContent = `${Math.round(state.az3d)}°`;
    render3DTab();
  });
  const endDrag3D = () => {
    if (!state.dragging3d) return;
    state.dragging3d = false;
    render3DTab();
  };
  c3d.addEventListener("pointerup", endDrag3D);
  c3d.addEventListener("pointercancel", endDrag3D);
  c3d.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    state.zoom3d = Math.max(0.6, Math.min(2.2, state.zoom3d * (ev.deltaY < 0 ? 1.09 : 0.92)));
    render3DTab();
  }, { passive: false });

  document.getElementById("inp-3d-angle").addEventListener("input", (e) => {
    state.az3d = parseFloat(e.target.value) || 0;
    document.getElementById("val-3d-angle").textContent = `${Math.round(state.az3d)}°`;
    render3DTab();
  });
  document.getElementById("inp-3d-clip").addEventListener("input", (e) => {
    state.clip3d = parseInt(e.target.value, 10) || 100;
    document.getElementById("val-3d-clip").textContent = `${state.clip3d}%`;
    render3DTab();
  });
  document.querySelectorAll("[data-mode3d]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode3d = btn.dataset.mode3d;
      document.querySelectorAll("[data-mode3d]").forEach((b) => b.classList.toggle("active", b === btn));
      render3DTab();
    });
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
  document.getElementById("chk-cmp-link").addEventListener("change", () => {});
  document.getElementById("cmp-left-z").addEventListener("input", (e) => {
    if (document.getElementById("chk-cmp-link").checked) {
      document.getElementById("cmp-right-z").value = e.target.value;
      renderCompareTab();
    }
  });

  // Plan Scans closed-loop EI button
  document.getElementById("btn-run-suggested")?.addEventListener("click", async (e) => {
    const kv = state.suggestedKpa || 195;
    document.getElementById("inp-kpa").value = String(kv);
    document.getElementById("val-kpa").textContent = `${kv} kPa`;
    document.getElementById("gen-kind").value = "felt";
    syncGeneratorParameterVisibility();
    await runActiveGenerator(e.currentTarget);
  });

  // Python / HPC Script modal & BPX JSON export
  const modal = document.getElementById("python-modal");
  document.getElementById("btn-python-modal").addEventListener("click", () => {
    if (!state.activeRun) return;
    document.getElementById("python-code-box").value = buildPythonReproduceScript(state.activeRun);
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

  document.getElementById("btn-export-json").addEventListener("click", () => {
    if (!state.activeRun) return;
    const blob = new Blob([buildBpxJson(state.activeRun)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `openimpala_bpx_${state.activeRun.id}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  });

  window.addEventListener("resize", () => renderAll());
}

async function boot() {
  applyTheme();
  initWorker();
  syncGeneratorParameterVisibility();
  await syncXrayControlsToDataset();
  bindEvents();

  // Solve the primary 195 kPa sweet-spot PAN carbon felt at 64^3 so page boot is sub-2-second
  const bootRun = await runSolverJob({
    id: "boot_felt_64_195",
    label: "PAN Carbon Felt (195 kPa, 3D SDF)",
    provenance: "synthetic_3d_sdf",
    genKind: "felt",
    nz: 64, ny: 64, nx: 64,
    voxUm: 2.0,
    clampingKpa: 195,
    porosity: 0.86,
    featureUm: 9.6,
    binderFrac: 0.045,
    chemistryKey: "vanadium_flow_felt",
    seed: 42
  });
  recordRun(bootRun);
  const sl = document.getElementById("inp-sim-slice");
  sl.max = "63";
  sl.value = "32";
  renderAll();
}

boot();
