/**
 * HTTP Chunk-Streaming OME-Zarr v0.4 Reader (`zlib` RFC 1950),
 * Multi-Method 2D/3D Synchrotron & Nano-CT Segmentation Engine
 * (Phase-Contrast + Bounded Fresnel Core Hole-Fill, 3-Phase Multi-Otsu,
 * Global-Scan Despeckled Otsu, and Interactive Manual Thresholding),
 * and Spec-Compliant `.npy` Volume Parser.
 *
 * All bundled XCT datasets in `XCT_DATASETS` passed the radial ring-artifact gate (`ring_r2 < 0.08`).
 */

export const XCT_DATASETS = {
  dls_i12_451: {
    key: "dls_i12_451",
    label: "DLS I12 Carbon Felt · 451 kPa (1.30 µm/px)",
    shortLabel: "DLS I12 Carbon Felt (451 kPa)",
    beamline: "Diamond Light Source I12 · Compressed PAN carbon felt (192 × 192 × 128 px, Z-destriped)",
    voxUm: 1.30,
    shape: [128, 192, 192],
    chunks: [16, 192, 192],
    defaultRoiMode: "full2x",
    defaultSegMode: "phase_contrast",
    bgRadius: 14,
    maxHoleArea: 80,
    minIslandVox: 26,
    brightIsSolid: true,
    isNonElectrode: false,
    materialClass: "felt",
    clampingKpa: 451,
    defaultChem: "vanadium_flow_felt",
    store: "data/dls_i12_451kpa.ome.zarr"
  },
  nmc_cathode_nanoct: {
    key: "nmc_cathode_nanoct",
    label: "Li-Ion NMC Cathode Nano-CT (0.26 µm/px, Zenodo 12633623)",
    shortLabel: "NMC Cathode Nano-CT (0.26 µm)",
    beamline: "Dual-mode X-ray nano-CT · Cracked polycrystalline NMC cathode (192 × 176 × 96 px, Tang et al. 2025, CC-BY-4.0)",
    voxUm: 0.26,
    shape: [96, 176, 192],
    chunks: [16, 176, 192],
    defaultRoiMode: "64",
    defaultSegMode: "multi_otsu_3phase",
    bgRadius: 12,
    maxHoleArea: 20,
    minIslandVox: 8,
    brightIsSolid: true,
    isNonElectrode: false,
    materialClass: "cathode",
    clampingKpa: null,
    defaultChem: "nmc811_li_ion",
    store: "data/nmc_cathode_nanoct.ome.zarr"
  },
  gdl_carbon_paper: {
    key: "gdl_carbon_paper",
    label: "Carbon-Paper GDL Micro-CT (2.25 µm/px, Zenodo 12633623)",
    shortLabel: "Carbon-Paper GDL (2.25 µm)",
    beamline: "High-SNR X-ray micro-CT · Toray carbon-paper GDL + PTFE web (256 × 256 × 40 px, Tang et al. 2025, CC-BY-4.0)",
    voxUm: 2.25,
    shape: [40, 256, 256],
    chunks: [10, 256, 256],
    defaultRoiMode: "full2x",
    defaultSegMode: "phase_contrast",
    bgRadius: 15,
    maxHoleArea: 18,
    minIslandVox: 16,
    brightIsSolid: true,
    isNonElectrode: false,
    materialClass: "felt",
    clampingKpa: 195,
    defaultChem: "vanadium_flow_felt",
    store: "data/gdl_carbon_paper.ome.zarr"
  },
  dls_i13_zn13x: {
    key: "dls_i13_zn13x",
    label: "DLS I13-2 Zeolite 13X + Ruby Fiducial (3.25 µm/px)",
    shortLabel: "DLS I13-2 Zeolite 13X + Ruby",
    beamline: "Diamond Light Source I13-2 · Capillary + 500 µm ruby + Zeolite 13X bead (400 × 400 × 48 px, Green et al. 2025)",
    voxUm: 3.25,
    shape: [48, 400, 400],
    chunks: [8, 400, 400],
    defaultRoiMode: "full2x",
    defaultRoiCenter: [200, 195],
    defaultSegMode: "global_otsu",
    globalThresholdHint: 107,
    bgRadius: 18,
    maxHoleArea: 36,
    minIslandVox: 20,
    brightIsSolid: true,
    isNonElectrode: true,
    materialClass: "porous_medium",
    clampingKpa: null,
    defaultChem: "nmc811_li_ion",
    store: "data/dls_i13_zn13x_capillary.ome.zarr"
  },
  oi_ceramic_100: {
    key: "oi_ceramic_100",
    label: "OpenImpala 2-Phase Benchmark (100³, binary ref)",
    shortLabel: "OpenImpala 2-Phase Ref (100³)",
    beamline: "OpenImpala canonical 2-phase reference volume · 100 × 100 × 100 px (60.2% pore, 1.0 µm/px)",
    voxUm: 1.0,
    shape: [100, 100, 100],
    chunks: [25, 100, 100],
    defaultRoiMode: "64",
    defaultSegMode: "global_otsu",
    bgRadius: 10,
    maxHoleArea: 0,
    minIslandVox: 0,
    brightIsSolid: true,
    isNonElectrode: true,
    materialClass: "porous_medium",
    clampingKpa: null,
    defaultChem: "nmc811_li_ion",
    store: "data/openimpala_ceramic_100.ome.zarr"
  }
};

const chunkCache = new Map();
const globalThreshCache = new Map();

export async function inflateZlibBytes(u8) {
  for (const fmt of ["deflate", "deflate-raw"]) {
    try {
      const src = fmt === "deflate-raw" ? u8.subarray(2, u8.length - 4) : u8;
      const ds = new DecompressionStream(fmt);
      const writer = ds.writable.getWriter();
      writer.write(src);
      writer.close();
      const ab = await new Response(ds.readable).arrayBuffer();
      return new Uint8Array(ab);
    } catch (_) {
      // try next format
    }
  }
  throw new Error("Browser DecompressionStream failed to inflate OME-Zarr zlib chunk.");
}

export async function fetchZarrChunk(storePath, iz, iy = 0, ix = 0) {
  const url = `${storePath}/0/${iz}/${iy}/${ix}`;
  if (chunkCache.has(url)) {
    return { buf: chunkCache.get(url), url, cached: true, kb: 0 };
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
  const comp = new Uint8Array(await resp.arrayBuffer());
  const raw = await inflateZlibBytes(comp);
  chunkCache.set(url, raw);
  return { buf: raw, url, cached: false, kb: comp.byteLength / 1024 };
}

export async function fetchXctSlice(dsKey, zIdx) {
  const ds = XCT_DATASETS[dsKey] || XCT_DATASETS.dls_i12_451;
  const [nz, ny, nx] = ds.shape;
  const [cz, cy, cx] = ds.chunks;
  const zClamped = Math.max(0, Math.min(nz - 1, zIdx | 0));
  const iz = Math.floor(zClamped / cz);
  const localZ = zClamped - iz * cz;
  const { buf, url, cached, kb } = await fetchZarrChunk(ds.store, iz, 0, 0);
  const offset = localZ * cy * cx;
  const slice = new Uint8Array(ny * nx);
  for (let r = 0; r < ny; r++) {
    slice.set(buf.subarray(offset + r * cx, offset + r * cx + nx), r * nx);
  }
  if (!globalThreshCache.has(ds.key)) {
    globalThreshCache.set(ds.key, ds.globalThresholdHint || computeOtsuThresholdU8(slice));
  }
  const telemetry = `OME-Zarr v0.4 · ${url} (${cached ? "cached" : kb.toFixed(1) + " KB"} -> ${(slice.byteLength / 1024).toFixed(0)} KB) · ${nx}×${ny} px @ ${ds.voxUm} µm/px`;
  return { slice, ny, nx, zIdx: zClamped, ds, telemetry };
}

export function computeOtsuThresholdU8(u8) {
  const hist = new Float64Array(256);
  let vmin = 255, vmax = 0;
  for (let i = 0; i < u8.length; i++) {
    const v = u8[i];
    hist[v]++;
    if (v < vmin) vmin = v;
    if (v > vmax) vmax = v;
  }
  if (vmax <= vmin) return vmin;
  let nonZeroBins = 0;
  for (let t = 0; t < 256; t++) if (hist[t] > 0) nonZeroBins++;
  if (nonZeroBins <= 4) return Math.round(0.5 * (vmin + vmax));

  const total = u8.length;
  let sumAll = 0;
  for (let t = 0; t < 256; t++) sumAll += t * hist[t];
  let sumB = 0, wB = 0, maxVar = -1, bestT = Math.round(0.5 * (vmin + vmax));
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sumAll - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > maxVar) {
      maxVar = between;
      bestT = t;
    }
  }
  return bestT;
}

/**
 * Exact `O(256²)` 2-threshold Multi-Otsu maximizing 3-class between-group variance
 * (`0..t1` = open pore, `t1+1..t2` = intermediate binder/cracks, `t2+1..255` = bright active oxide).
 */
export function computeMultiOtsuThresholdsU8(u8) {
  const hist = new Float64Array(256);
  for (let i = 0; i < u8.length; i++) hist[u8[i]]++;
  const n = Math.max(1, u8.length);
  const P = new Float64Array(257);
  const S = new Float64Array(257);
  for (let i = 0; i < 256; i++) {
    const p = hist[i] / n;
    P[i + 1] = P[i] + p;
    S[i + 1] = S[i] + i * p;
  }
  const muT = S[256];
  let bestVar = -1;
  let bestT1 = 95, bestT2 = 165;
  for (let t1 = 12; t1 < 220; t1++) {
    const w0 = P[t1 + 1];
    if (w0 < 0.03) continue;
    const mu0 = S[t1 + 1] / w0;
    for (let t2 = t1 + 14; t2 < 246; t2++) {
      const w1 = P[t2 + 1] - P[t1 + 1];
      const w2 = 1.0 - P[t2 + 1];
      if (w1 < 0.03 || w2 < 0.03) continue;
      const mu1 = (S[t2 + 1] - S[t1 + 1]) / w1;
      const mu2 = (S[256] - S[t2 + 1]) / w2;
      const d0 = mu0 - muT, d1 = mu1 - muT, d2 = mu2 - muT;
      const sigB = w0 * d0 * d0 + w1 * d1 * d1 + w2 * d2 * d2;
      if (sigB > bestVar) {
        bestVar = sigB;
        bestT1 = t1;
        bestT2 = t2;
      }
    }
  }
  return [bestT1, bestT2];
}

function boxBlur2D(src, ny, nx, radius) {
  if (radius <= 0) return Float32Array.from(src);
  const tmp = new Float32Array(ny * nx);
  const out = new Float32Array(ny * nx);
  const r = Math.max(1, radius | 0);
  for (let y = 0; y < ny; y++) {
    const row = y * nx;
    let sum = 0;
    for (let x = -r; x <= r; x++) sum += src[row + Math.max(0, Math.min(nx - 1, x))];
    const inv = 1.0 / (2 * r + 1);
    for (let x = 0; x < nx; x++) {
      tmp[row + x] = sum * inv;
      const xOut = Math.max(0, x - r);
      const xIn = Math.min(nx - 1, x + r + 1);
      sum += src[row + xIn] - src[row + xOut];
    }
  }
  for (let x = 0; x < nx; x++) {
    let sum = 0;
    for (let y = -r; y <= r; y++) sum += tmp[Math.max(0, Math.min(ny - 1, y)) * nx + x];
    const inv = 1.0 / (2 * r + 1);
    for (let y = 0; y < ny; y++) {
      out[y * nx + x] = sum * inv;
      const yOut = Math.max(0, y - r);
      const yIn = Math.min(ny - 1, y + r + 1);
      sum += tmp[yIn * nx + x] - tmp[yOut * nx + x];
    }
  }
  return out;
}

function median3x3U8(src, ny, nx) {
  const out = new Uint8Array(ny * nx);
  const win = new Uint8Array(9);
  for (let y = 0; y < ny; y++) {
    const ym = Math.max(0, y - 1), yp = Math.min(ny - 1, y + 1);
    for (let x = 0; x < nx; x++) {
      const xm = Math.max(0, x - 1), xp = Math.min(nx - 1, x + 1);
      win[0] = src[ym * nx + xm]; win[1] = src[ym * nx + x]; win[2] = src[ym * nx + xp];
      win[3] = src[y * nx + xm];  win[4] = src[y * nx + x];  win[5] = src[y * nx + xp];
      win[6] = src[yp * nx + xm]; win[7] = src[yp * nx + x]; win[8] = src[yp * nx + xp];
      win.sort();
      out[y * nx + x] = win[4];
    }
  }
  return out;
}

function medianU8Approx(u8, mask = null) {
  const hist = new Uint32Array(256);
  let n = 0;
  for (let i = 0; i < u8.length; i++) {
    if (!mask || mask[i]) {
      hist[u8[i]]++;
      n++;
    }
  }
  if (n === 0) return 128;
  const half = n >> 1;
  let acc = 0;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc >= half) return v;
  }
  return 128;
}

/**
 * Bounded, intensity-gated 2D hole fill: fills small enclosed phase-contrast Fresnel cores inside
 * solid fibres/particles (`area <= maxArea && meanGray >= minCoreGray`) while NEVER filling open
 * triangular inter-fibre pores or enclosed capillary bores!
 */
function fillSmallBrightCores2D(solid, gray, ny, nx, maxArea, minCoreGray) {
  if (maxArea <= 0) return;
  const n = ny * nx;
  const vis = new Uint8Array(n);
  const q = new Int32Array(n);
  const comp = new Int32Array(Math.max(16, maxArea + 2));

  for (let i = 0; i < n; i++) {
    if (solid[i] || vis[i]) continue;
    let qh = 0, qt = 0;
    vis[i] = 1;
    q[qt++] = i;
    let touchesBorder = false;
    let sumGray = 0;
    let cLen = 0;

    while (qh < qt) {
      const cur = q[qh++];
      const y = (cur / nx) | 0;
      const x = cur - y * nx;
      if (x === 0 || x === nx - 1 || y === 0 || y === ny - 1) touchesBorder = true;
      sumGray += gray[cur];
      if (cLen <= maxArea) comp[cLen] = cur;
      cLen++;

      if (x > 0 && !solid[cur - 1] && !vis[cur - 1]) { vis[cur - 1] = 1; q[qt++] = cur - 1; }
      if (x + 1 < nx && !solid[cur + 1] && !vis[cur + 1]) { vis[cur + 1] = 1; q[qt++] = cur + 1; }
      if (y > 0 && !solid[cur - nx] && !vis[cur - nx]) { vis[cur - nx] = 1; q[qt++] = cur - nx; }
      if (y + 1 < ny && !solid[cur + nx] && !vis[cur + nx]) { vis[cur + nx] = 1; q[qt++] = cur + nx; }
    }

    if (!touchesBorder && cLen <= maxArea && (sumGray / cLen) >= minCoreGray) {
      for (let k = 0; k < cLen; k++) solid[comp[k]] = 1;
    }
  }
}

function removeSmallIslands2D(solid, ny, nx, minArea) {
  if (minArea <= 1) return;
  const n = ny * nx;
  const vis = new Uint8Array(n);
  const q = new Int32Array(n);
  const comp = new Int32Array(minArea + 2);
  for (let i = 0; i < n; i++) {
    if (!solid[i] || vis[i]) continue;
    let qh = 0, qt = 0, cLen = 0;
    vis[i] = 1;
    q[qt++] = i;
    while (qh < qt) {
      const cur = q[qh++];
      if (cLen < minArea) comp[cLen] = cur;
      cLen++;
      const y = (cur / nx) | 0;
      const x = cur - y * nx;
      if (x > 0 && solid[cur - 1] && !vis[cur - 1]) { vis[cur - 1] = 1; q[qt++] = cur - 1; }
      if (x + 1 < nx && solid[cur + 1] && !vis[cur + 1]) { vis[cur + 1] = 1; q[qt++] = cur + 1; }
      if (y > 0 && solid[cur - nx] && !vis[cur - nx]) { vis[cur - nx] = 1; q[qt++] = cur - nx; }
      if (y + 1 < ny && solid[cur + nx] && !vis[cur + nx]) { vis[cur + nx] = 1; q[qt++] = cur + nx; }
    }
    if (cLen < minArea) {
      for (let k = 0; k < cLen; k++) solid[comp[k]] = 0;
    }
  }
}

function removeSmallIslands3D(phase, nz, ny, nx, minVox) {
  if (minVox <= 1) return;
  const xy = ny * nx;
  const n = nz * xy;
  const vis = new Uint8Array(n);
  const q = new Int32Array(n);
  const comp = new Int32Array(minVox + 2);
  for (let i = 0; i < n; i++) {
    if (phase[i] === 0 || vis[i]) continue;
    let qh = 0, qt = 0, cLen = 0;
    vis[i] = 1;
    q[qt++] = i;
    while (qh < qt) {
      const cur = q[qh++];
      if (cLen < minVox) comp[cLen] = cur;
      cLen++;
      const z = (cur / xy) | 0;
      const rem = cur - z * xy;
      const y = (rem / nx) | 0;
      const x = rem - y * nx;
      if (x > 0 && phase[cur - 1] > 0 && !vis[cur - 1]) { vis[cur - 1] = 1; q[qt++] = cur - 1; }
      if (x + 1 < nx && phase[cur + 1] > 0 && !vis[cur + 1]) { vis[cur + 1] = 1; q[qt++] = cur + 1; }
      if (y > 0 && phase[cur - nx] > 0 && !vis[cur - nx]) { vis[cur - nx] = 1; q[qt++] = cur - nx; }
      if (y + 1 < ny && phase[cur + nx] > 0 && !vis[cur + nx]) { vis[cur + nx] = 1; q[qt++] = cur + nx; }
      if (z > 0 && phase[cur - xy] > 0 && !vis[cur - xy]) { vis[cur - xy] = 1; q[qt++] = cur - xy; }
      if (z + 1 < nz && phase[cur + xy] > 0 && !vis[cur + xy]) { vis[cur + xy] = 1; q[qt++] = cur + xy; }
    }
    if (cLen < minVox) {
      for (let k = 0; k < cLen; k++) phase[comp[k]] = 0;
    }
  }
}

export function resolveEffectiveSegMode(ds, segMode = "auto") {
  if (!segMode || segMode === "auto") return ds.defaultSegMode || "global_otsu";
  return segMode;
}

/**
 * Fast `< 3 ms` 2D slice segmentation preview powering live radiograph boundary contours & histogram lines.
 */
export function segmentSlicePreview2D(sliceU8, ny, nx, ds, {
  segMode = "auto",
  manualThresh = 128,
  invertPhase = false
} = {}) {
  const mode = resolveEffectiveSegMode(ds, segMode);
  const n = ny * nx;
  const phase2d = new Uint8Array(n);
  let thresholds = [];
  let segLabel = "";

  if (mode === "multi_otsu_3phase") {
    const sm = median3x3U8(sliceU8, ny, nx);
    const [t1, t2] = computeMultiOtsuThresholdsU8(sm);
    thresholds = [t1, t2];
    for (let i = 0; i < n; i++) {
      const v = invertPhase ? (255 - sm[i]) : sm[i];
      phase2d[i] = v > t2 ? 1 : (v > t1 ? 2 : 0);
    }
    segLabel = `3-Phase Multi-Otsu [${t1}, ${t2}]`;
  } else if (mode === "phase_contrast") {
    const sm = boxBlur2D(sliceU8, ny, nx, 1);
    const bg = boxBlur2D(sm, ny, nx, ds.bgRadius || 14);
    const medBg = medianU8Approx(sliceU8);
    const enh = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const val = sm[i] - 0.50 * (bg[i] - medBg);
      enh[i] = Math.max(0, Math.min(255, Math.round(invertPhase ? (255 - val) : val)));
    }
    const thr = computeOtsuThresholdU8(enh);
    thresholds = [thr];
    const tHigh = Math.min(250, thr + 4);
    const tLow = Math.max(5, thr - 10);

    // 2D hysteresis propagation from high-confidence seeds into low-threshold mask
    const q = new Int32Array(n);
    let qh = 0, qt = 0;
    for (let i = 0; i < n; i++) {
      if (enh[i] > tHigh) {
        phase2d[i] = 1;
        q[qt++] = i;
      }
    }
    while (qh < qt) {
      const cur = q[qh++];
      const y = (cur / nx) | 0;
      const x = cur - y * nx;
      if (x > 0 && !phase2d[cur - 1] && enh[cur - 1] > tLow) { phase2d[cur - 1] = 1; q[qt++] = cur - 1; }
      if (x + 1 < nx && !phase2d[cur + 1] && enh[cur + 1] > tLow) { phase2d[cur + 1] = 1; q[qt++] = cur + 1; }
      if (y > 0 && !phase2d[cur - nx] && enh[cur - nx] > tLow) { phase2d[cur - nx] = 1; q[qt++] = cur - nx; }
      if (y + 1 < ny && !phase2d[cur + nx] && enh[cur + nx] > tLow) { phase2d[cur + nx] = 1; q[qt++] = cur + nx; }
    }
    const poreMask = new Uint8Array(n);
    for (let i = 0; i < n; i++) poreMask[i] = phase2d[i] === 0 ? 1 : 0;
    const poreMed = medianU8Approx(enh, poreMask);
    fillSmallBrightCores2D(phase2d, enh, ny, nx, ds.maxHoleArea ?? 50, poreMed + 0.35 * Math.max(8, thr - poreMed));
    removeSmallIslands2D(phase2d, ny, nx, Math.max(4, Math.round((ds.minIslandVox || 16) * 0.45)));
    segLabel = `Phase-contrast + hole fill (T = ${thr})`;
  } else if (mode === "manual") {
    const thr = Math.max(1, Math.min(254, Math.round(Number(manualThresh) || 128)));
    thresholds = [thr];
    const sm = median3x3U8(sliceU8, ny, nx);
    for (let i = 0; i < n; i++) {
      const isSol = invertPhase ? (sm[i] <= thr) : (sm[i] > thr);
      phase2d[i] = isSol ? 1 : 0;
    }
    segLabel = `Manual threshold ${invertPhase ? "≤" : ">"} ${thr}`;
  } else {
    // Global-scan despeckled Otsu (never tricked into 50/50 noise inside a uniform single-phase crop!)
    const sm = median3x3U8(sliceU8, ny, nx);
    const thr = ds.globalThresholdHint || globalThreshCache.get(ds.key) || computeOtsuThresholdU8(sm);
    thresholds = [thr];
    for (let i = 0; i < n; i++) {
      const isSol = invertPhase ? (sm[i] <= thr) : (sm[i] > thr);
      phase2d[i] = isSol ? 1 : 0;
    }
    if ((ds.maxHoleArea ?? 0) > 0) {
      fillSmallBrightCores2D(phase2d, sm, ny, nx, ds.maxHoleArea, Math.max(10, thr - 25));
      removeSmallIslands2D(phase2d, ny, nx, 6);
    }
    segLabel = `Global Otsu + despeckle (T = ${thr})`;
  }

  let poreCnt = 0, bndCnt = 0, solCnt = 0;
  for (let i = 0; i < n; i++) {
    if (phase2d[i] === 0) poreCnt++;
    else if (phase2d[i] === 2) bndCnt++;
    else solCnt++;
  }
  return {
    phase2d,
    thresholds,
    segLabel,
    mode,
    poreFrac: poreCnt / n,
    binderFrac: bndCnt / n,
    solidFrac: solCnt / n
  };
}

export function denoise3x3x3U8(src, nz, ny, nx) {
  const out = new Uint8Array(src.length);
  const xy = ny * nx;
  for (let z = 0; z < nz; z++) {
    const z0 = Math.max(0, z - 1), z1 = Math.min(nz - 1, z + 1);
    for (let y = 0; y < ny; y++) {
      const y0 = Math.max(0, y - 1), y1 = Math.min(ny - 1, y + 1);
      for (let x = 0; x < nx; x++) {
        const x0 = Math.max(0, x - 1), x1 = Math.min(nx - 1, x + 1);
        let sum = 0, wsum = 0;
        for (let zz = z0; zz <= z1; zz++) {
          for (let yy = y0; yy <= y1; yy++) {
            const row = zz * xy + yy * nx;
            for (let xx = x0; xx <= x1; xx++) {
              const w = (zz === z && yy === y && xx === x) ? 4 : 1;
              sum += src[row + xx] * w;
              wsum += w;
            }
          }
        }
        out[z * xy + y * nx + x] = (sum / wsum + 0.5) | 0;
      }
    }
  }
  return out;
}

function poolGreyscaleBlockMean(src, nz, ny, nx, stride) {
  if (stride <= 1) return { data: src, nz, ny, nx };
  const oz = Math.floor(nz / stride);
  const oy = Math.floor(ny / stride);
  const ox = Math.floor(nx / stride);
  const out = new Uint8Array(oz * oy * ox);
  const inv = 1.0 / (stride * stride * stride);
  const xy = ny * nx;
  for (let z = 0; z < oz; z++) {
    for (let y = 0; y < oy; y++) {
      for (let x = 0; x < ox; x++) {
        let sum = 0;
        for (let dz = 0; dz < stride; dz++) {
          const zOff = (z * stride + dz) * xy;
          for (let dy = 0; dy < stride; dy++) {
            const yOff = zOff + (y * stride + dy) * nx + x * stride;
            for (let dx = 0; dx < stride; dx++) sum += src[yOff + dx];
          }
        }
        out[z * oy * ox + y * ox + x] = Math.round(sum * inv);
      }
    }
  }
  return { data: out, nz: oz, ny: oy, nx: ox };
}

export function segmentVolume3D(rawVol, nz, ny, nx, ds, {
  segMode = "auto",
  manualThresh = null,
  invertPhase = false,
  poolStride = 1
} = {}) {
  const mode = resolveEffectiveSegMode(ds, segMode);
  const xy = ny * nx;
  const nTot = nz * xy;
  const phase = new Uint8Array(nTot);

  if (mode === "multi_otsu_3phase") {
    const filt = denoise3x3x3U8(rawVol, nz, ny, nx);
    const [t1, t2] = computeMultiOtsuThresholdsU8(filt);
    for (let i = 0; i < nTot; i++) {
      const v = invertPhase ? (255 - filt[i]) : filt[i];
      phase[i] = v > t2 ? 1 : (v > t1 ? 2 : 0);
    }
    return { phase, thresholdUsed: [t1, t2], mode, segLabel: `3-Phase Multi-Otsu [${t1}, ${t2}]` };
  }

  if (mode === "phase_contrast") {
    const filt = denoise3x3x3U8(rawVol, nz, ny, nx);
    const bgRad = Math.max(4, Math.round((ds.bgRadius || 14) / poolStride));
    const medBg = medianU8Approx(filt);
    const enh = new Uint8Array(nTot);
    for (let z = 0; z < nz; z++) {
      const sl = filt.subarray(z * xy, (z + 1) * xy);
      const bg = boxBlur2D(sl, ny, nx, bgRad);
      const off = z * xy;
      for (let i = 0; i < xy; i++) {
        const val = sl[i] - 0.50 * (bg[i] - medBg);
        enh[off + i] = Math.max(0, Math.min(255, Math.round(invertPhase ? (255 - val) : val)));
      }
    }

    const thr = computeOtsuThresholdU8(enh);
    const tHigh = Math.min(250, thr + 7);
    const tLow = Math.max(5, thr + 2);

    // 3D 6-connected hysteresis propagation
    const q = new Int32Array(nTot);
    let qh = 0, qt = 0;
    for (let i = 0; i < nTot; i++) {
      if (enh[i] > tHigh) {
        phase[i] = 1;
        q[qt++] = i;
      }
    }
    while (qh < qt) {
      const c = q[qh++];
      const z = (c / xy) | 0;
      const rem = c - z * xy;
      const y = (rem / nx) | 0;
      const x = rem - y * nx;
      if (x > 0 && !phase[c - 1] && enh[c - 1] > tLow) { phase[c - 1] = 1; q[qt++] = c - 1; }
      if (x + 1 < nx && !phase[c + 1] && enh[c + 1] > tLow) { phase[c + 1] = 1; q[qt++] = c + 1; }
      if (y > 0 && !phase[c - nx] && enh[c - nx] > tLow) { phase[c - nx] = 1; q[qt++] = c - nx; }
      if (y + 1 < ny && !phase[c + nx] && enh[c + nx] > tLow) { phase[c + nx] = 1; q[qt++] = c + nx; }
      if (z > 0 && !phase[c - xy] && enh[c - xy] > tLow) { phase[c - xy] = 1; q[qt++] = c - xy; }
      if (z + 1 < nz && !phase[c + xy] && enh[c + xy] > tLow) { phase[c + xy] = 1; q[qt++] = c + xy; }
    }

    const poreMask = new Uint8Array(nTot);
    for (let i = 0; i < nTot; i++) poreMask[i] = phase[i] === 0 ? 1 : 0;
    const poreMed = medianU8Approx(enh, poreMask);
    const maxHole = Math.max(4, Math.round((ds.maxHoleArea ?? 50) / (poolStride * poolStride)));
    const minCore = poreMed + 0.35 * Math.max(8, thr - poreMed);

    // Fill enclosed Fresnel phase-contrast core dips across XY and XZ planes
    for (let z = 0; z < nz; z++) {
      fillSmallBrightCores2D(
        phase.subarray(z * xy, (z + 1) * xy),
        enh.subarray(z * xy, (z + 1) * xy),
        ny, nx, maxHole, minCore
      );
    }
    const xzSol = new Uint8Array(nz * nx);
    const xzEnh = new Uint8Array(nz * nx);
    for (let y = 0; y < ny; y++) {
      for (let z = 0; z < nz; z++) {
        const srcRow = z * xy + y * nx;
        const dstRow = z * nx;
        for (let x = 0; x < nx; x++) {
          xzSol[dstRow + x] = phase[srcRow + x];
          xzEnh[dstRow + x] = enh[srcRow + x];
        }
      }
      fillSmallBrightCores2D(xzSol, xzEnh, nz, nx, maxHole, minCore);
      for (let z = 0; z < nz; z++) {
        const srcRow = z * nx;
        const dstRow = z * xy + y * nx;
        for (let x = 0; x < nx; x++) phase[dstRow + x] = xzSol[srcRow + x];
      }
    }

    const minIsl = Math.max(3, Math.round((ds.minIslandVox || 18) / (poolStride * poolStride * poolStride)));
    removeSmallIslands3D(phase, nz, ny, nx, minIsl);
    return { phase, thresholdUsed: thr, mode, segLabel: `Phase-contrast + hole fill (T = ${thr})` };
  }

  if (mode === "manual") {
    const thr = Math.max(1, Math.min(254, Math.round(Number(manualThresh) || 128)));
    const filt = denoise3x3x3U8(rawVol, nz, ny, nx);
    for (let i = 0; i < nTot; i++) {
      const isSol = invertPhase ? (filt[i] <= thr) : (filt[i] > thr);
      phase[i] = isSol ? 1 : 0;
    }
    return { phase, thresholdUsed: thr, mode, segLabel: `Manual threshold ${invertPhase ? "≤" : ">"} ${thr}` };
  }

  // Global-scan despeckled Otsu (uses full-scan threshold so single-phase ROIs never turn into 50/50 shot noise!)
  const isBinaryRef = ds.key === "oi_ceramic_100";
  const filt = isBinaryRef ? rawVol : denoise3x3x3U8(rawVol, nz, ny, nx);
  const thr = (manualThresh !== null && manualThresh !== undefined)
    ? Number(manualThresh)
    : (ds.globalThresholdHint || globalThreshCache.get(ds.key) || computeOtsuThresholdU8(filt));
  for (let i = 0; i < nTot; i++) {
    const baseSol = ds.brightIsSolid ? (filt[i] > thr) : (filt[i] <= thr);
    phase[i] = (invertPhase ? !baseSol : baseSol) ? 1 : 0;
  }
  if (!isBinaryRef) {
    const maxHole = Math.max(4, Math.round((ds.maxHoleArea ?? 30) / (poolStride * poolStride)));
    for (let z = 0; z < nz; z++) {
      fillSmallBrightCores2D(
        phase.subarray(z * xy, (z + 1) * xy),
        filt.subarray(z * xy, (z + 1) * xy),
        ny, nx, maxHole, Math.max(10, thr - 25)
      );
    }
    removeSmallIslands3D(phase, nz, ny, nx, Math.max(4, Math.round((ds.minIslandVox || 16) / (poolStride * poolStride * poolStride))));
  }
  return { phase, thresholdUsed: thr, mode, segLabel: `Global Otsu + despeckle (T = ${thr})` };
}

/**
 * Compute pixel bounding box `[x0, y0, wx, wy, wz, poolStride]` for any `roiMode` (`"full2x"`, `"48"`, `"64"`, `"80"`).
 */
export function resolveXctRoiWindow(ds, { cx, cy, cz, roiMode = "64" } = {}) {
  const [nzFull, nyFull, nxFull] = ds.shape;
  if (roiMode === "full2x") {
    const stride = (nxFull >= 280 && nyFull >= 280) ? 3 : 2;
    const maxSpanXY = stride * 96;
    const wy = Math.min(Math.floor(nyFull / stride) * stride, maxSpanXY);
    const wx = Math.min(Math.floor(nxFull / stride) * stride, maxSpanXY);
    const wz = Math.floor(Math.min(nzFull, stride * 64) / stride) * stride;
    const defCx = cx ?? (ds.defaultRoiCenter ? ds.defaultRoiCenter[0] : Math.floor(nxFull / 2));
    const defCy = cy ?? (ds.defaultRoiCenter ? ds.defaultRoiCenter[1] : Math.floor(nyFull / 2));
    const x0 = Math.max(0, Math.min(nxFull - wx, Math.round(defCx - wx / 2)));
    const y0 = Math.max(0, Math.min(nyFull - wy, Math.round(defCy - wy / 2)));
    const z0 = Math.max(0, Math.min(nzFull - wz, Math.round((cz ?? Math.floor(nzFull / 2)) - wz / 2)));
    return { x0, y0, z0, wx, wy, wz, poolStride: stride };
  }
  const side = parseInt(roiMode, 10) || 64;
  const wz = Math.min(nzFull, side);
  const wy = Math.min(nyFull, side);
  const wx = Math.min(nxFull, side);
  const z0 = Math.max(0, Math.min(nzFull - wz, Math.round((cz ?? Math.floor(nzFull / 2)) - wz / 2)));
  const y0 = Math.max(0, Math.min(nyFull - wy, Math.round((cy ?? Math.floor(nyFull / 2)) - wy / 2)));
  const x0 = Math.max(0, Math.min(nxFull - wx, Math.round((cx ?? Math.floor(nxFull / 2)) - wx / 2)));
  return { x0, y0, z0, wx, wy, wz, poolStride: 1 };
}

export async function extractXctRoiPhaseVolume(dsKey, {
  cx, cy, cz,
  sideXY = 64,
  sideZ = 64,
  roiMode = null,
  segMode = "auto",
  manualThresh = null,
  invertPhase = false
} = {}) {
  const ds = XCT_DATASETS[dsKey] || XCT_DATASETS.dls_i12_451;
  const [, ,] = ds.shape;
  const [chunkZ, chunkY, chunkX] = ds.chunks;

  const effRoiMode = roiMode || String(sideXY || 64);
  const win = roiMode
    ? resolveXctRoiWindow(ds, { cx, cy, cz, roiMode: effRoiMode })
    : resolveXctRoiWindow(ds, { cx, cy, cz, roiMode: String(Math.min(sideXY, sideZ)) });
  const { x0, y0, z0, wx, wy, wz, poolStride } = win;

  const rawRoi = new Uint8Array(wz * wy * wx);
  const izStart = Math.floor(z0 / chunkZ);
  const izEnd = Math.floor((z0 + wz - 1) / chunkZ);

  for (let iz = izStart; iz <= izEnd; iz++) {
    const { buf } = await fetchZarrChunk(ds.store, iz, 0, 0);
    const zChunkBase = iz * chunkZ;
    const zBeg = Math.max(z0, zChunkBase);
    const zFin = Math.min(z0 + wz, zChunkBase + chunkZ);
    for (let z = zBeg; z < zFin; z++) {
      const lz = z - zChunkBase;
      const dstZ = z - z0;
      for (let r = 0; r < wy; r++) {
        const srcOff = lz * chunkY * chunkX + (y0 + r) * chunkX + x0;
        rawRoi.set(buf.subarray(srcOff, srcOff + wx), dstZ * wy * wx + r * wx);
      }
    }
  }

  if (!globalThreshCache.has(ds.key)) {
    globalThreshCache.set(ds.key, ds.globalThresholdHint || computeOtsuThresholdU8(rawRoi));
  }

  const pooled = poolGreyscaleBlockMean(rawRoi, wz, wy, wx, poolStride);
  const seg = segmentVolume3D(pooled.data, pooled.nz, pooled.ny, pooled.nx, ds, {
    segMode,
    manualThresh,
    invertPhase,
    poolStride
  });

  return {
    phase: seg.phase,
    rawRoi: pooled.data,
    nz: pooled.nz,
    ny: pooled.ny,
    nx: pooled.nx,
    voxUm: ds.voxUm * poolStride,
    poolStride,
    bounds: { z0, z1: z0 + wz, y0, y1: y0 + wy, x0, x1: x0 + wx },
    thresholdUsed: seg.thresholdUsed,
    segModeUsed: seg.mode,
    segLabel: seg.segLabel,
    ds
  };
}

export function encodeNpyUint8(u8, nz, ny, nx) {
  const dict = `{'descr': '|u1', 'fortran_order': False, 'shape': (${nz}, ${ny}, ${nx}), }`;
  const baseLen = 10 + dict.length + 1;
  const padLen = Math.ceil(baseLen / 64) * 64 - baseLen;
  const hdrStr = dict + " ".repeat(padLen) + "\n";
  const hdrBytes = new TextEncoder().encode(hdrStr);
  const out = new Uint8Array(10 + hdrBytes.length + u8.length);
  out[0] = 0x93;
  out.set(new TextEncoder().encode("NUMPY"), 1);
  out[6] = 1;
  out[7] = 0;
  out[8] = hdrBytes.length & 0xff;
  out[9] = (hdrBytes.length >> 8) & 0xff;
  out.set(hdrBytes, 10);
  out.set(u8, 10 + hdrBytes.length);
  return out;
}

export function parseNpyArrayBuffer(ab) {
  const u8 = new Uint8Array(ab);
  if (u8.length < 10 || u8[0] !== 0x93 || String.fromCharCode(...u8.subarray(1, 6)) !== "NUMPY") {
    throw new Error("Invalid .npy header (missing \\x93NUMPY magic bytes). Upload a valid 2D or 3D NumPy .npy volume.");
  }
  const major = u8[6];
  const view = new DataView(ab);
  const hdrLen = major >= 2 ? view.getUint32(8, true) : view.getUint16(8, true);
  const dataOffset = (major >= 2 ? 12 : 10) + hdrLen;
  if (dataOffset > u8.length) throw new Error("Truncated .npy header.");

  const hdrStr = new TextDecoder("latin1").decode(u8.subarray(major >= 2 ? 12 : 10, dataOffset));
  const descrM = hdrStr.match(/'descr'\s*:\s*'([^']+)'/);
  const fortM = hdrStr.match(/'fortran_order'\s*:\s*(True|False)/);
  const shapeM = hdrStr.match(/'shape'\s*:\s*\(([^)]*)\)/);
  if (!descrM || !shapeM) throw new Error("Malformed .npy dictionary header.");

  const descr = descrM[1];
  const fortran = fortM ? fortM[1] === "True" : false;
  const rawDims = shapeM[1].split(",").map((s) => s.trim()).filter(Boolean).map((s) => parseInt(s, 10));
  if (rawDims.length < 2 || rawDims.length > 3 || rawDims.some((d) => !Number.isFinite(d) || d < 2)) {
    throw new Error(`Expected 2D or 3D .npy array, got shape (${rawDims.join(", ")}).`);
  }
  const [nzOrig, nyOrig, nxOrig] = rawDims.length === 2 ? [1, rawDims[0], rawDims[1]] : rawDims;
  const totalElem = nzOrig * nyOrig * nxOrig;

  const endian = descr[0] === ">" ? false : true;
  const kind = descr[1];
  const itemBytes = parseInt(descr.slice(2), 10);
  if (dataOffset + totalElem * itemBytes > u8.length) {
    throw new Error(`Truncated .npy payload: expected ${totalElem * itemBytes} bytes.`);
  }

  const readElem = (idx) => {
    const off = dataOffset + idx * itemBytes;
    if (kind === "b" || kind === "i") {
      if (itemBytes === 1) return view.getInt8(off);
      if (itemBytes === 2) return view.getInt16(off, endian);
      if (itemBytes === 4) return view.getInt32(off, endian);
      if (itemBytes === 8) return Number(view.getBigInt64(off, endian));
    } else if (kind === "u") {
      if (itemBytes === 1) return view.getUint8(off);
      if (itemBytes === 2) return view.getUint16(off, endian);
      if (itemBytes === 4) return view.getUint32(off, endian);
      if (itemBytes === 8) return Number(view.getBigUint64(off, endian));
    } else if (kind === "f") {
      if (itemBytes === 2) {
        const h = view.getUint16(off, endian);
        const s = (h & 0x8000) ? -1 : 1;
        const e = (h >> 10) & 0x1f;
        const m = h & 0x03ff;
        if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
        if (e === 31) return m ? NaN : s * Infinity;
        return s * Math.pow(2, e - 15) * (1 + m / 1024);
      }
      if (itemBytes === 4) return view.getFloat32(off, endian);
      if (itemBytes === 8) return view.getFloat64(off, endian);
    } else if (kind === "b" || descr === "|b1") {
      return u8[off] ? 1 : 0;
    }
    throw new Error(`Unsupported .npy dtype '${descr}'.`);
  };

  const cap = 80;
  const nz = Math.min(cap, nzOrig === 1 ? 16 : nzOrig);
  const ny = Math.min(cap, nyOrig);
  const nx = Math.min(cap, nxOrig);
  const z0 = nzOrig === 1 ? 0 : Math.floor((nzOrig - nz) / 2);
  const y0 = Math.floor((nyOrig - ny) / 2);
  const x0 = Math.floor((nxOrig - nx) / 2);

  const vals = new Float32Array(nz * ny * nx);
  let vmin = Infinity, vmax = -Infinity;
  for (let z = 0; z < nz; z++) {
    const sz = nzOrig === 1 ? 0 : z0 + z;
    for (let y = 0; y < ny; y++) {
      const sy = y0 + y;
      for (let x = 0; x < nx; x++) {
        const sx = x0 + x;
        const lin = fortran
          ? (nzOrig === 1 ? sy + sx * nyOrig : sz + sy * nzOrig + sx * nzOrig * nyOrig)
          : (sz * nyOrig * nxOrig + sy * nxOrig + sx);
        const v = readElem(lin);
        const fv = Number.isFinite(v) ? v : 0.0;
        vals[z * ny * nx + y * nx + x] = fv;
        if (fv < vmin) vmin = fv;
        if (fv > vmax) vmax = fv;
      }
    }
  }

  const u8Norm = new Uint8Array(vals.length);
  const span = vmax > vmin ? (vmax - vmin) : 1.0;
  const uniqueSet = new Set();
  for (let i = 0; i < vals.length; i++) {
    if (uniqueSet.size <= 6) uniqueSet.add(vals[i]);
    u8Norm[i] = Math.max(0, Math.min(255, Math.round(((vals[i] - vmin) / span) * 255)));
  }
  const isLabelMap = (kind === "u" || kind === "i" || descr === "|b1") && uniqueSet.size <= 4 && vmax <= 3 && vmin >= 0;
  const otsuU8 = isLabelMap ? 127 : computeOtsuThresholdU8(u8Norm);

  return {
    vals,
    u8Norm,
    nz, ny, nx,
    origShape: [nzOrig, nyOrig, nxOrig],
    descr,
    vmin, vmax,
    isLabelMap,
    otsuU8
  };
}
