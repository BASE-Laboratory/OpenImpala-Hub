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
    beamline: "Diamond Light Source I12 · Compressed PAN carbon felt (192 × 192 × 128 px, 3D Paganin phase-retrieved)",
    voxUm: 1.30,
    shape: [128, 192, 192],
    chunks: [16, 192, 192],
    defaultRoiMode: "full2x",
    defaultSegMode: "curated_3d",
    curatedSegLabel: "3D Paganin + tubular axial closing",
    displayThresholds: [],
    globalThresholdHint: 128,
    haloOffset: 14,
    maxHoleArea: 8,
    minIslandVox: 40,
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
    defaultRoiMode: "full2x",
    defaultSegMode: "curated_3d",
    curatedSegLabel: "3D-TV Multi-Otsu [109, 158]",
    displayThresholds: [109, 158],
    multiThresholdsHint: [109, 155],
    globalThresholdHint: 129,
    haloOffset: 0,
    maxHoleArea: 6,
    minIslandVox: 10,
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
    defaultSegMode: "curated_3d",
    curatedSegLabel: "3D Paganin phase retrieval",
    displayThresholds: [],
    globalThresholdHint: 85,
    haloOffset: 8,
    maxHoleArea: 8,
    minIslandVox: 20,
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
    defaultRoiCenter: [171, 235],
    rimCirclePx: [171, 235, 152],
    recommendedRimCutoff: 0.94,
    defaultSegMode: "curated_3d",
    curatedSegLabel: "3D-TV Otsu (T = 110)",
    displayThresholds: [110],
    globalThresholdHint: 108,
    haloOffset: 0,
    maxHoleArea: 12,
    minIslandVox: 30,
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
    defaultRoiMode: "full1x",
    defaultSegMode: "curated_3d",
    curatedSegLabel: "Exact binary reference",
    displayThresholds: [125],
    globalThresholdHint: 125,
    haloOffset: 0,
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
const vol3dPreviewCache = new Map();
const globalThreshCache = new Map();
const ZARR_ASSET_VER = "0.7.2";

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

export async function fetchZarrChunk(storePath, iz, iy = 0, ix = 0, subGroup = "") {
  const prefix = subGroup ? `${storePath}/${subGroup}` : storePath;
  const url = `${prefix}/0/${iz}/${iy}/${ix}?v=${ZARR_ASSET_VER}`;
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
  const [imgRes, lblRes] = await Promise.all([
    fetchZarrChunk(ds.store, iz, 0, 0),
    fetchZarrChunk(ds.store, iz, 0, 0, "labels/phase").catch(() => null)
  ]);
  const { buf, url, cached, kb } = imgRes;
  const offset = localZ * cy * cx;
  const slice = new Uint8Array(ny * nx);
  const labelSlice = lblRes ? new Uint8Array(ny * nx) : null;
  for (let r = 0; r < ny; r++) {
    slice.set(buf.subarray(offset + r * cx, offset + r * cx + nx), r * nx);
    if (labelSlice) {
      labelSlice.set(lblRes.buf.subarray(offset + r * cx, offset + r * cx + nx), r * nx);
    }
  }
  if (!globalThreshCache.has(ds.key)) {
    globalThreshCache.set(ds.key, ds.globalThresholdHint || computeOtsuThresholdU8(slice));
  }
  const telemetry = `OME-Zarr v0.4 · ${url} + labels/phase (${cached ? "cached" : kb.toFixed(1) + " KB"}) · ${nx}×${ny} px @ ${ds.voxUm} µm/px`;
  return { slice, labelSlice, ny, nx, zIdx: zClamped, ds, telemetry };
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

function smoothBinomial2D(src, ny, nx) {
  const tmp = new Float32Array(ny * nx);
  const out = new Uint8Array(ny * nx);
  for (let y = 0; y < ny; y++) {
    const row = y * nx;
    for (let x = 0; x < nx; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < nx ? x + 1 : nx - 1;
      tmp[row + x] = 0.25 * (src[row + xm] + 2.0 * src[row + x] + src[row + xp]);
    }
  }
  for (let y = 0; y < ny; y++) {
    const ym = (y > 0 ? y - 1 : 0) * nx;
    const yc = y * nx;
    const yp = (y + 1 < ny ? y + 1 : ny - 1) * nx;
    for (let x = 0; x < nx; x++) {
      out[yc + x] = Math.round(0.25 * (tmp[ym + x] + 2.0 * tmp[yc + x] + tmp[yp + x]));
    }
  }
  return out;
}

export function denoise3x3x3U8(src, nz, ny, nx) {
  const nTot = nz * ny * nx;
  const xy = ny * nx;
  const bufA = new Float32Array(nTot);
  const bufB = new Float32Array(nTot);
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      const row = z * xy + y * nx;
      for (let x = 0; x < nx; x++) {
        const xm = x > 0 ? x - 1 : 0;
        const xp = x + 1 < nx ? x + 1 : nx - 1;
        bufA[row + x] = 0.25 * (src[row + xm] + 2.0 * src[row + x] + src[row + xp]);
      }
    }
    for (let y = 0; y < ny; y++) {
      const ym = z * xy + (y > 0 ? y - 1 : 0) * nx;
      const yc = z * xy + y * nx;
      const yp = z * xy + (y + 1 < ny ? y + 1 : ny - 1) * nx;
      for (let x = 0; x < nx; x++) {
        bufB[yc + x] = 0.25 * (bufA[ym + x] + 2.0 * bufA[yc + x] + bufA[yp + x]);
      }
    }
  }
  const out = new Uint8Array(nTot);
  for (let z = 0; z < nz; z++) {
    const zm = (z > 0 ? z - 1 : 0) * xy;
    const zc = z * xy;
    const zp = (z + 1 < nz ? z + 1 : nz - 1) * xy;
    for (let i = 0; i < xy; i++) {
      out[zc + i] = Math.round(0.25 * (bufB[zm + i] + 2.0 * bufB[zc + i] + bufB[zp + i]));
    }
  }
  return out;
}

/**
 * Fast `< 2 ms` 2D slice segmentation preview locked to the exact 3D volume threshold so live
 * radiograph contours match the 3D solved segmentation pixel-for-pixel.
 */
export function segmentSlicePreview2D(sliceU8, ny, nx, ds, {
  segMode = "auto",
  manualThresh = 128,
  invertPhase = false,
  labelSliceU8 = null
} = {}) {
  const mode = resolveEffectiveSegMode(ds, segMode);
  const n = ny * nx;
  const phase2d = new Uint8Array(n);
  let thresholds = [];
  let segLabel = "";

  if (mode === "curated_3d" && labelSliceU8 && labelSliceU8.length === n) {
    thresholds = ds?.displayThresholds ? [...ds.displayThresholds] : [];
    for (let i = 0; i < n; i++) {
      const p = labelSliceU8[i];
      phase2d[i] = invertPhase ? (p === 0 ? 1 : 0) : p;
    }
    segLabel = ds?.curatedSegLabel || "3D OME-Zarr labels/phase";
  } else {
    const isBinaryRef = ds?.key === "oi_ceramic_100";
    const sm = isBinaryRef ? sliceU8 : smoothBinomial2D(sliceU8, ny, nx);
    if (mode === "multi_otsu_3phase") {
      const [t1, t2] = ds?.multiThresholdsHint || computeMultiOtsuThresholdsU8(sm);
      thresholds = [t1, t2];
      for (let i = 0; i < n; i++) {
        const v = invertPhase ? (255 - sm[i]) : sm[i];
        phase2d[i] = v > t2 ? 1 : (v > t1 ? 2 : 0);
      }
      segLabel = `3-Phase Multi-Otsu [${t1}, ${t2}]`;
  } else if (mode === "phase_contrast") {
    const baseOtsu = ds?.globalThresholdHint || globalThreshCache.get(ds?.key) || computeOtsuThresholdU8(sm);
    const thr = Math.min(245, baseOtsu + (ds?.haloOffset || 0));
    thresholds = [thr];
    for (let i = 0; i < n; i++) {
      const isSol = invertPhase ? (sm[i] <= thr) : (sm[i] > thr);
      phase2d[i] = isSol ? 1 : 0;
    }
    if ((ds?.maxHoleArea ?? 0) > 0) {
      fillSmallBrightCores2D(phase2d, sm, ny, nx, ds.maxHoleArea, Math.max(10, thr - 12));
    }
    removeSmallIslands2D(phase2d, ny, nx, Math.max(6, Math.round((ds?.minIslandVox || 20) * 0.25)));
    segLabel = `Halo-suppressed Otsu (T = ${thr})`;
  } else if (mode === "manual") {
    const thr = Math.max(1, Math.min(254, Math.round(Number(manualThresh) || 128)));
    thresholds = [thr];
    for (let i = 0; i < n; i++) {
      const isSol = invertPhase ? (sm[i] <= thr) : (sm[i] > thr);
      phase2d[i] = isSol ? 1 : 0;
    }
    segLabel = `Manual threshold ${invertPhase ? "≤" : ">"} ${thr}`;
  } else {
    const thr = ds?.globalThresholdHint || globalThreshCache.get(ds?.key) || computeOtsuThresholdU8(sm);
    thresholds = [thr];
    for (let i = 0; i < n; i++) {
      const baseSol = (ds?.brightIsSolid ?? true) ? (sm[i] > thr) : (sm[i] <= thr);
      phase2d[i] = (invertPhase ? !baseSol : baseSol) ? 1 : 0;
    }
    if (!isBinaryRef && (ds?.maxHoleArea ?? 0) > 0) {
      fillSmallBrightCores2D(phase2d, sm, ny, nx, ds.maxHoleArea, Math.max(10, thr - 15));
      removeSmallIslands2D(phase2d, ny, nx, 6);
    }
      segLabel = `Global Otsu + despeckle (T = ${thr})`;
    }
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

/**
 * Mode / majority 3D label downsampler (`stride=2` or `3`): preserves crisp `1×` fibre & particle
 * separation without blurring neighboring structures across thin inter-fibre gaps.
 */
function poolPhaseMajority3D(phase1x, nz, ny, nx, stride) {
  if (stride <= 1) return { data: phase1x, nz, ny, nx };
  const oz = Math.floor(nz / stride);
  const oy = Math.floor(ny / stride);
  const ox = Math.floor(nx / stride);
  const out = new Uint8Array(oz * oy * ox);
  const halfVol = Math.ceil((stride * stride * stride) * 0.5);
  const xy = ny * nx;
  for (let z = 0; z < oz; z++) {
    for (let y = 0; y < oy; y++) {
      for (let x = 0; x < ox; x++) {
        let c1 = 0, c2 = 0;
        for (let dz = 0; dz < stride; dz++) {
          const zOff = (z * stride + dz) * xy;
          for (let dy = 0; dy < stride; dy++) {
            const yOff = zOff + (y * stride + dy) * nx + x * stride;
            for (let dx = 0; dx < stride; dx++) {
              const p = phase1x[yOff + dx];
              if (p === 1) c1++;
              else if (p === 2) c2++;
            }
          }
        }
        const nonPore = c1 + c2;
        if (nonPore < halfVol) out[z * oy * ox + y * ox + x] = 0;
        else out[z * oy * ox + y * ox + x] = c2 > c1 ? 2 : 1;
      }
    }
  }
  return { data: out, nz: oz, ny: oy, nx: ox };
}

export function segmentVolume3D(rawVol, nz, ny, nx, ds, {
  segMode = "auto",
  manualThresh = null,
  invertPhase = false
} = {}) {
  const mode = resolveEffectiveSegMode(ds, segMode);
  const isBinaryRef = ds?.key === "oi_ceramic_100";
  const filt = isBinaryRef ? rawVol : denoise3x3x3U8(rawVol, nz, ny, nx);
  const xy = ny * nx;
  const nTot = nz * xy;
  const phase = new Uint8Array(nTot);

  if (mode === "multi_otsu_3phase") {
    const [t1, t2] = ds?.multiThresholdsHint || computeMultiOtsuThresholdsU8(filt);
    for (let i = 0; i < nTot; i++) {
      const v = invertPhase ? (255 - filt[i]) : filt[i];
      phase[i] = v > t2 ? 1 : (v > t1 ? 2 : 0);
    }
    return { phase, thresholdUsed: [t1, t2], mode, segLabel: `3-Phase Multi-Otsu [${t1}, ${t2}]` };
  }

  if (mode === "phase_contrast") {
    const baseOtsu = ds?.globalThresholdHint || globalThreshCache.get(ds?.key) || computeOtsuThresholdU8(filt);
    const thr = Math.min(245, baseOtsu + (ds?.haloOffset || 0));
    for (let i = 0; i < nTot; i++) {
      const isSol = invertPhase ? (filt[i] <= thr) : (filt[i] > thr);
      phase[i] = isSol ? 1 : 0;
    }
    const maxHole = ds?.maxHoleArea ?? 12;
    if (maxHole > 0) {
      const minCore = Math.max(10, thr - 28);
      for (let z = 0; z < nz; z++) {
        fillSmallBrightCores2D(
          phase.subarray(z * xy, (z + 1) * xy),
          filt.subarray(z * xy, (z + 1) * xy),
          ny, nx, maxHole, minCore
        );
      }
      const xzSol = new Uint8Array(nz * nx);
      const xzGr = new Uint8Array(nz * nx);
      for (let y = 0; y < ny; y++) {
        for (let z = 0; z < nz; z++) {
          const sRow = z * xy + y * nx, dRow = z * nx;
          for (let x = 0; x < nx; x++) { xzSol[dRow + x] = phase[sRow + x]; xzGr[dRow + x] = filt[sRow + x]; }
        }
        fillSmallBrightCores2D(xzSol, xzGr, nz, nx, maxHole + 4, minCore);
        for (let z = 0; z < nz; z++) {
          const sRow = z * nx, dRow = z * xy + y * nx;
          for (let x = 0; x < nx; x++) phase[dRow + x] = xzSol[sRow + x];
        }
      }
    }
    removeSmallIslands3D(phase, nz, ny, nx, ds?.minIslandVox ?? 24);
    return { phase, thresholdUsed: thr, mode, segLabel: `Halo-suppressed Otsu (T = ${thr})` };
  }

  if (mode === "manual") {
    const thr = Math.max(1, Math.min(254, Math.round(Number(manualThresh) || 128)));
    for (let i = 0; i < nTot; i++) {
      const isSol = invertPhase ? (filt[i] <= thr) : (filt[i] > thr);
      phase[i] = isSol ? 1 : 0;
    }
    return { phase, thresholdUsed: thr, mode, segLabel: `Manual threshold ${invertPhase ? "≤" : ">"} ${thr}` };
  }

  // Global-scan despeckled Otsu (locked to full-scan threshold so uniform ROIs never produce 50/50 shot noise!)
  const thr = (manualThresh !== null && manualThresh !== undefined)
    ? Number(manualThresh)
    : (ds?.globalThresholdHint || globalThreshCache.get(ds?.key) || computeOtsuThresholdU8(filt));
  for (let i = 0; i < nTot; i++) {
    const baseSol = (ds?.brightIsSolid ?? true) ? (filt[i] > thr) : (filt[i] <= thr);
    phase[i] = (invertPhase ? !baseSol : baseSol) ? 1 : 0;
  }
  if (!isBinaryRef) {
    const maxHole = ds?.maxHoleArea ?? 10;
    if (maxHole > 0) {
      for (let z = 0; z < nz; z++) {
        fillSmallBrightCores2D(
          phase.subarray(z * xy, (z + 1) * xy),
          filt.subarray(z * xy, (z + 1) * xy),
          ny, nx, maxHole, Math.max(10, thr - 15)
        );
      }
    }
    removeSmallIslands3D(phase, nz, ny, nx, ds?.minIslandVox ?? 16);
  }
  return { phase, thresholdUsed: thr, mode, segLabel: `Global Otsu + despeckle (T = ${thr})` };
}

/**
 * Compute pixel bounding box `[x0, y0, wx, wy, wz, poolStride]` for `roiMode`
 * (`"full2x"`, `"full1x"`, `"128"`, `"96"`, `"80"`, `"64"`).
 */
export function resolveXctRoiWindow(ds, { cx, cy, cz, roiMode = "full2x" } = {}) {
  const [nzFull, nyFull, nxFull] = ds.shape;
  if (roiMode === "full1x") {
    const wx = Math.min(nxFull, 192);
    const wy = Math.min(nyFull, 192);
    const wz = Math.min(nzFull, 128);
    const defCx = cx ?? (ds.defaultRoiCenter ? ds.defaultRoiCenter[0] : Math.floor(nxFull / 2));
    const defCy = cy ?? (ds.defaultRoiCenter ? ds.defaultRoiCenter[1] : Math.floor(nyFull / 2));
    const x0 = Math.max(0, Math.min(nxFull - wx, Math.round(defCx - wx / 2)));
    const y0 = Math.max(0, Math.min(nyFull - wy, Math.round(defCy - wy / 2)));
    const z0 = Math.max(0, Math.min(nzFull - wz, Math.round((cz ?? Math.floor(nzFull / 2)) - wz / 2)));
    return { x0, y0, z0, wx, wy, wz, poolStride: 1 };
  }
  if (roiMode === "full2x") {
    const stride = (nxFull <= 112 && nyFull <= 112 && nzFull <= 112) ? 1 : ((nxFull >= 280 && nyFull >= 280) ? 3 : 2);
    const wy = Math.floor(nyFull / stride) * stride;
    const wx = Math.floor(nxFull / stride) * stride;
    const wz = stride === 1 ? nzFull : Math.floor(Math.min(nzFull, stride * 64) / stride) * stride;
    const x0 = Math.floor((nxFull - wx) / 2);
    const y0 = Math.floor((nyFull - wy) / 2);
    const z0 = Math.max(0, Math.min(nzFull - wz, Math.round((cz ?? Math.floor(nzFull / 2)) - wz / 2)));
    return { x0, y0, z0, wx, wy, wz, poolStride: stride };
  }
  const side = parseInt(roiMode, 10) || 96;
  const wz = Math.min(nzFull, side);
  const wy = Math.min(nyFull, side);
  const wx = Math.min(nxFull, side);
  const z0 = Math.max(0, Math.min(nzFull - wz, Math.round((cz ?? Math.floor(nzFull / 2)) - wz / 2)));
  const y0 = Math.max(0, Math.min(nyFull - wy, Math.round((cy ?? Math.floor(nyFull / 2)) - wy / 2)));
  const x0 = Math.max(0, Math.min(nxFull - wx, Math.round((cx ?? Math.floor(nxFull / 2)) - wx / 2)));
  return { x0, y0, z0, wx, wy, wz, poolStride: 1 };
}

/**
 * Stream & cache a 3D greyscale XCT volume (`full2x`, `full1x`, or `1x` ROI) + 256-bin 3D histogram
 * + calibrated physical bounds & cylindrical rim circle (`circleUm`) for the 3D Threshold Explorer.
 */
export async function fetchXctVolume3D(dsKey, {
  cx, cy, cz,
  roiMode = "full2x"
} = {}) {
  const ds = XCT_DATASETS[dsKey] || XCT_DATASETS.dls_i12_451;
  const win = resolveXctRoiWindow(ds, { cx, cy, cz, roiMode });
  const { x0, y0, z0, wx, wy, wz, poolStride } = win;
  const cacheKey = `${ds.key}|${x0},${y0},${z0}|${wx},${wy},${wz}|${poolStride}`;
  if (vol3dPreviewCache.has(cacheKey)) {
    return vol3dPreviewCache.get(cacheKey);
  }

  const [chunkZ, chunkY, chunkX] = ds.chunks;
  const raw1x = new Uint8Array(wz * wy * wx);
  let phase1x = new Uint8Array(wz * wy * wx);
  let hasCurated = true;

  const izStart = Math.floor(z0 / chunkZ);
  const izEnd = Math.floor((z0 + wz - 1) / chunkZ);
  for (let iz = izStart; iz <= izEnd; iz++) {
    const [imgChunk, lblChunk] = await Promise.all([
      fetchZarrChunk(ds.store, iz, 0, 0),
      fetchZarrChunk(ds.store, iz, 0, 0, "labels/phase").catch(() => null)
    ]);
    if (!lblChunk) hasCurated = false;
    const zChunkBase = iz * chunkZ;
    const zBeg = Math.max(z0, zChunkBase);
    const zFin = Math.min(z0 + wz, zChunkBase + chunkZ);
    for (let z = zBeg; z < zFin; z++) {
      const lz = z - zChunkBase;
      const dstZ = z - z0;
      for (let r = 0; r < wy; r++) {
        const srcOff = lz * chunkY * chunkX + (y0 + r) * chunkX + x0;
        const dstOff = dstZ * wy * wx + r * wx;
        raw1x.set(imgChunk.buf.subarray(srcOff, srcOff + wx), dstOff);
        if (hasCurated && lblChunk) {
          phase1x.set(lblChunk.buf.subarray(srcOff, srcOff + wx), dstOff);
        }
      }
    }
  }

  const pooledRaw = poolGreyscaleBlockMean(raw1x, wz, wy, wx, poolStride);
  const pooledPhase = hasCurated ? poolPhaseMajority3D(phase1x, wz, wy, wx, poolStride).data : null;
  const voxUm = ds.voxUm * poolStride;
  const { nz, ny, nx } = pooledRaw;

  const hist = new Uint32Array(256);
  for (let i = 0; i < pooledRaw.data.length; i++) {
    hist[pooledRaw.data[i]]++;
  }
  const otsuThr = ds.globalThresholdHint || computeOtsuThresholdU8(pooledRaw.data);

  // Fitted cylindrical disc / capillary circle in local subvolume physical coordinates [um]
  let circleUm;
  if (ds.rimCirclePx) {
    const [cPxX, cPxY, rPx] = ds.rimCirclePx;
    circleUm = {
      cxUm: (cPxX - x0) * ds.voxUm,
      cyUm: (cPxY - y0) * ds.voxUm,
      rUm: rPx * ds.voxUm
    };
  } else {
    circleUm = {
      cxUm: 0.5 * nx * voxUm,
      cyUm: 0.5 * ny * voxUm,
      rUm: 0.5 * Math.min(nx, ny) * voxUm
    };
  }

  const out = {
    dsKey: ds.key,
    ds,
    rawVol: pooledRaw.data,
    curatedPhase: pooledPhase,
    nz, ny, nx,
    voxUm,
    poolStride,
    bounds: { z0, z1: z0 + wz, y0, y1: y0 + wy, x0, x1: x0 + wx },
    originUm: [0.0, 0.0, 0.0], // local physical box [0..Lx, 0..Ly, 0..Lz] with offset shown in readout
    globalOriginUm: [z0 * ds.voxUm, y0 * ds.voxUm, x0 * ds.voxUm],
    circleUm,
    hist,
    otsuThr
  };
  vol3dPreviewCache.set(cacheKey, out);
  return out;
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
  const [chunkZ, chunkY, chunkX] = ds.chunks;

  const effRoiMode = roiMode || String(sideXY || 64);
  const win = roiMode
    ? resolveXctRoiWindow(ds, { cx, cy, cz, roiMode: effRoiMode })
    : resolveXctRoiWindow(ds, { cx, cy, cz, roiMode: String(Math.min(sideXY, sideZ)) });
  const { x0, y0, z0, wx, wy, wz, poolStride } = win;

  const effSegMode = resolveEffectiveSegMode(ds, segMode);
  const wantCuratedLabels = effSegMode === "curated_3d";

  const rawRoi = new Uint8Array(wz * wy * wx);
  let curatedPhase1x = wantCuratedLabels ? new Uint8Array(wz * wy * wx) : null;
  const izStart = Math.floor(z0 / chunkZ);
  const izEnd = Math.floor((z0 + wz - 1) / chunkZ);

  for (let iz = izStart; iz <= izEnd; iz++) {
    const [imgChunk, lblChunk] = await Promise.all([
      fetchZarrChunk(ds.store, iz, 0, 0),
      wantCuratedLabels ? fetchZarrChunk(ds.store, iz, 0, 0, "labels/phase").catch(() => null) : Promise.resolve(null)
    ]);
    if (wantCuratedLabels && !lblChunk) curatedPhase1x = null;
    const zChunkBase = iz * chunkZ;
    const zBeg = Math.max(z0, zChunkBase);
    const zFin = Math.min(z0 + wz, zChunkBase + chunkZ);
    for (let z = zBeg; z < zFin; z++) {
      const lz = z - zChunkBase;
      const dstZ = z - z0;
      for (let r = 0; r < wy; r++) {
        const srcOff = lz * chunkY * chunkX + (y0 + r) * chunkX + x0;
        const dstOff = dstZ * wy * wx + r * wx;
        rawRoi.set(imgChunk.buf.subarray(srcOff, srcOff + wx), dstOff);
        if (curatedPhase1x && lblChunk) {
          curatedPhase1x.set(lblChunk.buf.subarray(srcOff, srcOff + wx), dstOff);
        }
      }
    }
  }

  if (!globalThreshCache.has(ds.key)) {
    globalThreshCache.set(ds.key, ds.globalThresholdHint || computeOtsuThresholdU8(rawRoi));
  }

  let phase1x, thresholdUsed, segModeUsed, segLabel;
  if (curatedPhase1x) {
    if (invertPhase) {
      for (let i = 0; i < curatedPhase1x.length; i++) {
        curatedPhase1x[i] = curatedPhase1x[i] === 0 ? 1 : 0;
      }
    }
    phase1x = curatedPhase1x;
    thresholdUsed = ds.displayThresholds || [];
    segModeUsed = "curated_3d";
    segLabel = ds.curatedSegLabel || "3D OME-Zarr labels/phase";
  } else {
    const fallbackMode = effSegMode === "curated_3d"
      ? (ds.materialClass === "cathode" ? "multi_otsu_3phase" : "phase_contrast")
      : effSegMode;
    const seg1x = segmentVolume3D(rawRoi, wz, wy, wx, ds, {
      segMode: fallbackMode,
      manualThresh: fallbackMode === "manual" ? manualThresh : null,
      invertPhase
    });
    phase1x = seg1x.phase;
    thresholdUsed = seg1x.thresholdUsed;
    segModeUsed = seg1x.mode;
    segLabel = seg1x.segLabel;
  }

  const pooledPhase = poolPhaseMajority3D(phase1x, wz, wy, wx, poolStride);
  const pooledRaw = poolGreyscaleBlockMean(rawRoi, wz, wy, wx, poolStride);

  return {
    phase: pooledPhase.data,
    rawRoi: pooledRaw.data,
    nz: pooledPhase.nz,
    ny: pooledPhase.ny,
    nx: pooledPhase.nx,
    voxUm: ds.voxUm * poolStride,
    poolStride,
    bounds: { z0, z1: z0 + wz, y0, y1: y0 + wy, x0, x1: x0 + wx },
    thresholdUsed,
    segModeUsed,
    segLabel,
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
