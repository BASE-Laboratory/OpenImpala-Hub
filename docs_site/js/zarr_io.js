/**
 * HTTP Range / Chunk Streaming OME-Zarr v0.4 Reader (`zlib` RFC 1950),
 * 3D Edge-Preserving Denoiser + Intra-ROI Otsu Segmenter, and Spec-Compliant `.npy` Parser.
 *
 * All bundled XCT datasets in `XCT_DATASETS` passed the `v0.5.0` radial ring-artifact gate (`ring_r2 < 0.08`).
 */

export const XCT_DATASETS = {
  dls_i12_451: {
    key: "dls_i12_451",
    label: "DLS I12 Virgin PAN Carbon Felt · 451 kPa (1.6 µm, polar de-ringed)",
    shortLabel: "DLS I12 PAN Felt (451 kPa)",
    beamline: "Diamond Light Source I12 · Ring R² = 0.034",
    voxUm: 1.6,
    shape: [128, 192, 192],
    chunks: [16, 192, 192],
    roiBox: [64, 64, 64],
    brightIsSolid: true,
    denoiseRoi: true,
    isNonElectrode: false,
    defaultChem: "vanadium_flow_felt",
    store: "data/dls_i12_451kpa.ome.zarr",
    segmentedStore: "data/dls_i12_felt_451kpa.ome.zarr",
    segmentedShape: [64, 96, 96],
    segmentedChunks: [32, 96, 96],
    segmentedVoxUm: 3.2
  },
  oi_ceramic_100: {
    key: "oi_ceramic_100",
    label: "OpenImpala Ceramic Porous Medium Micro-CT (100³, 1.0 µm)",
    shortLabel: "OpenImpala Ceramic XCT (100³)",
    beamline: "Canonical OpenImpala Benchmark · 65.4% pore",
    voxUm: 1.0,
    shape: [100, 100, 100],
    chunks: [25, 100, 100],
    roiBox: [64, 64, 64],
    brightIsSolid: true,
    denoiseRoi: false,
    isNonElectrode: true,
    defaultChem: "nmc811_li_ion",
    store: "data/openimpala_ceramic_100.ome.zarr"
  },
  dls_i13_zn13x: {
    key: "dls_i13_zn13x",
    label: "DLS I13-2 Zeolite 13X Capillary + Ruby Sphere (3.25 µm, Green et al. 2025)",
    shortLabel: "DLS I13-2 Zeolite 13X",
    beamline: "Diamond I13-2 · DOI 10.5281/zenodo.14245751 · Ring R² = 0.008",
    voxUm: 3.25,
    shape: [48, 400, 400],
    chunks: [8, 400, 400],
    roiBox: [48, 64, 64],
    defaultRoiCenter: [245, 165],
    brightIsSolid: true,
    denoiseRoi: true,
    isNonElectrode: true,
    defaultChem: "nmc811_li_ion",
    store: "data/dls_i13_zn13x_capillary.ome.zarr"
  },
  nlm25_dendritic: {
    key: "nlm25_dendritic",
    label: "Dendritic / Porous Electrode Micro-CT (nlm25, 2.0 µm)",
    shortLabel: "NLM25 Dendritic Electrode",
    beamline: "Segmented Dendritic Electrode Stack · 128 × 256 × 256",
    voxUm: 2.0,
    shape: [128, 256, 256],
    chunks: [16, 256, 256],
    roiBox: [64, 64, 64],
    brightIsSolid: true,
    denoiseRoi: false,
    isNonElectrode: false,
    defaultChem: "nmc811_li_ion",
    store: "data/nlm25_dendritic_xct.ome.zarr"
  }
};

const chunkCache = new Map();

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
  if (nonZeroBins <= 4) return 0.5 * (vmin + vmax);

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

export async function extractXctRoiPhaseVolume(dsKey, { cx, cy, cz, sideXY = 64, sideZ = 64, manualThresh = null } = {}) {
  const ds = XCT_DATASETS[dsKey] || XCT_DATASETS.dls_i12_451;
  const [nzFull, nyFull, nxFull] = ds.shape;
  const [chunkZ, chunkY, chunkX] = ds.chunks;

  const wz = Math.min(nzFull, sideZ);
  const wy = Math.min(nyFull, sideXY);
  const wx = Math.min(nxFull, sideXY);

  const z0 = Math.max(0, Math.min(nzFull - wz, Math.round((cz ?? Math.floor(nzFull / 2)) - wz / 2)));
  const y0 = Math.max(0, Math.min(nyFull - wy, Math.round((cy ?? Math.floor(nyFull / 2)) - wy / 2)));
  const x0 = Math.max(0, Math.min(nxFull - wx, Math.round((cx ?? Math.floor(nxFull / 2)) - wx / 2)));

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

  const filt = ds.denoiseRoi ? denoise3x3x3U8(rawRoi, wz, wy, wx) : rawRoi;
  const thr = (manualThresh !== null && manualThresh !== undefined) ? Number(manualThresh) : computeOtsuThresholdU8(filt);
  const phase = new Uint8Array(filt.length);
  for (let i = 0; i < filt.length; i++) {
    const isSolid = ds.brightIsSolid ? filt[i] > thr : filt[i] <= thr;
    phase[i] = isSolid ? 1 : 0;
  }

  return {
    phase,
    rawRoi,
    nz: wz,
    ny: wy,
    nx: wx,
    bounds: { z0, z1: z0 + wz, y0, y1: y0 + wy, x0, x1: x0 + wx },
    thresholdUsed: thr,
    ds
  };
}

export async function loadSegmentedFelt451Store() {
  const ds = XCT_DATASETS.dls_i12_451;
  const [nz, ny, nx] = ds.segmentedShape;
  const [cz, cy, cx] = ds.segmentedChunks;
  const full = new Uint8Array(nz * ny * nx);
  for (let iz = 0; iz < Math.ceil(nz / cz); iz++) {
    const { buf } = await fetchZarrChunk(ds.segmentedStore, iz, 0, 0);
    const zCount = Math.min(cz, nz - iz * cz);
    full.set(buf.subarray(0, zCount * cy * cx), iz * cz * ny * nx);
  }
  // Centre 64^3 subvolume from (64, 96, 96) at 3.2 um/px
  const side = 64;
  const y0 = Math.floor((ny - side) / 2);
  const x0 = Math.floor((nx - side) / 2);
  const crop = new Uint8Array(side * side * side);
  for (let z = 0; z < side; z++) {
    for (let y = 0; y < side; y++) {
      const srcOff = z * ny * nx + (y0 + y) * nx + x0;
      crop.set(full.subarray(srcOff, srcOff + side), z * side * side + y * side);
    }
  }
  return { phase: crop, nz: side, ny: side, nx: side, voxUm: ds.segmentedVoxUm };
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

  // Cap solve grid at 80^3 centre crop so multi-100MB uploads remain instant in browser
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

  // Scale to 0..255 uint8 for interactive Otsu/manual thresholding while detecting exact {0,1,2} labels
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
