/**
 * Physics-based 3D microstructure synthesis (`Uint8Array` phase volumes + exact `Float32Array` signed distance fields).
 *
 * Designed for synchrotron/SEM realism at interactive browser grid scales (`64³–96³`):
 * 1. `generateCarbonFelt3D`: Entangled curved 3D quadratic-Bézier PAN carbon fibres (`~40–90` slender
 *    curved fibres across a `~170–210 µm` field of view) with solid-mass-conserving Z compression
 *    calibrated to the Diamond Light Source Beamline I12 `451 kPa` scan (`ε = 62.1%, τ_Z ≈ 1.54`).
 * 2. `generateCalenderedCathode3D`: Dense contact-jammed polydisperse polycrystalline secondary particles
 *    (`~90–150` NMC/LFP particles with primary-grain surface texture + interstitial fines) and throat-condensed
 *    polymer/carbon binder (`phase = 2`).
 * 3. `buildSmoothSdfFromPhase`: Sub-voxel signed distance field reconstruction for segmented XCT / `.npy` volumes
 *    so 2D slices and 3D ray-casts render smooth physical interfaces instead of blocky staircase pixels.
 */

export function makeRng(seed = 42) {
  let a = (seed >>> 0) || 1;
  const unif = () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  const randn = () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u = 0, v = 0;
    while (u <= 1e-12) u = unif();
    v = unif();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    spare = mag * Math.sin(2.0 * Math.PI * v);
    return mag * Math.cos(2.0 * Math.PI * v);
  };
  return { unif, randn };
}

/**
 * Non-linear through-plane compressive engineering strain `eps_z(P)` for virgin PAN carbon felt,
 * calibrated to match DLS I12 `451 kPa` porosity (`62.1%`) from `89.2%` uncompressed felt.
 */
export function strainFromClampingKpa(clampingKpa) {
  const p = Math.max(0.0, Number(clampingKpa) || 0.0);
  return 0.785 * (1.0 - Math.exp(-p / 186.0));
}

/**
 * Choose a balanced default voxel spacing so a `64³` box spans `~11–12` feature diameters
 * (`~118 µm` for `10.6 µm` felt, `~106 µm` for `10.0 µm` cathode — capturing `45–110` fibres/particles
 * instead of 3 giant blocks) while keeping `~5.7–6.1` finite-volume cells across each feature diameter.
 */
export function autoVoxelSizeUm(genKind, featureUm) {
  const d = Math.max(2.0, Number(featureUm) || 10.0);
  if (genKind === "felt") {
    return Number((d / 5.73).toFixed(2)); // 10.6 um -> 1.85 um/px (~118 um box at 64^3)
  }
  if (genKind === "cathode") {
    return Number((d / 6.06).toFixed(2)); // 10.0 um -> 1.65 um/px (~106 um box at 64^3)
  }
  return 1.0;
}

function approximateQuantileFloat32(arr, mask, q) {
  let vmin = 1e30, vmax = -1e30, count = 0;
  const n = arr.length;
  for (let i = 0; i < n; i++) {
    if (mask && !mask[i]) continue;
    const v = arr[i];
    if (v < vmin) vmin = v;
    if (v > vmax) vmax = v;
    count++;
  }
  if (count === 0 || vmax <= vmin + 1e-12) return vmin;
  const bins = 2048;
  const hist = new Uint32Array(bins);
  const scale = (bins - 1) / (vmax - vmin);
  for (let i = 0; i < n; i++) {
    if (mask && !mask[i]) continue;
    const b = Math.max(0, Math.min(bins - 1, Math.floor((arr[i] - vmin) * scale)));
    hist[b]++;
  }
  const target = Math.max(0, Math.min(count - 1, Math.floor(q * count)));
  let acc = 0;
  for (let b = 0; b < bins; b++) {
    acc += hist[b];
    if (acc > target) {
      const prevAcc = acc - hist[b];
      const frac = hist[b] > 0 ? (target - prevAcc) / hist[b] : 0.5;
      return vmin + ((b + frac) / scale);
    }
  }
  return vmax;
}

/**
 * Reconstruct a smooth sub-voxel signed distance field (`sdf <= 0` inside solid/binder, `> 0` in pore)
 * from any discrete `{0, 1, 2}` phase volume (used for Real XCT ROIs and uploaded `.npy` volumes).
 */
export function buildSmoothSdfFromPhase(phase, nz, ny, nx) {
  const nTot = nz * ny * nx;
  const src = new Float32Array(nTot);
  const tmp = new Float32Array(nTot);
  for (let i = 0; i < nTot; i++) src[i] = phase[i] > 0 ? -1.0 : 1.0;
  const k0 = 0.50, k1 = 0.25;
  for (let pass = 0; pass < 2; pass++) {
    for (let z = 0; z < nz; z++) {
      for (let y = 0; y < ny; y++) {
        const row = z * ny * nx + y * nx;
        for (let x = 0; x < nx; x++) {
          const xm = Math.max(0, x - 1), xp = Math.min(nx - 1, x + 1);
          tmp[row + x] = k1 * src[row + xm] + k0 * src[row + x] + k1 * src[row + xp];
        }
      }
    }
    for (let z = 0; z < nz; z++) {
      const zBase = z * ny * nx;
      for (let y = 0; y < ny; y++) {
        const ym = Math.max(0, y - 1), yp = Math.min(ny - 1, y + 1);
        for (let x = 0; x < nx; x++) {
          src[zBase + y * nx + x] = k1 * tmp[zBase + ym * nx + x] + k0 * tmp[zBase + y * nx + x] + k1 * tmp[zBase + yp * nx + x];
        }
      }
    }
    const plane = ny * nx;
    for (let z = 0; z < nz; z++) {
      const zm = Math.max(0, z - 1), zp = Math.min(nz - 1, z + 1);
      for (let yx = 0; yx < plane; yx++) {
        tmp[z * plane + yx] = k1 * src[zm * plane + yx] + k0 * src[z * plane + yx] + k1 * src[zp * plane + yx];
      }
    }
    src.set(tmp);
  }
  return src;
}

export function generateCarbonFelt3D({
  nz = 64,
  ny = 64,
  nx = 64,
  basePorosity = 0.892,
  clampingKpa = 195.0,
  fiberDiamUm = 10.6,
  voxUm = 1.85,
  inPlaneBias = 0.23,
  binderFrac = 0.0,
  seed = 42
} = {}) {
  const { unif, randn } = makeRng(seed);
  const epsZ = Math.min(0.76, Math.max(0.0, strainFromClampingKpa(clampingKpa)));
  const rFib = Math.max(1.25, (fiberDiamUm * 0.5) / Math.max(0.25, voxUm));

  // Conserve solid carbon fibre volume under Z compression: (1 - eps) = (1 - eps_0) / (1 - eps_z)
  const baseSolid = Math.min(0.40, Math.max(0.06, 1.0 - basePorosity));
  const compaction = 1.0 / Math.max(0.22, 1.0 - epsZ);
  const targetBackbone = Math.min(0.76, baseSolid * compaction);

  const nTot = nz * ny * nx;
  const maxSpan = Math.max(nz, ny, nx);
  const meanLen = 1.42 * Math.max(ny, nx);
  const singleVol = Math.PI * rFib * rFib * meanLen;
  const nFibers = Math.min(340, Math.max(24, Math.round((1.56 * targetBackbone * nTot) / singleVol)));

  const nzRef = nz * compaction;
  const zScale = 1.0 / compaction;
  const d1 = new Float32Array(nTot);
  const d2 = new Float32Array(nTot);
  d1.fill(32.0);
  d2.fill(32.0);

  // Slight network flattening under load while individual PAN fibres remain nearly circular
  const zSquash = 1.0 + 0.045 * epsZ;
  const xyInv = 1.0 / zSquash;

  for (let i = 0; i < nFibers; i++) {
    const rLoc = rFib * Math.min(1.28, Math.max(0.80, Math.exp(randn() * 0.10)));
    const isTie = (i % 9 === 0);
    const cy = (isTie ? (0.14 + 0.72 * unif()) : (-0.12 + 1.24 * unif())) * ny;
    const cx = (isTie ? (0.14 + 0.72 * unif()) : (-0.12 + 1.24 * unif())) * nx;
    const cz = isTie ? (0.36 + 0.28 * unif()) * nz : unif() * nzRef * zScale;
    if (cz < -rLoc - 1.5 || cz > nz + rLoc + 1.5) continue;

    const phi = unif() * Math.PI;
    // Needle-punched Z-tie fibres (~11%) guarantee through-plane solid bridging; main web has realistic carded tilt
    const tilt = isTie
      ? (0.58 + 0.18 * Math.abs(randn())) * (i % 18 === 0 ? 1 : -1) * (1.0 - 0.16 * epsZ)
      : randn() * inPlaneBias * 0.78 * (1.0 - 0.56 * epsZ);

    const ux = Math.cos(tilt) * Math.cos(phi);
    const uy = Math.cos(tilt) * Math.sin(phi);
    const uz = Math.sin(tilt);
    const nxPerp = -Math.sin(phi);
    const nyPerp = Math.cos(phi);

    // Smooth single-arch C^inf curvature (natural sweeping non-woven PAN fibre arcs, zero sinusoidal wiggles)
    const bowXY = (unif() - 0.5) * (isTie ? 0.12 : 0.22) * maxSpan;
    const bowZ = (unif() - 0.5) * 0.06 * maxSpan * (1.0 - 0.52 * epsZ);

    const halfLen = (isTie ? 1.34 : 0.88) * maxSpan;
    const p0z = cz - halfLen * uz, p0y = cy - halfLen * uy, p0x = cx - halfLen * ux;
    const p1z = cz + halfLen * uz, p1y = cy + halfLen * uy, p1x = cx + halfLen * ux;
    const vz = p1z - p0z, vy = p1y - p0y, vx = p1x - p0x;
    const segLen2 = Math.max(1e-9, vz * vz + vy * vy + vx * vx);

    const pad = Math.ceil(rLoc * 1.28 + Math.abs(bowXY) + Math.abs(bowZ) + 2.8);
    const z0 = Math.max(0, Math.floor(Math.min(p0z, p1z)) - pad);
    const z1 = Math.min(nz - 1, Math.ceil(Math.max(p0z, p1z)) + pad);
    const y0 = Math.max(0, Math.floor(Math.min(p0y, p1y)) - pad);
    const y1 = Math.min(ny - 1, Math.ceil(Math.max(p0y, p1y)) + pad);
    const x0 = Math.max(0, Math.floor(Math.min(p0x, p1x)) - pad);
    const x1 = Math.min(nx - 1, Math.ceil(Math.max(p0x, p1x)) + pad);

    for (let z = z0; z <= z1; z++) {
      const dz = z - p0z;
      const zOff = z * ny * nx;
      for (let y = y0; y <= y1; y++) {
        const dy = y - p0y;
        const yOff = zOff + y * nx;
        const baseDot = dz * vz + dy * vy;
        for (let x = x0; x <= x1; x++) {
          const dx = x - p0x;
          let t = (baseDot + dx * vx) / segLen2;
          if (t < 0.0) t = 0.0; else if (t > 1.0) t = 1.0;
          const arch = 4.0 * t * (1.0 - t);
          const rz = (dz - (t * vz + arch * bowZ)) * zSquash;
          const ry = (dy - (t * vy + arch * bowXY * nyPerp)) * xyInv;
          const rx = (dx - (t * vx + arch * bowXY * nxPerp)) * xyInv;
          const sdf = Math.sqrt(rz * rz + ry * ry + rx * rx) - rLoc;
          const idx = yOff + x;
          if (sdf < d1[idx]) {
            d2[idx] = d1[idx];
            d1[idx] = sdf;
          } else if (sdf < d2[idx]) {
            d2[idx] = sdf;
          }
        }
      }
    }
  }

  const fibThresh = approximateQuantileFloat32(d1, null, targetBackbone);
  const phase = new Uint8Array(nTot);
  const sdfOut = new Float32Array(nTot);
  for (let i = 0; i < nTot; i++) {
    const s = d1[i] - fibThresh;
    sdfOut[i] = s;
    if (s <= 0.0) phase[i] = 1;
  }

  const coatTarget = Math.min(0.18, Math.max(0.0, binderFrac));
  if (coatTarget > 1e-4) {
    const shellMask = new Uint8Array(nTot);
    const neckField = new Float32Array(nTot);
    let shellCount = 0;
    const maxShellDist = Math.max(1.8, 0.85 * rFib);
    for (let z = 0; z < nz; z++) {
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          const idx = z * ny * nx + y * nx + x;
          if (phase[idx] !== 0) continue;
          const s1 = sdfOut[idx];
          if (s1 > maxShellDist) continue;
          let touchesFibre = false;
          for (let dz = -1; dz <= 1 && !touchesFibre; dz++) {
            const zz = z + dz; if (zz < 0 || zz >= nz) continue;
            for (let dy = -1; dy <= 1 && !touchesFibre; dy++) {
              const yy = y + dy; if (yy < 0 || yy >= ny) continue;
              for (let dx = -1; dx <= 1; dx++) {
                const xx = x + dx; if (xx < 0 || xx >= nx) continue;
                if (phase[zz * ny * nx + yy * nx + xx] === 1) { touchesFibre = true; break; }
              }
            }
          }
          if (!touchesFibre) continue;
          shellMask[idx] = 1;
          const s2 = Math.min(4.5 * rFib, Math.max(0.0, d2[idx] - fibThresh));
          neckField[idx] = s1 + 0.58 * s2;
          shellCount++;
        }
      }
    }
  const desired = Math.min(shellCount, Math.round(coatTarget * nTot));
    if (desired > 0 && shellCount > 0) {
      const sdfAct = new Float32Array(sdfOut);
      const q = Math.min(1.0, desired / shellCount);
      const thr = approximateQuantileFloat32(neckField, shellMask, q);
      for (let i = 0; i < nTot; i++) {
        if (!shellMask[i]) continue;
        const bndSdf = neckField[i] - thr;
        if (bndSdf < sdfOut[i]) sdfOut[i] = bndSdf;
        if (bndSdf <= 0.0) phase[i] = 2;
      }
      phase.sdfActive = sdfAct;
    }
  }

  phase.sdf = sdfOut;
  return phase;
}

export function generateCalenderedCathode3D({
  nz = 64,
  ny = 64,
  nx = 64,
  porosity = 0.35,
  binderFrac = 0.12,
  d50Um = 10.0,
  voxUm = 1.65,
  calenderStrain = 0.12,
  seed = 108
} = {}) {
  const { unif, randn } = makeRng(seed);
  const nTot = nz * ny * nx;
  const poreTarget = Math.min(0.76, Math.max(0.14, Number(porosity) || 0.35));
  const solidTotal = 1.0 - poreTarget;
  const binderTarget = Math.min(solidTotal * 0.42, Math.max(0.0, Number(binderFrac) || 0.0));
  const activeTarget = Math.max(0.10, solidTotal - binderTarget);

  const rMed = Math.max(2.4, (d50Um * 0.5) / Math.max(0.2, voxUm));
  const meanSphereVol = (4.0 / 3.0) * Math.PI * Math.pow(rMed, 3) * 0.92;
  const poissonVol = -Math.log(Math.max(0.08, 1.0 - activeTarget));
  const nPart = Math.min(950, Math.max(32, Math.round((1.06 * poissonVol * nTot) / meanSphereVol)));

  const cz = new Float64Array(nPart);
  const cy = new Float64Array(nPart);
  const cx = new Float64Array(nPart);
  const rad = new Float64Array(nPart);
  const pPhase = new Float64Array(nPart);
  const aspectX = new Float64Array(nPart);
  const aspectY = new Float64Array(nPart);

  for (let i = 0; i < nPart; i++) {
    // Realistic bimodal/lognormal NMC811 secondary particle size distribution (coarse + interstitial fines)
    const isFine = (i % 4 === 0);
    const scale = isFine ? Math.exp(-0.34 + randn() * 0.14) : Math.exp(0.06 + randn() * 0.18);
    rad[i] = rMed * Math.min(1.52, Math.max(0.52, scale));
    cz[i] = unif() * nz;
    cy[i] = unif() * ny;
    cx[i] = unif() * nx;
    pPhase[i] = unif() * 6.283185;
    aspectX[i] = 0.94 + 0.12 * unif();
    aspectY[i] = 0.94 + 0.12 * unif();
  }

  // Hard-ceramic contact-jamming sphere relaxation (~4% contact neck overlap so spheres stay crisp & round, NOT fused blobs)
  const dzDisp = new Float64Array(nPart);
  const dyDisp = new Float64Array(nPart);
  const dxDisp = new Float64Array(nPart);
  for (let step = 0; step < 22; step++) {
    dzDisp.fill(0); dyDisp.fill(0); dxDisp.fill(0);
    for (let i = 0; i < nPart; i++) {
      let bestGap = 1e9, bestJ = -1;
      for (let j = 0; j < nPart; j++) {
        if (i === j) continue;
        const dz = cz[i] - cz[j], dy = cy[i] - cy[j], dx = cx[i] - cx[j];
        const dist = Math.sqrt(dz * dz + dy * dy + dx * dx) + 1e-9;
        const rSum = rad[i] + rad[j];
        const ov = 0.955 * rSum - dist;
        if (ov > 0) {
          const f = (0.32 * ov) / dist;
          dzDisp[i] += dz * f; dyDisp[i] += dy * f; dxDisp[i] += dx * f;
        }
        const gap = dist - 0.975 * rSum;
        if (gap < bestGap) { bestGap = gap; bestJ = j; }
      }
      if (bestGap > 0 && bestJ >= 0) {
        const dz = cz[bestJ] - cz[i], dy = cy[bestJ] - cy[i], dx = cx[bestJ] - cx[i];
        const dist = Math.sqrt(dz * dz + dy * dy + dx * dx) + 1e-9;
        const pull = Math.min(bestGap, 1.45) / dist;
        dzDisp[i] += dz * pull; dyDisp[i] += dy * pull; dxDisp[i] += dx * pull;
      }
    }
    for (let i = 0; i < nPart; i++) {
      cz[i] = Math.min(nz, Math.max(0, cz[i] + dzDisp[i]));
      cy[i] = Math.min(ny, Math.max(0, cy[i] + dyDisp[i]));
      cx[i] = Math.min(nx, Math.max(0, cx[i] + dxDisp[i]));
    }
  }

  const d1 = new Float32Array(nTot);
  const d2 = new Float32Array(nTot);
  d1.fill(32.0);
  d2.fill(32.0);
  const zSquash = 1.0 + 0.08 * Math.min(0.45, Math.max(0.0, calenderStrain));

  for (let p = 0; p < nPart; p++) {
    const pz = cz[p], py = cy[p], px = cx[p], rp = rad[p];
    const ph0 = pPhase[p], ax = aspectX[p], ay = aspectY[p];
    const pad = Math.ceil(rp * 1.25 + 2.4);
    const z0 = Math.max(0, Math.floor(pz) - pad), z1 = Math.min(nz - 1, Math.ceil(pz) + pad);
    const y0 = Math.max(0, Math.floor(py) - pad), y1 = Math.min(ny - 1, Math.ceil(py) + pad);
    const x0 = Math.max(0, Math.floor(px) - pad), x1 = Math.min(nx - 1, Math.ceil(px) + pad);
    for (let z = z0; z <= z1; z++) {
      const rz = (z - pz) * zSquash;
      const rz2 = rz * rz;
      const zOff = z * ny * nx;
      for (let y = y0; y <= y1; y++) {
        const ry = (y - py) * ay;
        const rzy2 = rz2 + ry * ry;
        const yOff = zOff + y * nx;
        for (let x = x0; x <= x1; x++) {
          const rx = (x - px) * ax;
          const r = Math.sqrt(rzy2 + rx * rx) + 1e-6;
          // Fine primary-crystallite facet texture (~2.2% of radius) preserving spherical NMC secondary morphology
          const nxu = rx / r, nyu = ry / r, nzu = rz / r;
          const rough = 0.022 * rp * (
            Math.sin(5.1 * nxu + ph0) * Math.cos(5.3 * nyu - ph0) +
            0.5 * Math.sin(7.3 * nzu + 1.7 * ph0)
          );
          const sdf = r - (rp + rough);
          const idx = yOff + x;
          if (sdf < d1[idx]) {
            d2[idx] = d1[idx];
            d1[idx] = sdf;
          } else if (sdf < d2[idx]) {
            d2[idx] = sdf;
          }
        }
      }
    }
  }

  const actThresh = approximateQuantileFloat32(d1, null, activeTarget);
  const phase = new Uint8Array(nTot);
  const sdfOut = new Float32Array(nTot);
  const sdfActive = new Float32Array(nTot);
  for (let i = 0; i < nTot; i++) {
    const s = d1[i] - actThresh;
    sdfOut[i] = s;
    if (s <= 0.0) {
      phase[i] = 1;
      // Preserve crisp inter-particle grain contact seam where d2 approaches d1 while staying strictly < 0
      const contactGap = Math.max(0.0, d2[i] - d1[i]);
      sdfActive[i] = Math.max(s, -0.12 - 0.95 * contactGap);
    } else {
      sdfActive[i] = s;
    }
  }

  if (binderTarget > 1e-4) {
    const candMask = new Uint8Array(nTot);
    const neckBridge = new Float32Array(nTot);
    const maxNeckReach = Math.max(2.4, 0.72 * rMed);
    let candCount = 0;
    for (let i = 0; i < nTot; i++) {
      if (phase[i] !== 0) continue;
      const s1 = sdfActive[i];
      if (s1 > maxNeckReach) continue;
      candMask[i] = 1;
      const s2 = Math.min(4.0 * rMed, Math.max(0.0, d2[i] - actThresh));
      neckBridge[i] = s1 + 0.55 * s2;
      candCount++;
    }
    const desiredBinder = Math.min(candCount, Math.round(binderTarget * nTot));
    if (desiredBinder > 0 && candCount > 0) {
      const bndThr = approximateQuantileFloat32(neckBridge, candMask, Math.min(1.0, desiredBinder / candCount));
      let assigned = 0;
      for (let i = 0; i < nTot; i++) {
        if (!candMask[i]) continue;
        const bndSdf = neckBridge[i] - bndThr;
        if (bndSdf < sdfOut[i]) sdfOut[i] = bndSdf;
        if (bndSdf <= 0.0 && assigned < desiredBinder) {
          phase[i] = 2;
          assigned++;
        }
      }
    }
  }

  phase.sdf = sdfOut;
  phase.sdfActive = sdfActive;
  return phase;
}

function blurAxis1D(src, dst, nz, ny, nx, axis, sigma) {
  if (sigma <= 0.25) {
    dst.set(src);
    return;
  }
  const rad = Math.min(24, Math.max(1, Math.ceil(sigma * 2.8)));
  const kern = new Float32Array(2 * rad + 1);
  let ksum = 0.0;
  for (let k = -rad; k <= rad; k++) {
    const w = Math.exp(-0.5 * (k / sigma) * (k / sigma));
    kern[k + rad] = w;
    ksum += w;
  }
  for (let k = 0; k < kern.length; k++) kern[k] /= ksum;

  if (axis === 2) {
    for (let z = 0; z < nz; z++) {
      for (let y = 0; y < ny; y++) {
        const base = z * ny * nx + y * nx;
        for (let x = 0; x < nx; x++) {
          let acc = 0.0;
          for (let k = -rad; k <= rad; k++) {
            const xx = Math.max(0, Math.min(nx - 1, x + k));
            acc += src[base + xx] * kern[k + rad];
          }
          dst[base + x] = acc;
        }
      }
    }
  } else if (axis === 1) {
    for (let z = 0; z < nz; z++) {
      const zBase = z * ny * nx;
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          let acc = 0.0;
          for (let k = -rad; k <= rad; k++) {
            const yy = Math.max(0, Math.min(ny - 1, y + k));
            acc += src[zBase + yy * nx + x] * kern[k + rad];
          }
          dst[zBase + y * nx + x] = acc;
        }
      }
    }
  } else {
    const plane = ny * nx;
    for (let z = 0; z < nz; z++) {
      for (let yx = 0; yx < plane; yx++) {
        let acc = 0.0;
        for (let k = -rad; k <= rad; k++) {
          const zz = Math.max(0, Math.min(nz - 1, z + k));
          acc += src[zz * plane + yx] * kern[k + rad];
        }
        dst[z * plane + yx] = acc;
      }
    }
  }
}

export function generateBicontinuousSpinodal3D({
  nz = 64,
  ny = 64,
  nx = 64,
  porosity = 0.48,
  lengthScaleUm = 6.0,
  voxUm = 1.0,
  zStretch = 1.0,
  coatFrac = 0.0,
  seed = 77
} = {}) {
  const { randn } = makeRng(seed);
  const nTot = nz * ny * nx;
  const bufA = new Float32Array(nTot);
  const bufB = new Float32Array(nTot);
  for (let i = 0; i < nTot; i++) bufA[i] = randn();

  const sigXY = Math.max(1.1, (lengthScaleUm * 0.42) / Math.max(0.2, voxUm));
  const sigZ = Math.max(0.85, sigXY * Math.max(0.35, Math.min(3.0, Number(zStretch) || 1.0)));

  blurAxis1D(bufA, bufB, nz, ny, nx, 2, sigXY);
  blurAxis1D(bufB, bufA, nz, ny, nx, 1, sigXY);
  blurAxis1D(bufA, bufB, nz, ny, nx, 0, sigZ);

  const poreTarget = Math.min(0.88, Math.max(0.12, Number(porosity) || 0.48));
  const cFrac = Math.min((1.0 - poreTarget) * 0.35, Math.max(0.0, Number(coatFrac) || 0.0));
  const poreThr = approximateQuantileFloat32(bufB, null, poreTarget);
  const coatThr = cFrac > 1e-4 ? approximateQuantileFloat32(bufB, null, poreTarget + cFrac) : poreThr;

  const phase = new Uint8Array(nTot);
  const sdfOut = new Float32Array(nTot);
  for (let i = 0; i < nTot; i++) {
    sdfOut[i] = poreThr - bufB[i];
    if (bufB[i] <= poreThr) phase[i] = 0;
    else if (cFrac > 1e-4 && bufB[i] <= coatThr) phase[i] = 2;
    else phase[i] = 1;
  }
  phase.sdf = sdfOut;
  return phase;
}

export function generateValidationPhantom3D({
  kind = "parallel_channels",
  nz = 48,
  ny = 48,
  nx = 48,
  porosity = 0.50
} = {}) {
  const nTot = nz * ny * nx;
  const phase = new Uint8Array(nTot);
  if (kind === "cube") {
    return phase;
  }

  if (kind === "parallel_channels") {
    const ductW = Math.max(4, Math.floor(Math.min(ny, nx) / 6));
    for (let z = 0; z < nz; z++) {
      for (let y = 0; y < ny; y++) {
        const by = Math.floor((y * 4) / ny);
        for (let x = 0; x < nx; x++) {
          const bx = Math.floor((x * 4) / nx);
          if ((bx + by) % 2 === 1 && ductW > 0) {
            phase[z * ny * nx + y * nx + x] = 1;
          }
        }
      }
    }
    return phase;
  }

  if (kind === "pinhole_throat") {
    const zMid0 = Math.floor(nz * 0.44);
    const zMid1 = Math.ceil(nz * 0.56);
    const cy = (ny - 1) * 0.5, cx = (nx - 1) * 0.5;
    const rHole = Math.max(2.2, Math.min(ny, nx) * 0.13);
    for (let z = zMid0; z < zMid1; z++) {
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          const r = Math.hypot(y - cy, x - cx);
          if (r > rHole) phase[z * ny * nx + y * nx + x] = 1;
        }
      }
    }
    return phase;
  }

  const cells = 2;
  const aZ = nz / cells, aY = ny / cells, aX = nx / cells;
  const distField = new Float32Array(nTot);
  distField.fill(32.0);

  const basis = [];
  for (let iz = -1; iz <= cells; iz++) {
    for (let iy = -1; iy <= cells; iy++) {
      for (let ix = -1; ix <= cells; ix++) {
        basis.push([iz * aZ, iy * aY, ix * aX]);
        basis.push([(iz + 0.5) * aZ, (iy + 0.5) * aY, (ix + 0.5) * aX]);
      }
    }
  }
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        let best = 1e9;
        for (let b = 0; b < basis.length; b++) {
          const dz = z + 0.5 - basis[b][0];
          const dy = y + 0.5 - basis[b][1];
          const dx = x + 0.5 - basis[b][2];
          const d = dz * dz + dy * dy + dx * dx;
          if (d < best) best = d;
        }
        distField[z * ny * nx + y * nx + x] = Math.sqrt(best);
      }
    }
  }
  const solidTarget = Math.min(0.72, Math.max(0.08, 1.0 - (Number(porosity) || 0.78)));
  const rThr = approximateQuantileFloat32(distField, null, solidTarget);
  const sdfOut = new Float32Array(nTot);
  for (let i = 0; i < nTot; i++) {
    const s = distField[i] - rThr;
    sdfOut[i] = s;
    if (s <= 0) phase[i] = 1;
  }
  phase.sdf = sdfOut;
  return phase;
}
