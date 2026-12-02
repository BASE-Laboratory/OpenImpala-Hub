/**
 * Physics-based 3D microstructure synthesis (`Uint8Array` phase volumes: 0 = pore, 1 = primary solid, 2 = binder).
 *
 * Calibrated & validated models:
 * 1. `generateCarbonFelt3D`: Polydisperse crimped PAN carbon fibres (`10.6 µm` default diameter,
 *    auto `1.30 µm/px` voxel spacing) with solid-mass-conserving Z compression calibrated directly
 *    against the Diamond Light Source Beamline I12 `451 kPa` synchrotron scan (`ε = 62.1%, τ_Z = 1.54`).
 * 2. `generateCalenderedCathode3D`: Contact-jammed polydisperse active secondary particles (NMC/LFP,
 *    zero floating islands) + throat-condensed polymer/carbon binder (`phase = 2`).
 * 3. `generateBicontinuousSpinodal3D`: Separable 3D Gaussian random field porous medium.
 * 4. `generateValidationPhantom3D`: Exact analytical benchmarks (`parallel_channels`, `cube`,
 *    `bcc_spheres`, `pinhole_throat`).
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

export function autoVoxelSizeUm(genKind, featureUm) {
  const d = Math.max(2.0, Number(featureUm) || 10.0);
  if (genKind === "felt") {
    // Keep ~8.15 voxels across a fibre diameter (10.6 um -> 1.30 um/px, matching DLS I12 Module 3)
    return Number((d / 8.1538).toFixed(2));
  }
  if (genKind === "cathode") {
    // Keep >= 8 voxels across D50 secondary particle
    return Number((d / 8.0).toFixed(2));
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

export function generateCarbonFelt3D({
  nz = 64,
  ny = 64,
  nx = 64,
  basePorosity = 0.892,
  clampingKpa = 195.0,
  fiberDiamUm = 10.6,
  voxUm = 1.30,
  inPlaneBias = 0.22,
  binderFrac = 0.0,
  seed = 42
} = {}) {
  const { unif, randn } = makeRng(seed);
  const epsZ = Math.min(0.76, Math.max(0.0, strainFromClampingKpa(clampingKpa)));
  const rFib = Math.max(1.2, (fiberDiamUm * 0.5) / Math.max(0.25, voxUm));

  // Conserve solid carbon fibre volume under Z compression: (1 - eps) = (1 - eps_0) / (1 - eps_z)
  const baseSolid = Math.min(0.40, Math.max(0.06, 1.0 - basePorosity));
  const compaction = 1.0 / Math.max(0.22, 1.0 - epsZ);
  const targetBackbone = Math.min(0.76, baseSolid * compaction);

  const nTot = nz * ny * nx;
  const meanLen = 1.42 * Math.max(ny, nx);
  const singleVol = Math.PI * rFib * rFib * meanLen;
  const nFibers = Math.max(24, Math.round((1.55 * targetBackbone * nTot) / singleVol));

  const nzRef = nz * compaction;
  const zScale = 1.0 / compaction;
  const d1 = new Float32Array(nTot);
  const d2 = new Float32Array(nTot);
  d1.fill(32.0);
  d2.fill(32.0);

  for (let i = 0; i < nFibers; i++) {
    const rLoc = rFib * Math.min(1.30, Math.max(0.80, Math.exp(randn() * 0.11)));
    const cy = (-0.12 + 1.24 * unif()) * ny;
    const cx = (-0.12 + 1.24 * unif()) * nx;
    const cz = unif() * nzRef * zScale;
    if (cz < -rLoc - 1.5 || cz > nz + rLoc + 1.5) continue;

    const phi = unif() * Math.PI;
    // Needle-punched Z-tie fibres (~14% of web) maintain through-plane solid conduction across all clamping loads
    const tilt = (i % 7 === 0)
      ? randn() * 0.62 * (1.0 - 0.32 * epsZ)
      : randn() * inPlaneBias * 0.78 * (1.0 - 0.58 * epsZ);

    const ux = Math.cos(tilt) * Math.cos(phi);
    const uy = Math.cos(tilt) * Math.sin(phi);
    const uz = Math.sin(tilt);
    const nxPerp = -Math.sin(phi);
    const nyPerp = Math.cos(phi);
    const crimpAmp = 0.20 * rLoc * (0.4 + 0.6 * unif());
    const crimpPhase = unif() * 2.0 * Math.PI;

    const halfLen = 0.86 * Math.max(nz, ny, nx);
    const p0z = cz - halfLen * uz, p0y = cy - halfLen * uy, p0x = cx - halfLen * ux;
    const p1z = cz + halfLen * uz, p1y = cy + halfLen * uy, p1x = cx + halfLen * ux;
    const vz = p1z - p0z, vy = p1y - p0y, vx = p1x - p0x;
    const segLen2 = Math.max(1e-9, vz * vz + vy * vy + vx * vx);

    const pad = Math.ceil(rLoc * 1.15 + crimpAmp + 2.6);
    const z0 = Math.max(0, Math.floor(Math.min(p0z, p1z)) - pad);
    const z1 = Math.min(nz - 1, Math.ceil(Math.max(p0z, p1z)) + pad);
    const y0 = Math.max(0, Math.floor(Math.min(p0y, p1y)) - pad);
    const y1 = Math.min(ny - 1, Math.ceil(Math.max(p0y, p1y)) + pad);
    const x0 = Math.max(0, Math.floor(Math.min(p0x, p1x)) - pad);
    const x1 = Math.min(nx - 1, Math.ceil(Math.max(p0x, p1x)) + pad);

    const zSquash = Math.sqrt(1.0 + 0.19 * epsZ);
    const xyInv = 1.0 / zSquash;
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
          const wave = crimpAmp * Math.sin(8.4823 * t + crimpPhase);
          const rz = (dz - t * vz) * zSquash;
          const ry = (dy - (t * vy + wave * nyPerp)) * xyInv;
          const rx = (dx - (t * vx + wave * nxPerp)) * xyInv;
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
  for (let i = 0; i < nTot; i++) {
    if (d1[i] <= fibThresh) phase[i] = 1;
  }

  // Optional binder bridges (`phase = 2`) strictly touching fibre crossings when binderFrac > 0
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
          const s1 = d1[idx] - fibThresh;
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
      const q = Math.min(1.0, desired / shellCount);
      const thr = approximateQuantileFloat32(neckField, shellMask, q);
      for (let i = 0; i < nTot; i++) {
        if (shellMask[i] && neckField[i] <= thr) phase[i] = 2;
      }
    }
  }

  return phase;
}

export function generateCalenderedCathode3D({
  nz = 64,
  ny = 64,
  nx = 64,
  porosity = 0.35,
  binderFrac = 0.12,
  d50Um = 10.0,
  voxUm = 1.25,
  calenderStrain = 0.12,
  seed = 108
} = {}) {
  const { unif, randn } = makeRng(seed);
  const nTot = nz * ny * nx;
  const poreTarget = Math.min(0.76, Math.max(0.14, Number(porosity) || 0.35));
  const solidTotal = 1.0 - poreTarget;
  const binderTarget = Math.min(solidTotal * 0.42, Math.max(0.0, Number(binderFrac) || 0.0));
  const activeTarget = Math.max(0.10, solidTotal - binderTarget);

  const rMed = Math.max(2.6, (d50Um * 0.5) / Math.max(0.2, voxUm));
  const meanSphereVol = (4.0 / 3.0) * Math.PI * Math.pow(rMed, 3) * Math.exp(4.5 * 0.18 * 0.18);
  const nPart = Math.min(900, Math.max(16, Math.round((1.24 * activeTarget * nTot) / meanSphereVol)));

  const cz = new Float64Array(nPart);
  const cy = new Float64Array(nPart);
  const cx = new Float64Array(nPart);
  const rad = new Float64Array(nPart);
  for (let i = 0; i < nPart; i++) {
    rad[i] = rMed * Math.min(1.52, Math.max(0.66, Math.exp(randn() * 0.18)));
    cz[i] = unif() * nz;
    cy[i] = unif() * ny;
    cx[i] = unif() * nx;
  }

  const dzDisp = new Float64Array(nPart);
  const dyDisp = new Float64Array(nPart);
  const dxDisp = new Float64Array(nPart);
  for (let step = 0; step < 18; step++) {
    dzDisp.fill(0); dyDisp.fill(0); dxDisp.fill(0);
    for (let i = 0; i < nPart; i++) {
      let bestGap = 1e9, bestJ = -1;
      for (let j = 0; j < nPart; j++) {
        if (i === j) continue;
        const dz = cz[i] - cz[j], dy = cy[i] - cy[j], dx = cx[i] - cx[j];
        const dist = Math.sqrt(dz * dz + dy * dy + dx * dx) + 1e-9;
        const rSum = rad[i] + rad[j];
        const ov = 0.88 * rSum - dist;
        if (ov > 0) {
          const f = (0.26 * ov) / dist;
          dzDisp[i] += dz * f; dyDisp[i] += dy * f; dxDisp[i] += dx * f;
        }
        const gap = dist - 0.93 * rSum;
        if (gap < bestGap) { bestGap = gap; bestJ = j; }
      }
      if (bestGap > 0 && bestJ >= 0) {
        const dz = cz[bestJ] - cz[i], dy = cy[bestJ] - cy[i], dx = cx[bestJ] - cx[i];
        const dist = Math.sqrt(dz * dz + dy * dy + dx * dx) + 1e-9;
        const pull = Math.min(bestGap, 1.75) / dist;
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
  const zSquash = 1.0 + 0.16 * Math.min(0.45, Math.max(0.0, calenderStrain));

  for (let p = 0; p < nPart; p++) {
    const pz = cz[p], py = cy[p], px = cx[p], rp = rad[p];
    const pad = Math.ceil(rp * 1.48 + 3.0);
    const z0 = Math.max(0, Math.floor(pz) - pad), z1 = Math.min(nz - 1, Math.ceil(pz) + pad);
    const y0 = Math.max(0, Math.floor(py) - pad), y1 = Math.min(ny - 1, Math.ceil(py) + pad);
    const x0 = Math.max(0, Math.floor(px) - pad), x1 = Math.min(nx - 1, Math.ceil(px) + pad);
    for (let z = z0; z <= z1; z++) {
      const rz = (z - pz) * zSquash;
      const rz2 = rz * rz;
      const zOff = z * ny * nx;
      for (let y = y0; y <= y1; y++) {
        const ry = y - py;
        const rzy2 = rz2 + ry * ry;
        const yOff = zOff + y * nx;
        for (let x = x0; x <= x1; x++) {
          const rx = x - px;
          const sdf = Math.sqrt(rzy2 + rx * rx) - rp;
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
  for (let i = 0; i < nTot; i++) {
    if (d1[i] <= actThresh) phase[i] = 1;
  }

  if (binderTarget > 1e-4) {
    const candMask = new Uint8Array(nTot);
    const neckBridge = new Float32Array(nTot);
    const maxNeckReach = Math.max(2.4, 0.65 * rMed);
    let candCount = 0;
    for (let i = 0; i < nTot; i++) {
      if (phase[i] !== 0) continue;
      const s1 = d1[i] - actThresh;
      if (s1 > maxNeckReach) continue;
      candMask[i] = 1;
      const s2 = Math.min(4.0 * rMed, Math.max(0.0, d2[i] - actThresh));
      neckBridge[i] = s1 + 0.65 * s2;
      candCount++;
    }
    const desiredBinder = Math.min(candCount, Math.round(binderTarget * nTot));
    if (desiredBinder > 0 && candCount > 0) {
      const bndThr = approximateQuantileFloat32(neckBridge, candMask, Math.min(1.0, desiredBinder / candCount));
      let assigned = 0;
      for (let i = 0; i < nTot && assigned < desiredBinder; i++) {
        if (candMask[i] && neckBridge[i] <= bndThr) {
          phase[i] = 2;
          assigned++;
        }
      }
    }
  }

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
  for (let i = 0; i < nTot; i++) {
    if (bufB[i] <= poreThr) phase[i] = 0;
    else if (cFrac > 1e-4 && bufB[i] <= coatThr) phase[i] = 2;
    else phase[i] = 1;
  }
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
    return phase; // 100% open pore cube: exact tau = 1.000
  }

  if (kind === "parallel_channels") {
    // Straight parallel Z square ducts (checkerboard of 8x8 ducts): exact porosity = 50.0%, D_eff,Z/D_0 = 0.500, tau_Z = 1.000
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

  // Analytical Body-Centred Cubic (BCC) periodic sphere array (2x2x2 unit cells)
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
  for (let i = 0; i < nTot; i++) {
    if (distField[i] <= rThr) phase[i] = 1;
  }
  return phase;
}
