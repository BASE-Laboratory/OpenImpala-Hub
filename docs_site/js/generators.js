/**
 * Physics-based 3D microstructure synthesis (`Uint8Array` phase volumes + `Float32Array` signed distance fields
 * + companion 8-bit `Uint8Array` pseudo-XCT forward attenuation volumes).
 *
 * Shared deterministic specification with `src/openimpala_hub/engine/generators.py` (`Mulberry32` + Box-Muller PRNG):
 * 1. `generateCarbonFelt3D`: Periodic continuous elastica-draped PAN carbon fibres + needle-punched Z-ties
 *    with 3-pass post-pruning solid mass conservation calibrated to the Diamond Light Source Beamline I12 `451 kPa` scan.
 * 2. `generateCalenderedCathode3D`: Periodic cell-list DEM packing with true Z-calendering (`z_i <- z_i * (1 - strain)`),
 *    disjoint Laguerre power-diagram flat contact facets, and 2-pass post-pruning mass-conserving active solid + patchy floc CBD.
 * 3. `generateFlakeGraphiteAnode3D`: Oblate platelet periodic DEM packing with inverse-transpose calendering normal
 *    alignment (`n <- F^-T n_0 / ||F^-T n_0||`), disjoint Laguerre contact flats, and patchy floc CBD.
 * 4. `buildSmoothSdfFromPhase`: Sub-voxel signed distance field reconstruction for segmented XCT / `.npy` volumes.
 */

const _nowMs = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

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

function pbcDelta(d, L) {
  return d - L * Math.round(d / L);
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
 * Choose a balanced default voxel spacing so a `64³` box spans `~10–12` feature diameters
 * while keeping `~5.7–6.2` finite-volume cells across each feature diameter.
 */
export function autoVoxelSizeUm(genKind, featureUm) {
  const d = Math.max(2.0, Number(featureUm) || 10.0);
  if (genKind === "felt") {
    return Number((d / 5.73).toFixed(2)); // 10.6 um -> 1.85 um/px (~118 um box at 64^3)
  }
  if (genKind === "cathode") {
    return Number((d / 6.06).toFixed(2)); // 10.0 um -> 1.65 um/px (~106 um box at 64^3)
  }
  if (genKind === "anode") {
    return Number((d / 6.25).toFixed(2)); // 12.5 um -> 2.00 um/px (~128 um box at 64^3)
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
  const bins = 4096;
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

function fastQuantileCountFloat32(arr, count, q) {
  if (count <= 0) return 0.0;
  let vmin = 1e30, vmax = -1e30;
  for (let i = 0; i < count; i++) {
    const v = arr[i];
    if (v < vmin) vmin = v;
    if (v > vmax) vmax = v;
  }
  if (vmax <= vmin + 1e-12) return vmin;
  const bins = 4096;
  const hist = new Uint32Array(bins);
  const scale = (bins - 1) / (vmax - vmin);
  for (let i = 0; i < count; i++) {
    const b = Math.max(0, Math.min(bins - 1, ((arr[i] - vmin) * scale) | 0));
    hist[b]++;
  }
  const target = Math.max(0, Math.min(count - 1, Math.floor(q * count)));
  let acc = 0;
  for (let b = 0; b < bins; b++) {
    acc += hist[b];
    if (acc > target) {
      const frac = hist[b] > 0 ? (target - (acc - hist[b])) / hist[b] : 0.5;
      return vmin + (b + frac) / scale;
    }
  }
  return vmax;
}

/**
 * Find the largest periodic 6-connected component of `targetVal` in `phase`.
 */
function largestPeriodic6Component(phase, nz, ny, nx, targetVal, compId, queue) {
  const nTot = nz * ny * nx;
  const xy = ny * nx;
  compId.fill(0);
  let cid = 0, bestRoot = -1, bestSize = 0;
  for (let i = 0; i < nTot; i++) {
    if (phase[i] !== targetVal || compId[i] !== 0) continue;
    cid++;
    let head = 0, tail = 0;
    queue[tail++] = i;
    compId[i] = cid;
    while (head < tail) {
      const u = queue[head++];
      const z = (u / xy) | 0, rem = u - z * xy, y = (rem / nx) | 0, x = rem - y * nx;
      const v0 = ((z + 1) % nz) * xy + y * nx + x;
      const v1 = ((z + nz - 1) % nz) * xy + y * nx + x;
      const v2 = z * xy + ((y + 1) % ny) * nx + x;
      const v3 = z * xy + ((y + ny - 1) % ny) * nx + x;
      const v4 = z * xy + y * nx + ((x + 1) % nx);
      const v5 = z * xy + y * nx + ((x + nx - 1) % nx);
      if (phase[v0] === targetVal && compId[v0] === 0) { compId[v0] = cid; queue[tail++] = v0; }
      if (phase[v1] === targetVal && compId[v1] === 0) { compId[v1] = cid; queue[tail++] = v1; }
      if (phase[v2] === targetVal && compId[v2] === 0) { compId[v2] = cid; queue[tail++] = v2; }
      if (phase[v3] === targetVal && compId[v3] === 0) { compId[v3] = cid; queue[tail++] = v3; }
      if (phase[v4] === targetVal && compId[v4] === 0) { compId[v4] = cid; queue[tail++] = v4; }
      if (phase[v5] === targetVal && compId[v5] === 0) { compId[v5] = cid; queue[tail++] = v5; }
    }
    if (tail > bestSize) { bestSize = tail; bestRoot = cid; }
  }
  return { bestRoot, bestSize };
}

/**
 * Retain only `phase === 2` voxels reachable via periodic 6-connected paths from `phase === 1`.
 */
function pruneUnattachedPhase2Periodic(phase, nz, ny, nx, visited, queue) {
  const nTot = nz * ny * nx;
  const xy = ny * nx;
  visited.fill(0);
  let head = 0, tail = 0;
  for (let i = 0; i < nTot; i++) {
    if (phase[i] === 1) {
      visited[i] = 1;
      queue[tail++] = i;
    }
  }
  while (head < tail) {
    const u = queue[head++];
    const z = (u / xy) | 0, rem = u - z * xy, y = (rem / nx) | 0, x = rem - y * nx;
    const v0 = ((z + 1) % nz) * xy + y * nx + x;
    const v1 = ((z + nz - 1) % nz) * xy + y * nx + x;
    const v2 = z * xy + ((y + 1) % ny) * nx + x;
    const v3 = z * xy + ((y + ny - 1) % ny) * nx + x;
    const v4 = z * xy + y * nx + ((x + 1) % nx);
    const v5 = z * xy + y * nx + ((x + nx - 1) % nx);
    if (phase[v0] === 2 && !visited[v0]) { visited[v0] = 1; queue[tail++] = v0; }
    if (phase[v1] === 2 && !visited[v1]) { visited[v1] = 1; queue[tail++] = v1; }
    if (phase[v2] === 2 && !visited[v2]) { visited[v2] = 1; queue[tail++] = v2; }
    if (phase[v3] === 2 && !visited[v3]) { visited[v3] = 1; queue[tail++] = v3; }
    if (phase[v4] === 2 && !visited[v4]) { visited[v4] = 1; queue[tail++] = v4; }
    if (phase[v5] === 2 && !visited[v5]) { visited[v5] = 1; queue[tail++] = v5; }
  }
  let kept = 0, pruned = 0;
  for (let i = 0; i < nTot; i++) {
    if (phase[i] === 2) {
      if (visited[i]) kept++;
      else { phase[i] = 0; pruned++; }
    }
  }
  return { kept, pruned };
}

/**
 * Forward pseudo-XCT 8-bit greyscale synthesis (`Beer-Lambert` phase attenuation + subtle Fresnel edge contrast + photon noise).
 */
export function synthesizePseudoXctGreyscale3D(phase, sdf, nz, ny, nx, seed = 42) {
  const { randn } = makeRng((seed >>> 0) ^ 0x9e3779b9);
  const nTot = nz * ny * nx;
  const raw = new Uint8Array(nTot);
  const xy = ny * nx;
  for (let z = 0; z < nz; z++) {
    const zm = ((z + nz - 1) % nz) * xy, z0 = z * xy, zp = ((z + 1) % nz) * xy;
    for (let y = 0; y < ny; y++) {
      const ym = ((y + ny - 1) % ny) * nx, y0 = y * nx, yp = ((y + 1) % ny) * nx;
      for (let x = 0; x < nx; x++) {
        const xm = (x + nx - 1) % nx, xp = (x + 1) % nx;
        const idx = z0 + y0 + x;
        const p = phase[idx];
        let mu = p === 1 ? 194.0 : (p === 2 ? 116.0 : 38.0);
        if (sdf) {
          const s = sdf[idx];
          if (Math.abs(s) < 1.8) {
            const lap = (
              sdf[z0 + y0 + xm] + sdf[z0 + y0 + xp] +
              sdf[z0 + ym + x] + sdf[z0 + yp + x] +
              sdf[zm + y0 + x] + sdf[zp + y0 + x] - 6.0 * s
            );
            mu += -9.0 * lap;
          }
        }
        const val = Math.round(mu + 5.2 * randn());
        raw[idx] = val < 0 ? 0 : (val > 255 ? 255 : val);
      }
    }
  }
  return raw;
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

/**
 * Periodic continuous elastica-draped PAN carbon felt with 3-pass post-pruning mass conservation.
 */
export function generateCarbonFelt3D({
  nz = 64,
  ny = 64,
  nx = 64,
  basePorosity = 0.892,
  clampingKpa = 195.0,
  compressionStrain = null,
  fiberDiamUm = 10.6,
  voxUm = 1.85,
  inPlaneBias = 0.23,
  binderFrac = 0.0,
  wantPseudoXct = true,
  seed = 42
} = {}) {
  const tStart = _nowMs();
  const { unif, randn } = makeRng(seed);
  const epsZ = compressionStrain !== null && compressionStrain !== undefined
    ? Math.min(0.76, Math.max(0.0, Number(compressionStrain)))
    : Math.min(0.76, Math.max(0.0, strainFromClampingKpa(clampingKpa)));
  const rFib = Math.max(1.25, (fiberDiamUm * 0.5) / Math.max(0.25, voxUm));

  // Conserve solid carbon fibre mass under Z compression: (1 - eps) = (1 - eps_0) / (1 - eps_z)
  const nTot = nz * ny * nx;
  const baseSolid = Math.min(0.45, Math.max(0.05, 1.0 - basePorosity));
  const compaction = 1.0 / Math.max(0.22, 1.0 - epsZ);
  const targetSolidFrac = Math.min(0.76, baseSolid * compaction);
  const targetSolidVox = Math.round(targetSolidFrac * nTot);

  const Lx = nx, Ly = ny, Lz = nz;
  const Lz0 = Lz * compaction;
  const chords = [[1, 0], [0, 1], [1, 1], [1, -1]];
  const lenFactor = Math.max(0.84, 1.03 - 0.50 * targetSolidFrac);
  const targetLenTot = ((targetSolidFrac * Lx * Ly * Lz) / (Math.PI * rFib * rFib)) * lenFactor;
  const M = 18;
  const fRad = [];
  const fWrap = [];
  const nodePos = [];
  let accLen = 0.0;
  let fCount = 0;
  const zAmpScale = Math.max(0.6, Math.min(1.6, inPlaneBias / 0.23));

  while (accLen < targetLenTot && fCount < 320) {
    const isTie = (fCount === 0 || fCount === 2 || (fCount % 6 === 0));
    let mx = 0, my = 0, mz = 0;
    if (isTie) {
      mz = 1;
    } else {
      const ch = chords[Math.floor(unif() * chords.length)];
      mx = ch[0]; my = ch[1];
    }
    const rLoc = rFib * Math.min(1.40, Math.max(0.82, Math.exp(0.04 + randn() * 0.15)));
    const x0 = isTie ? (0.18 + 0.64 * unif()) * Lx : unif() * Lx;
    const y0 = isTie ? (0.18 + 0.64 * unif()) * Ly : unif() * Ly;
    const z0 = isTie ? 0.0 : unif() * Lz0;
    const hxy = Math.hypot(mx, my) || 1.0;
    const ampXY = (isTie ? 0.9 : 2.2) * rFib * randn();
    const ampZ = isTie ? 0.0 : (1.5 * zAmpScale * rFib * randn());
    const ph1 = unif() * Math.PI * 2.0, ph2 = unif() * Math.PI * 2.0;
    const wz = mz * Lz, wy = my * Ly, wx = mx * Lx;
    fRad.push(rLoc);
    fWrap.push(wz, wy, wx);
    for (let k = 0; k < M; k++) {
      const t = k / M;
      const s1 = Math.sin(2.0 * Math.PI * t + ph1);
      const s2 = Math.sin(2.0 * Math.PI * t + ph2);
      const pz = isTie ? (t * Lz) : ((z0 + ampZ * s2) * (1.0 - epsZ));
      const py = isTie ? (y0 + ampXY * Math.sin(2.0 * Math.PI * t + ph2)) : (y0 + t * wy + (mx / hxy) * ampXY * s1);
      const px = isTie ? (x0 + ampXY * s1) : (x0 + t * wx - (my / hxy) * ampXY * s1);
      nodePos.push(pz, py, px);
    }
    accLen += Math.hypot(wx, wy, wz) * ((rLoc / rFib) ** 2);
    fCount++;
  }

  // Periodic cell-list centerline contact repulsion + closed-chord Euler-Bernoulli bending drape
  const nNodes = fCount * M;
  const P = new Float64Array(nodePos);
  const disp = new Float64Array(nNodes * 3);
  const rSearch = Math.max(2.5, 2.35 * rFib);
  const gz = Math.max(1, Math.floor(Lz / rSearch));
  const gy = Math.max(1, Math.floor(Ly / rSearch));
  const gx = Math.max(1, Math.floor(Lx / rSearch));
  const head = new Int32Array(gz * gy * gx);
  const next = new Int32Array(nNodes);

  for (let it = 0; it < 14; it++) {
    head.fill(-1);
    for (let u = 0; u < nNodes; u++) {
      const pz = ((P[3 * u] % Lz) + Lz) % Lz;
      const py = ((P[3 * u + 1] % Ly) + Ly) % Ly;
      const px = ((P[3 * u + 2] % Lx) + Lx) % Lx;
      const iz = Math.min(gz - 1, ((pz / Lz) * gz) | 0);
      const iy = Math.min(gy - 1, ((py / Ly) * gy) | 0);
      const ix = Math.min(gx - 1, ((px / Lx) * gx) | 0);
      const c = (iz * gy + iy) * gx + ix;
      next[u] = head[c];
      head[c] = u;
    }
    disp.fill(0);
    for (let iz = 0; iz < gz; iz++) {
      for (let iy = 0; iy < gy; iy++) {
        for (let ix = 0; ix < gx; ix++) {
          const cA = (iz * gy + iy) * gx + ix;
          for (let dzc = -1; dzc <= 1; dzc++) {
            if (gz === 1 && dzc !== 0) continue;
            if (gz === 2 && dzc === -1) continue;
            const jz = (iz + dzc + gz) % gz;
            for (let dyc = -1; dyc <= 1; dyc++) {
              if (gy === 1 && dyc !== 0) continue;
              if (gy === 2 && dyc === -1) continue;
              const jy = (iy + dyc + gy) % gy;
              for (let dxc = -1; dxc <= 1; dxc++) {
                if (gx === 1 && dxc !== 0) continue;
                if (gx === 2 && dxc === -1) continue;
                const jx = (ix + dxc + gx) % gx;
                const cB = (jz * gy + jy) * gx + jx;
                if (cB < cA) continue;
                for (let u = head[cA]; u !== -1; u = next[u]) {
                  const fu = (u / M) | 0;
                  for (let v = (cA === cB ? next[u] : head[cB]); v !== -1; v = next[v]) {
                    const fv = (v / M) | 0;
                    if (fu === fv) continue;
                    const dz = pbcDelta(P[3 * u] - P[3 * v], Lz);
                    const dy = pbcDelta(P[3 * u + 1] - P[3 * v + 1], Ly);
                    const dx = pbcDelta(P[3 * u + 2] - P[3 * v + 2], Lx);
                    const dist = Math.hypot(dz, dy, dx) + 1e-9;
                    const minDist = (0.82 - 0.14 * epsZ) * (fRad[fu] + fRad[fv]);
                    if (dist < minDist) {
                      const push = (0.32 * (minDist - dist)) / dist;
                      disp[3 * u] += dz * push; disp[3 * u + 1] += dy * push; disp[3 * u + 2] += dx * push;
                      disp[3 * v] -= dz * push; disp[3 * v + 1] -= dy * push; disp[3 * v + 2] -= dx * push;
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    for (let u = 0; u < nNodes; u++) {
      P[3 * u] += Math.max(-1.1, Math.min(1.1, disp[3 * u]));
      P[3 * u + 1] += Math.max(-1.1, Math.min(1.1, disp[3 * u + 1]));
      P[3 * u + 2] += Math.max(-1.1, Math.min(1.1, disp[3 * u + 2]));
    }
    for (let f = 0; f < fCount; f++) {
      const wz = fWrap[3 * f], wy = fWrap[3 * f + 1], wx = fWrap[3 * f + 2];
      const base = f * M;
      const orig = P.slice(3 * base, 3 * (base + M));
      for (let k = 0; k < M; k++) {
        const km = k === 0 ? M - 1 : k - 1;
        const kp = k === M - 1 ? 0 : k + 1;
        const pzm = orig[3 * km] - (k === 0 ? wz : 0);
        const pym = orig[3 * km + 1] - (k === 0 ? wy : 0);
        const pxm = orig[3 * km + 2] - (k === 0 ? wx : 0);
        const pzp = orig[3 * kp] + (k === M - 1 ? wz : 0);
        const pyp = orig[3 * kp + 1] + (k === M - 1 ? wy : 0);
        const pxp = orig[3 * kp + 2] + (k === M - 1 ? wx : 0);
        const u = base + k;
        P[3 * u] = orig[3 * k] + 0.22 * (pzm - 2.0 * orig[3 * k] + pzp);
        P[3 * u + 1] = orig[3 * k + 1] + 0.22 * (pym - 2.0 * orig[3 * k + 1] + pyp);
        P[3 * u + 2] = orig[3 * k + 2] + 0.22 * (pxm - 2.0 * orig[3 * k + 2] + pxp);
      }
    }
  }

  // Seat any un-contacted fibre onto the Z-tie-anchored network so 0 fibres float in mid-air
  const fConn = new Uint8Array(fCount);
  for (let f = 0; f < fCount; f++) if (fWrap[3 * f] !== 0) fConn[f] = 1;
  if (!fConn.some((v) => v === 1) && fCount > 0) fConn[0] = 1;
  for (let sweep = 0; sweep < fCount; sweep++) {
    let anyNew = false;
    for (let f = 0; f < fCount; f++) {
      if (fConn[f]) continue;
      for (let g = 0; g < fCount && !fConn[f]; g++) {
        if (!fConn[g]) continue;
        const touchLim = 0.72 * (fRad[f] + fRad[g]);
        for (let kf = 0; kf < M && !fConn[f]; kf++) {
          const uf = f * M + kf;
          for (let kg = 0; kg < M; kg++) {
            const ug = g * M + kg;
            const d = Math.hypot(
              pbcDelta(P[3 * uf] - P[3 * ug], Lz),
              pbcDelta(P[3 * uf + 1] - P[3 * ug + 1], Ly),
              pbcDelta(P[3 * uf + 2] - P[3 * ug + 2], Lx)
            );
            if (d <= touchLim) { fConn[f] = 1; anyNew = true; break; }
          }
        }
      }
    }
    if (!anyNew) {
      let orphan = -1;
      for (let f = 0; f < fCount; f++) if (!fConn[f]) { orphan = f; break; }
      if (orphan < 0) break;
      let bestGap = 1e9, bestDz = 0, bestDy = 0, bestDx = 0, bestDist = 1.0;
      for (let g = 0; g < fCount; g++) {
        if (!fConn[g]) continue;
        const rSum = 0.68 * (fRad[orphan] + fRad[g]);
        for (let kf = 0; kf < M; kf++) {
          const uf = orphan * M + kf;
          for (let kg = 0; kg < M; kg++) {
            const ug = g * M + kg;
            const dz = pbcDelta(P[3 * ug] - P[3 * uf], Lz);
            const dy = pbcDelta(P[3 * ug + 1] - P[3 * uf + 1], Ly);
            const dx = pbcDelta(P[3 * ug + 2] - P[3 * uf + 2], Lx);
            const dist = Math.hypot(dz, dy, dx) + 1e-9;
            if (dist - rSum < bestGap) {
              bestGap = dist - rSum; bestDz = dz; bestDy = dy; bestDx = dx; bestDist = dist;
            }
          }
        }
      }
      if (bestGap > 0) {
        const s = bestGap / bestDist;
        for (let kf = 0; kf < M; kf++) {
          const uf = orphan * M + kf;
          P[3 * uf] += bestDz * s; P[3 * uf + 1] += bestDy * s; P[3 * uf + 2] += bestDx * s;
        }
      }
      fConn[orphan] = 1;
    }
  }

  // Periodic capsule rasterisation into normalized radial field rho = d_centerline / r_loc
  const rho1 = new Float32Array(nTot);
  const rho2 = new Float32Array(nTot);
  rho1.fill(32.0);
  rho2.fill(32.0);
  const zSquash = 1.0 + 0.04 * epsZ;
  const xyInv = 1.0 / zSquash;

  for (let f = 0; f < fCount; f++) {
    const rLoc = fRad[f], invR = 1.0 / rLoc;
    const wz = fWrap[3 * f], wy = fWrap[3 * f + 1], wx = fWrap[3 * f + 2];
    const pad = Math.ceil(rLoc * 1.65 + 2.2);
    const base = f * M;
    for (let k = 0; k < M; k++) {
      const kp = k === M - 1 ? 0 : k + 1;
      const az = P[3 * (base + k)], ay = P[3 * (base + k) + 1], ax = P[3 * (base + k) + 2];
      const bz = P[3 * (base + kp)] + (k === M - 1 ? wz : 0);
      const by = P[3 * (base + kp) + 1] + (k === M - 1 ? wy : 0);
      const bx = P[3 * (base + kp) + 2] + (k === M - 1 ? wx : 0);
      const abz = bz - az, aby = by - ay, abx = bx - ax;
      const ab2 = abz * abz + aby * aby + abx * abx + 1e-12;
      const mz = Math.round(0.5 * (az + bz)), my = Math.round(0.5 * (ay + by)), mx = Math.round(0.5 * (ax + bx));
      const rz = Math.ceil(0.5 * Math.abs(abz) + pad);
      const ry = Math.ceil(0.5 * Math.abs(aby) + pad);
      const rx = Math.ceil(0.5 * Math.abs(abx) + pad);
      for (let oz = -rz; oz <= rz; oz++) {
        const z = ((mz + oz) % nz + nz) % nz;
        const qz = (mz + oz + 0.5) - az;
        const zOff = z * ny * nx;
        for (let oy = -ry; oy <= ry; oy++) {
          const y = ((my + oy) % ny + ny) % ny;
          const qy = (my + oy + 0.5) - ay;
          const yOff = zOff + y * nx;
          const dotZY = qz * abz + qy * aby;
          for (let ox = -rx; ox <= rx; ox++) {
            const x = ((mx + ox) % nx + nx) % nx;
            const qx = (mx + ox + 0.5) - ax;
            let t = (dotZY + qx * abx) / ab2;
            if (t < 0.0) t = 0.0; else if (t > 1.0) t = 1.0;
            const dz = (qz - t * abz) * zSquash;
            const dy = (qy - t * aby) * xyInv;
            const dx = (qx - t * abx) * xyInv;
            const rn = Math.hypot(dz, dy, dx) * invR;
            const idx = yOff + x;
            if (rn < rho1[idx]) {
              rho2[idx] = rho1[idx];
              rho1[idx] = rn;
            } else if (rn < rho2[idx]) {
              rho2[idx] = rn;
            }
          }
        }
      }
    }
  }

  const phase = new Uint8Array(nTot);
  const compId = new Int32Array(nTot);
  const queue = new Int32Array(nTot);
  let lambda = fastQuantileCountFloat32(rho1, nTot, targetSolidFrac);
  for (let pass = 0; pass < 3; pass++) {
    for (let i = 0; i < nTot; i++) phase[i] = rho1[i] <= lambda ? 1 : 0;
    const { bestRoot, bestSize } = largestPeriodic6Component(phase, nz, ny, nx, 1, compId, queue);
    let pruned = 0;
    for (let i = 0; i < nTot; i++) {
      if (phase[i] === 1 && compId[i] !== bestRoot) {
        phase[i] = 0;
        pruned++;
      }
    }
    if (Math.abs(targetSolidVox - bestSize) <= Math.max(4, Math.round(0.0005 * nTot)) || pass === 2) break;
    lambda = fastQuantileCountFloat32(rho1, nTot, Math.min(0.85, (targetSolidVox + pruned) / nTot));
  }

  const sdfOut = new Float32Array(nTot);
  for (let i = 0; i < nTot; i++) {
    sdfOut[i] = (rho1[i] - lambda) * rFib;
  }

  const coatTarget = Math.min(0.18, Math.max(0.0, Number(binderFrac) || 0.0));
  if (coatTarget > 1e-4) {
    const candScores = new Float32Array(nTot);
    const candIdx = new Int32Array(nTot);
    let nCand = 0;
    const maxShellDist = Math.max(2.0, 0.90 * rFib);
    for (let idx = 0; idx < nTot; idx++) {
      if (phase[idx] !== 0) continue;
      const s1 = sdfOut[idx];
      if (s1 > maxShellDist) continue;
      const s2 = Math.min(4.5 * rFib, Math.max(0.0, (rho2[idx] - lambda) * rFib));
      candScores[nCand] = s1 + 0.58 * s2;
      candIdx[nCand] = idx;
      nCand++;
    }
    const targetCoatVox = Math.round(coatTarget * nTot);
    const visited = new Uint8Array(nTot);
    let wantCoat = Math.min(nCand, targetCoatVox);
    if (nCand > 0 && wantCoat > 0) {
      const sdfAct = new Float32Array(sdfOut);
      let thr = 0.0;
      for (let pass = 0; pass < 2; pass++) {
        thr = fastQuantileCountFloat32(candScores, nCand, Math.min(1.0, wantCoat / nCand));
        for (let k = 0; k < nCand; k++) phase[candIdx[k]] = candScores[k] <= thr ? 2 : 0;
        const { kept, pruned } = pruneUnattachedPhase2Periodic(phase, nz, ny, nx, visited, queue);
        if (Math.abs(targetCoatVox - kept) <= Math.max(4, Math.round(0.001 * nTot)) || pass === 1) break;
        wantCoat = Math.min(nCand, targetCoatVox + pruned);
      }
      for (let k = 0; k < nCand; k++) {
        const idx = candIdx[k];
        if (phase[idx] === 2) {
          const bndSdf = Math.min(-0.05, candScores[k] - thr);
          if (bndSdf < sdfOut[idx]) sdfOut[idx] = bndSdf;
        }
      }
      phase.sdfActive = sdfAct;
    }
  }

  phase.sdf = sdfOut;
  if (wantPseudoXct) {
    phase.rawVol = synthesizePseudoXctGreyscale3D(phase, sdfOut, nz, ny, nx, seed);
  }
  phase.genMs = Math.round(_nowMs() - tStart);
  return phase;
}

/**
 * Shared Periodic Jammed DEM + True Z-Calendering + Disjoint Laguerre Flat-Contact Facets + Patchy Floc CBD.
 */
function generateCalenderedGranularCore3D({
  nz = 64,
  ny = 64,
  nx = 64,
  porosity = null,
  uncalenderedPorosity = null,
  calenderStrain = 0.20,
  binderFrac = null,
  binderSolidShare = null,
  d50Um = 10.0,
  voxUm = 1.65,
  aspectOb = 1.0,
  wantPseudoXct = true,
  seed = 108
} = {}) {
  const tStart = _nowMs();
  const { unif, randn } = makeRng(seed);
  const strain = Math.max(0.0, Math.min(0.42, Number(calenderStrain) || 0.0));
  const Lx = nx, Ly = ny, Lz = nz;
  const Lz0 = Lz / (1.0 - strain);
  const nTot = nz * ny * nx;

  // Resolve conserved reference & calendered phase fractions:
  // If uncalenderedPorosity is supplied, solid(strain) = (1 - eps_0) / (1 - strain).
  // Otherwise, legacy `porosity` specifies the achieved porosity at `strain`, corresponding to
  // solid_0 = (1 - porosity) * (1 - strain).
  let active0, cbd0, targetActiveFrac, targetCbdFrac;
  if (uncalenderedPorosity !== null && uncalenderedPorosity !== undefined) {
    const eps0 = Math.min(0.78, Math.max(0.25, Number(uncalenderedPorosity)));
    const solid0 = 1.0 - eps0;
    const share = (binderSolidShare !== null && binderSolidShare !== undefined)
      ? Math.min(0.42, Math.max(0.0, Number(binderSolidShare)))
      : (binderFrac !== null && binderFrac !== undefined
        ? Math.min(0.42, Math.max(0.0, Number(binderFrac)) / Math.max(1e-6, solid0))
        : (aspectOb > 1.2 ? 0.08 : 0.16));
    active0 = solid0 * (1.0 - share);
    cbd0 = solid0 * share;
    targetActiveFrac = Math.min(0.88, active0 / (1.0 - strain));
    targetCbdFrac = Math.min(0.92 - targetActiveFrac, cbd0 / (1.0 - strain));
  } else {
    const poreTarget = Math.min(0.76, Math.max(0.14, Number(porosity ?? 0.35)));
    const solidAtStrain = 1.0 - poreTarget;
    const cbdAtStrain = (binderSolidShare !== null && binderSolidShare !== undefined)
      ? solidAtStrain * Math.min(0.42, Math.max(0.0, Number(binderSolidShare)))
      : Math.min(solidAtStrain * 0.42, Math.max(0.0, Number(binderFrac ?? 0.12)));
    targetActiveFrac = Math.max(0.08, solidAtStrain - cbdAtStrain);
    targetCbdFrac = Math.max(0.0, cbdAtStrain);
    active0 = targetActiveFrac * (1.0 - strain);
    cbd0 = targetCbdFrac * (1.0 - strain);
  }
  const targetActiveVox = Math.round(targetActiveFrac * nTot);
  const targetCbdVox = Math.round(targetCbdFrac * nTot);

  const rMedVox = Math.max(2.2, (d50Um * 0.5) / Math.max(0.2, voxUm));
  const vol0 = Lx * Ly * Lz0;
  const targetActVol0 = active0 * vol0;
  const radii = [];
  const normals = [];
  let sumVol = 0.0;

  while (sumVol < targetActVol0 && radii.length < 15000) {
    const isFine = (radii.length % 4 === 0);
    const s = isFine ? Math.exp(-0.28 + randn() * 0.14) : Math.exp(0.05 + randn() * 0.16);
    const rEq = rMedVox * Math.min(1.45, Math.max(0.55, s));
    const v = (4.0 / 3.0) * Math.PI * rEq * rEq * rEq;
    if (sumVol + v > targetActVol0 * 1.015 && radii.length > 12) break;
    radii.push(rEq);
    // Inverse-transpose normal transformation n <- F^-T n_0 under F = diag(1 - strain, 1, 1)
    const tilt0 = (aspectOb > 1.2 ? 0.55 : 1.57) * randn();
    const phi0 = unif() * Math.PI * 2.0;
    const nz0 = Math.cos(tilt0) / (1.0 - strain);
    const ny0 = Math.sin(tilt0) * Math.sin(phi0);
    const nx0 = Math.sin(tilt0) * Math.cos(phi0);
    const nNorm = Math.hypot(nz0, ny0, nx0) + 1e-12;
    normals.push(nz0 / nNorm, ny0 / nNorm, nx0 / nNorm);
    sumVol += v;
  }

  const nPart = radii.length;
  const normArr = new Float64Array(normals);
  const vScale = Math.cbrt(targetActVol0 / Math.max(1e-9, sumVol));
  const rad = new Float64Array(nPart);
  let rMax = 0.0;
  for (let i = 0; i < nPart; i++) {
    rad[i] = radii[i] * vScale;
    if (rad[i] > rMax) rMax = rad[i];
  }

  // Stratified shuffled periodic lattice placement (homogeneous across octants, zero void caverns)
  const cz = new Float64Array(nPart);
  const cy = new Float64Array(nPart);
  const cx = new Float64Array(nPart);
  const gSide = Math.max(1, Math.ceil(Math.cbrt(nPart)));
  const totalCells = gSide * gSide * gSide;
  const order = new Int32Array(totalCells);
  for (let k = 0; k < totalCells; k++) order[k] = k;
  for (let k = totalCells - 1; k > 0; k--) {
    const j = Math.floor(unif() * (k + 1));
    const tmp = order[k]; order[k] = order[j]; order[j] = tmp;
  }
  for (let i = 0; i < nPart; i++) {
    const cell = order[i % totalCells];
    const iz = (cell / (gSide * gSide)) | 0;
    const iy = ((cell / gSide) | 0) % gSide;
    const ix = cell % gSide;
    cz[i] = ((iz + 0.15 + 0.70 * unif()) / gSide) * Lz0;
    cy[i] = ((iy + 0.15 + 0.70 * unif()) / gSide) * Ly;
    cx[i] = ((ix + 0.15 + 0.70 * unif()) / gSide) * Lx;
  }

  function buildCellList(boxZ, rSearch) {
    const gz = Math.max(1, Math.floor(boxZ / rSearch));
    const gy = Math.max(1, Math.floor(Ly / rSearch));
    const gx = Math.max(1, Math.floor(Lx / rSearch));
    const head = new Int32Array(gz * gy * gx);
    head.fill(-1);
    const next = new Int32Array(nPart);
    for (let i = 0; i < nPart; i++) {
      const iz = Math.min(gz - 1, Math.max(0, ((cz[i] / boxZ) * gz) | 0));
      const iy = Math.min(gy - 1, Math.max(0, ((cy[i] / Ly) * gy) | 0));
      const ix = Math.min(gx - 1, Math.max(0, ((cx[i] / Lx) * gx) | 0));
      const c = (iz * gy + iy) * gx + ix;
      next[i] = head[c];
      head[c] = i;
    }
    return { gz, gy, gx, head, next };
  }

  function relaxPeriodicDEM(boxZ, steps, overlapTolFrac) {
    const rSearch = Math.max(3.0, 2.15 * rMax * Math.cbrt(aspectOb));
    const fz = new Float64Array(nPart);
    const fy = new Float64Array(nPart);
    const fx = new Float64Array(nPart);
    const zMetric = aspectOb > 1.2 ? 1.35 : 1.0;
    const xyMetric = aspectOb > 1.2 ? 0.86 : 1.0;

    for (let st = 0; st < steps; st++) {
      const { gz, gy, gx, head, next } = buildCellList(boxZ, rSearch);
      fz.fill(0); fy.fill(0); fx.fill(0);
      for (let iz = 0; iz < gz; iz++) {
        for (let iy = 0; iy < gy; iy++) {
          for (let ix = 0; ix < gx; ix++) {
            const cA = (iz * gy + iy) * gx + ix;
            for (let dzc = -1; dzc <= 1; dzc++) {
              if (gz === 1 && dzc !== 0) continue;
              if (gz === 2 && dzc === -1) continue;
              const jz = (iz + dzc + gz) % gz;
              for (let dyc = -1; dyc <= 1; dyc++) {
                if (gy === 1 && dyc !== 0) continue;
                if (gy === 2 && dyc === -1) continue;
                const jy = (iy + dyc + gy) % gy;
                for (let dxc = -1; dxc <= 1; dxc++) {
                  if (gx === 1 && dxc !== 0) continue;
                  if (gx === 2 && dxc === -1) continue;
                  const jx = (ix + dxc + gx) % gx;
                  const cB = (jz * gy + jy) * gx + jx;
                  if (cB < cA) continue;
                  for (let i = head[cA]; i !== -1; i = next[i]) {
                    for (let j = (cA === cB ? next[i] : head[cB]); j !== -1; j = next[j]) {
                      const dz = pbcDelta(cz[i] - cz[j], boxZ);
                      const dy = pbcDelta(cy[i] - cy[j], Ly);
                      const dx = pbcDelta(cx[i] - cx[j], Lx);
                      const dEff = Math.hypot(dz * zMetric, dy * xyMetric, dx * xyMetric) + 1e-9;
                      const rSum = (rad[i] + rad[j]) * (1.0 - overlapTolFrac);
                      if (dEff < rSum) {
                        const push = (0.34 * (rSum - dEff)) / dEff;
                        fz[i] += dz * push; fy[i] += dy * push; fx[i] += dx * push;
                        fz[j] -= dz * push; fy[j] -= dy * push; fx[j] -= dx * push;
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
      for (let i = 0; i < nPart; i++) {
        cz[i] = ((cz[i] + Math.max(-1.5, Math.min(1.5, fz[i]))) % boxZ + boxZ) % boxZ;
        cy[i] = ((cy[i] + Math.max(-1.5, Math.min(1.5, fy[i]))) % Ly + Ly) % Ly;
        cx[i] = ((cx[i] + Math.max(-1.5, Math.min(1.5, fx[i]))) % Lx + Lx) % Lx;
      }
    }
  }

  // 1. Uncalendered bed relaxation -> 2. Z-calendering z_i <- z_i*(1 - strain) -> 3. Jammed overlap relaxation
  relaxPeriodicDEM(Lz0, 16, 0.015);
  for (let i = 0; i < nPart; i++) cz[i] *= (1.0 - strain);
  relaxPeriodicDEM(Lz, 22, 0.025 + 0.22 * strain);

  // 4. Seat any under-coordinated rattler onto its nearest neighbour
  const rSearchNb = Math.max(3.5, 2.5 * rMax * Math.cbrt(aspectOb));
  {
    const { gz, gy, gx, head, next } = buildCellList(Lz, rSearchNb);
    for (let i = 0; i < nPart; i++) {
      const iz = Math.min(gz - 1, Math.max(0, ((cz[i] / Lz) * gz) | 0));
      const iy = Math.min(gy - 1, Math.max(0, ((cy[i] / Ly) * gy) | 0));
      const ix = Math.min(gx - 1, Math.max(0, ((cx[i] / Lx) * gx) | 0));
      let bestGap = 1e9, bestJ = -1;
      for (let dzc = -1; dzc <= 1; dzc++) {
        if (gz === 1 && dzc !== 0) continue;
        if (gz === 2 && dzc === -1) continue;
        const jz = (iz + dzc + gz) % gz;
        for (let dyc = -1; dyc <= 1; dyc++) {
          if (gy === 1 && dyc !== 0) continue;
          if (gy === 2 && dyc === -1) continue;
          const jy = (iy + dyc + gy) % gy;
          for (let dxc = -1; dxc <= 1; dxc++) {
            if (gx === 1 && dxc !== 0) continue;
            if (gx === 2 && dxc === -1) continue;
            const jx = (ix + dxc + gx) % gx;
            for (let j = head[(jz * gy + jy) * gx + jx]; j !== -1; j = next[j]) {
              if (j === i) continue;
              const dz = pbcDelta(cz[j] - cz[i], Lz);
              const dy = pbcDelta(cy[j] - cy[i], Ly);
              const dx = pbcDelta(cx[j] - cx[i], Lx);
              const gap = Math.hypot(dz, dy, dx) - (rad[i] + rad[j]);
              if (gap < bestGap) { bestGap = gap; bestJ = j; }
            }
          }
        }
      }
      if (bestGap > -0.22 && bestJ >= 0) {
        const dz = pbcDelta(cz[bestJ] - cz[i], Lz);
        const dy = pbcDelta(cy[bestJ] - cy[i], Ly);
        const dx = pbcDelta(cx[bestJ] - cx[i], Lx);
        const d = Math.hypot(dz, dy, dx) + 1e-9;
        const shift = bestGap + 0.26;
        cz[i] = ((cz[i] + (dz / d) * shift) % Lz + Lz) % Lz;
        cy[i] = ((cy[i] + (dy / d) * shift) % Ly + Ly) % Ly;
        cx[i] = ((cx[i] + (dx / d) * shift) % Lx + Lx) % Lx;
      }
    }
  }

  // 5. Disjoint Laguerre Power-Diagram Cell Assignment + Tight Oblate AABB
  const power1 = new Float32Array(nTot);
  const power2 = new Float32Array(nTot);
  const rho1 = new Float32Array(nTot);
  const rho2 = new Float32Array(nTot);
  const rOwn = new Float32Array(nTot);
  power1.fill(1e9); power2.fill(1e9);
  rho1.fill(32.0); rho2.fill(32.0);

  const isOblate = aspectOb > 1.05;
  const obShort = Math.pow(aspectOb, 2.0 / 3.0);
  const obLong = 1.0 / Math.pow(aspectOb, 1.0 / 3.0);
  const maxStretch = isOblate ? (1.0 / obLong) : 1.0;

  for (let i = 0; i < nPart; i++) {
    const Ri = rad[i];
    const Ri2 = Ri * Ri;
    const invRi = 1.0 / Ri;
    const nzU = normArr[3 * i], nyU = normArr[3 * i + 1], nxU = normArr[3 * i + 2];
    let reachZ, reachY, reachX;
    if (isOblate) {
      const aLong = Ri * maxStretch * 1.18 + 2.0;
      const aShort = (Ri / obShort) * 1.18 + 2.0;
      reachZ = Math.ceil(Math.hypot(nzU * aShort, Math.sqrt(Math.max(0.0, 1.0 - nzU * nzU)) * aLong));
      reachY = Math.ceil(Math.hypot(nyU * aShort, Math.sqrt(Math.max(0.0, 1.0 - nyU * nyU)) * aLong));
      reachX = Math.ceil(Math.hypot(nxU * aShort, Math.sqrt(Math.max(0.0, 1.0 - nxU * nxU)) * aLong));
    } else {
      reachZ = reachY = reachX = Math.ceil(Ri * 1.18 + 2.2);
    }

    const czi = cz[i], cyi = cy[i], cxi = cx[i];
    const rzi = Math.round(czi), ryi = Math.round(cyi), rxi = Math.round(cxi);

    for (let oz = -reachZ; oz <= reachZ; oz++) {
      const z = ((rzi + oz) % nz + nz) % nz;
      const dz = (rzi + oz + 0.5) - czi;
      const dz2 = dz * dz;
      const zOff = z * ny * nx;
      for (let oy = -reachY; oy <= reachY; oy++) {
        const y = ((ryi + oy) % ny + ny) % ny;
        const dy = (ryi + oy + 0.5) - cyi;
        const dzy2 = dz2 + dy * dy;
        const yOff = zOff + y * nx;
        const dotZY = dz * nzU + dy * nyU;
        for (let ox = -reachX; ox <= reachX; ox++) {
          const x = ((rxi + ox) % nx + nx) % nx;
          const dx = (rxi + ox + 0.5) - cxi;
          let r2;
          if (isOblate) {
            const dotN = dotZY + dx * nxU;
            const pz = dz - dotN * nzU, py = dy - dotN * nyU, px = dx - dotN * nxU;
            r2 = (dotN * obShort) * (dotN * obShort) + (pz * pz + py * py + px * px) * (obLong * obLong);
          } else {
            r2 = dzy2 + dx * dx;
          }
          const pwr = r2 - Ri2;
          const idx = yOff + x;
          if (pwr < power1[idx]) {
            power2[idx] = power1[idx];
            rho2[idx] = rho1[idx];
            power1[idx] = pwr;
            rho1[idx] = Math.sqrt(r2) * invRi;
            rOwn[idx] = Ri;
          } else if (pwr < power2[idx]) {
            power2[idx] = pwr;
            rho2[idx] = Math.sqrt(r2) * invRi;
          }
        }
      }
    }
  }

  // 6. Two-pass post-pruning mass conservation for active solid (`phase === 1`)
  const phase = new Uint8Array(nTot);
  const compId = new Int32Array(nTot);
  const queue = new Int32Array(nTot);
  let lambda = fastQuantileCountFloat32(rho1, nTot, targetActiveFrac);

  for (let pass = 0; pass < 2; pass++) {
    for (let i = 0; i < nTot; i++) phase[i] = rho1[i] <= lambda ? 1 : 0;
    const { bestRoot, bestSize } = largestPeriodic6Component(phase, nz, ny, nx, 1, compId, queue);
    let prunedSolid = 0;
    for (let i = 0; i < nTot; i++) {
      if (phase[i] === 1 && compId[i] !== bestRoot) {
        phase[i] = 0;
        prunedSolid++;
      }
    }
    if (Math.abs(targetActiveVox - bestSize) <= Math.max(4, Math.round(0.0005 * nTot)) || pass === 1) break;
    const adjFrac = Math.min(0.92, (targetActiveVox + prunedSolid) / nTot);
    lambda = fastQuantileCountFloat32(rho1, nTot, adjFrac);
  }

  const sdfOut = new Float32Array(nTot);
  const sdfActive = new Float32Array(nTot);
  for (let i = 0; i < nTot; i++) {
    const rRef = rOwn[i] || rMedVox;
    const sSphere = (rho1[i] - lambda) * rRef;
    if (phase[i] === 1) {
      const seam = 0.25 * (power2[i] - power1[i]) / Math.max(1.5, rRef);
      const sAct = Math.max(sSphere, -0.10 - seam);
      sdfActive[i] = sAct;
      sdfOut[i] = sAct;
    } else {
      const sExt = Math.max(0.04, sSphere);
      sdfActive[i] = sExt;
      sdfOut[i] = sExt;
    }
  }

  // 7. Patchy flocculated interstitial CBD (`phase === 2`) with shared Mulberry32 smoothing & 2-pass mass balance
  if (targetCbdVox > 0) {
    const { randn: randnFloc } = makeRng((seed >>> 0) ^ 0xa5a55a5a);
    const floc = new Float32Array(nTot);
    const tmp = new Float32Array(nTot);
    for (let k = 0; k < nTot; k++) floc[k] = randnFloc();
    const xy = ny * nx;
    for (let pass = 0; pass < 2; pass++) {
      for (let z = 0; z < nz; z++) {
        for (let y = 0; y < ny; y++) {
          const r0 = z * xy + y * nx;
          for (let x = 0; x < nx; x++) {
            tmp[r0 + x] = 0.25 * floc[r0 + ((x + nx - 1) % nx)] + 0.5 * floc[r0 + x] + 0.25 * floc[r0 + ((x + 1) % nx)];
          }
        }
      }
      for (let z = 0; z < nz; z++) {
        const z0 = z * xy;
        for (let y = 0; y < ny; y++) {
          const ym = ((y + ny - 1) % ny) * nx, y0 = y * nx, yp = ((y + 1) % ny) * nx;
          for (let x = 0; x < nx; x++) {
            floc[z0 + y0 + x] = 0.25 * tmp[z0 + ym + x] + 0.5 * tmp[z0 + y0 + x] + 0.25 * tmp[z0 + yp + x];
          }
        }
      }
      for (let z = 0; z < nz; z++) {
        const zm = ((z + nz - 1) % nz) * xy, z0 = z * xy, zp = ((z + 1) % nz) * xy;
        for (let p = 0; p < xy; p++) {
          tmp[z0 + p] = 0.25 * floc[zm + p] + 0.5 * floc[z0 + p] + 0.25 * floc[zp + p];
        }
      }
      floc.set(tmp);
    }

    const candScores = new Float32Array(nTot);
    const candIdx = new Int32Array(nTot);
    let nCand = 0;
    const maxReach = Math.max(2.2, 0.68 * rMedVox);
    for (let idx = 0; idx < nTot; idx++) {
      if (phase[idx] !== 0) continue;
      const s1 = sdfActive[idx];
      if (s1 > maxReach) continue;
      const s2 = Math.min(3.5 * rMedVox, Math.max(0.0, (rho2[idx] - lambda) * (rOwn[idx] || rMedVox)));
      candScores[nCand] = s1 + 0.55 * s2 - 1.85 * floc[idx];
      candIdx[nCand] = idx;
      nCand++;
    }

    const visited = new Uint8Array(nTot);
    let wantCbd = Math.min(nCand, targetCbdVox);
    let thr = 0.0;
    for (let pass = 0; pass < 2 && nCand > 0; pass++) {
      thr = fastQuantileCountFloat32(candScores, nCand, Math.min(1.0, wantCbd / nCand));
      for (let k = 0; k < nCand; k++) phase[candIdx[k]] = candScores[k] <= thr ? 2 : 0;
      const { kept, pruned } = pruneUnattachedPhase2Periodic(phase, nz, ny, nx, visited, queue);
      if (Math.abs(targetCbdVox - kept) <= Math.max(4, Math.round(0.001 * nTot)) || pass === 1) break;
      wantCbd = Math.min(nCand, targetCbdVox + pruned);
    }
    for (let k = 0; k < nCand; k++) {
      const idx = candIdx[k];
      if (phase[idx] === 2) {
        const bndSdf = Math.min(-0.05, candScores[k] - thr);
        if (bndSdf < sdfOut[idx]) sdfOut[idx] = bndSdf;
      }
    }
  }

  phase.sdf = sdfOut;
  phase.sdfActive = sdfActive;
  if (wantPseudoXct) {
    phase.rawVol = synthesizePseudoXctGreyscale3D(phase, sdfOut, nz, ny, nx, seed);
  }
  phase.genMs = Math.round(_nowMs() - tStart);
  return phase;
}

export function generateCalenderedCathode3D(opts = {}) {
  return generateCalenderedGranularCore3D({
    nz: 64,
    ny: 64,
    nx: 64,
    d50Um: 10.0,
    voxUm: 1.65,
    calenderStrain: 0.18,
    aspectOb: 1.0,
    seed: 108,
    ...opts
  });
}

export function generateFlakeGraphiteAnode3D(opts = {}) {
  return generateCalenderedGranularCore3D({
    nz: 64,
    ny: 64,
    nx: 64,
    uncalenderedPorosity: opts.porosity === undefined ? (opts.uncalenderedPorosity ?? 0.50) : opts.uncalenderedPorosity,
    d50Um: 12.5,
    voxUm: 2.00,
    calenderStrain: 0.22,
    binderSolidShare: opts.binderSolidShare ?? (opts.binderFrac === undefined ? 0.08 : null),
    aspectOb: opts.aspectRatio ?? 2.8,
    seed: 208,
    ...opts
  });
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
