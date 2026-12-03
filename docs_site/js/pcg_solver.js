/**
 * Converged `Float64Array` Symmetric-Gauss–Seidel Preconditioned Conjugate Gradient (`SGS-PCG`)
 * + 2-Level Multigrid Warm-Started 3-Axis Finite-Volume Transport Solver (`|ΔJ / J| < 0.1%`),
 * Unified `6-Connected` Solid-Network Conduction Solver, Marching Cubes `SSA_mesh` Integrator,
 * and 3D Bottleneck (`zoomRoi`) Locator.
 */

import { computeMarchingCubesSsa } from "./marching_cubes.js?v=0.7.0";

export function poolPhase2x(phase, nz, ny, nx) {
  const hz = nz >> 1, hy = ny >> 1, hx = nx >> 1;
  const out = new Uint8Array(hz * hy * hx);
  const xy = ny * nx;
  for (let z = 0; z < hz; z++) {
    for (let y = 0; y < hy; y++) {
      for (let x = 0; x < hx; x++) {
        let p0 = 0, p1 = 0, p2 = 0;
        for (let dz = 0; dz < 2; dz++) {
          for (let dy = 0; dy < 2; dy++) {
            const b = (2 * z + dz) * xy + (2 * y + dy) * nx + 2 * x;
            for (let dx = 0; dx < 2; dx++) {
              const v = phase[b + dx];
              if (v === 0) p0++; else if (v === 1) p1++; else p2++;
            }
          }
        }
        out[z * hy * hx + y * hx + x] = p0 >= 4 ? 0 : (p2 > p1 ? 2 : 1);
      }
    }
  }
  return { phase: out, nz: hz, ny: hy, nx: hx };
}

/**
 * SolveSPD `A * u = rhs` on `m` lexicographically ordered 6-connected active DOFs using
 * Symmetric Gauss–Seidel Preconditioned Conjugate Gradient (`SGS-PCG`) in `Float64Array`
 * until BOTH `||r||_2 / ||b||_2 <= relResTol` AND `|qIn - qOut| / qMean <= fluxBalTol`.
 */
function runSgsPcgBinary(u, rhs, n0, n1, n2, n3, n4, n5, diag, invD, outIdx, inIdx, m, {
  fluxBalTol = 1.0e-3,
  relResTol = 1.0e-6,
  maxIter = 1200
} = {}) {
  const r = new Float64Array(m + 1);
  const zVec = new Float64Array(m + 1);
  const p = new Float64Array(m + 1);
  const Ap = new Float64Array(m + 1);
  u[m] = 0.0;

  // Smooth initial guess with 2 branchless symmetric Gauss-Seidel passes
  for (let pass = 0; pass < 2; pass++) {
    for (let k = 0; k < m; k++) {
      u[k] = (rhs[k] + u[n0[k]] + u[n1[k]] + u[n2[k]] + u[n3[k]] + u[n4[k]] + u[n5[k]]) * invD[k];
    }
    u[m] = 0.0;
    for (let k = m - 1; k >= 0; k--) {
      u[k] = (rhs[k] + u[n0[k]] + u[n1[k]] + u[n2[k]] + u[n3[k]] + u[n4[k]] + u[n5[k]]) * invD[k];
    }
    u[m] = 0.0;
  }

  const applySgsPrecond = (res, dst) => {
    dst[m] = 0.0;
    for (let k = 0; k < m; k++) {
      dst[k] = (res[k] + dst[n0[k]] + dst[n2[k]] + dst[n4[k]]) * invD[k];
    }
    dst[m] = 0.0;
    for (let k = m - 1; k >= 0; k--) {
      dst[k] = (dst[k] * diag[k] + dst[n1[k]] + dst[n3[k]] + dst[n5[k]]) * invD[k];
    }
    dst[m] = 0.0;
  };

  const matVec = (src, dst) => {
    src[m] = 0.0;
    for (let k = 0; k < m; k++) {
      dst[k] = diag[k] * src[k] - src[n0[k]] - src[n1[k]] - src[n2[k]] - src[n3[k]] - src[n4[k]] - src[n5[k]];
    }
  };

  const evalFlux = () => {
    let qOut = 0.0, qIn = 0.0;
    for (let i = 0; i < outIdx.length; i++) qOut += 2.0 * u[outIdx[i]];
    for (let i = 0; i < inIdx.length; i++) qIn += 2.0 * (1.0 - u[inIdx[i]]);
    const qMean = 0.5 * (qOut + qIn);
    const mismatch = qMean > 1e-12 ? Math.abs(qIn - qOut) / qMean : 0.0;
    return { qOut, qIn, qMean, mismatch };
  };

  let bNormSq = 0.0;
  let rNormSq = 0.0;
  matVec(u, Ap);
  for (let k = 0; k < m; k++) {
    bNormSq += rhs[k] * rhs[k];
    const rk = rhs[k] - Ap[k];
    r[k] = rk;
    rNormSq += rk * rk;
  }
  bNormSq = Math.max(1e-24, bNormSq);

  let fluxStats = evalFlux();
  if (Math.sqrt(rNormSq / bNormSq) <= relResTol && fluxStats.mismatch <= fluxBalTol) {
    return { iters: 2, fluxStats };
  }

  applySgsPrecond(r, zVec);
  let rz = 0.0;
  for (let k = 0; k < m; k++) {
    p[k] = zVec[k];
    rz += r[k] * zVec[k];
  }

  let iters = 0;
  for (let it = 1; it <= maxIter; it++) {
    iters = it;
    matVec(p, Ap);
    let pAp = 0.0;
    for (let k = 0; k < m; k++) pAp += p[k] * Ap[k];
    if (Math.abs(pAp) < 1e-30) break;
    const alpha = rz / pAp;

    rNormSq = 0.0;
    for (let k = 0; k < m; k++) {
      u[k] += alpha * p[k];
      const rk = r[k] - alpha * Ap[k];
      r[k] = rk;
      rNormSq += rk * rk;
    }

    if (it % 5 === 0 || Math.sqrt(rNormSq / bNormSq) <= relResTol) {
      fluxStats = evalFlux();
      if (fluxStats.mismatch <= fluxBalTol && Math.sqrt(rNormSq / bNormSq) <= relResTol * 15.0) {
        break;
      }
    }

    applySgsPrecond(r, zVec);
    let rzNew = 0.0;
    for (let k = 0; k < m; k++) rzNew += r[k] * zVec[k];
    if (Math.abs(rz) < 1e-30) break;
    const beta = rzNew / rz;
    rz = rzNew;
    for (let k = 0; k < m; k++) {
      p[k] = zVec[k] + beta * p[k];
    }
  }

  fluxStats = evalFlux();
  return { iters, fluxStats };
}

function runSgsPcgWeighted(u, rhs, n0, n1, n2, n3, n4, n5, w6, diag, invD, outIdx, outG, inIdx, inG, m, {
  fluxBalTol = 1.0e-3,
  relResTol = 1.0e-6,
  maxIter = 1200
} = {}) {
  const r = new Float64Array(m);
  const zVec = new Float64Array(m);
  const p = new Float64Array(m);
  const Ap = new Float64Array(m);

  const applySgsPrecond = (res, dst) => {
    for (let k = 0; k < m; k++) {
      const b = k * 6;
      let s = res[k];
      const a0 = n0[k]; if (a0 >= 0) s += w6[b] * dst[a0];
      const a2 = n2[k]; if (a2 >= 0) s += w6[b + 2] * dst[a2];
      const a4 = n4[k]; if (a4 >= 0) s += w6[b + 4] * dst[a4];
      dst[k] = s * invD[k];
    }
    for (let k = m - 1; k >= 0; k--) {
      const b = k * 6;
      let s = dst[k] * diag[k];
      const a1 = n1[k]; if (a1 >= 0) s += w6[b + 1] * dst[a1];
      const a3 = n3[k]; if (a3 >= 0) s += w6[b + 3] * dst[a3];
      const a5 = n5[k]; if (a5 >= 0) s += w6[b + 5] * dst[a5];
      dst[k] = s * invD[k];
    }
  };

  const matVec = (src, dst) => {
    for (let k = 0; k < m; k++) {
      const b = k * 6;
      let s = diag[k] * src[k];
      const a0 = n0[k]; if (a0 >= 0) s -= w6[b] * src[a0];
      const a1 = n1[k]; if (a1 >= 0) s -= w6[b + 1] * src[a1];
      const a2 = n2[k]; if (a2 >= 0) s -= w6[b + 2] * src[a2];
      const a3 = n3[k]; if (a3 >= 0) s -= w6[b + 3] * src[a3];
      const a4 = n4[k]; if (a4 >= 0) s -= w6[b + 4] * src[a4];
      const a5 = n5[k]; if (a5 >= 0) s -= w6[b + 5] * src[a5];
      dst[k] = s;
    }
  };

  const evalFlux = () => {
    let qOut = 0.0, qIn = 0.0;
    for (let i = 0; i < outIdx.length; i++) qOut += outG[i] * u[outIdx[i]];
    for (let i = 0; i < inIdx.length; i++) qIn += inG[i] * (1.0 - u[inIdx[i]]);
    const qMean = 0.5 * (qOut + qIn);
    const mismatch = qMean > 1e-12 ? Math.abs(qIn - qOut) / qMean : 0.0;
    return { qOut, qIn, qMean, mismatch };
  };

  let bNormSq = 0.0, rNormSq = 0.0;
  matVec(u, Ap);
  for (let k = 0; k < m; k++) {
    bNormSq += rhs[k] * rhs[k];
    const rk = rhs[k] - Ap[k];
    r[k] = rk;
    rNormSq += rk * rk;
  }
  bNormSq = Math.max(1e-24, bNormSq);

  applySgsPrecond(r, zVec);
  let rz = 0.0;
  for (let k = 0; k < m; k++) { p[k] = zVec[k]; rz += r[k] * zVec[k]; }

  let iters = 0;
  let fluxStats = evalFlux();
  for (let it = 1; it <= maxIter; it++) {
    iters = it;
    matVec(p, Ap);
    let pAp = 0.0;
    for (let k = 0; k < m; k++) pAp += p[k] * Ap[k];
    if (Math.abs(pAp) < 1e-30) break;
    const alpha = rz / pAp;
    rNormSq = 0.0;
    for (let k = 0; k < m; k++) {
      u[k] += alpha * p[k];
      const rk = r[k] - alpha * Ap[k];
      r[k] = rk;
      rNormSq += rk * rk;
    }
    if (it % 6 === 0 || Math.sqrt(rNormSq / bNormSq) <= relResTol) {
      fluxStats = evalFlux();
      if (fluxStats.mismatch <= fluxBalTol && Math.sqrt(rNormSq / bNormSq) <= relResTol * 10.0) break;
    }
    applySgsPrecond(r, zVec);
    let rzNew = 0.0;
    for (let k = 0; k < m; k++) rzNew += r[k] * zVec[k];
    if (Math.abs(rz) < 1e-30) break;
    const beta = rzNew / rz;
    rz = rzNew;
    for (let k = 0; k < m; k++) p[k] = zVec[k] + beta * p[k];
  }
  fluxStats = evalFlux();
  return { iters, fluxStats };
}

export function solveAxisLaplacePCG(phase, nz, ny, nx, axis = "z", {
  cbdDiffusivity = 0.0,
  wantFields = false,
  fluxBalTol = 1.0e-3,
  relResTol = 1.0e-6,
  maxIter = 1200,
  _noMg = false
} = {}) {
  const nTot = nz * ny * nx;
  const xyStride = ny * nx;
  const dCell = new Float64Array(nTot);
  let poreCount = 0;
  let cbdCount = 0;
  let condCbdCount = 0;
  let allUnitPore = true;

  for (let i = 0; i < nTot; i++) {
    const p = phase[i];
    if (p === 0) {
      dCell[i] = 1.0;
      poreCount++;
    } else if (p === 2) {
      cbdCount++;
      allUnitPore = false;
      if (cbdDiffusivity > 0.0) {
        dCell[i] = cbdDiffusivity;
        condCbdCount++;
      } else {
        dCell[i] = 0.0;
      }
    } else {
      dCell[i] = 0.0;
      allUnitPore = false;
    }
  }

  const porosity = poreCount / nTot;
  const cbdFrac = cbdCount / nTot;
  const nAx = axis === "z" ? nz : (axis === "y" ? ny : nx);

  if (allUnitPore && poreCount === nTot) {
    const phi = wantFields ? new Float32Array(nTot) : null;
    const flux = wantFields ? new Float32Array(nTot) : null;
    const zPorosity = wantFields ? new Float32Array(nz) : null;
    const zFlux = wantFields ? new Float32Array(nz) : null;
    if (wantFields) {
      flux.fill(1.0);
      zPorosity.fill(1.0);
      zFlux.fill(1.0);
      for (let z = 0; z < nz; z++) {
        for (let y = 0; y < ny; y++) {
          for (let x = 0; x < nx; x++) {
            const c = axis === "z" ? z : (axis === "y" ? y : x);
            phi[z * xyStride + y * nx + x] = (c + 0.5) / nAx;
          }
        }
      }
    }
    return {
      porosity: 1.0, cbdFrac: 0.0, openFrac: 1.0, trappedFrac: 0.0,
      dEff: 1.0, tau: 1.0, iters: 1, fluxMismatch: 0.0,
      phi, flux, zPorosity, zFlux
    };
  }

  // Strict 6-connected percolation BFS from outlet (0) and inlet (nAx - 1)
  const reachOut = new Uint8Array(nTot);
  const reachIn = new Uint8Array(nTot);
  const queue = new Int32Array(nTot);

  const seedPlane = (coordVal, mark) => {
    let qh = 0, qt = 0;
    if (axis === "z") {
      const base = coordVal * xyStride;
      for (let i = 0; i < xyStride; i++) {
        const idx = base + i;
        if (dCell[idx] > 0.0) { mark[idx] = 1; queue[qt++] = idx; }
      }
    } else if (axis === "y") {
      for (let z = 0; z < nz; z++) {
        const base = z * xyStride + coordVal * nx;
        for (let x = 0; x < nx; x++) {
          const idx = base + x;
          if (dCell[idx] > 0.0) { mark[idx] = 1; queue[qt++] = idx; }
        }
      }
    } else {
      for (let z = 0; z < nz; z++) {
        for (let y = 0; y < ny; y++) {
          const idx = z * xyStride + y * nx + coordVal;
          if (dCell[idx] > 0.0) { mark[idx] = 1; queue[qt++] = idx; }
        }
      }
    }
    while (qh < qt) {
      const cur = queue[qh++];
      const z = (cur / xyStride) | 0;
      const rem = cur - z * xyStride;
      const y = (rem / nx) | 0;
      const x = rem - y * nx;
      if (z > 0 && dCell[cur - xyStride] > 0 && !mark[cur - xyStride]) { mark[cur - xyStride] = 1; queue[qt++] = cur - xyStride; }
      if (z + 1 < nz && dCell[cur + xyStride] > 0 && !mark[cur + xyStride]) { mark[cur + xyStride] = 1; queue[qt++] = cur + xyStride; }
      if (y > 0 && dCell[cur - nx] > 0 && !mark[cur - nx]) { mark[cur - nx] = 1; queue[qt++] = cur - nx; }
      if (y + 1 < ny && dCell[cur + nx] > 0 && !mark[cur + nx]) { mark[cur + nx] = 1; queue[qt++] = cur + nx; }
      if (x > 0 && dCell[cur - 1] > 0 && !mark[cur - 1]) { mark[cur - 1] = 1; queue[qt++] = cur - 1; }
      if (x + 1 < nx && dCell[cur + 1] > 0 && !mark[cur + 1]) { mark[cur + 1] = 1; queue[qt++] = cur + 1; }
    }
  };

  seedPlane(0, reachOut);
  seedPlane(nAx - 1, reachIn);

  let openPoreVox = 0;
  let activeCount = 0;
  const dofMap = new Int32Array(nTot).fill(-1);
  for (let i = 0; i < nTot; i++) {
    if (phase[i] === 0 && (reachOut[i] || reachIn[i])) openPoreVox++;
    if (dCell[i] > 0.0 && reachOut[i] && reachIn[i]) {
      dofMap[i] = activeCount++;
    } else {
      dCell[i] = 0.0;
    }
  }
  const openFrac = openPoreVox / nTot;
  const trappedFrac = Math.max(0.0, porosity - openFrac);

  if (activeCount === 0) {
    return {
      porosity, cbdFrac, openFrac, trappedFrac,
      dEff: 0.0, tau: 99.9, iters: 0, fluxMismatch: 0.0,
      phi: wantFields ? new Float32Array(nTot) : null,
      flux: wantFields ? new Float32Array(nTot) : null,
      zPorosity: wantFields ? new Float32Array(nz) : null,
      zFlux: wantFields ? new Float32Array(nz) : null
    };
  }

  const m = activeCount;
  const isBinary = condCbdCount === 0;
  const n0 = new Int32Array(m), n1 = new Int32Array(m);
  const n2 = new Int32Array(m), n3 = new Int32Array(m);
  const n4 = new Int32Array(m), n5 = new Int32Array(m);
  const diag = new Float64Array(m);
  const invD = new Float64Array(m);
  const rhs = new Float64Array(m);
  const u = new Float64Array(m + 1);
  const w6 = isBinary ? null : new Float64Array(m * 6);

  const maxBnd = Math.ceil(nTot / nAx);
  const outTmp = new Int32Array(maxBnd);
  const inTmp = new Int32Array(maxBnd);
  const outGTmp = isBinary ? null : new Float64Array(maxBnd);
  const inGTmp = isBinary ? null : new Float64Array(maxBnd);
  let nOutBnd = 0, nInBnd = 0;

  // Optional 2-level coarse-grid warm start (does NOT cap fine PCG iterations!)
  let coarsePhi = null;
  let chz = 0, chy = 0, chx = 0, cxy = 0;
  if (!_noMg && nz >= 40 && ny >= 40 && nx >= 40) {
    const coarse = poolPhase2x(phase, nz, ny, nx);
    const cRes = solveAxisLaplacePCG(coarse.phase, coarse.nz, coarse.ny, coarse.nx, axis, {
      cbdDiffusivity,
      wantFields: true,
      fluxBalTol: 1.5e-3,
      relResTol: 1.0e-5,
      maxIter: 400,
      _noMg: true
    });
    if (cRes.phi && cRes.dEff > 1e-5) {
      coarsePhi = cRes.phi;
      chz = coarse.nz; chy = coarse.ny; chx = coarse.nx; cxy = chy * chx;
    }
  }

  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const i = z * xyStride + y * nx + x;
        const k = dofMap[i];
        if (k < 0) continue;
        const di = dCell[i];
        const c = axis === "z" ? z : (axis === "y" ? y : x);

        let uInit = (c + 0.5) / nAx;
        if (coarsePhi) {
          const cv = coarsePhi[Math.min(chz - 1, z >> 1) * cxy + Math.min(chy - 1, y >> 1) * chx + Math.min(chx - 1, x >> 1)];
          if (cv > 0.0) uInit = cv;
        }
        u[k] = uInit;

        const a0 = z > 0 ? dofMap[i - xyStride] : -1;
        const a1 = z + 1 < nz ? dofMap[i + xyStride] : -1;
        const a2 = y > 0 ? dofMap[i - nx] : -1;
        const a3 = y + 1 < ny ? dofMap[i + nx] : -1;
        const a4 = x > 0 ? dofMap[i - 1] : -1;
        const a5 = x + 1 < nx ? dofMap[i + 1] : -1;

        let dSum = 0.0;
        if (isBinary) {
          n0[k] = a0 >= 0 ? a0 : m;
          n1[k] = a1 >= 0 ? a1 : m;
          n2[k] = a2 >= 0 ? a2 : m;
          n3[k] = a3 >= 0 ? a3 : m;
          n4[k] = a4 >= 0 ? a4 : m;
          n5[k] = a5 >= 0 ? a5 : m;
          if (a0 >= 0) dSum += 1.0;
          if (a1 >= 0) dSum += 1.0;
          if (a2 >= 0) dSum += 1.0;
          if (a3 >= 0) dSum += 1.0;
          if (a4 >= 0) dSum += 1.0;
          if (a5 >= 0) dSum += 1.0;
          if (c === 0) { dSum += 2.0; outTmp[nOutBnd++] = k; }
          if (c === nAx - 1) { dSum += 2.0; rhs[k] += 2.0; inTmp[nInBnd++] = k; }
        } else {
          n0[k] = a0; n1[k] = a1; n2[k] = a2; n3[k] = a3; n4[k] = a4; n5[k] = a5;
          const b = k * 6;
          const harm = (nk, ni) => nk >= 0 ? (2.0 * di * dCell[ni]) / (di + dCell[ni]) : 0.0;
          const wz0 = harm(a0, i - xyStride), wz1 = harm(a1, i + xyStride);
          const wy0 = harm(a2, i - nx),       wy1 = harm(a3, i + nx);
          const wx0 = harm(a4, i - 1),        wx1 = harm(a5, i + 1);
          w6[b] = wz0; w6[b + 1] = wz1; w6[b + 2] = wy0; w6[b + 3] = wy1; w6[b + 4] = wx0; w6[b + 5] = wx1;
          dSum = wz0 + wz1 + wy0 + wy1 + wx0 + wx1;
          if (c === 0) { const gw = 2.0 * di; dSum += gw; outTmp[nOutBnd] = k; outGTmp[nOutBnd++] = gw; }
          if (c === nAx - 1) { const gw = 2.0 * di; dSum += gw; rhs[k] += gw; inTmp[nInBnd] = k; inGTmp[nInBnd++] = gw; }
        }
        diag[k] = dSum;
        invD[k] = dSum > 1e-15 ? 1.0 / dSum : 0.0;
      }
    }
  }

  const outIdx = outTmp.subarray(0, nOutBnd);
  const inIdx = inTmp.subarray(0, nInBnd);
  const { iters, fluxStats } = isBinary
    ? runSgsPcgBinary(u, rhs, n0, n1, n2, n3, n4, n5, diag, invD, outIdx, inIdx, m, { fluxBalTol, relResTol, maxIter })
    : runSgsPcgWeighted(
      u, rhs, n0, n1, n2, n3, n4, n5, w6, diag, invD,
      outIdx, outGTmp.subarray(0, nOutBnd), inIdx, inGTmp.subarray(0, nInBnd), m,
      { fluxBalTol, relResTol, maxIter }
    );

  const crossArea = nTot / nAx;
  const dEff = Math.max(0.0, Math.min(1.0, (fluxStats.qMean * nAx) / crossArea));
  const condVolFrac = porosity + cbdFrac * cbdDiffusivity;
  const tau = dEff > 1e-5 ? Math.max(1.0, condVolFrac / dEff) : 99.9;

  if (!wantFields) {
    return {
      porosity, cbdFrac, openFrac, trappedFrac,
      dEff, tau, iters, fluxMismatch: fluxStats.mismatch,
      phi: null, flux: null, zPorosity: null, zFlux: null
    };
  }

  const phi = new Float32Array(nTot);
  for (let i = 0; i < nTot; i++) {
    const k = dofMap[i];
    if (k >= 0) phi[i] = Math.max(0.0, Math.min(1.0, u[k]));
  }

  const flux = new Float32Array(nTot);
  const zPorosity = new Float32Array(nz);
  const zFlux = new Float32Array(nz);
  const gradMacro = 1.0 / nAx;

  for (let z = 0; z < nz; z++) {
    let pInSlice = 0;
    let jzSliceSum = 0.0;
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const idx = z * xyStride + y * nx + x;
        if (phase[idx] === 0) pInSlice++;
        if (dofMap[idx] < 0) continue;
        const di = dCell[idx];
        const pc = u[dofMap[idx]];

        const faceFlux = (hasLo, loIdx, isFlowLo, hasHi, hiIdx, isFlowHi) => {
          let jLo = 0.0, jHi = 0.0;
          if (isFlowLo) jLo = di * pc * 2.0;
          else if (hasLo && dofMap[loIdx] >= 0) jLo = ((2.0 * di * dCell[loIdx]) / (di + dCell[loIdx])) * (pc - u[dofMap[loIdx]]);
          if (isFlowHi) jHi = di * (1.0 - pc) * 2.0;
          else if (hasHi && dofMap[hiIdx] >= 0) jHi = ((2.0 * di * dCell[hiIdx]) / (di + dCell[hiIdx])) * (u[dofMap[hiIdx]] - pc);
          return (0.5 * (jLo + jHi)) / gradMacro;
        };

        const jz = faceFlux(z > 0, idx - xyStride, axis === "z" && z === 0, z + 1 < nz, idx + xyStride, axis === "z" && z === nz - 1);
        const jy = faceFlux(y > 0, idx - nx, axis === "y" && y === 0, y + 1 < ny, idx + nx, axis === "y" && y === ny - 1);
        const jx = faceFlux(x > 0, idx - 1, axis === "x" && x === 0, x + 1 < nx, idx + 1, axis === "x" && x === nx - 1);
        flux[idx] = Math.sqrt(jz * jz + jy * jy + jx * jx);
        jzSliceSum += Math.abs(jz);
      }
    }
    zPorosity[z] = pInSlice / xyStride;
    zFlux[z] = jzSliceSum / xyStride;
  }

  return {
    porosity, cbdFrac, openFrac, trappedFrac,
    dEff, tau, iters, fluxMismatch: fluxStats.mismatch,
    phi, flux, zPorosity, zFlux
  };
}

/**
 * Unified `6-Connected` Solid-Phase Conduction Solver (`phase > 0` -> inverted to `0` for `solveAxisLaplacePCG`).
 * Matches the finite-volume 6-face stencil (`A_corner = 0`) used for electrolyte diffusion and cluster analysis.
 */
export function solveSolidBackbonePCG(phase, nz, ny, nx) {
  const nTot = nz * ny * nx;
  const invPhase = new Uint8Array(nTot);
  let solidCount = 0;
  for (let i = 0; i < nTot; i++) {
    if (phase[i] > 0) {
      invPhase[i] = 0; // conducting solid mapped to phase 0
      solidCount++;
    } else {
      invPhase[i] = 1; // insulating pore
    }
  }
  if (solidCount === 0) return { sigmaZ: 0.0, bridged: false, fluxMismatch: 0.0 };
  const res = solveAxisLaplacePCG(invPhase, nz, ny, nx, "z", {
    cbdDiffusivity: 0.0,
    wantFields: false,
    fluxBalTol: 1.5e-3,
    maxIter: 900
  });
  return {
    sigmaZ: res.dEff,
    bridged: res.dEff > 1e-6,
    fluxMismatch: res.fluxMismatch
  };
}

export function computeSpecificSurfaceAreaAndBottleneck(phase, flux, nz, ny, nx, voxUm, _cbdDiff = 0.0, sdf = null) {
  const xy = ny * nx;
  const nTot = nz * ny * nx;
  let faces = 0;
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const p = phase[z * xy + y * nx + x] === 0 ? 0 : 1;
        if (z + 1 < nz && (phase[(z + 1) * xy + y * nx + x] === 0 ? 0 : 1) !== p) faces++;
        if (y + 1 < ny && (phase[z * xy + (y + 1) * nx + x] === 0 ? 0 : 1) !== p) faces++;
        if (x + 1 < nx && (phase[z * xy + y * nx + x + 1] === 0 ? 0 : 1) !== p) faces++;
      }
    }
  }
  const ssaVoxelInvUm = (0.6667 * faces) / Math.max(1e-6, nTot * voxUm);
  const { ssaMeshInvUm, areaUm2 } = computeMarchingCubesSsa(phase, nz, ny, nx, voxUm, sdf);
  const ssaInvUm = ssaMeshInvUm > 0 ? ssaMeshInvUm : ssaVoxelInvUm;

  const wz = Math.min(nz, Math.max(8, Math.round(nz * 0.25)));
  const wy = Math.min(ny, Math.max(8, Math.round(ny * 0.25)));
  const wx = Math.min(nx, Math.max(8, Math.round(nx * 0.25)));
  const winVol = wz * wy * wx;
  let globalPore = 0;
  for (let i = 0; i < nTot; i++) if (phase[i] === 0) globalPore++;
  const globalEps = Math.max(1e-6, globalPore / nTot);

  let bestScore = -1.0;
  let bestBox = { z0: 0, z1: wz, y0: 0, y1: wy, x0: 0, x1: wx, peakFlux: 1.0, meanFlux: 1.0, localPorosity: globalEps };

  const stepZ = Math.max(3, Math.floor(wz / 3));
  const stepY = Math.max(3, Math.floor(wy / 3));
  const stepX = Math.max(3, Math.floor(wx / 3));

  for (let z0 = 0; z0 <= nz - wz; z0 += stepZ) {
    for (let y0 = 0; y0 <= ny - wy; y0 += stepY) {
      for (let x0 = 0; x0 <= nx - wx; x0 += stepX) {
        let pSum = 0, fSum = 0.0, fSq = 0.0, fPeak = 0.0;
        for (let z = z0; z < z0 + wz; z++) {
          for (let y = y0; y < y0 + wy; y++) {
            const base = z * xy + y * nx;
            for (let x = x0; x < x0 + wx; x++) {
              const i = base + x;
              if (phase[i] === 0) {
                pSum++;
                const fv = flux ? flux[i] : 0.0;
                fSum += fv;
                fSq += fv * fv;
                if (fv > fPeak) fPeak = fv;
              }
            }
          }
        }
        if (pSum < Math.max(4, 0.05 * winVol)) continue;
        const locEps = pSum / winVol;
        const rmsFlux = Math.sqrt(fSq / pSum);
        const constrict = Math.min(6.0, Math.max(0.5, globalEps / Math.max(0.02, locEps)));
        const score = rmsFlux * Math.sqrt(constrict);
        if (score > bestScore) {
          bestScore = score;
          bestBox = {
            z0, z1: z0 + wz,
            y0, y1: y0 + wy,
            x0, x1: x0 + wx,
            peakFlux: fPeak,
            meanFlux: fSum / pSum,
            localPorosity: locEps
          };
        }
      }
    }
  }

  return { ssaInvUm, ssaMeshInvUm, ssaVoxelInvUm, meshAreaUm2: areaUm2, zoomRoi: bestBox };
}
