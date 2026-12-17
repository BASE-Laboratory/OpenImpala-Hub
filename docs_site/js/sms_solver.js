/**
 * In-Browser 3D Staggered MAC Finite-Volume Linear Elasticity Solver (`SMS v0.3.1` port).
 *
 * Faithful JavaScript (`Float64Array` / `Float32Array`) implementation of
 * `BASE-Laboratory/structural_mechanics_solver` (`src/sms_solver.f90`, `src/sms_halo.f90`,
 * and `sms.effective_modulus` in `python/sms/_core.py`):
 * - Staggered Marker-and-Cell (MAC) face displacements `U(nx+3, ny+2, nz+2)`,
 *   `V(nx+2, ny+3, nz+2)`, `W(nx+2, ny+2, nz+3)` in `(x, y, z)` coordinates,
 * - 4-cell harmonic edge shear averaging (`harmonic4`) preventing checkerboard shear leakage
 *   and enforcing traction-free internal pore walls,
 * - Quarter-symmetry unconfined uniaxial Z-compression (`BC_SYMMETRY` on `-x, -y, -z, +z`,
 *   `BC_FREE` traction-free lateral surfaces on `+x, +y`),
 * - Solid-masked transverse finite-difference shear strains (`maskedTransverseDiff`),
 *   cell-centred von Mises stress `vm_stress`, and homogenised axial modulus `E_eff`.
 */

const BC_PERIODIC = 0;
const BC_DIRICHLET = 1;
const BC_SYMMETRY = 2;
const BC_FREE = 3;

function harmonic4(a, b, c, d) {
  if (a <= 0.0 || b <= 0.0 || c <= 0.0 || d <= 0.0) return 0.0;
  return 4.0 / (1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d);
}

function maskedTransverseDiff(valC, valM1, valP1, validM1, validP1, dx) {
  if (validM1 && validP1) return (valP1 - valM1) / (2.0 * dx);
  if (validP1) return (valP1 - valC) / dx;
  if (validM1) return (valC - valM1) / dx;
  return 0.0;
}

/**
 * Downsample `(nz, ny, nx)` `{0, 1, 2}` phase volume onto a coarse `(cz, cy, cx)` solid fraction
 * volume (`<= maxSide` per axis) preserving thin load-bearing fibre/particle necks.
 */
export function coarsenPhaseForSms(phase, nz, ny, nx, {
  maxSide = 24,
  binderModulusRatio = 0.18
} = {}) {
  const stride = Math.max(1, Math.ceil(Math.max(nz, ny, nx) / Math.max(8, maxSide)));
  if (stride === 1) {
    // Permute (z, y, x) -> SMS (x, y, z)
    const fSolid = new Float64Array(nx * ny * nz);
    for (let z = 0; z < nz; z++) {
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          const p = phase[z * ny * nx + y * nx + x];
          const sf = p === 1 ? 1.0 : (p === 2 ? binderModulusRatio : 0.0);
          fSolid[x + nx * (y + ny * z)] = sf;
        }
      }
    }
    return { fSolidXYZ: fSolid, cx: nx, cy: ny, cz: nz, stride: 1 };
  }

  const cz = Math.max(4, Math.floor(nz / stride));
  const cy = Math.max(4, Math.floor(ny / stride));
  const cx = Math.max(4, Math.floor(nx / stride));
  const fSolid = new Float64Array(cx * cy * cz);

  for (let kz = 0; kz < cz; kz++) {
    const z0 = Math.floor((kz * nz) / cz);
    const z1 = Math.max(z0 + 1, Math.floor(((kz + 1) * nz) / cz));
    for (let jy = 0; jy < cy; jy++) {
      const y0 = Math.floor((jy * ny) / cy);
      const y1 = Math.max(y0 + 1, Math.floor(((jy + 1) * ny) / cy));
      for (let ix = 0; ix < cx; ix++) {
        const x0 = Math.floor((ix * nx) / cx);
        const x1 = Math.max(x0 + 1, Math.floor(((ix + 1) * nx) / cx));
        let sumSf = 0.0, cnt = 0;
        for (let z = z0; z < z1; z++) {
          for (let y = y0; y < y1; y++) {
            const row = z * ny * nx + y * nx;
            for (let x = x0; x < x1; x++) {
              const p = phase[row + x];
              sumSf += p === 1 ? 1.0 : (p === 2 ? binderModulusRatio : 0.0);
              cnt++;
            }
          }
        }
        const meanSf = sumSf / Math.max(1, cnt);
        // Threshold-sharpen coarse cells (>= 0.25 -> load-bearing solid) to preserve fibre connectivity
        fSolid[ix + cx * (jy + cy * kz)] = meanSf >= 0.25 ? Math.min(1.0, 0.35 + 0.65 * meanSf) : 0.0;
      }
    }
  }
  return { fSolidXYZ: fSolid, cx, cy, cz, stride };
}

function updateCellHalo(A, nx, ny, nz, btype, bval) {
  const sx = nx + 2, sy = ny + 2, sxy = sx * sy;
  // X faces (0 and nx + 1)
  for (let k = 0; k <= nz + 1; k++) {
    for (let j = 0; j <= ny + 1; j++) {
      const base = j * sx + k * sxy;
      A[base + 0] = btype[0] === BC_PERIODIC ? A[base + nx] : (btype[0] === BC_FREE ? 0.0 : (btype[0] === BC_DIRICHLET ? bval[0] : A[base + 1]));
      A[base + nx + 1] = btype[1] === BC_PERIODIC ? A[base + 1] : (btype[1] === BC_FREE ? 0.0 : (btype[1] === BC_DIRICHLET ? bval[1] : A[base + nx]));
    }
  }
  // Y faces (0 and ny + 1)
  for (let k = 0; k <= nz + 1; k++) {
    const kOff = k * sxy;
    for (let i = 0; i <= nx + 1; i++) {
      A[kOff + 0 * sx + i] = btype[2] === BC_PERIODIC ? A[kOff + ny * sx + i] : (btype[2] === BC_FREE ? 0.0 : (btype[2] === BC_DIRICHLET ? bval[2] : A[kOff + 1 * sx + i]));
      A[kOff + (ny + 1) * sx + i] = btype[3] === BC_PERIODIC ? A[kOff + 1 * sx + i] : (btype[3] === BC_FREE ? 0.0 : (btype[3] === BC_DIRICHLET ? bval[3] : A[kOff + ny * sx + i]));
    }
  }
  // Z faces (0 and nz + 1)
  for (let j = 0; j <= ny + 1; j++) {
    const jOff = j * sx;
    for (let i = 0; i <= nx + 1; i++) {
      A[0 * sxy + jOff + i] = btype[4] === BC_PERIODIC ? A[nz * sxy + jOff + i] : (btype[4] === BC_FREE ? 0.0 : (btype[4] === BC_DIRICHLET ? bval[4] : A[1 * sxy + jOff + i]));
      A[(nz + 1) * sxy + jOff + i] = btype[5] === BC_PERIODIC ? A[1 * sxy + jOff + i] : (btype[5] === BC_FREE ? 0.0 : (btype[5] === BC_DIRICHLET ? bval[5] : A[nz * sxy + jOff + i]));
    }
  }
}

function applyTangentialVal(interior, bt, bv) {
  if (bt === BC_DIRICHLET) return 2.0 * bv - interior;
  return interior; // SYMMETRY and FREE tangential ghosts equal interior
}

function updateStaggeredHalo(D, nx, ny, nz, ui, vj, wk, btype, bval) {
  const ux = nx + ui + 1;
  const uy = ny + vj + 1;
  const uz = nz + wk + 1;
  const sx = ux + 1;
  const sy = uy + 1;
  const sxy = sx * sy;

  if (ui === 1) {
    // Normal X (0, 1, nx+1, nx+2)
    for (let k = 0; k <= uz; k++) {
      for (let j = 0; j <= uy; j++) {
        const base = j * sx + k * sxy;
        if (btype[0] === BC_PERIODIC) {
          D[base + 0] = D[base + nx];
          D[base + nx + 1] = D[base + 1];
          D[base + nx + 2] = D[base + 1];
        } else {
          if (btype[0] === BC_DIRICHLET || btype[0] === BC_SYMMETRY) {
            D[base + 1] = bval[0]; D[base + 0] = bval[0];
          } else if (btype[0] === BC_FREE) {
            D[base + 0] = D[base + 1];
          }
          if (btype[1] === BC_DIRICHLET || btype[1] === BC_SYMMETRY) {
            D[base + nx + 1] = bval[1]; D[base + nx + 2] = bval[1];
          } else if (btype[1] === BC_FREE) {
            D[base + nx + 2] = D[base + nx + 1];
          }
        }
      }
    }
    // Tangential Y
    for (let k = 0; k <= uz; k++) {
      const kOff = k * sxy;
      for (let i = 0; i <= ux; i++) {
        D[kOff + 0 * sx + i] = btype[2] === BC_PERIODIC ? D[kOff + ny * sx + i] : applyTangentialVal(D[kOff + 1 * sx + i], btype[2], bval[2]);
        D[kOff + (ny + 1) * sx + i] = btype[3] === BC_PERIODIC ? D[kOff + 1 * sx + i] : applyTangentialVal(D[kOff + ny * sx + i], btype[3], bval[3]);
      }
    }
    // Tangential Z
    for (let j = 0; j <= uy; j++) {
      const jOff = j * sx;
      for (let i = 0; i <= ux; i++) {
        D[0 * sxy + jOff + i] = btype[4] === BC_PERIODIC ? D[nz * sxy + jOff + i] : applyTangentialVal(D[1 * sxy + jOff + i], btype[4], bval[4]);
        D[(nz + 1) * sxy + jOff + i] = btype[5] === BC_PERIODIC ? D[1 * sxy + jOff + i] : applyTangentialVal(D[nz * sxy + jOff + i], btype[5], bval[5]);
      }
    }
  } else if (vj === 1) {
    // Normal Y
    for (let k = 0; k <= uz; k++) {
      const kOff = k * sxy;
      for (let i = 0; i <= ux; i++) {
        if (btype[2] === BC_PERIODIC) {
          D[kOff + 0 * sx + i] = D[kOff + ny * sx + i];
          D[kOff + (ny + 1) * sx + i] = D[kOff + 1 * sx + i];
          D[kOff + (ny + 2) * sx + i] = D[kOff + 1 * sx + i];
        } else {
          if (btype[2] === BC_DIRICHLET || btype[2] === BC_SYMMETRY) {
            D[kOff + 1 * sx + i] = bval[2]; D[kOff + 0 * sx + i] = bval[2];
          } else if (btype[2] === BC_FREE) {
            D[kOff + 0 * sx + i] = D[kOff + 1 * sx + i];
          }
          if (btype[3] === BC_DIRICHLET || btype[3] === BC_SYMMETRY) {
            D[kOff + (ny + 1) * sx + i] = bval[3]; D[kOff + (ny + 2) * sx + i] = bval[3];
          } else if (btype[3] === BC_FREE) {
            D[kOff + (ny + 2) * sx + i] = D[kOff + (ny + 1) * sx + i];
          }
        }
      }
    }
    // Tangential X
    for (let k = 0; k <= uz; k++) {
      for (let j = 0; j <= uy; j++) {
        const base = j * sx + k * sxy;
        D[base + 0] = btype[0] === BC_PERIODIC ? D[base + nx] : applyTangentialVal(D[base + 1], btype[0], bval[0]);
        D[base + nx + 1] = btype[1] === BC_PERIODIC ? D[base + 1] : applyTangentialVal(D[base + nx], btype[1], bval[1]);
      }
    }
    // Tangential Z
    for (let j = 0; j <= uy; j++) {
      const jOff = j * sx;
      for (let i = 0; i <= ux; i++) {
        D[0 * sxy + jOff + i] = btype[4] === BC_PERIODIC ? D[nz * sxy + jOff + i] : applyTangentialVal(D[1 * sxy + jOff + i], btype[4], bval[4]);
        D[(nz + 1) * sxy + jOff + i] = btype[5] === BC_PERIODIC ? D[1 * sxy + jOff + i] : applyTangentialVal(D[nz * sxy + jOff + i], btype[5], bval[5]);
      }
    }
  } else {
    // Normal Z
    for (let j = 0; j <= uy; j++) {
      const jOff = j * sx;
      for (let i = 0; i <= ux; i++) {
        if (btype[4] === BC_PERIODIC) {
          D[0 * sxy + jOff + i] = D[nz * sxy + jOff + i];
          D[(nz + 1) * sxy + jOff + i] = D[1 * sxy + jOff + i];
          D[(nz + 2) * sxy + jOff + i] = D[1 * sxy + jOff + i];
        } else {
          if (btype[4] === BC_DIRICHLET || btype[4] === BC_SYMMETRY) {
            D[1 * sxy + jOff + i] = bval[4]; D[0 * sxy + jOff + i] = bval[4];
          } else if (btype[4] === BC_FREE) {
            D[0 * sxy + jOff + i] = D[1 * sxy + jOff + i];
          }
          if (btype[5] === BC_DIRICHLET || btype[5] === BC_SYMMETRY) {
            D[(nz + 1) * sxy + jOff + i] = bval[5]; D[(nz + 2) * sxy + jOff + i] = bval[5];
          } else if (btype[5] === BC_FREE) {
            D[(nz + 2) * sxy + jOff + i] = D[(nz + 1) * sxy + jOff + i];
          }
        }
      }
    }
    // Tangential X
    for (let k = 0; k <= uz; k++) {
      for (let j = 0; j <= uy; j++) {
        const base = j * sx + k * sxy;
        D[base + 0] = btype[0] === BC_PERIODIC ? D[base + nx] : applyTangentialVal(D[base + 1], btype[0], bval[0]);
        D[base + nx + 1] = btype[1] === BC_PERIODIC ? D[base + 1] : applyTangentialVal(D[base + nx], btype[1], bval[1]);
      }
    }
    // Tangential Y
    for (let k = 0; k <= uz; k++) {
      const kOff = k * sxy;
      for (let i = 0; i <= ux; i++) {
        D[kOff + 0 * sx + i] = btype[2] === BC_PERIODIC ? D[kOff + ny * sx + i] : applyTangentialVal(D[kOff + 1 * sx + i], btype[2], bval[2]);
        D[kOff + (ny + 1) * sx + i] = btype[3] === BC_PERIODIC ? D[kOff + 1 * sx + i] : applyTangentialVal(D[kOff + ny * sx + i], btype[3], bval[3]);
      }
    }
  }
}

function sweepComponent(nx, ny, nz, omega, U, V, W, L1, L2, muXY, muXZ, muYZ, ui, vj, wk, sweepd, btype, bval) {
  const csx = nx + 2, csy = ny + 2, csxy = csx * csy;
  const usx = nx + 3, usxy = usx * (ny + 2);
  const vsx = nx + 2, vsxy = vsx * (ny + 3);
  const wsx = nx + 2, wsxy = wsx * (ny + 2);

  const westOuter  = btype[0] !== BC_PERIODIC;
  const eastOuter  = btype[1] !== BC_PERIODIC;
  const southOuter = btype[2] !== BC_PERIODIC;
  const northOuter = btype[3] !== BC_PERIODIC;
  const lowOuter   = btype[4] !== BC_PERIODIC;
  const highOuter  = btype[5] !== BC_PERIODIC;

  let iLo = 1, iHi = nx;
  if (ui === 1) {
    if (westOuter && (btype[0] === BC_DIRICHLET || btype[0] === BC_SYMMETRY)) iLo = 2;
    if (eastOuter && btype[1] === BC_FREE) iHi = nx + 1;
  }
  let jLo = 1, jHi = ny;
  if (vj === 1) {
    if (southOuter && (btype[2] === BC_DIRICHLET || btype[2] === BC_SYMMETRY)) jLo = 2;
    if (northOuter && btype[3] === BC_FREE) jHi = ny + 1;
  }
  let kLo = 1, kHi = nz;
  if (wk === 1) {
    if (lowOuter && (btype[4] === BC_DIRICHLET || btype[4] === BC_SYMMETRY)) kLo = 2;
    if (highOuter && btype[5] === BC_FREE) kHi = nz + 1;
  }

  const imin = sweepd >= 0 ? iLo : iHi, imax = sweepd >= 0 ? iHi : iLo, istep = sweepd >= 0 ? 1 : -1;
  const jmin = sweepd >= 0 ? jLo : jHi, jmax = sweepd >= 0 ? jHi : jLo, jstep = sweepd >= 0 ? 1 : -1;
  const kmin = sweepd >= 0 ? kLo : kHi, kmax = sweepd >= 0 ? kHi : kLo, kstep = sweepd >= 0 ? 1 : -1;

  const nI = Math.abs(imax - imin) + 1;
  const nJ = Math.abs(jmax - jmin) + 1;
  const nK = Math.abs(kmax - kmin) + 1;

  const D = ui === 1 ? U : (vj === 1 ? V : W);
  const dsx = ui === 1 ? usx : (vj === 1 ? vsx : wsx);
  const dsxy = ui === 1 ? usxy : (vj === 1 ? vsxy : wsxy);

  let resSq = 0.0, maxStep = 0.0;

  for (let kk = 0; kk < nK; kk++) {
    const k = kmin + kk * kstep;
    for (let jj = 0; jj < nJ; jj++) {
      const j = jmin + jj * jstep;
      for (let ii = 0; ii < nI; ii++) {
        const i = imin + ii * istep;
        const dIdx = i + j * dsx + k * dsxy;
        const Dold = D[dIdx];
        const De = D[dIdx + 1], Dw = D[dIdx - 1];
        const Dn = D[dIdx + dsx], Ds = D[dIdx - dsx];
        const Dh = D[dIdx + dsxy], Dl = D[dIdx - dsxy];

        let Ae = 0, Aw = 0, An = 0, As = 0, Ah = 0, Al = 0, Ap = 0, Src = 0;

        if (ui === 1 && westOuter && i === 1 && btype[0] === BC_FREE) {
          const c = 1 + j * csx + k * csxy;
          const lamE = L1[c], muE = L2[c];
          Ae = 2.0 * muE + lamE; Ap = -Ae;
          Src = lamE * (V[1 + (j + 1) * vsx + k * vsxy] - V[1 + j * vsx + k * vsxy] + W[1 + j * wsx + (k + 1) * wsxy] - W[1 + j * wsx + k * wsxy]);
        } else if (ui === 1 && eastOuter && i === nx + 1 && btype[1] === BC_FREE) {
          const c = nx + j * csx + k * csxy;
          const lamW = L1[c], muW = L2[c];
          Aw = 2.0 * muW + lamW; Ap = -Aw;
          Src = -lamW * (V[nx + (j + 1) * vsx + k * vsxy] - V[nx + j * vsx + k * vsxy] + W[nx + j * wsx + (k + 1) * wsxy] - W[nx + j * wsx + k * wsxy]);
        } else if (vj === 1 && southOuter && j === 1 && btype[2] === BC_FREE) {
          const c = i + 1 * csx + k * csxy;
          const lamN = L1[c], muN = L2[c];
          An = 2.0 * muN + lamN; Ap = -An;
          Src = lamN * (U[(i + 1) + 1 * usx + k * usxy] - U[i + 1 * usx + k * usxy] + W[i + 1 * wsx + (k + 1) * wsxy] - W[i + 1 * wsx + k * wsxy]);
        } else if (vj === 1 && northOuter && j === ny + 1 && btype[3] === BC_FREE) {
          const c = i + ny * csx + k * csxy;
          const lamS = L1[c], muS = L2[c];
          As = 2.0 * muS + lamS; Ap = -As;
          Src = -lamS * (U[(i + 1) + ny * usx + k * usxy] - U[i + ny * usx + k * usxy] + W[i + ny * wsx + (k + 1) * wsxy] - W[i + ny * wsx + k * wsxy]);
        } else if (wk === 1 && lowOuter && k === 1 && btype[4] === BC_FREE) {
          const c = i + j * csx + 1 * csxy;
          const lamH = L1[c], muH = L2[c];
          Ah = 2.0 * muH + lamH; Ap = -Ah;
          Src = lamH * (U[(i + 1) + j * usx + 1 * usxy] - U[i + j * usx + 1 * usxy] + V[i + (j + 1) * vsx + 1 * vsxy] - V[i + j * vsx + 1 * vsxy]);
        } else if (wk === 1 && highOuter && k === nz + 1 && btype[5] === BC_FREE) {
          const c = i + j * csx + nz * csxy;
          const lamL = L1[c], muL = L2[c];
          Al = 2.0 * muL + lamL; Ap = -Al;
          Src = -lamL * (U[(i + 1) + j * usx + nz * usxy] - U[i + j * usx + nz * usxy] + V[i + (j + 1) * vsx + nz * vsxy] - V[i + j * vsx + nz * vsxy]);
        } else {
          const c = i + j * csx + k * csxy;
          const lamE = L1[c], lamN = L1[c], lamH = L1[c];
          const lamW = L1[c - 1], lamS = L1[c - csx], lamL = L1[c - csxy];

          let muE, muW, muN, muS, muH, muL;
          if (ui === 1) {
            muE = L2[c]; muW = L2[c - 1];
            muN = muXY[c + csx]; muS = muXY[c];
            muH = muXZ[c + csxy]; muL = muXZ[c];
          } else if (vj === 1) {
            muE = muXY[c + 1]; muW = muXY[c];
            muN = L2[c]; muS = L2[c - csx];
            muH = muYZ[c + csxy]; muL = muYZ[c];
          } else {
            muE = muXZ[c + 1]; muW = muXZ[c];
            muN = muYZ[c + csx]; muS = muYZ[c];
            muH = L2[c]; muL = L2[c - csxy];
          }

          if (ui === 0 && westOuter  && i === 1  && btype[0] === BC_FREE) muW = 0.0;
          if (ui === 0 && eastOuter  && i === nx && btype[1] === BC_FREE) muE = 0.0;
          if (vj === 0 && southOuter && j === 1  && btype[2] === BC_FREE) muS = 0.0;
          if (vj === 0 && northOuter && j === ny && btype[3] === BC_FREE) muN = 0.0;
          if (wk === 0 && lowOuter   && k === 1  && btype[4] === BC_FREE) muL = 0.0;
          if (wk === 0 && highOuter  && k === nz && btype[5] === BC_FREE) muH = 0.0;

          Ae = (1 + ui) * muE + ui * lamE;
          Aw = (1 + ui) * muW + ui * lamW;
          An = (1 + vj) * muN + vj * lamN;
          As = (1 + vj) * muS + vj * lamS;
          Ah = (1 + wk) * muH + wk * lamH;
          Al = (1 + wk) * muL + wk * lamL;
          Ap = -(Ae + Aw + An + As + Ah + Al);

          const uBase = i + j * usx + k * usxy;
          const uShift = -vj * usx - wk * usxy;
          const u_ip_j_k = U[uBase + 1], u_i_j_k = U[uBase];
          const u_ip_jm_km = U[uBase + 1 + uShift], u_i_jm_km = U[uBase + uShift];

          const vBase = i + j * vsx + k * vsxy;
          const vShift = -ui - wk * vsxy;
          const v_i_jp_k = V[vBase + vsx], v_i_j_k = V[vBase];
          const v_im_jp_km = V[vBase + vsx + vShift], v_im_j_km = V[vBase + vShift];

          const wBase = i + j * wsx + k * wsxy;
          const wShift = -ui - vj * wsx;
          const w_i_j_kp = W[wBase + wsxy], w_i_j_k = W[wBase];
          const w_im_jm_kp = W[wBase + wsxy + wShift], w_im_jm_k = W[wBase + wShift];

          const CrU =
            (vj * lamN + wk * lamH) * (u_ip_j_k - u_i_j_k) -
            (vj * lamS + wk * lamL) * (u_ip_jm_km - u_i_jm_km) +
            (vj * muE + wk * muE) * (u_ip_j_k - u_ip_jm_km) -
            (vj * muW + wk * muW) * (u_i_j_k - u_i_jm_km);

          const CrV =
            (ui * lamE + wk * lamH) * (v_i_jp_k - v_i_j_k) -
            (ui * lamW + wk * lamL) * (v_im_jp_km - v_im_j_km) +
            (ui * muN + wk * muN) * (v_i_jp_k - v_im_jp_km) -
            (ui * muS + wk * muS) * (v_i_j_k - v_im_j_km);

          const CrW =
            (ui * lamE + vj * lamN) * (w_i_j_kp - w_i_j_k) -
            (ui * lamW + vj * lamS) * (w_im_jm_kp - w_im_jm_k) +
            (ui * muH + vj * muH) * (w_i_j_kp - w_im_jm_kp) -
            (ui * muL + vj * muL) * (w_i_j_k - w_im_jm_k);

          Src = (vj + wk) * CrU + (ui + wk) * CrV + (ui + vj) * CrW;

          if (ui === 0 && westOuter  && i === 1  && btype[0] === BC_DIRICHLET) { Src += 2.0 * Aw * bval[0]; Ap -= Aw; Aw = 0.0; }
          if (ui === 0 && eastOuter  && i === nx && btype[1] === BC_DIRICHLET) { Src += 2.0 * Ae * bval[1]; Ap -= Ae; Ae = 0.0; }
          if (vj === 0 && southOuter && j === 1  && btype[2] === BC_DIRICHLET) { Src += 2.0 * As * bval[2]; Ap -= As; As = 0.0; }
          if (vj === 0 && northOuter && j === ny && btype[3] === BC_DIRICHLET) { Src += 2.0 * An * bval[3]; Ap -= An; An = 0.0; }
          if (wk === 0 && lowOuter   && k === 1  && btype[4] === BC_DIRICHLET) { Src += 2.0 * Al * bval[4]; Ap -= Al; Al = 0.0; }
          if (wk === 0 && highOuter  && k === nz && btype[5] === BC_DIRICHLET) { Src += 2.0 * Ah * bval[5]; Ap -= Ah; Ah = 0.0; }
        }

        const sumCoeff = Ae * De + Aw * Dw + An * Dn + As * Ds + Ah * Dh + Al * Dl + Src;
        const rLoc = sumCoeff + Ap * Dold;
        resSq += rLoc * rLoc;

        const Dp = Math.abs(Ap) > 1e-30 ? (1.0 - omega) * Dold + omega * (sumCoeff / (-Ap)) : Dold;
        const stepLoc = Math.abs(Dp - Dold);
        if (stepLoc > maxStep) maxStep = stepLoc;
        D[dIdx] = Dp;
      }
    }
  }
  return { resSq, maxStep };
}

/**
 * Exact 3D staggered MAC `SMS` unconfined compression solve on an `(nx, ny, nz)` solid-fraction array.
 */
export function solveSmsUnconfinedCore(fSolidXYZ, nx, ny, nz, {
  dx = 1.0e-6,
  youngsModulus = 1.0e9,
  poissonRatio = 0.28,
  appliedStrain = -1.0e-3,
  voidContrast = 1.0e-4,
  solidThreshold = 1.0e-3,
  omega = 1.6,
  rtol = 8.0e-4,
  maxIter = 450,
  checkInterval = 15
} = {}) {
  const csx = nx + 2, csy = ny + 2, csz = nz + 2, csxy = csx * csy;
  const fLoc = new Float64Array(csx * csy * csz);
  const L1 = new Float64Array(csx * csy * csz);
  const L2 = new Float64Array(csx * csy * csz);

  for (let k = 1; k <= nz; k++) {
    for (let j = 1; j <= ny; j++) {
      for (let i = 1; i <= nx; i++) {
        fLoc[i + j * csx + k * csxy] = fSolidXYZ[(i - 1) + nx * ((j - 1) + ny * (k - 1))];
      }
    }
  }

  // Quarter-symmetry unconfined Z compression: SYMMETRY on [-x, -y, -z, +z], FREE on [+x, +y]
  const btype = [BC_SYMMETRY, BC_FREE, BC_SYMMETRY, BC_FREE, BC_SYMMETRY, BC_SYMMETRY];
  const bcMat = [BC_SYMMETRY, BC_SYMMETRY, BC_SYMMETRY, BC_SYMMETRY, BC_SYMMETRY, BC_SYMMETRY];
  const bcZero = [0, 0, 0, 0, 0, 0];

  const delta = appliedStrain * (nz * dx);
  const bcUNd = [0, 0, 0, 0, 0, 0];
  const bcVNd = [0, 0, 0, 0, 0, 0];
  const bcWNd = [0, 0, 0, 0, 0, delta / dx];

  updateCellHalo(fLoc, nx, ny, nz, bcMat, bcZero);

  const nu = poissonRatio;
  const denomL1 = (1.0 + nu) * (1.0 - 2.0 * nu);
  const denomL2 = 2.0 * (1.0 + nu);

  for (let k = 1; k <= nz; k++) {
    for (let j = 1; j <= ny; j++) {
      for (let i = 1; i <= nx; i++) {
        const idx = i + j * csx + k * csxy;
        const sf = fLoc[idx];
        const eCell = Math.max(voidContrast, voidContrast * (1.0 - sf) + sf);
        L1[idx] = (eCell * nu) / denomL1;
        L2[idx] = eCell / denomL2;
      }
    }
  }
  updateCellHalo(L1, nx, ny, nz, bcMat, bcZero);
  updateCellHalo(L2, nx, ny, nz, bcMat, bcZero);

  // Precompute static 4-cell harmonic edge shear moduli once (eliminates 24 divisions/cell/iter!)
  const muXY = new Float64Array(csx * csy * csz);
  const muXZ = new Float64Array(csx * csy * csz);
  const muYZ = new Float64Array(csx * csy * csz);
  for (let k = 1; k <= nz + 1; k++) {
    for (let j = 1; j <= ny + 1; j++) {
      for (let i = 1; i <= nx + 1; i++) {
        const c = i + j * csx + k * csxy;
        muXY[c] = harmonic4(L2[c], L2[c - 1], L2[c - csx], L2[c - 1 - csx]);
        muXZ[c] = harmonic4(L2[c], L2[c - 1], L2[c - csxy], L2[c - 1 - csxy]);
        muYZ[c] = harmonic4(L2[c], L2[c - csx], L2[c - csxy], L2[c - csx - csxy]);
      }
    }
  }

  const U = new Float64Array((nx + 3) * (ny + 2) * (nz + 2));
  const V = new Float64Array((nx + 2) * (ny + 3) * (nz + 2));
  const W = new Float64Array((nx + 2) * (ny + 2) * (nz + 3));

  const usx = nx + 3, usxy = usx * (ny + 2);
  const vsx = nx + 2, vsxy = vsx * (ny + 3);
  const wsx = nx + 2, wsxy = wsx * (ny + 2);
  for (let k = 1; k <= nz + 1; k++) {
    const wInit = ((k - 1) / nz) * bcWNd[5];
    for (let j = 1; j <= ny; j++) {
      for (let i = 1; i <= nx; i++) {
        W[i + j * wsx + k * wsxy] = wInit;
      }
    }
  }

  updateStaggeredHalo(U, nx, ny, nz, 1, 0, 0, btype, bcUNd);
  updateStaggeredHalo(V, nx, ny, nz, 0, 1, 0, btype, bcVNd);
  updateStaggeredHalo(W, nx, ny, nz, 0, 0, 1, btype, bcWNd);

  let res0Norm = -1.0;
  let converged = false;
  let iterations = 0;
  let relRes = 1.0;

  for (let iter = 1; iter <= maxIter; iter++) {
    const sweepDir = (iter % 2 === 1) ? 1 : -1;
    const su = sweepComponent(nx, ny, nz, omega, U, V, W, L1, L2, muXY, muXZ, muYZ, 1, 0, 0, sweepDir, btype, bcUNd);
    updateStaggeredHalo(U, nx, ny, nz, 1, 0, 0, btype, bcUNd);

    const sv = sweepComponent(nx, ny, nz, omega, U, V, W, L1, L2, muXY, muXZ, muYZ, 0, 1, 0, sweepDir, btype, bcVNd);
    updateStaggeredHalo(V, nx, ny, nz, 0, 1, 0, btype, bcVNd);

    const sw = sweepComponent(nx, ny, nz, omega, U, V, W, L1, L2, muXY, muXZ, muYZ, 0, 0, 1, sweepDir, btype, bcWNd);
    updateStaggeredHalo(W, nx, ny, nz, 0, 0, 1, btype, bcWNd);

    if (iter === 1 || iter % checkInterval === 0 || iter === maxIter) {
      const resNorm = Math.sqrt(Math.max(0.0, su.resSq + sv.resSq + sw.resSq));
      if (res0Norm < 0.0) res0Norm = resNorm;
      iterations = iter;
      if (res0Norm <= 1e-30 && Math.max(su.maxStep, sv.maxStep, sw.maxStep) <= 1e-30) {
        converged = true;
        relRes = 0.0;
        break;
      }
      relRes = resNorm / Math.max(res0Norm, 1e-30);
      if (relRes <= rtol) {
        converged = true;
        break;
      }
    }
  }

  for (let idx = 0; idx < U.length; idx++) U[idx] *= dx;
  for (let idx = 0; idx < V.length; idx++) V[idx] *= dx;
  for (let idx = 0; idx < W.length; idx++) W[idx] *= dx;

  // Compute cell-centred strains, von Mises stress, and homogenised axial modulus E_eff
  const uFull = new Float64Array(csx * csy * csz);
  const vFull = new Float64Array(csx * csy * csz);
  const wFull = new Float64Array(csx * csy * csz);
  const solidMask = new Uint8Array(csx * csy * csz);

  for (let k = 0; k <= nz + 1; k++) {
    for (let j = 0; j <= ny + 1; j++) {
      for (let i = 0; i <= nx + 1; i++) {
        const c = i + j * csx + k * csxy;
        solidMask[c] = fLoc[c] >= solidThreshold ? 1 : 0;
        uFull[c] = 0.5 * (U[i + j * usx + k * usxy] + U[(i + 1) + j * usx + k * usxy]);
        vFull[c] = 0.5 * (V[i + j * vsx + k * vsxy] + V[i + (j + 1) * vsx + k * vsxy]);
        wFull[c] = 0.5 * (W[i + j * wsx + k * wsxy] + W[i + j * wsx + (k + 1) * wsxy]);
      }
    }
  }

  const lam0 = (youngsModulus * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
  const mu0 = youngsModulus / (2.0 * (1.0 + nu));
  const vmXYZ = new Float64Array(nx * ny * nz);
  let sumSigmaZZ = 0.0;

  for (let k = 1; k <= nz; k++) {
    for (let j = 1; j <= ny; j++) {
      for (let i = 1; i <= nx; i++) {
        const c = i + j * csx + k * csxy;
        const sf = fLoc[c];
        const outIdx = (i - 1) + nx * ((j - 1) + ny * (k - 1));
        if (sf >= solidThreshold) {
          const exx = (U[(i + 1) + j * usx + k * usxy] - U[i + j * usx + k * usxy]) / dx;
          const eyy = (V[i + (j + 1) * vsx + k * vsxy] - V[i + j * vsx + k * vsxy]) / dx;
          const ezz = (W[i + j * wsx + (k + 1) * wsxy] - W[i + j * wsx + k * wsxy]) / dx;

          const dudy = maskedTransverseDiff(uFull[c], uFull[c - csx], uFull[c + csx], solidMask[c - csx] === 1, solidMask[c + csx] === 1, dx);
          const dvdx = maskedTransverseDiff(vFull[c], vFull[c - 1],   vFull[c + 1],   solidMask[c - 1] === 1,   solidMask[c + 1] === 1,   dx);
          const dvdz = maskedTransverseDiff(vFull[c], vFull[c - csxy],vFull[c + csxy],solidMask[c - csxy] === 1,solidMask[c + csxy] === 1,dx);
          const dwdy = maskedTransverseDiff(wFull[c], wFull[c - csx], wFull[c + csx], solidMask[c - csx] === 1, solidMask[c + csx] === 1, dx);
          const dudz = maskedTransverseDiff(uFull[c], uFull[c - csxy],uFull[c + csxy],solidMask[c - csxy] === 1,solidMask[c + csxy] === 1,dx);
          const dwdx = maskedTransverseDiff(wFull[c], wFull[c - 1],   wFull[c + 1],   solidMask[c - 1] === 1,   solidMask[c + 1] === 1,   dx);

          const exy = 0.5 * (dudy + dvdx);
          const eyz = 0.5 * (dvdz + dwdy);
          const exz = 0.5 * (dudz + dwdx);
          const eScale = Math.max(voidContrast, voidContrast * (1.0 - sf) + sf);
          const tr = exx + eyy + ezz;

          const sxx = eScale * (2.0 * mu0 * exx + lam0 * tr);
          const syy = eScale * (2.0 * mu0 * eyy + lam0 * tr);
          const szz = eScale * (2.0 * mu0 * ezz + lam0 * tr);
          const sxy = eScale * (2.0 * mu0 * exy);
          const syz = eScale * (2.0 * mu0 * eyz);
          const sxz = eScale * (2.0 * mu0 * exz);

          sumSigmaZZ += szz;
          vmXYZ[outIdx] = Math.sqrt(
            0.5 * ((sxx - syy) * (sxx - syy) + (syy - szz) * (syy - szz) + (szz - sxx) * (szz - sxx)) +
            3.0 * (sxy * sxy + syz * syz + sxz * sxz)
          );
        }
      }
    }
  }

  const meanSigmaZZ = sumSigmaZZ / (nx * ny * nz);
  const eEffPa = Math.max(0.0, meanSigmaZZ / appliedStrain);
  return {
    eEffPa,
    relativeStiffness: eEffPa / Math.max(1.0, youngsModulus),
    vmXYZ,
    converged,
    iterations,
    relativeResidual: relRes
  };
}

/**
 * High-level browser pipeline entry point mirroring `openimpala_hub.engine.mechanics.run_optional_mechanics`:
 * solves 3D `SMS` staggered MAC elasticity on `<= 24³` coarse grid and upsamples `vmStressMpa` onto `(nz, ny, nx)`.
 */
export function evaluateSmsMechanics3D(phase, nz, ny, nx, {
  voxUm = 1.65,
  materialClass = "cathode",
  clampingKpa = null,
  chemistryKey = "nmc811_li_ion",
  maxMechanicsSide = 24
} = {}) {
  const t0 = performance.now();
  const nTot = nz * ny * nx;
  let solidCount = 0;
  for (let i = 0; i < nTot; i++) if (phase[i] > 0) solidCount++;

  if (solidCount === 0) {
    return {
      smsVersion: "0.3.1",
      nx,
      ny,
      nz,
      solveGrid: [nz, ny, nx],
      solidModulusGpa: 0.0,
      bulkModulusGpa: 0.0,
      effectiveModulusGpa: 0.0,
      relativeStiffness: 0.0,
      appliedLoadMpa: 0.0,
      appliedMacroMpa: 0.0,
      meanVonMisesMpa: 0.0,
      peakVonMisesMpa: 0.0,
      stressConcentration: 0.0,
      converged: true,
      iterations: 0,
      solveMs: 0,
      vmMpa: new Float32Array(nTot)
    };
  }

  const bulkModulusGpa = materialClass === "felt"
    ? 18.0
    : (materialClass === "anode" ? 32.0 : (chemistryKey === "lfp_high_rate" ? 115.0 : 140.0));

  const coarse = coarsenPhaseForSms(phase, nz, ny, nx, {
    maxSide: maxMechanicsSide,
    binderModulusRatio: 0.08
  });
  const dxCoarseM = Math.max(0.05, voxUm) * coarse.stride * 1.0e-6;
  const e0Pa = bulkModulusGpa * 1.0e9;
  const appliedStrain = -1.0e-3;

  const core = solveSmsUnconfinedCore(coarse.fSolidXYZ, coarse.cx, coarse.cy, coarse.cz, {
    dx: dxCoarseM,
    youngsModulus: e0Pa,
    poissonRatio: 0.28,
    appliedStrain,
    voidContrast: solidCount < nTot ? 1.0e-4 : 1.0e-6,
    rtol: 1.2e-3,
    maxIter: 320
  });

  // Scale von Mises stress to physical loading:
  // - Carbon felt: scale directly to the actual applied cell clamping pressure P_clamp (MPa)
  // - Cathode / porous medium: 0.1% compressive stack/calendering strain (|E_eff * eps| in MPa)
  const rawMacroMpa = Math.max(1e-5, Math.abs(core.eEffPa * appliedStrain) * 1.0e-6);
  const targetMacroMpa = (materialClass === "felt" && clampingKpa !== null)
    ? Math.max(0.015, Number(clampingKpa) * 1.0e-3)
    : rawMacroMpa;
  const stressScale = (core.eEffPa > 1.0e3) ? (targetMacroMpa / rawMacroMpa) : 0.0;

  // Permute coarse (cx, cy, cz) -> (cz, cy, cx) in MPa and extrapolate 1 cell into void before trilinear upsampling
  const { cx, cy, cz } = coarse;
  const cxy = cy * cx;
  const vmCoarseZYX = new Float32Array(cz * cy * cx);
  const validC = new Uint8Array(cz * cy * cx);
  const solidVals = [];

  for (let kz = 0; kz < cz; kz++) {
    for (let jy = 0; jy < cy; jy++) {
      for (let ix = 0; ix < cx; ix++) {
        const xyzIdx = ix + cx * (jy + cy * kz);
        const zyxIdx = kz * cxy + jy * cx + ix;
        if (coarse.fSolidXYZ[xyzIdx] >= 1e-3) {
          const vMpa = core.vmXYZ[xyzIdx] * 1.0e-6 * stressScale;
          vmCoarseZYX[zyxIdx] = vMpa;
          validC[zyxIdx] = 1;
          solidVals.push(vMpa);
        }
      }
    }
  }

  // 1-ring solid-value dilation on coarse grid so trilinear upsampling onto fine curved SDF edges doesn't drop to 0
  const vmExtrap = new Float32Array(vmCoarseZYX);
  for (let kz = 0; kz < cz; kz++) {
    for (let jy = 0; jy < cy; jy++) {
      for (let ix = 0; ix < cx; ix++) {
        const idx = kz * cxy + jy * cx + ix;
        if (validC[idx]) continue;
        let s = 0.0, c = 0;
        if (ix > 0 && validC[idx - 1]) { s += vmCoarseZYX[idx - 1]; c++; }
        if (ix + 1 < cx && validC[idx + 1]) { s += vmCoarseZYX[idx + 1]; c++; }
        if (jy > 0 && validC[idx - cx]) { s += vmCoarseZYX[idx - cx]; c++; }
        if (jy + 1 < cy && validC[idx + cx]) { s += vmCoarseZYX[idx + cx]; c++; }
        if (kz > 0 && validC[idx - cxy]) { s += vmCoarseZYX[idx - cxy]; c++; }
        if (kz + 1 < cz && validC[idx + cxy]) { s += vmCoarseZYX[idx + cxy]; c++; }
        if (c > 0) vmExtrap[idx] = s / c;
      }
    }
  }

  const vmFine = new Float32Array(nTot);
  const scaleZ = (cz - 1) / Math.max(1, nz - 1);
  const scaleY = (cy - 1) / Math.max(1, ny - 1);
  const scaleX = (cx - 1) / Math.max(1, nx - 1);

  for (let z = 0; z < nz; z++) {
    const gz = z * scaleZ; const z0 = gz | 0; const z1 = Math.min(cz - 1, z0 + 1); const fz = gz - z0;
    for (let y = 0; y < ny; y++) {
      const gy = y * scaleY; const y0 = gy | 0; const y1 = Math.min(cy - 1, y0 + 1); const fy = gy - y0;
      const outRow = z * ny * nx + y * nx;
      const o00 = z0 * cxy + y0 * cx, o01 = z0 * cxy + y1 * cx;
      const o10 = z1 * cxy + y0 * cx, o11 = z1 * cxy + y1 * cx;
      for (let x = 0; x < nx; x++) {
        const idx = outRow + x;
        if (phase[idx] === 0) continue;
        const gx = x * scaleX; const x0 = gx | 0; const x1 = Math.min(cx - 1, x0 + 1); const fx = gx - x0;
        const c00 = vmExtrap[o00 + x0] * (1 - fx) + vmExtrap[o00 + x1] * fx;
        const c01 = vmExtrap[o01 + x0] * (1 - fx) + vmExtrap[o01 + x1] * fx;
        const c10 = vmExtrap[o10 + x0] * (1 - fx) + vmExtrap[o10 + x1] * fx;
        const c11 = vmExtrap[o11 + x0] * (1 - fx) + vmExtrap[o11 + x1] * fx;
        const val = (c00 * (1 - fy) + c01 * fy) * (1 - fz) + (c10 * (1 - fy) + c11 * fy) * fz;
        vmFine[idx] = phase[idx] === 2 ? val * 0.35 : val;
      }
    }
  }

  solidVals.sort((a, b) => a - b);
  const meanVm = solidVals.length ? solidVals.reduce((a, b) => a + b, 0) / solidVals.length : 0.0;
  const peakVm = solidVals.length ? solidVals[Math.min(solidVals.length - 1, Math.floor(solidVals.length * 0.992))] : 0.0;
  const scf = core.eEffPa > 1.0e3 ? (peakVm / Math.max(1e-4, targetMacroMpa)) : 0.0;

  return {
    smsVersion: "0.3.1",
    nx: cx,
    ny: cy,
    nz: cz,
    solveGrid: [cz, cy, cx],
    solidModulusGpa: bulkModulusGpa,
    bulkModulusGpa,
    effectiveModulusGpa: core.eEffPa * 1.0e-9,
    relativeStiffness: core.relativeStiffness,
    appliedLoadMpa: targetMacroMpa,
    appliedMacroMpa: targetMacroMpa,
    meanVonMisesMpa: meanVm,
    peakVonMisesMpa: peakVm,
    stressConcentration: scf,
    converged: core.converged,
    iterations: core.iterations,
    solveMs: Math.max(1, Math.round(performance.now() - t0)),
    vmMpa: vmFine
  };
}
