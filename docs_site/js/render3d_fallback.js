/**
 * Real-Time 3D Hybrid Ray-Caster (`v0.6.2`):
 * 1. `mode3d === "solid"`: Amanatides–Woo DDA + 5-step trilinear `sdf(x,y,z) = 0` surface bisection
 *    and analytical trilinear SDF normals for smooth curved fibres, spherical particles, and binder bridges.
 * 2. `mode3d === "flux"` & `"pores"`: Step-size-invariant Beer–Lambert volumetric emission–absorption
 *    ray-marching with X-ray Fresnel smoked-glass solid silhouettes, smooth trilinear pore-flux plumes,
 *    3D peak-throat wireframe callout, and quantitative `|J/J₀|` colorbar.
 * 3. Exact widescreen / ultrawide aspect-ratio preservation (`rw / rh === cssW / cssH`).
 */

import { cmapRGB } from "./render2d.js?v=0.7.0";

function projectPoint(x, y, z, cam) {
  const dx = x - cam.cx, dy = y - cam.cy, dz = z - cam.cz;
  const rx = dx * cam.right[0] + dy * cam.right[1] + dz * cam.right[2];
  const ry = dx * cam.up[0] + dy * cam.up[1] + dz * cam.up[2];
  return {
    sx: cam.halfW + rx * cam.pxScale,
    sy: cam.halfH - ry * cam.pxScale
  };
}

function buildCamera(nx, ny, nz, w, h, azDeg, elDeg, zoom = 1.0) {
  const az = (azDeg * Math.PI) / 180.0;
  const el = (Math.max(-75, Math.min(75, elDeg)) * Math.PI) / 180.0;
  const cosEl = Math.cos(el), sinEl = Math.sin(el);
  const cosAz = Math.cos(az), sinAz = Math.sin(az);
  const eyeDir = [cosEl * cosAz, cosEl * sinAz, sinEl];
  const rayDir = [-eyeDir[0], -eyeDir[1], -eyeDir[2]];

  let rx = -sinAz, ry = cosAz, rz = 0.0;
  const rLen = Math.hypot(rx, ry, rz) || 1.0;
  rx /= rLen; ry /= rLen;
  const ux = -sinEl * cosAz, uy = -sinEl * sinAz, uz = cosEl;

  const maxDim = Math.max(nx, ny, nz);
  const pxScale = (Math.min(w, h) / (maxDim * 1.56)) * Math.max(0.55, Math.min(2.4, zoom));

  return {
    cx: nx * 0.5,
    cy: ny * 0.5,
    cz: nz * 0.5,
    eyeDir,
    rayDir,
    right: [rx, ry, rz],
    up: [ux, uy, uz],
    halfW: w * 0.5,
    halfH: h * 0.5,
    pxScale,
    dist: maxDim * 2.5
  };
}

function sampleTrilinear(vol, nx, ny, nz, xy, px, py, pz) {
  const gx = Math.max(0.0, Math.min(nx - 1.0001, px - 0.5));
  const gy = Math.max(0.0, Math.min(ny - 1.0001, py - 0.5));
  const gz = Math.max(0.0, Math.min(nz - 1.0001, pz - 0.5));
  const x0 = gx | 0, y0 = gy | 0, z0 = gz | 0;
  const fx = gx - x0, fy = gy - y0, fz = gz - z0;
  const x1 = Math.min(nx - 1, x0 + 1);
  const y1 = Math.min(ny - 1, y0 + 1);
  const z1 = Math.min(nz - 1, z0 + 1);

  const o00 = z0 * xy + y0 * nx, o01 = z0 * xy + y1 * nx;
  const o10 = z1 * xy + y0 * nx, o11 = z1 * xy + y1 * nx;

  const c00 = vol[o00 + x0] * (1 - fx) + vol[o00 + x1] * fx;
  const c01 = vol[o01 + x0] * (1 - fx) + vol[o01 + x1] * fx;
  const c10 = vol[o10 + x0] * (1 - fx) + vol[o10 + x1] * fx;
  const c11 = vol[o11 + x0] * (1 - fx) + vol[o11 + x1] * fx;

  const c0 = c00 * (1 - fy) + c01 * fy;
  const c1 = c10 * (1 - fy) + c11 * fy;
  return c0 * (1 - fz) + c1 * fz;
}

/**
 * Emissive fire/plasma LUT tailored for 3D volumetric alpha compositing on dark viewport backgrounds
 * (avoids Magma's near-black bottom 35% so translucent 3D flux plumes never turn into muddy brown smoke).
 */
function emissiveFluxRGB(u) {
  const t = Math.max(0.0, Math.min(1.0, u));
  if (t < 0.35) {
    const s = t / 0.35;
    return [
      Math.round(92 + 132 * s),
      Math.round(24 + 54 * s),
      Math.round(138 - 48 * s)
    ];
  }
  if (t < 0.72) {
    const s = (t - 0.35) / 0.37;
    return [
      Math.round(224 + 28 * s),
      Math.round(78 + 118 * s),
      Math.round(90 - 62 * s)
    ];
  }
  const s = (t - 0.72) / 0.28;
  return [
    255,
    Math.round(196 + 56 * s),
    Math.round(28 + 195 * s)
  ];
}

function ensureFluxVolumeCache(run) {
  if (run._fluxSmooth3d && run._fluxStats3d) return;
  const { nx, ny, nz, phase, flux, cbdDiffusivity } = run;
  const xy = ny * nx;
  const nTot = nz * xy;
  const extrap = new Float32Array(flux);
  const valid = new Uint8Array(nTot);
  const sample = [];

  for (let i = 0; i < nTot; i++) {
    const isPore = phase[i] === 0 || (phase[i] === 2 && cbdDiffusivity > 0.01);
    if (isPore) {
      valid[i] = 1;
      if (flux[i] > 0.01 && (i % 2 === 0)) sample.push(flux[i]);
    }
  }

  // 1-ring 6-neighbour extrapolation into solid walls so trilinear flux at sdf = 0 has zero artificial 0-drop
  for (let z = 0; z < nz; z++) {
    const zOff = z * xy;
    for (let y = 0; y < ny; y++) {
      const yOff = zOff + y * nx;
      for (let x = 0; x < nx; x++) {
        const idx = yOff + x;
        if (valid[idx]) continue;
        let s = 0.0, c = 0;
        if (x > 0 && valid[idx - 1]) { s += flux[idx - 1]; c++; }
        if (x + 1 < nx && valid[idx + 1]) { s += flux[idx + 1]; c++; }
        if (y > 0 && valid[idx - nx]) { s += flux[idx - nx]; c++; }
        if (y + 1 < ny && valid[idx + nx]) { s += flux[idx + nx]; c++; }
        if (z > 0 && valid[idx - xy]) { s += flux[idx - xy]; c++; }
        if (z + 1 < nz && valid[idx + xy]) { s += flux[idx + xy]; c++; }
        if (c > 0) extrap[idx] = s / c;
      }
    }
  }

  sample.sort((a, b) => a - b);
  const q = (p) => (sample.length ? sample[Math.min(sample.length - 1, Math.floor(p * sample.length))] : 1.0);
  run._fluxSmooth3d = extrap;
  run._fluxStats3d = {
    p25: q(0.25),
    p50: q(0.50),
    p75: q(0.75),
    p92: q(0.92),
    p995: Math.max(1.25, q(0.995))
  };
}

function ensureConnectivityCache(run) {
  if (run._connMask3d) return run._connMask3d;
  const { nx, ny, nz, phase } = run;
  const xy = ny * nx;
  const nTot = nz * xy;
  const connMask = new Uint8Array(nTot);
  const q = new Int32Array(nTot);
  let qh = 0, qt = 0;
  for (const z of [0, nz - 1]) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const id = z * xy + y * nx + x;
        if (phase[id] === 0 && !connMask[id]) {
          connMask[id] = 1;
          q[qt++] = id;
        }
      }
    }
  }
  while (qh < qt) {
    const c = q[qh++];
    const z = (c / xy) | 0;
    const rem = c - z * xy;
    const y = (rem / nx) | 0;
    const x = rem - y * nx;
    if (z > 0 && phase[c - xy] === 0 && !connMask[c - xy]) { connMask[c - xy] = 1; q[qt++] = c - xy; }
    if (z + 1 < nz && phase[c + xy] === 0 && !connMask[c + xy]) { connMask[c + xy] = 1; q[qt++] = c + xy; }
    if (y > 0 && phase[c - nx] === 0 && !connMask[c - nx]) { connMask[c - nx] = 1; q[qt++] = c - nx; }
    if (y + 1 < ny && phase[c + nx] === 0 && !connMask[c + nx]) { connMask[c + nx] = 1; q[qt++] = c + nx; }
    if (x > 0 && phase[c - 1] === 0 && !connMask[c - 1]) { connMask[c - 1] = 1; q[qt++] = c - 1; }
    if (x + 1 < nx && phase[c + 1] === 0 && !connMask[c + 1]) { connMask[c + 1] = 1; q[qt++] = c + 1; }
  }
  run._connMask3d = connMask;
  return connMask;
}

export function renderVolume3D(canvas, run, {
  azDeg = 38,
  elDeg = 26,
  zoom = 1.0,
  clipPct = 100,
  mode3d = "solid",
  fluxCutoffPct = 45,
  solidGhostPct = 26,
  interactiveDrag = false
} = {}) {
  if (!canvas || !run) return { voxelCount: 0 };
  const dpr = Math.min(2.0, window.devicePixelRatio || 1);
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(260, Math.round(rect.width || canvas.clientWidth || 640));
  const cssH = Math.max(240, Math.round(rect.height || canvas.clientHeight || 480));

  const dispW = Math.round(cssW * dpr);
  const dispH = Math.round(cssH * dpr);
  if (canvas.width !== dispW || canvas.height !== dispH) {
    canvas.width = dispW;
    canvas.height = dispH;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const isVolumetric = mode3d === "flux" || mode3d === "pores";
  const maxRaySide = interactiveDrag ? (isVolumetric ? 250 : 310) : (isVolumetric ? 440 : 540);
  const rScale = Math.min(1.0, maxRaySide / Math.max(cssW, cssH));
  const rw = Math.max(170, Math.round(cssW * rScale));
  const rh = Math.max(140, Math.round(cssH * rScale));

  const { nx, ny, nz, phase, sdf } = run;
  const xy = ny * nx;
  const nTot = nz * xy;

  let solidVox = 0;
  for (let i = 0; i < nTot; i++) if (phase[i] > 0) solidVox++;

  if (solidVox === 0 && mode3d === "solid") {
    ctx.fillStyle = "#06080D";
    ctx.fillRect(0, 0, cssW, cssH);
    const camCss = buildCamera(nx, ny, nz, cssW, cssH, azDeg, elDeg, zoom);
    drawWireframeBox(ctx, nx, ny, nz, camCss, true);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.72)";
    ctx.lineWidth = 1.8;
    [0.22, 0.5, 0.78].forEach((fy) => {
      [0.22, 0.5, 0.78].forEach((fx) => {
        const pTop = projectPoint(fx * nx, fy * ny, nz * 0.92, camCss);
        const pBot = projectPoint(fx * nx, fy * ny, nz * 0.08, camCss);
        ctx.beginPath();
        ctx.moveTo(pTop.sx, pTop.sy);
        ctx.lineTo(pBot.sx, pBot.sy);
        ctx.stroke();
      });
    });
    draw3DCornerLabels(ctx, cssW, cssH, mode3d, clipPct);
    return { voxelCount: 0, isOpenCube: true };
  }

  const cam = buildCamera(nx, ny, nz, rw, rh, azDeg, elDeg, zoom);
  const off = document.createElement("canvas");
  off.width = rw;
  off.height = rh;
  const octx = off.getContext("2d");
  const img = octx.createImageData(rw, rh);
  const out = img.data;

  const bMaxX = nx;
  const bMaxY = Math.max(2, Math.round(ny * (clipPct / 100.0)));
  const bMaxZ = nz;

  const rdx = cam.rayDir[0], rdy = cam.rayDir[1], rdz = cam.rayDir[2];
  const invDx = Math.abs(rdx) > 1e-8 ? 1.0 / rdx : 1e8;
  const invDy = Math.abs(rdy) > 1e-8 ? 1.0 / rdy : 1e8;
  const invDz = Math.abs(rdz) > 1e-8 ? 1.0 / rdz : 1e8;

  const lx = cam.eyeDir[0] * 0.52 + cam.right[0] * 0.42 + cam.up[0] * 0.68;
  const ly = cam.eyeDir[1] * 0.52 + cam.right[1] * 0.42 + cam.up[1] * 0.68;
  const lz = cam.eyeDir[2] * 0.52 + cam.right[2] * 0.42 + cam.up[2] * 0.68;
  const lLen = Math.hypot(lx, ly, lz) || 1.0;
  const light = [lx / lLen, ly / lLen, lz / lLen];

  let fluxFloor = 0.5, fluxMax = 2.0;

  if (isVolumetric) {
    // ── Volumetric Emission-Absorption + Smoked-Glass Solid Silhouette Ray-Marcher ──
    let fluxSmooth = null;
    let connMask = null;
    if (mode3d === "flux") {
      ensureFluxVolumeCache(run);
      fluxSmooth = run._fluxSmooth3d;
      const st = run._fluxStats3d;
      fluxMax = st.p995;
      // Map cutoff slider [0..85%] smoothly from 0.15*p50 up to p92 so high cutoff isolates peak throats cleanly
      const cFrac = Math.max(0.0, Math.min(0.90, fluxCutoffPct / 100.0)) / 0.90;
      const hiGate = Math.min(fluxMax * 0.86, Math.max(st.p75, st.p92));
      fluxFloor = st.p25 * 0.35 + cFrac * (hiGate - st.p25 * 0.35);
    } else {
      connMask = ensureConnectivityCache(run);
    }

    const ghostGain = Math.max(0.0, Math.min(1.0, solidGhostPct / 100.0));
    const dt = interactiveDrag ? 0.95 : 0.58;
    const invSpan = 1.0 / Math.max(0.08, fluxMax - fluxFloor);

    for (let py = 0; py < rh; py++) {
      const vPlane = (cam.halfH - (py + 0.5)) / cam.pxScale;
      const bgR = Math.round(7 + 6 * (py / rh));
      const bgG = bgR + 2;
      const bgB = bgR + 7;

      for (let px = 0; px < rw; px++) {
        const uPlane = ((px + 0.5) - cam.halfW) / cam.pxScale;
        const ox = cam.cx + cam.eyeDir[0] * cam.dist + cam.right[0] * uPlane + cam.up[0] * vPlane;
        const oy = cam.cy + cam.eyeDir[1] * cam.dist + cam.right[1] * uPlane + cam.up[1] * vPlane;
        const oz = cam.cz + cam.eyeDir[2] * cam.dist + cam.right[2] * uPlane + cam.up[2] * vPlane;

        const tx1 = (0 - ox) * invDx, tx2 = (bMaxX - ox) * invDx;
        const ty1 = (0 - oy) * invDy, ty2 = (bMaxY - oy) * invDy;
        const tz1 = (0 - oz) * invDz, tz2 = (bMaxZ - oz) * invDz;

        const tNear = Math.max(Math.min(tx1, tx2), Math.min(ty1, ty2), Math.min(tz1, tz2));
        const tFar = Math.min(Math.max(tx1, tx2), Math.max(ty1, ty2), Math.max(tz1, tz2));
        const pOff = (py * rw + px) * 4;

        if (tFar <= Math.max(0.0, tNear)) {
          out[pOff] = bgR; out[pOff + 1] = bgG; out[pOff + 2] = bgB; out[pOff + 3] = 255;
          continue;
        }

        // Subtle jitter breaks wood-grain slicing bands along oblique rays
        const jBits = Math.imul(px ^ Math.imul(py, 374761393), 668265263) >>> 0;
        const jitter = ((jBits & 255) / 255.0) * dt * 0.75;
        let t = Math.max(0.0, tNear) + 0.02 + jitter;

        let accR = 0.0, accG = 0.0, accB = 0.0, accA = 0.0;
        let prevSolid = false;
        let firstSample = true;

        while (t < tFar && accA < 0.975) {
          const sx = ox + rdx * t;
          const sy = oy + rdy * t;
          const sz = oz + rdz * t;
          const ix = Math.max(0, Math.min(nx - 1, sx | 0));
          const iy = Math.max(0, Math.min(ny - 1, sy | 0));
          const iz = Math.max(0, Math.min(nz - 1, sz | 0));
          const idx = iz * xy + iy * nx + ix;
          const p = phase[idx];

          let inSolid = p === 1 || (mode3d === "flux" && p === 2 && run.cbdDiffusivity <= 0.01);
          if (sdf && (p > 0 || sdf[idx] < 0.8)) {
            const sVal = sampleTrilinear(sdf, nx, ny, nz, xy, sx, sy, sz);
            inSolid = sVal <= 0.0;
          }

          // 1. X-ray smoked-glass Fresnel silhouette on solid entry/exit surfaces
          if (ghostGain > 0.005) {
            if (firstSample && inSolid) {
              // Translucent cut-plane cross-section cap so sliced fibres/particles remain clear
              const aCap = Math.min(0.62, ghostGain * 0.42);
              const w = (1.0 - accA) * aCap;
              accR += w * 184; accG += w * 202; accB += w * 224; accA += w;
            } else if (!firstSample && inSolid !== prevSolid) {
              let rim = 0.55;
              let spec = 0.0;
              if (sdf) {
                const eps = 0.5;
                let gx = sampleTrilinear(sdf, nx, ny, nz, xy, sx + eps, sy, sz) - sampleTrilinear(sdf, nx, ny, nz, xy, sx - eps, sy, sz);
                let gy = sampleTrilinear(sdf, nx, ny, nz, xy, sx, sy + eps, sz) - sampleTrilinear(sdf, nx, ny, nz, xy, sx, sy - eps, sz);
                let gz = sampleTrilinear(sdf, nx, ny, nz, xy, sx, sy, sz + eps) - sampleTrilinear(sdf, nx, ny, nz, xy, sx, sy, sz - eps);
                const gl = Math.hypot(gx, gy, gz) || 1.0;
                gx /= gl; gy /= gl; gz /= gl;
                const ndotv = Math.min(1.0, Math.abs(gx * cam.eyeDir[0] + gy * cam.eyeDir[1] + gz * cam.eyeDir[2]));
                rim = Math.pow(1.0 - ndotv, 1.65);
                const ndotl = Math.max(0.0, gx * light[0] + gy * light[1] + gz * light[2]);
                spec = Math.pow(ndotl, 14) * 0.35;
              }
              const aShell = Math.min(0.75, ghostGain * (0.09 + 0.68 * rim));
              const w = (1.0 - accA) * aShell;
              accR += w * Math.min(255, 146 + 95 * spec);
              accG += w * Math.min(255, 168 + 95 * spec);
              accB += w * Math.min(255, 198 + 95 * spec);
              accA += w;
            }
          }

          // 2. Volumetric pore field emission-absorption
          if (!inSolid) {
            if (mode3d === "flux") {
              // Fast voxel check before trilinear interpolation
              if (fluxSmooth[idx] > fluxFloor * 0.72) {
                const fVal = sampleTrilinear(fluxSmooth, nx, ny, nz, xy, sx, sy, sz);
                if (fVal > fluxFloor) {
                  const u = Math.min(1.0, (fVal - fluxFloor) * invSpan);
                  const [er, eg, eb] = emissiveFluxRGB(Math.pow(u, 0.80));
                  const density = (0.05 + 1.85 * Math.pow(u, 2.25));
                  const aStep = 1.0 - Math.exp(-density * dt);
                  const boost = 1.0 + 0.28 * u * u;
                  const w = (1.0 - accA) * aStep;
                  accR += w * Math.min(255, er * boost);
                  accG += w * Math.min(255, eg * boost);
                  accB += w * Math.min(255, eb * boost);
                  accA += w;
                }
              }
            } else if (p === 0) {
              const isConn = connMask[idx] === 1;
              if (isConn) {
                const aStep = 1.0 - Math.exp(-0.022 * dt);
                const w = (1.0 - accA) * aStep;
                accR += w * 48; accG += w * 188; accB += w * 248; accA += w;
              } else {
                // Vivid high-opacity ruby-red isolated/trapped pore pockets
                const aStep = 1.0 - Math.exp(-0.62 * dt);
                const w = (1.0 - accA) * aStep;
                accR += w * 255; accG += w * 74; accB += w * 88; accA += w;
              }
            }
          }

          prevSolid = inSolid;
          firstSample = false;
          t += dt;
        }

        out[pOff]     = Math.min(255, Math.round(accR + (1.0 - accA) * bgR));
        out[pOff + 1] = Math.min(255, Math.round(accG + (1.0 - accA) * bgG));
        out[pOff + 2] = Math.min(255, Math.round(accB + (1.0 - accA) * bgB));
        out[pOff + 3] = 255;
      }
    }
  } else {
    // ── Surface Isosurface Ray-Caster (`mode3d === "solid"`) ──
    const stepX = rdx >= 0 ? 1 : -1;
    const stepY = rdy >= 0 ? 1 : -1;
    const stepZ = rdz >= 0 ? 1 : -1;
    const tDeltaX = Math.abs(invDx);
    const tDeltaY = Math.abs(invDy);
    const tDeltaZ = Math.abs(invDz);
    const useSmoothSdf = Boolean(sdf);

    for (let py = 0; py < rh; py++) {
      const vPlane = (cam.halfH - (py + 0.5)) / cam.pxScale;
      const bgV = Math.round(7 + 8 * (py / rh));
      for (let px = 0; px < rw; px++) {
        const uPlane = ((px + 0.5) - cam.halfW) / cam.pxScale;
        const ox = cam.cx + cam.eyeDir[0] * cam.dist + cam.right[0] * uPlane + cam.up[0] * vPlane;
        const oy = cam.cy + cam.eyeDir[1] * cam.dist + cam.right[1] * uPlane + cam.up[1] * vPlane;
        const oz = cam.cz + cam.eyeDir[2] * cam.dist + cam.right[2] * uPlane + cam.up[2] * vPlane;

        const tx1 = (0 - ox) * invDx, tx2 = (bMaxX - ox) * invDx;
        const ty1 = (0 - oy) * invDy, ty2 = (bMaxY - oy) * invDy;
        const tz1 = (0 - oz) * invDz, tz2 = (bMaxZ - oz) * invDz;

        const tNear = Math.max(Math.min(tx1, tx2), Math.min(ty1, ty2), Math.min(tz1, tz2));
        const tFar = Math.min(Math.max(tx1, tx2), Math.max(ty1, ty2), Math.max(tz1, tz2));

        const pOff = (py * rw + px) * 4;
        if (tFar <= Math.max(0.0, tNear)) {
          out[pOff] = bgV; out[pOff + 1] = bgV + 2; out[pOff + 2] = bgV + 6; out[pOff + 3] = 255;
          continue;
        }

        const tStart = Math.max(0.0, tNear) + 1e-4;
        const hx = ox + rdx * tStart;
        const hy = oy + rdy * tStart;
        const hz = oz + rdz * tStart;

        let ix = Math.max(0, Math.min(bMaxX - 1, Math.floor(hx)));
        let iy = Math.max(0, Math.min(bMaxY - 1, Math.floor(hy)));
        let iz = Math.max(0, Math.min(bMaxZ - 1, Math.floor(hz)));

        let tMaxX = tStart + ((stepX > 0 ? (ix + 1 - hx) : (hx - ix)) * tDeltaX);
        let tMaxY = tStart + ((stepY > 0 ? (iy + 1 - hy) : (hy - iy)) * tDeltaY);
        let tMaxZ = tStart + ((stepZ > 0 ? (iz + 1 - hz) : (hz - iz)) * tDeltaZ);

        let hitFace = -1;
        const epsFace = 1e-3;
        if (Math.abs(hx - 0) < epsFace || Math.abs(hx - bMaxX) < epsFace) hitFace = 0;
        else if (Math.abs(hy - 0) < epsFace || Math.abs(hy - bMaxY) < epsFace) hitFace = 1;
        else hitFace = 2;

        let hitIdx = -1;
        let hitMat = 0;
        let tEnter = tStart;
        let hitOnEntry = true;

        for (let steps = 0; steps < 280; steps++) {
          const idx = iz * xy + iy * nx + ix;
          const p = phase[idx];

          if (useSmoothSdf) {
            if (p > 0 || sdf[idx] <= 0.65) {
              const tNext = Math.min(tMaxX, tMaxY, tMaxZ);
              const tMid = 0.5 * (tEnter + tNext);
              const sEnter = sampleTrilinear(sdf, nx, ny, nz, xy, ox + rdx * tEnter, oy + rdy * tEnter, oz + rdz * tEnter);
              const sMid = sampleTrilinear(sdf, nx, ny, nz, xy, ox + rdx * tMid, oy + rdy * tMid, oz + rdz * tMid);
              const sExit = sampleTrilinear(sdf, nx, ny, nz, xy, ox + rdx * tNext, oy + rdy * tNext, oz + rdz * tNext);
              if (sEnter <= 0.0 || sMid <= 0.0 || sExit <= 0.0) {
                hitIdx = idx;
                if (sEnter > 0.0) {
                  // 5-step bisection along ray to find smooth continuous sdf(x,y,z) = 0 surface for BOTH solid & binder!
                  let ta = tEnter;
                  let tb = sMid <= 0.0 ? tMid : tNext;
                  for (let b = 0; b < 5; b++) {
                    const tm = 0.5 * (ta + tb);
                    const sm = sampleTrilinear(sdf, nx, ny, nz, xy, ox + rdx * tm, oy + rdy * tm, oz + rdz * tm);
                    if (sm <= 0.0) tb = tm; else ta = tm;
                  }
                  tEnter = 0.5 * (ta + tb);
                  hitOnEntry = false;
                }
                const hxHit = ox + rdx * tEnter, hyHit = oy + rdy * tEnter, hzHit = oz + rdz * tEnter;
                if (run.sdfActive) {
                  const sAct = sampleTrilinear(run.sdfActive, nx, ny, nz, xy, hxHit, hyHit, hzHit);
                  hitMat = sAct > 0.09 ? 2 : 1;
                } else {
                  hitMat = p === 2 ? 2 : 1;
                }
                break;
              }
            }
          } else if (p === 1 || p === 2) {
            hitIdx = idx; hitMat = p; break;
          }

          hitOnEntry = false;
          if (tMaxX < tMaxY) {
            if (tMaxX < tMaxZ) { tEnter = tMaxX; ix += stepX; tMaxX += tDeltaX; hitFace = 0; if (ix < 0 || ix >= bMaxX) break; }
            else { tEnter = tMaxZ; iz += stepZ; tMaxZ += tDeltaZ; hitFace = 2; if (iz < 0 || iz >= bMaxZ) break; }
          } else {
            if (tMaxY < tMaxZ) { tEnter = tMaxY; iy += stepY; tMaxY += tDeltaY; hitFace = 1; if (iy < 0 || iy >= bMaxY) break; }
            else { tEnter = tMaxZ; iz += stepZ; tMaxZ += tDeltaZ; hitFace = 2; if (iz < 0 || iz >= bMaxZ) break; }
          }
        }

        if (hitIdx < 0) {
          out[pOff] = bgV; out[pOff + 1] = bgV + 2; out[pOff + 2] = bgV + 6; out[pOff + 3] = 255;
          continue;
        }

        const hitX = ox + rdx * tEnter;
        const hitY = oy + rdy * tEnter;
        const hitZ = oz + rdz * tEnter;
        const isCutPlane = hitOnEntry && (
          (clipPct < 100 && Math.abs(hitY - bMaxY) < 0.08) ||
          Math.abs(hitX) < 0.05 || Math.abs(hitX - bMaxX) < 0.05 ||
          Math.abs(hitY) < 0.05 || Math.abs(hitZ) < 0.05 || Math.abs(hitZ - bMaxZ) < 0.05
        );

        let nxrm = 0.0, nyrm = 0.0, nzrm = 0.0;
        let occNeighbors = 0;
        for (let dz = -1; dz <= 1; dz++) {
          const zz = Math.max(0, Math.min(nz - 1, iz + dz));
          for (let dy = -1; dy <= 1; dy++) {
            const yy = Math.max(0, Math.min(ny - 1, iy + dy));
            for (let dx = -1; dx <= 1; dx++) {
              const xx = Math.max(0, Math.min(nx - 1, ix + dx));
              const occ = phase[zz * xy + yy * nx + xx] > 0 ? 1 : 0;
              occNeighbors += occ;
              if (!useSmoothSdf) {
                nxrm -= dx * occ; nyrm -= dy * occ; nzrm -= dz * occ;
              }
            }
          }
        }

        if (isCutPlane) {
          nxrm = hitFace === 0 ? -stepX : 0;
          nyrm = hitFace === 1 ? -stepY : 0;
          nzrm = hitFace === 2 ? -stepZ : 0;
        } else if (useSmoothSdf) {
          const eps = 0.45;
          nxrm = sampleTrilinear(sdf, nx, ny, nz, xy, hitX + eps, hitY, hitZ) - sampleTrilinear(sdf, nx, ny, nz, xy, hitX - eps, hitY, hitZ);
          nyrm = sampleTrilinear(sdf, nx, ny, nz, xy, hitX, hitY + eps, hitZ) - sampleTrilinear(sdf, nx, ny, nz, xy, hitX, hitY - eps, hitZ);
          nzrm = sampleTrilinear(sdf, nx, ny, nz, xy, hitX, hitY, hitZ + eps) - sampleTrilinear(sdf, nx, ny, nz, xy, hitX, hitY, hitZ - eps);
          const nLen = Math.hypot(nxrm, nyrm, nzrm) || 1.0;
          nxrm /= nLen; nyrm /= nLen; nzrm /= nLen;
        } else if (nxrm === 0 && nyrm === 0 && nzrm === 0) {
          nxrm = hitFace === 0 ? -stepX : 0;
          nyrm = hitFace === 1 ? -stepY : 0;
          nzrm = hitFace === 2 ? -stepZ : 0;
        } else {
          const nLen = Math.hypot(nxrm, nyrm, nzrm) || 1.0;
          nxrm /= nLen; nyrm /= nLen; nzrm /= nLen;
        }

        const ndotl = Math.max(0.0, nxrm * light[0] + nyrm * light[1] + nzrm * light[2]);
        const hxVec = light[0] + cam.eyeDir[0], hyVec = light[1] + cam.eyeDir[1], hzVec = light[2] + cam.eyeDir[2];
        const hLen = Math.hypot(hxVec, hyVec, hzVec) || 1.0;
        const ndoth = Math.max(0.0, (nxrm * hxVec + nyrm * hyVec + nzrm * hzVec) / hLen);
        const spec = Math.pow(ndoth, 26) * (isCutPlane ? 0.06 : 0.24);

        const ao = isCutPlane ? 0.96 : Math.max(0.40, Math.min(1.0, 1.22 - (occNeighbors / 27.0) * 0.68));
        const zDepth = 0.82 + 0.18 * (hitZ / Math.max(1, nz));
        const shade = mode3d === "stress"
          ? (0.48 + 0.52 * ndotl) * ao * zDepth
          : (0.30 + 0.70 * ndotl) * ao * zDepth;

        let cr = 186, cg = 198, cb = 214;
        if (mode3d === "stress" && run.mechanics?.vmMpa) {
          if (!run._vmSmooth3d) {
            const vmSrc = run.mechanics.vmMpa;
            const vmExt = new Float32Array(vmSrc);
            for (let zz = 0; zz < nz; zz++) {
              const zO = zz * xy;
              for (let yy = 0; yy < ny; yy++) {
                const yO = zO + yy * nx;
                for (let xx = 0; xx < nx; xx++) {
                  const ii = yO + xx;
                  if (phase[ii] > 0) continue;
                  let s = 0.0, c = 0;
                  if (xx > 0 && phase[ii - 1] > 0) { s += vmSrc[ii - 1]; c++; }
                  if (xx + 1 < nx && phase[ii + 1] > 0) { s += vmSrc[ii + 1]; c++; }
                  if (yy > 0 && phase[ii - nx] > 0) { s += vmSrc[ii - nx]; c++; }
                  if (yy + 1 < ny && phase[ii + nx] > 0) { s += vmSrc[ii + nx]; c++; }
                  if (zz > 0 && phase[ii - xy] > 0) { s += vmSrc[ii - xy]; c++; }
                  if (zz + 1 < nz && phase[ii + xy] > 0) { s += vmSrc[ii + xy]; c++; }
                  if (c > 0) vmExt[ii] = s / c;
                }
              }
            }
            run._vmSmooth3d = vmExt;
          }
          const vmMax = Math.max(0.5, run.mechanics.peakVonMisesMpa || 1.0);
          const vmVal = sampleTrilinear(run._vmSmooth3d, nx, ny, nz, xy, hitX, hitY, hitZ);
          const sNorm = Math.min(1.0, Math.max(0.10, Math.pow(vmVal / vmMax, 0.82)));
          [cr, cg, cb] = cmapRGB(sNorm, "inferno");
        } else if (hitMat === 1 && isCutPlane) {
          cr = 232; cg = 238; cb = 246;
        } else if (hitMat === 2) {
          cr = 56; cg = 189; cb = 248;
        }

        out[pOff]     = Math.min(255, Math.round(cr * shade + 255 * spec));
        out[pOff + 1] = Math.min(255, Math.round(cg * shade + 255 * spec));
        out[pOff + 2] = Math.min(255, Math.round(cb * shade + 255 * spec));
        out[pOff + 3] = 255;
      }
    }
  }

  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(off, 0, 0, cssW, cssH);

  const camCss = buildCamera(nx, ny, nz, cssW, cssH, azDeg, elDeg, zoom);
  drawWireframeBox(ctx, nx, bMaxY, nz, camCss, false);

  if (mode3d === "flux" && run.zoomRoi && run.porosity < 0.98 && run.genKind !== "parallel_channels") {
    const r = run.zoomRoi;
    if (r.y0 < bMaxY) {
      drawSubBoxWireframe(ctx, r.x0, r.x1, r.y0, Math.min(bMaxY, r.y1), r.z0, r.z1, camCss, `Peak throat (${r.peakFlux.toFixed(1)}×)`);
    }
    drawFluxColorbar3D(ctx, cssW, cssH, fluxFloor, fluxMax, "|J/J₀|", "flux");
  } else if (mode3d === "stress" && run.mechanics) {
    drawFluxColorbar3D(ctx, cssW, cssH, 0.0, Math.max(0.5, run.mechanics.peakVonMisesMpa || 1.0), "σ_vM [MPa]", "inferno");
  }

  draw3DCornerLabels(ctx, cssW, cssH, mode3d, clipPct);
  return { voxelCount: solidVox, isOpenCube: false };
}

function drawWireframeBox(ctx, bx, by, bz, cam, highlightAll = false) {
  const corners = [
    projectPoint(0, 0, 0, cam), projectPoint(bx, 0, 0, cam), projectPoint(bx, by, 0, cam), projectPoint(0, by, 0, cam),
    projectPoint(0, 0, bz, cam), projectPoint(bx, 0, bz, cam), projectPoint(bx, by, bz, cam), projectPoint(0, by, bz, cam)
  ];
  const edges = [
    [0, 1], [1, 2], [2, 3], [3, 0],
    [0, 4], [1, 5], [2, 6], [3, 7]
  ];
  ctx.strokeStyle = highlightAll ? "rgba(148, 163, 184, 0.45)" : "rgba(148, 163, 184, 0.28)";
  ctx.lineWidth = 1.1;
  edges.forEach(([a, b]) => {
    ctx.beginPath(); ctx.moveTo(corners[a].sx, corners[a].sy); ctx.lineTo(corners[b].sx, corners[b].sy); ctx.stroke();
  });
  ctx.strokeStyle = "rgba(56, 189, 248, 0.68)";
  ctx.lineWidth = 1.4;
  [[4, 5], [5, 6], [6, 7], [7, 4]].forEach(([a, b]) => {
    ctx.beginPath(); ctx.moveTo(corners[a].sx, corners[a].sy); ctx.lineTo(corners[b].sx, corners[b].sy); ctx.stroke();
  });
}

function drawSubBoxWireframe(ctx, x0, x1, y0, y1, z0, z1, cam, label) {
  const c = [
    projectPoint(x0, y0, z0, cam), projectPoint(x1, y0, z0, cam), projectPoint(x1, y1, z0, cam), projectPoint(x0, y1, z0, cam),
    projectPoint(x0, y0, z1, cam), projectPoint(x1, y0, z1, cam), projectPoint(x1, y1, z1, cam), projectPoint(x0, y1, z1, cam)
  ];
  const edges = [
    [0, 1], [1, 2], [2, 3], [3, 0],
    [4, 5], [5, 6], [6, 7], [7, 4],
    [0, 4], [1, 5], [2, 6], [3, 7]
  ];
  ctx.save();
  ctx.setLineDash([3, 3]);
  ctx.strokeStyle = "rgba(56, 189, 248, 0.90)";
  ctx.lineWidth = 1.3;
  edges.forEach(([a, b]) => {
    ctx.beginPath(); ctx.moveTo(c[a].sx, c[a].sy); ctx.lineTo(c[b].sx, c[b].sy); ctx.stroke();
  });
  ctx.setLineDash([]);
  if (label) {
    const topPt = c[6];
    ctx.font = "600 10px IBM Plex Mono, monospace";
    const tw = ctx.measureText(label).width + 8;
    ctx.fillStyle = "rgba(6, 10, 18, 0.84)";
    ctx.fillRect(topPt.sx - tw * 0.5, topPt.sy - 19, tw, 15);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.75)";
    ctx.lineWidth = 1;
    ctx.strokeRect(topPt.sx - tw * 0.5, topPt.sy - 19, tw, 15);
    ctx.fillStyle = "#F8FAFC";
    ctx.fillText(label, topPt.sx - tw * 0.5 + 4, topPt.sy - 8);
  }
  ctx.restore();
}

function drawFluxColorbar3D(ctx, w, h, vmin, vmax, title = "|J/J₀|", palette = "flux") {
  const barW = 11, barH = Math.min(150, Math.max(90, Math.round(h * 0.28)));
  const x = w - 68;
  const y = h - barH - 26;
  ctx.fillStyle = "rgba(6, 10, 18, 0.82)";
  ctx.fillRect(x - 8, y - 19, 70, barH + 30);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
  ctx.lineWidth = 1;
  ctx.strokeRect(x - 8, y - 19, 70, barH + 30);

  for (let r = 0; r < barH; r++) {
    const u = 1.0 - r / Math.max(1, barH - 1);
    const [cr, cg, cb] = palette === "flux" ? emissiveFluxRGB(Math.pow(u, 0.80)) : cmapRGB(u, palette);
    ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
    ctx.fillRect(x, y + r, barW, 1.5);
  }
  ctx.strokeStyle = "rgba(226, 232, 240, 0.45)";
  ctx.strokeRect(x, y, barW, barH);

  ctx.font = "600 10px IBM Plex Mono, monospace";
  ctx.fillStyle = "#E2E8F0";
  ctx.fillText(title, x - 4, y - 6);
  ctx.fillStyle = "#CBD5E1";
  const fmt = (v) => (vmax >= 25 ? Math.round(v).toString() : v.toFixed(2));
  ctx.fillText(fmt(vmax), x + barW + 5, y + 8);
  ctx.fillText(fmt(0.5 * (vmin + vmax)), x + barW + 5, y + barH * 0.5 + 3);
  ctx.fillText(fmt(vmin), x + barW + 5, y + barH);
}

function draw3DCornerLabels(ctx, w, h, mode3d = "solid", clipPct = 100) {
  ctx.font = "600 11px IBM Plex Mono, monospace";
  ctx.fillStyle = "#38BDF8";
  const topTxt = mode3d === "stress"
    ? "Z = top (unconfined compression platen · drag to orbit, scroll to zoom)"
    : "Z = top (ion inlet · drag to orbit, scroll to zoom)";
  ctx.fillText(topTxt, 14, 21);
  ctx.fillStyle = "#94A3B8";
  const legend = mode3d === "flux"
    ? "Volumetric 3D flux |J/J₀| + smoked-glass solid"
    : (mode3d === "stress"
      ? "3D von Mises stress σ_vM [MPa] (SMS staggered MAC)"
      : (mode3d === "pores" ? "Connected pore mist (cyan) vs trapped pores (red)" : "Solid (silver) & binder (cyan)"));
  ctx.fillText(`Z = 0 · ${legend} · Y cutaway ${clipPct}%`, 14, h - 12);
}
