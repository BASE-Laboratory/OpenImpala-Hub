/**
 * Real-Time 3D Amanatides-Woo DDA + Sub-Voxel Trilinear SDF Isosurface Ray-Caster (`v0.6.1`).
 *
 * Key upgrades:
 * 1. Exact widescreen / ultrawide aspect-ratio preservation (`rw / rh === cssW / cssH` on all monitors
 *    from 390 px mobile to 5120 px ultrawide, with crisp native-DPR HUD typography).
 * 2. Smooth sub-voxel trilinear `sdf(x,y,z) = 0` ray-surface bisection + analytical trilinear normals:
 *    eliminates blocky voxel staircase artefacts on curved 3D fibres and granular particles while
 *    preserving polished planar cross-sections on cutaway planes.
 */

import { cmapRGB } from "./render2d.js";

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

function sampleSdfTrilinear(sdf, nx, ny, nz, xy, px, py, pz) {
  // Voxel centres sit at (ix + 0.5, iy + 0.5, iz + 0.5)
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

  const c00 = sdf[o00 + x0] * (1 - fx) + sdf[o00 + x1] * fx;
  const c01 = sdf[o01 + x0] * (1 - fx) + sdf[o01 + x1] * fx;
  const c10 = sdf[o10 + x0] * (1 - fx) + sdf[o10 + x1] * fx;
  const c11 = sdf[o11 + x0] * (1 - fx) + sdf[o11 + x1] * fx;

  const c0 = c00 * (1 - fy) + c01 * fy;
  const c1 = c10 * (1 - fy) + c11 * fy;
  return c0 * (1 - fz) + c1 * fz;
}

export function renderVolume3D(canvas, run, {
  azDeg = 38,
  elDeg = 26,
  zoom = 1.0,
  clipPct = 100,
  mode3d = "solid",
  interactiveDrag = false
} = {}) {
  if (!canvas || !run) return { voxelCount: 0 };
  const dpr = Math.min(2.0, window.devicePixelRatio || 1);
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(260, Math.round(rect.width || canvas.clientWidth || 640));
  const cssH = Math.max(240, Math.round(rect.height || canvas.clientHeight || 480));

  // Keep canvas buffer strictly proportional to cssW / cssH so widescreen monitors NEVER stretch!
  const dispW = Math.round(cssW * dpr);
  const dispH = Math.round(cssH * dpr);
  if (canvas.width !== dispW || canvas.height !== dispH) {
    canvas.width = dispW;
    canvas.height = dispH;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  // Offscreen ray-cast buffer with exact same aspect ratio as cssW / cssH
  const maxRaySide = interactiveDrag ? 310 : 540;
  const rScale = Math.min(1.0, maxRaySide / Math.max(cssW, cssH));
  const rw = Math.max(180, Math.round(cssW * rScale));
  const rh = Math.max(150, Math.round(cssH * rScale));

  const { nx, ny, nz, phase, sdf, flux } = run;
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

  let connMask = null;
  if (mode3d === "pores") {
    connMask = new Uint8Array(nTot);
    const q = new Int32Array(nTot);
    let qh = 0, qt = 0;
    for (let z of [0, nz - 1]) {
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          const id = z * xy + y * nx + x;
          if (phase[id] !== 1 && !connMask[id]) {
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
      if (z > 0 && phase[c - xy] !== 1 && !connMask[c - xy]) { connMask[c - xy] = 1; q[qt++] = c - xy; }
      if (z + 1 < nz && phase[c + xy] !== 1 && !connMask[c + xy]) { connMask[c + xy] = 1; q[qt++] = c + xy; }
      if (y > 0 && phase[c - nx] !== 1 && !connMask[c - nx]) { connMask[c - nx] = 1; q[qt++] = c - nx; }
      if (y + 1 < ny && phase[c + nx] !== 1 && !connMask[c + nx]) { connMask[c + nx] = 1; q[qt++] = c + nx; }
      if (x > 0 && phase[c - 1] !== 1 && !connMask[c - 1]) { connMask[c - 1] = 1; q[qt++] = c - 1; }
      if (x + 1 < nx && phase[c + 1] !== 1 && !connMask[c + 1]) { connMask[c + 1] = 1; q[qt++] = c + 1; }
    }
  }

  let fluxMax = 1.5, fluxThr = 0.85;
  if (mode3d === "flux") {
    const fVals = [];
    for (let i = 0; i < nTot; i += 3) if (phase[i] !== 1 && flux[i] > 0.05) fVals.push(flux[i]);
    if (fVals.length > 10) {
      fVals.sort((a, b) => a - b);
      fluxMax = Math.max(1.2, fVals[Math.floor(fVals.length * 0.99)]);
      fluxThr = Math.max(0.35, fVals[Math.floor(fVals.length * 0.68)]);
    }
  }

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
  const stepX = rdx >= 0 ? 1 : -1;
  const stepY = rdy >= 0 ? 1 : -1;
  const stepZ = rdz >= 0 ? 1 : -1;
  const tDeltaX = Math.abs(invDx);
  const tDeltaY = Math.abs(invDy);
  const tDeltaZ = Math.abs(invDz);

  const lx = cam.eyeDir[0] * 0.52 + cam.right[0] * 0.42 + cam.up[0] * 0.68;
  const ly = cam.eyeDir[1] * 0.52 + cam.right[1] * 0.42 + cam.up[1] * 0.68;
  const lz = cam.eyeDir[2] * 0.52 + cam.right[2] * 0.42 + cam.up[2] * 0.68;
  const lLen = Math.hypot(lx, ly, lz) || 1.0;
  const light = [lx / lLen, ly / lLen, lz / lLen];

  const useSmoothSdf = Boolean(sdf && mode3d === "solid");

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
      let hx = ox + rdx * tStart;
      let hy = oy + rdy * tStart;
      let hz = oz + rdz * tStart;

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

        if (mode3d === "solid") {
          if (useSmoothSdf) {
            if (p > 0 || sdf[idx] <= 0.65) {
              const tNext = Math.min(tMaxX, tMaxY, tMaxZ);
              const tMid = 0.5 * (tEnter + tNext);
              const sEnter = sampleSdfTrilinear(sdf, nx, ny, nz, xy, ox + rdx * tEnter, oy + rdy * tEnter, oz + rdz * tEnter);
              const sMid = sampleSdfTrilinear(sdf, nx, ny, nz, xy, ox + rdx * tMid, oy + rdy * tMid, oz + rdz * tMid);
              const sExit = sampleSdfTrilinear(sdf, nx, ny, nz, xy, ox + rdx * tNext, oy + rdy * tNext, oz + rdz * tNext);
              if (sEnter <= 0.0 || sMid <= 0.0 || sExit <= 0.0) {
                hitIdx = idx;
                if (sEnter > 0.0) {
                  // 5-step bisection along ray to find smooth continuous sdf(x,y,z) = 0 surface for BOTH solid & binder!
                  let ta = tEnter;
                  let tb = sMid <= 0.0 ? tMid : tNext;
                  for (let b = 0; b < 5; b++) {
                    const tm = 0.5 * (ta + tb);
                    const sm = sampleSdfTrilinear(sdf, nx, ny, nz, xy, ox + rdx * tm, oy + rdy * tm, oz + rdz * tm);
                    if (sm <= 0.0) tb = tm; else ta = tm;
                  }
                  tEnter = 0.5 * (ta + tb);
                  hitOnEntry = false;
                }
                const hxHit = ox + rdx * tEnter, hyHit = oy + rdy * tEnter, hzHit = oz + rdz * tEnter;
                if (run.sdfActive) {
                  const sAct = sampleSdfTrilinear(run.sdfActive, nx, ny, nz, xy, hxHit, hyHit, hzHit);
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
        } else if (mode3d === "flux") {
          if (p !== 1 && flux[idx] >= fluxThr) { hitIdx = idx; hitMat = 3; break; }
          if (p === 1 && steps > 0 && (ix === 0 || iy === 0 || iz === 0)) { hitIdx = idx; hitMat = 1; break; }
        } else {
          if (p !== 1) {
            const isConn = connMask[idx] === 1;
            if (!isConn || (steps % 2 === 0)) { hitIdx = idx; hitMat = isConn ? 5 : 4; break; }
          }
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
            const occ = mode3d === "solid" ? (phase[zz * xy + yy * nx + xx] > 0 ? 1 : 0) : (phase[zz * xy + yy * nx + xx] !== 1 ? 1 : 0);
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
      } else if (useSmoothSdf && (hitMat === 1 || hitMat === 2)) {
        // Analytical central-difference gradient of trilinear SDF -> silky smooth cylindrical, spherical & meniscus shading!
        const eps = 0.45;
        nxrm = sampleSdfTrilinear(sdf, nx, ny, nz, xy, hitX + eps, hitY, hitZ) - sampleSdfTrilinear(sdf, nx, ny, nz, xy, hitX - eps, hitY, hitZ);
        nyrm = sampleSdfTrilinear(sdf, nx, ny, nz, xy, hitX, hitY + eps, hitZ) - sampleSdfTrilinear(sdf, nx, ny, nz, xy, hitX, hitY - eps, hitZ);
        nzrm = sampleSdfTrilinear(sdf, nx, ny, nz, xy, hitX, hitY, hitZ + eps) - sampleSdfTrilinear(sdf, nx, ny, nz, xy, hitX, hitY, hitZ - eps);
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
      const shade = (0.30 + 0.70 * ndotl) * ao * zDepth;

      let cr = 195, cg = 206, cb = 220;
      if (hitMat === 1) {
        if (isCutPlane) { cr = 232; cg = 238; cb = 246; } // Bright polished cut cross-section
        else { cr = 186; cg = 198; cb = 214; }
      } else if (hitMat === 2) {
        cr = 56; cg = 189; cb = 248; // Cyan polymer/carbon binder
      } else if (hitMat === 3) {
        const fNorm = Math.min(1.0, flux[hitIdx] / fluxMax);
        [cr, cg, cb] = cmapRGB(fNorm, "magma");
      } else if (hitMat === 4) {
        cr = 239; cg = 68; cb = 68;
      } else if (hitMat === 5) {
        cr = 56; cg = 189; cb = 248;
      }

      out[pOff]     = Math.min(255, Math.round(cr * shade + 255 * spec));
      out[pOff + 1] = Math.min(255, Math.round(cg * shade + 255 * spec));
      out[pOff + 2] = Math.min(255, Math.round(cb * shade + 255 * spec));
      out[pOff + 3] = 255;
    }
  }

  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(off, 0, 0, cssW, cssH);

  // Draw crisp native-DPR wireframe box and corner labels directly on HiDPI canvas (never stretched!)
  const camCss = buildCamera(nx, ny, nz, cssW, cssH, azDeg, elDeg, zoom);
  drawWireframeBox(ctx, nx, bMaxY, nz, camCss, false);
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

function draw3DCornerLabels(ctx, w, h, mode3d = "solid", clipPct = 100) {
  ctx.font = "600 11px IBM Plex Mono, monospace";
  ctx.fillStyle = "#38BDF8";
  ctx.fillText("Z = top (ion inlet · drag to orbit, scroll to zoom)", 14, 21);
  ctx.fillStyle = "#94A3B8";
  const clipTxt = clipPct < 100 ? ` · Y cutaway ${clipPct}%` : "";
  const modeTxt = mode3d === "flux" ? "3D flux bottlenecks |J/J₀|" : (mode3d === "pores" ? "Connected (cyan) vs trapped (red) pores" : "Solid (silver) & binder (cyan)");
  ctx.fillText(`Z = 0 (outlet) · ${modeTxt}${clipTxt}`, 14, h - 12);
}
