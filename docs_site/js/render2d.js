/**
 * Instrument-grade 2D Canvas Renderers (`Explore`, `Compare`, `Cell performance`, `Plan experiments`).
 *
 * Includes:
 * - HiDPI retina scaling (`prepCanvas`),
 * - Sub-pixel bilinear PDE field interpolation inside pores with shaded solid & binder phases,
 * - Calibrated physical `µm` scale bar + quantitative vertical colorbar + bottleneck ROI box,
 * - Material-locked `VRFB` polarization / ASR charts vs `Li-ion` galvanostatic C-rate / overpotential charts,
 * - Matérn-5/2 GP planner with round ticks, `Ω·cm²` units, and observed session runs.
 */

import { fitMatern52GaussianProcess } from "./electrochem.js";

export function cmapRGB(t, name = "magma") {
  const x = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  if (name === "grayscale") {
    const g = Math.round(x * 255);
    return [g, g, g];
  }
  const stops = name === "viridis"
    ? [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]]
    : (name === "inferno"
      ? [[4, 3, 18], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]]
      : [[8, 6, 22], [86, 18, 110], [187, 55, 84], [249, 140, 10], [252, 253, 191]]);
  const pos = x * (stops.length - 1);
  const i0 = Math.min(stops.length - 2, Math.floor(pos));
  const f = pos - i0;
  const a = stops[i0], b = stops[i0 + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f)
  ];
}

export function prepCanvas(canvas, cssHeight = null) {
  const dpr = Math.min(2.5, window.devicePixelRatio || 1);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(220, Math.round(rect.width || canvas.clientWidth || 360));
  const h = Math.max(140, Math.round(cssHeight || rect.height || canvas.clientHeight || 220));
  const pw = Math.round(w * dpr);
  const ph = Math.round(h * dpr);
  if (canvas.width !== pw || canvas.height !== ph) {
    canvas.width = pw;
    canvas.height = ph;
  }
  const c = canvas.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { c, w, h, dpr };
}

function niceScaleBarUm(fovUm) {
  const target = fovUm * 0.22;
  const cands = [2, 5, 10, 20, 25, 50, 100, 200, 250, 500];
  let best = cands[0];
  for (const v of cands) {
    if (Math.abs(v - target) < Math.abs(best - target)) best = v;
  }
  return best;
}

function drawScaleBar(c, box, fovWidthUm) {
  if (!fovWidthUm || fovWidthUm <= 0) return;
  const barUm = niceScaleBarUm(fovWidthUm);
  const barPx = (barUm / fovWidthUm) * box.dw;
  if (barPx < 18 || barPx > box.dw * 0.6) return;
  const x1 = box.dx + box.dw - 10;
  const x0 = x1 - barPx;
  const y = box.dy + box.dh - 11;

  c.fillStyle = "rgba(6, 8, 13, 0.80)";
  c.fillRect(x0 - 6, y - 17, barPx + 12, 22);
  c.strokeStyle = "rgba(226, 232, 240, 0.28)";
  c.lineWidth = 1;
  c.strokeRect(x0 - 6, y - 17, barPx + 12, 22);

  c.strokeStyle = "#F8FAFC";
  c.lineWidth = 2.5;
  c.beginPath();
  c.moveTo(x0, y);
  c.lineTo(x1, y);
  c.stroke();

  c.fillStyle = "#F8FAFC";
  c.font = "600 10px IBM Plex Mono, monospace";
  const label = `${barUm} µm`;
  const tw = c.measureText(label).width;
  c.fillText(label, x0 + (barPx - tw) * 0.5, y - 5);
}

function drawVerticalColorbar(c, x, y, barW, barH, cmapName, vmin, vmax, unitTitle, isPhaseMode = false) {
  if (isPhaseMode) {
    const items = [
      { col: "rgb(14, 18, 28)", lbl: "Pore (0)" },
      { col: "rgb(203, 213, 225)", lbl: "Solid (1)" },
      { col: "rgb(56, 189, 248)", lbl: "Binder (2)" }
    ];
    c.font = "600 10px IBM Plex Mono, monospace";
    items.forEach((it, idx) => {
      const yy = y + 18 + idx * 36;
      c.fillStyle = it.col;
      c.fillRect(x, yy, 14, 14);
      c.strokeStyle = "rgba(226,232,240,0.45)";
      c.strokeRect(x, yy, 14, 14);
      c.fillStyle = "#CBD5E1";
      c.fillText(it.lbl, x, yy + 26);
    });
    return;
  }

  for (let r = 0; r < barH; r++) {
    const t = 1.0 - r / Math.max(1, barH - 1);
    const [cr, cg, cb] = cmapRGB(t, cmapName);
    c.fillStyle = `rgb(${cr},${cg},${cb})`;
    c.fillRect(x, y + r, barW, 1.5);
  }
  c.strokeStyle = "rgba(226, 232, 240, 0.38)";
  c.lineWidth = 1;
  c.strokeRect(x, y, barW, barH);

  c.fillStyle = "#E2E8F0";
  c.font = "600 10px IBM Plex Mono, monospace";
  c.fillText(unitTitle, x - 2, y - 7);
  const fmt = (v) => (vmax >= 20 ? Math.round(v).toString() : v.toFixed(2));
  [0.0, 0.5, 1.0].forEach((frac) => {
    const val = vmin + (1.0 - frac) * (vmax - vmin);
    const py = y + frac * barH;
    c.fillStyle = "#CBD5E1";
    c.fillText(fmt(val), x + barW + 5, py + 3.5);
  });
}

export function renderSimulatedSlice2D(canvas, run, {
  planeMode = "xz",
  sliceIdx = 0,
  layerMode = "flux",
  smoothPores = true,
  showZoomRoi = true
} = {}) {
  const { c, w, h } = prepCanvas(canvas);
  c.fillStyle = "#07090E";
  c.fillRect(0, 0, w, h);

  let pw = run.nx, ph = run.nz, maxIdx = run.ny - 1;
  if (planeMode === "xy") { pw = run.nx; ph = run.ny; maxIdx = run.nz - 1; }
  else if (planeMode === "yz") { pw = run.ny; ph = run.nz; maxIdx = run.nx - 1; }
  const sIdx = Math.max(0, Math.min(maxIdx, sliceIdx | 0));

  const field2d = new Float32Array(ph * pw);
  const phase2d = new Uint8Array(ph * pw);
  const raw2d = run.rawVol ? new Uint8Array(ph * pw) : null;
  const phi2d = new Float32Array(ph * pw);
  const flux2d = new Float32Array(ph * pw);
  const vm2d = run.mechanics?.vmMpa ? new Float32Array(ph * pw) : null;
  const sdf2d = run.sdf ? new Float32Array(ph * pw) : null;
  const sdfAct2d = run.sdfActive ? new Float32Array(ph * pw) : sdf2d;

  const isStressMode = layerMode === "stress" && Boolean(vm2d);
  let vmax = isStressMode ? Math.max(0.5, run.mechanics.peakVonMisesMpa || 1.0) : 1.5;
  const fluxSample = [];

  for (let r = 0; r < ph; r++) {
    for (let col = 0; col < pw; col++) {
      let idx3;
      if (planeMode === "xy") idx3 = sIdx * run.ny * run.nx + r * run.nx + col;
      else if (planeMode === "yz") idx3 = (run.nz - 1 - r) * run.ny * run.nx + col * run.nx + sIdx;
      else idx3 = (run.nz - 1 - r) * run.ny * run.nx + sIdx * run.nx + col;

      const idx2 = r * pw + col;
      const p = run.phase[idx3];
      phase2d[idx2] = p;
      if (raw2d) raw2d[idx2] = run.rawVol[idx3];
      phi2d[idx2] = run.phi[idx3];
      flux2d[idx2] = run.flux[idx3];
      if (vm2d) vm2d[idx2] = run.mechanics.vmMpa[idx3];
      if (sdf2d) sdf2d[idx2] = run.sdf[idx3];
      if (run.sdfActive && sdfAct2d) sdfAct2d[idx2] = run.sdfActive[idx3];
      const fv = isStressMode ? vm2d[idx2] : (layerMode === "flux" ? run.flux[idx3] : run.phi[idx3]);
      field2d[idx2] = fv;
      if (layerMode === "flux" && p !== 1 && fv > 0) fluxSample.push(fv);
    }
  }
  if (layerMode === "flux" && fluxSample.length > 8) {
    fluxSample.sort((a, b) => a - b);
    vmax = Math.max(1.25, fluxSample[Math.min(fluxSample.length - 1, Math.floor(fluxSample.length * 0.992))]);
  }

  // Extrapolate scalar field 2 cells across phase boundary so bilinear sampling at sdf = 0 has zero artificial 0-halo
  const extrapField = new Float32Array(field2d);
  const validMask = new Uint8Array(ph * pw);
  for (let i = 0; i < ph * pw; i++) {
    validMask[i] = isStressMode
      ? (phase2d[i] > 0 ? 1 : 0)
      : ((phase2d[i] === 0 || (phase2d[i] === 2 && run.cbdDiffusivity > 0.01)) ? 1 : 0);
  }
  for (let ring = 0; ring < 2; ring++) {
    const nextField = new Float32Array(extrapField);
    const nextMask = new Uint8Array(validMask);
    for (let r = 0; r < ph; r++) {
      for (let col = 0; col < pw; col++) {
        const idx = r * pw + col;
        if (validMask[idx]) continue;
        let s = 0.0, cnt = 0;
        for (let dr = -1; dr <= 1; dr++) {
          const rr = r + dr; if (rr < 0 || rr >= ph) continue;
          for (let dc = -1; dc <= 1; dc++) {
            const cc = col + dc; if (cc < 0 || cc >= pw) continue;
            const nb = rr * pw + cc;
            if (validMask[nb]) { s += extrapField[nb]; cnt++; }
          }
        }
        if (cnt > 0) {
          nextField[idx] = s / cnt;
          nextMask[idx] = 1;
        }
      }
    }
    extrapField.set(nextField);
    validMask.set(nextMask);
  }

  const cbarReserve = 70;
  const availW = Math.max(120, w - cbarReserve - 16);
  const availH = Math.max(120, h - 16);
  const scale = Math.min(availW / pw, availH / ph);
  const dw = Math.max(64, Math.round(pw * scale));
  const dh = Math.max(64, Math.round(ph * scale));
  const dx = Math.floor((availW - dw) * 0.5) + 8;
  const dy = Math.floor((h - dh) * 0.5);

  const off = document.createElement("canvas");
  off.width = dw;
  off.height = dh;
  const oc = off.getContext("2d");
  const img = oc.createImageData(dw, dh);
  const data = img.data;

  const cmapName = isStressMode ? "inferno" : (layerMode === "flux" ? "magma" : "viridis");
  const aaWidth = Math.max(0.13, (pw / Math.max(1, dw)) * 1.20);
  const useSubvoxelSdf = Boolean(smoothPores && sdf2d);

  for (let py = 0; py < dh; py++) {
    const gy = ((py + 0.5) / dh) * ph - 0.5;
    const r0 = Math.max(0, Math.min(ph - 1, Math.floor(gy)));
    const r1 = Math.max(0, Math.min(ph - 1, r0 + 1));
    const fy = Math.max(0, Math.min(1, gy - r0));
    const rNear = Math.max(0, Math.min(ph - 1, Math.round(gy)));

    for (let px = 0; px < dw; px++) {
      const gx = ((px + 0.5) / dw) * pw - 0.5;
      const c0 = Math.max(0, Math.min(pw - 1, Math.floor(gx)));
      const c1 = Math.max(0, Math.min(pw - 1, c0 + 1));
      const fx = Math.max(0, Math.min(1, gx - c0));
      const cNear = Math.max(0, Math.min(pw - 1, Math.round(gx)));

      const iNear = rNear * pw + cNear;
      const pNear = phase2d[iNear];
      const outOff = (py * dw + px) * 4;

      const i00 = r0 * pw + c0, i01 = r0 * pw + c1, i10 = r1 * pw + c0, i11 = r1 * pw + c1;
      const w00 = (1 - fy) * (1 - fx), w01 = (1 - fy) * fx, w10 = fy * (1 - fx), w11 = fy * fx;

      const interpScalar = smoothPores
        ? (extrapField[i00] * w00 + extrapField[i01] * w01 + extrapField[i10] * w10 + extrapField[i11] * w11)
        : field2d[iNear];

      // 1. Open electrolyte pore base layer
      let cr = 11, cg = 15, cb = 24;
      if (layerMode !== "phase" && !isStressMode) {
        const norm = layerMode === "flux" ? interpScalar / vmax : interpScalar;
        [cr, cg, cb] = cmapRGB(norm, cmapName);
      }

      const hBits = Math.imul(px ^ Math.imul(py, 374761393), 668265263) >>> 0;
      const detNoise = (((hBits ^ (hBits >>> 13)) & 255) / 255.0 - 0.5) * 7.0;

      if (useSubvoxelSdf) {
        const sTot = sdf2d[i00] * w00 + sdf2d[i01] * w01 + sdf2d[i10] * w10 + sdf2d[i11] * w11;
        const sAct = sdfAct2d[i00] * w00 + sdfAct2d[i01] * w01 + sdfAct2d[i10] * w10 + sdfAct2d[i11] * w11;

        if (isStressMode) {
          // Map 3D SMS von Mises stress onto smooth SDF solid & binder geometry!
          const totAlpha = Math.max(0.0, Math.min(1.0, 0.5 - sTot / aaWidth));
          if (totAlpha > 0.004) {
            const sNorm = Math.min(1.0, Math.max(0.08, Math.pow(interpScalar / vmax, 0.85)));
            const [mr, mg, mb] = cmapRGB(sNorm, "inferno");
            const rim = Math.exp(-Math.pow((sAct + 0.14) / 0.24, 2)) * 22.0;
            const sr = Math.min(255, Math.round(mr + rim));
            const sg = Math.min(255, Math.round(mg + rim));
            const sb = Math.min(255, Math.round(mb + rim));
            cr = Math.round(cr * (1 - totAlpha) + sr * totAlpha);
            cg = Math.round(cg * (1 - totAlpha) + sg * totAlpha);
            cb = Math.round(cb * (1 - totAlpha) + sb * totAlpha);
          }
        } else {
          // 2. Smooth concave binder bridge (where sTot <= 0 before sAct <= 0)
          if (run.sdfActive) {
            const totAlpha = Math.max(0.0, Math.min(1.0, 0.5 - sTot / aaWidth));
            if (totAlpha > 0.004) {
              const br = Math.max(24, Math.min(82, Math.round(44 + detNoise * 1.1)));
              const bg = Math.max(125, Math.min(205, Math.round(168 + detNoise * 1.2)));
              const bb = Math.max(175, Math.min(248, Math.round(224 + detNoise * 1.2)));
              const blendBnd = (layerMode !== "phase" && run.cbdDiffusivity > 0.01) ? 0.45 * totAlpha : totAlpha;
              cr = Math.round(cr * (1 - blendBnd) + br * blendBnd);
              cg = Math.round(cg * (1 - blendBnd) + bg * blendBnd);
              cb = Math.round(cb * (1 - blendBnd) + bb * blendBnd);
            }
          } else if (!run.sdfActive && pNear === 2) {
            cr = 48; cg = 172; cb = 228;
          }

          // 3. Smooth primary active particle / carbon fibre (sAct <= 0)
          const actAlpha = Math.max(0.0, Math.min(1.0, 0.5 - sAct / aaWidth));
          if (actAlpha > 0.004) {
            const depth = Math.min(1.0, Math.max(0.0, -sAct / 1.50));
            const fresnelRim = Math.exp(-Math.pow((sAct + 0.16) / 0.24, 2)) * 19.0;
            const isContactSeam = (sTot < -0.55 && sAct > -0.26) ? -28.0 * Math.max(0.0, 1.0 - Math.abs(sAct + 0.14) / 0.14) : 0.0;
            const baseLum = 174.0 + 22.0 * depth + fresnelRim + isContactSeam + detNoise;
            const sr = Math.max(118, Math.min(244, Math.round(baseLum)));
            const sg = Math.max(124, Math.min(248, Math.round(baseLum + 5)));
            const sb = Math.max(132, Math.min(253, Math.round(baseLum + 11)));
            cr = Math.round(cr * (1 - actAlpha) + sr * actAlpha);
            cg = Math.round(cg * (1 - actAlpha) + sg * actAlpha);
            cb = Math.round(cb * (1 - actAlpha) + sb * actAlpha);
          }
        }
      } else {
        if (isStressMode && pNear > 0) {
          [cr, cg, cb] = cmapRGB(Math.pow(field2d[iNear] / vmax, 0.85), "inferno");
        } else if (raw2d && pNear > 0 && layerMode !== "phase") {
          const rawVal = raw2d[i00] * w00 + raw2d[i01] * w01 + raw2d[i10] * w10 + raw2d[i11] * w11;
          const lum = Math.max(48, Math.min(246, Math.round(52 + 0.78 * rawVal)));
          if (pNear === 1) {
            cr = lum; cg = Math.min(252, lum + 3); cb = Math.min(255, lum + 7);
          } else {
            cr = Math.round(0.55 * lum + 24);
            cg = Math.round(0.55 * lum + 95);
            cb = Math.round(0.55 * lum + 128);
          }
          // Crisp 1-px screen-space phase contour matching Raw X-ray scan live contour!
          const gxL = Math.max(0, Math.min(pw - 1, Math.round(((px - 0.5) / dw) * pw - 0.5)));
          const gxR = Math.max(0, Math.min(pw - 1, Math.round(((px + 1.5) / dw) * pw - 0.5)));
          const gyU = Math.max(0, Math.min(ph - 1, Math.round(((py - 0.5) / dh) * ph - 0.5)));
          const gyD = Math.max(0, Math.min(ph - 1, Math.round(((py + 1.5) / dh) * ph - 0.5)));
          const pL = phase2d[rNear * pw + gxL], pR = phase2d[rNear * pw + gxR];
          const pU = phase2d[gyU * pw + cNear], pD = phase2d[gyD * pw + cNear];
          if (pL === 0 || pR === 0 || pU === 0 || pD === 0) {
            cr = 34; cg = 211; cb = 238;
          } else if (pNear === 1 && (pL === 2 || pR === 2 || pU === 2 || pD === 2)) {
            cr = 251; cg = 191; cb = 36;
          }
        } else if (pNear === 1) {
          cr = 192; cg = 200; cb = 212;
        } else if (pNear === 2) {
          cr = 52; cg = 176; cb = 232;
        }
      }

      data[outOff] = cr;
      data[outOff + 1] = cg;
      data[outOff + 2] = cb;
      data[outOff + 3] = 255;
    }
  }
  oc.putImageData(img, 0, 0);
  c.drawImage(off, dx, dy);

  c.strokeStyle = "rgba(148, 163, 184, 0.32)";
  c.lineWidth = 1;
  c.strokeRect(dx, dy, dw, dh);

  const roi = run.zoomRoi;
  if (!isStressMode && showZoomRoi && roi && run.porosity < 0.98 && run.tau < 50 && run.genKind !== "parallel_channels") {
    let hit = false, rx0 = 0, ry0 = 0, rw = 0, rh = 0;
    if (planeMode === "xy" && sIdx >= roi.z0 && sIdx < roi.z1) {
      hit = true;
      rx0 = dx + (roi.x0 / pw) * dw; ry0 = dy + (roi.y0 / ph) * dh;
      rw = ((roi.x1 - roi.x0) / pw) * dw; rh = ((roi.y1 - roi.y0) / ph) * dh;
    } else if (planeMode === "xz" && sIdx >= roi.y0 && sIdx < roi.y1) {
      hit = true;
      rx0 = dx + (roi.x0 / pw) * dw; ry0 = dy + ((run.nz - roi.z1) / ph) * dh;
      rw = ((roi.x1 - roi.x0) / pw) * dw; rh = ((roi.z1 - roi.z0) / ph) * dh;
    } else if (planeMode === "yz" && sIdx >= roi.x0 && sIdx < roi.x1) {
      hit = true;
      rx0 = dx + (roi.y0 / pw) * dw; ry0 = dy + ((run.nz - roi.z1) / ph) * dh;
      rw = ((roi.y1 - roi.y0) / pw) * dw; rh = ((roi.z1 - roi.z0) / ph) * dh;
    }
    if (hit) {
      c.save();
      c.strokeStyle = "#38BDF8";
      c.lineWidth = 2;
      c.setLineDash([5, 4]);
      c.strokeRect(rx0, ry0, rw, rh);
      c.setLineDash([]);
      const tag = `Bottleneck (${roi.peakFlux.toFixed(1)}×)`;
      c.font = "600 10px IBM Plex Mono, monospace";
      const tw = c.measureText(tag).width + 10;
      const ty = Math.max(dy + 4, ry0 - 19);
      const tx = Math.min(dx + dw - tw - 4, Math.max(dx + 4, rx0));
      c.fillStyle = "rgba(8, 15, 28, 0.86)";
      c.fillRect(tx, ty, tw, 16);
      c.fillStyle = "#38BDF8";
      c.fillText(tag, tx + 5, ty + 11.5);
      c.restore();
    }
  }

  if (planeMode !== "xy") {
    const compact = dw < 290;
    c.font = compact ? "600 9.5px IBM Plex Mono, monospace" : "600 10px IBM Plex Mono, monospace";
    const inTxt = isStressMode
      ? (compact ? "↓ Z load" : "↓ Z compression platen")
      : (compact ? "↓ Inlet (φ = 1)" : "↓ Inlet (Z = top, φ = 1)");
    const outTxt = isStressMode
      ? (compact ? "↑ Roller Z=0" : "↑ Roller base (Z = 0)")
      : (compact ? "↓ Outlet (φ = 0)" : "↓ Outlet (Z = 0, φ = 0)");
    const drawPill = (txt, py, maxWidthPx) => {
      const tw = Math.min(maxWidthPx, c.measureText(txt).width + 10);
      c.fillStyle = "rgba(5, 8, 14, 0.82)";
      c.fillRect(dx + 6, py, tw, 17);
      c.strokeStyle = "rgba(56, 189, 248, 0.58)";
      c.lineWidth = 1;
      c.strokeRect(dx + 6, py, tw, 17);
      c.fillStyle = "#E2E8F0";
      c.fillText(txt, dx + 11, py + 12);
    };
    drawPill(inTxt, dy + 6, dw - 12);
    drawPill(outTxt, dy + dh - 23, Math.max(96, dw - 96));
  }

  drawScaleBar(c, { dx, dy, dw, dh }, pw * run.voxUm);

  const cbarX = dx + dw + 12;
  const cbarY = dy + 18;
  const cbarH = Math.max(90, dh - 32);
  const cbarMax = (layerMode === "flux" || isStressMode) ? vmax : 1.0;
  const cbarTitle = isStressMode
    ? "σ_vM [MPa]"
    : (layerMode === "flux" ? "|J/J₀|" : (layerMode === "phi" ? "φ [-]" : "Phase"));
  drawVerticalColorbar(
    c, cbarX, cbarY, 12, cbarH,
    cmapName,
    0.0,
    cbarMax,
    cbarTitle,
    layerMode === "phase"
  );

  return {
    dx, dy, dw, dh, pw, ph, sIdx, planeMode, voxUm: run.voxUm,
    phase2d, phi2d, flux2d, vm2d
  };
}

export function renderRawXctSlice2D(canvas, sliceU8, nx, ny, voxUm, {
  cmap = "grayscale",
  roiCx = null,
  roiCy = null,
  roiSide = 64,
  roiWin = null,
  segPreview = null,
  showSegOverlay = false
} = {}) {
  const { c, w, h } = prepCanvas(canvas);
  c.fillStyle = "#07090E";
  c.fillRect(0, 0, w, h);

  const cbarReserve = 70;
  const availW = Math.max(120, w - cbarReserve - 16);
  const availH = Math.max(120, h - 16);
  const scale = Math.min(availW / nx, availH / ny);
  const dw = Math.max(64, Math.round(nx * scale));
  const dh = Math.max(64, Math.round(ny * scale));
  const dx = Math.floor((availW - dw) * 0.5) + 8;
  const dy = Math.floor((h - dh) * 0.5);

  const off = document.createElement("canvas");
  off.width = nx;
  off.height = ny;
  const oc = off.getContext("2d");
  const img = oc.createImageData(nx, ny);
  const p2d = (showSegOverlay && segPreview?.phase2d?.length === sliceU8.length) ? segPreview.phase2d : null;

  for (let y = 0; y < ny; y++) {
    const row = y * nx;
    for (let x = 0; x < nx; x++) {
      const i = row + x;
      let [r, g, b] = cmapRGB(sliceU8[i] / 255, cmap);
      if (p2d) {
        const ph = p2d[i];
        if (ph > 0) {
          const edgePore = (
            (x > 0 && p2d[i - 1] === 0) ||
            (x + 1 < nx && p2d[i + 1] === 0) ||
            (y > 0 && p2d[i - nx] === 0) ||
            (y + 1 < ny && p2d[i + nx] === 0)
          );
          const edgeAct = ph === 1 && (
            (x > 0 && p2d[i - 1] === 2) ||
            (x + 1 < nx && p2d[i + 1] === 2) ||
            (y > 0 && p2d[i - nx] === 2) ||
            (y + 1 < ny && p2d[i + nx] === 2)
          );
          if (edgePore) {
            r = 34; g = 211; b = 238;   // crisp cyan solid/binder-to-pore contour
          } else if (edgeAct) {
            r = 251; g = 191; b = 36;   // crisp amber active-to-binder contour
          } else if (ph === 2) {
            r = Math.round(r * 0.80 + 56 * 0.20);
            g = Math.round(g * 0.80 + 189 * 0.20);
            b = Math.round(b * 0.80 + 248 * 0.20);
          } else {
            r = Math.round(r * 0.84 + 34 * 0.16);
            g = Math.round(g * 0.84 + 211 * 0.16);
            b = Math.round(b * 0.84 + 238 * 0.16);
          }
        }
      }
      const o = i * 4;
      img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = 255;
    }
  }
  oc.putImageData(img, 0, 0);
  c.imageSmoothingEnabled = true;
  c.drawImage(off, dx, dy, dw, dh);

  const sx = dw / nx, sy = dh / ny;
  if (roiWin) {
    const { x0, y0, wx, wy, wz, poolStride } = roiWin;
    c.strokeStyle = "#38BDF8";
    c.lineWidth = 2.0;
    c.setLineDash(poolStride > 1 ? [6, 4] : []);
    c.strokeRect(dx + x0 * sx, dy + y0 * sy, wx * sx, wy * sy);
    c.setLineDash([]);
    const boxUmX = Math.round(wx * voxUm);
    const lbl = poolStride > 1
      ? `Solve region ${wx}×${wy}×${wz} (${poolStride}× -> ${Math.floor(wx / poolStride)}×${Math.floor(wy / poolStride)}×${Math.floor(wz / poolStride)}, ${boxUmX} µm)`
      : `ROI ${wx}×${wy}×${wz} px (${boxUmX} µm)`;
    c.font = "600 10px IBM Plex Mono, monospace";
    const lw = Math.min(dw - 8, c.measureText(lbl).width + 10);
    const pillY = y0 * sy > 22 ? (dy + y0 * sy - 18) : (dy + y0 * sy + 4);
    const pillX = Math.min(dx + dw - lw - 4, Math.max(dx + 4, dx + x0 * sx));
    c.fillStyle = "rgba(8, 15, 28, 0.86)";
    c.fillRect(pillX, pillY, lw, 16);
    c.fillStyle = "#38BDF8";
    c.fillText(lbl, pillX + 5, pillY + 11.5);
  } else if (roiCx !== null && roiCy !== null) {
    const bw = Math.min(nx, roiSide), bh = Math.min(ny, roiSide);
    const x0 = Math.max(0, Math.min(nx - bw, roiCx - bw * 0.5));
    const y0 = Math.max(0, Math.min(ny - bh, roiCy - bh * 0.5));
    c.strokeStyle = "#38BDF8";
    c.lineWidth = 2.2;
    c.strokeRect(dx + x0 * sx, dy + y0 * sy, bw * sx, bh * sy);
  }

  if (p2d && segPreview) {
    const bndBit = segPreview.binderFrac > 0.005 ? ` · binder ${(segPreview.binderFrac * 100).toFixed(1)}%` : "";
    const ovTxt = `${segPreview.segLabel} · pore ε = ${(segPreview.poreFrac * 100).toFixed(1)}%${bndBit}`;
    c.font = "600 10px IBM Plex Mono, monospace";
    const tw = Math.min(dw - 12, c.measureText(ovTxt).width + 12);
    const py = dy + dh - 44;
    c.fillStyle = "rgba(6, 10, 18, 0.86)";
    c.fillRect(dx + 6, py, tw, 17);
    c.strokeStyle = "rgba(34, 211, 238, 0.65)";
    c.lineWidth = 1;
    c.strokeRect(dx + 6, py, tw, 17);
    c.fillStyle = "#E2E8F0";
    c.fillText(ovTxt, dx + 11, py + 12);
  }

  drawScaleBar(c, { dx, dy, dw, dh }, nx * voxUm);
  drawVerticalColorbar(c, dx + dw + 12, dy + 18, 12, Math.max(90, dh - 32), cmap, 0, 255, "I [u8]", false);

  return { dx, dy, dw, dh, pw: nx, ph: ny, voxUm, sliceU8, segPhase2d: p2d };
}

export function drawDischargeCanvas(canvas, run, theme = "light") {
  const cssH = canvas.id === "pores-discharge-canvas" ? 290 : 196;
  const { c, w, h } = prepCanvas(canvas, cssH);
  const fg = theme === "dark" ? "#E5DADA" : "#2F3E46";
  const muted = theme === "dark" ? "rgba(229,218,218,0.72)" : "rgba(47,62,70,0.74)";
  const grid = theme === "dark" ? "rgba(229,218,218,0.14)" : "rgba(47,62,70,0.14)";
  const acc = theme === "dark" ? "#6EA8FE" : "#0035F5";
  c.clearRect(0, 0, w, h);
  const padL = 54, padR = 14, padT = 26, padB = 32;
  const pw = w - padL - padR, ph = h - padT - padB;

  // Mode A: Carbon felt VRFB polarization curve (Cell voltage V vs Current density mA/cm²)
  if (run.materialClass === "felt" && run.vrfb) {
    const vTop = 1.90, vBot = 0.80;
    c.font = "10px IBM Plex Mono, monospace";
    [1.8, 1.6, 1.4, 1.2, 1.0, 0.8].forEach((vt) => {
      const py = padT + ((vTop - vt) / (vTop - vBot)) * ph;
      c.strokeStyle = vt === 1.4 ? "rgba(148,163,184,0.42)" : grid;
      c.lineWidth = 1;
      c.beginPath(); c.moveTo(padL, py); c.lineTo(w - padR, py); c.stroke();
      c.fillStyle = muted;
      c.fillText(`${vt.toFixed(1)} V`, 14, py + 3.5);
    });
    [0, 100, 200, 300].forEach((jt) => {
      const px = padL + (jt / 300) * pw;
      c.strokeStyle = grid; c.beginPath(); c.moveTo(px, padT); c.lineTo(px, h - padB); c.stroke();
      c.fillStyle = muted;
      c.fillText(`${jt}`, px - (jt === 300 ? 20 : (jt === 0 ? 3 : 10)), h - padB + 13);
    });
    c.strokeStyle = "rgba(128,128,128,0.34)";
    c.strokeRect(padL, padT, pw, ph);

    // Charge curve
    c.beginPath(); c.strokeStyle = "#0EA5E9"; c.lineWidth = 2.1;
    run.vrfb.polPts.forEach((pt, idx) => {
      const px = padL + (pt.jMaCm2 / 300) * pw;
      const py = padT + ((vTop - Math.min(vTop, pt.vChg)) / (vTop - vBot)) * ph;
      if (idx === 0) c.moveTo(px, py); else c.lineTo(px, py);
    });
    c.stroke();

    // Discharge curve
    c.beginPath(); c.strokeStyle = acc; c.lineWidth = 2.3;
    run.vrfb.polPts.forEach((pt, idx) => {
      const px = padL + (pt.jMaCm2 / 300) * pw;
      const py = padT + ((vTop - Math.max(vBot, pt.vDis)) / (vTop - vBot)) * ph;
      if (idx === 0) c.moveTo(px, py); else c.lineTo(px, py);
    });
    c.stroke();

    c.font = "600 10px Montserrat, sans-serif";
    c.fillStyle = acc; c.fillText("— Discharge V(J)", padL + 2, 15);
    c.fillStyle = "#0EA5E9"; c.fillText("— Charge V(J)", padL + 114, 15);

    c.save();
    c.translate(11, padT + ph / 2 + 26);
    c.rotate(-Math.PI / 2);
    c.fillStyle = fg; c.font = "10.5px Montserrat, sans-serif";
    c.fillText("Voltage [V]", 0, 0);
    c.restore();

    c.fillStyle = fg; c.font = "10.5px Montserrat, sans-serif";
    c.fillText("Current density [mA/cm²]", padL + Math.max(0, pw / 2 - 66), h - 4);
    return;
  }

  // Mode B: Li-ion cathode galvanostatic discharge (0.5C, 1C, 2C, 4C)
  if (run.materialClass === "cathode" && run.echem) {
    const ec = run.echem;
    const vTop = ec.vPlotTop, vBot = ec.vPlotBot;
    c.font = "10px IBM Plex Mono, monospace";
    ec.yTicks.forEach((vt) => {
      const py = padT + ((vTop - vt) / (vTop - vBot)) * ph;
      c.strokeStyle = grid; c.lineWidth = 1;
      c.beginPath(); c.moveTo(padL, py); c.lineTo(w - padR, py); c.stroke();
      c.fillStyle = muted;
      c.fillText(`${vt.toFixed(1)} V`, 14, py + 3.5);
    });
    [0, 50, 100].forEach((xt) => {
      const px = padL + (xt / 100) * pw;
      c.strokeStyle = grid; c.beginPath(); c.moveTo(px, padT); c.lineTo(px, h - padB); c.stroke();
      c.fillStyle = muted; c.fillText(`${xt}%`, px - (xt === 100 ? 22 : (xt === 50 ? 10 : 4)), h - padB + 13);
    });
    c.strokeStyle = "rgba(128,128,128,0.34)";
    c.strokeRect(padL, padT, pw, ph);

    c.save();
    c.translate(11, padT + ph / 2 + 28);
    c.rotate(-Math.PI / 2);
    c.fillStyle = fg; c.font = "10.5px Montserrat, sans-serif";
    c.fillText("Voltage [V]", 0, 0);
    c.restore();

    const cols = [fg, acc, "#0EA5E9", "#D90429"];
    ec.curves.forEach((cv, idx) => {
      c.beginPath(); c.strokeStyle = cols[idx % cols.length]; c.lineWidth = 2.2;
      for (let i = 0; i < cv.capPts.length; i++) {
        const px = padL + (cv.capPts[i] / 100) * pw;
        const py = padT + ((vTop - Math.max(vBot, Math.min(vTop, cv.voltPts[i]))) / (vTop - vBot)) * ph;
        if (i === 0) c.moveTo(px, py); else c.lineTo(px, py);
      }
      c.stroke();
      c.fillStyle = cols[idx % cols.length]; c.font = "600 10px Montserrat, sans-serif";
      c.fillText(`${cv.cRate}C`, padL + 4 + idx * 46, 15);
    });
    c.fillStyle = fg; c.font = "10.5px Montserrat, sans-serif";
    c.fillText("Delivered capacity (%)", padL + Math.max(0, pw / 2 - 58), h - 4);
    return;
  }

  // Mode C: Non-electrode porous medium Z slice porosity & flux profile
  const zLen = run.zPorosity?.length || 2;
  c.font = "10px IBM Plex Mono, monospace";
  [0, 50, 100].forEach((yv) => {
    const py = padT + ((100 - yv) / 100) * ph;
    c.strokeStyle = grid; c.lineWidth = 1;
    c.beginPath(); c.moveTo(padL, py); c.lineTo(w - padR, py); c.stroke();
    c.fillStyle = muted; c.fillText(`${yv}%`, 16, py + 3.5);
  });
  [0, Math.floor((zLen - 1) / 2), zLen - 1].forEach((zv, idx) => {
    const px = padL + (zv / Math.max(1, zLen - 1)) * pw;
    c.strokeStyle = grid; c.beginPath(); c.moveTo(px, padT); c.lineTo(px, h - padB); c.stroke();
    c.fillStyle = muted; c.fillText(`z=${zv}`, px - (idx === 2 ? 28 : (idx === 1 ? 14 : 2)), h - padB + 13);
  });
  c.strokeStyle = "rgba(128,128,128,0.34)";
  c.strokeRect(padL, padT, pw, ph);

  if (run.zPorosity) {
    c.beginPath(); c.strokeStyle = acc; c.lineWidth = 2.2;
    for (let z = 0; z < zLen; z++) {
      const px = padL + (z / Math.max(1, zLen - 1)) * pw;
      const py = padT + (1 - Math.max(0, Math.min(1, run.zPorosity[z]))) * ph;
      if (z === 0) c.moveTo(px, py); else c.lineTo(px, py);
    }
    c.stroke();

    c.beginPath(); c.strokeStyle = "#D90429"; c.lineWidth = 2.0;
    for (let z = 0; z < zLen; z++) {
      const px = padL + (z / Math.max(1, zLen - 1)) * pw;
      const py = padT + (1 - Math.max(0, Math.min(1, run.zFlux[z]))) * ph;
      if (z === 0) c.moveTo(px, py); else c.lineTo(px, py);
    }
    c.stroke();
  }

  c.font = "600 10px Montserrat, sans-serif";
  c.fillStyle = acc; c.fillText("— Porosity ε(z)", padL + 2, 15);
  c.fillStyle = "#D90429"; c.fillText("— Flux J_z / J_0", padL + 118, 15);
  c.fillStyle = fg; c.font = "10.5px Montserrat, sans-serif";
  c.fillText("Axial Z slice (outlet → inlet)", padL + Math.max(0, pw / 2 - 78), h - 4);
}

function drawTopLegendRow(c, parts, padL, availW, fg) {
  // Dedicated non-overlapping 2x2 or 1x4 legend above plot frame so labels never truncate or collide
  c.font = "600 10px Montserrat, sans-serif";
  const twoRows = availW < 390;
  parts.forEach((pt, idx) => {
    const col = twoRows ? (idx % 2) : idx;
    const row = twoRows ? Math.floor(idx / 2) : 0;
    const slotW = twoRows ? (availW / 2) : (availW / parts.length);
    const lx = padL + col * slotW;
    const ly = 5 + row * 14;
    c.fillStyle = pt.col;
    c.fillRect(lx, ly, 9, 9);
    c.fillStyle = fg;
    c.fillText(pt.label, lx + 13, ly + 8.5);
  });
  return twoRows ? 36 : 24;
}

export function drawOverpotentialAndConnectivityCanvas(canvas, run, theme = "light") {
  const { c, w, h } = prepCanvas(canvas, 290);
  const fg = theme === "dark" ? "#E5DADA" : "#2F3E46";
  const muted = theme === "dark" ? "rgba(229,218,218,0.72)" : "rgba(47,62,70,0.72)";
  const grid = theme === "dark" ? "rgba(229,218,218,0.14)" : "rgba(47,62,70,0.14)";
  c.clearRect(0, 0, w, h);

  const padL = 54, padR = 16, padB = 34;
  const pw = w - padL - padR;

  // Mode A: VRFB voltage loss / ASR breakdown across 50, 100, 150, 250 mA/cm²
  if (run.materialClass === "felt" && run.vrfb) {
    const parts = [
      { key: "etaIonicMv", label: "Ionic", col: theme === "dark" ? "#6EA8FE" : "#0035F5" },
      { key: "etaMassTransMv", label: "Mass trans.", col: "#0EA5E9" },
      { key: "etaKineticMv", label: "Kinetic", col: "#F59E0B" },
      { key: "etaElectronicMv", label: "Electronic + contact", col: "#D90429" }
    ];
    const padT = drawTopLegendRow(c, parts, padL, pw, fg);
    const ph = h - padT - padB;

    const bars = run.vrfb.bars;
    const totals = bars.map((b) => b.etaIonicMv + b.etaElectronicMv + b.etaKineticMv + b.etaMassTransMv);
    const yMax = Math.max(100, Math.ceil((Math.max(...totals) * 1.15) / 50) * 50);

    c.font = "10px IBM Plex Mono, monospace";
    [0, 0.5, 1.0].forEach((f) => {
      const v = Math.round(f * yMax);
      const py = padT + (1 - f) * ph;
      c.strokeStyle = grid; c.beginPath(); c.moveTo(padL, py); c.lineTo(w - padR, py); c.stroke();
      c.fillStyle = muted; c.fillText(`${v}`, 14, py + 3.5);
    });
    c.strokeStyle = "rgba(128,128,128,0.34)";
    c.strokeRect(padL, padT, pw, ph);

    const slotW = pw / bars.length;
    const barW = Math.min(44, slotW * 0.52);
    bars.forEach((b, i) => {
      const bx = padL + i * slotW + (slotW - barW) * 0.5;
      let accMv = 0;
      parts.forEach((pt) => {
        const mv = b[pt.key];
        const bh = (mv / yMax) * ph;
        const by = padT + ph - ((accMv + mv) / yMax) * ph;
        c.fillStyle = pt.col;
        c.fillRect(bx, by, barW, Math.max(1, bh));
        accMv += mv;
      });
      c.fillStyle = fg; c.font = "600 10px IBM Plex Mono, monospace";
      c.fillText(`${b.jMaCm2}`, bx + barW * 0.5 - 10, h - padB + 14);
    });

    c.save();
    c.translate(11, padT + ph / 2 + 38);
    c.rotate(-Math.PI / 2);
    c.fillStyle = fg; c.font = "10.5px Montserrat, sans-serif";
    c.fillText("Voltage loss [mV]", 0, 0);
    c.restore();
    c.fillStyle = fg; c.font = "10.5px Montserrat, sans-serif";
    c.fillText("Current density [mA/cm²]", padL + Math.max(0, pw / 2 - 66), h - 4);
    return;
  }

  // Mode B: Li-ion cathode mid-SOC overpotential waterfall across 0.5C, 1C, 2C, 4C
  if (run.materialClass === "cathode" && run.echem?.curves?.length) {
    const parts = [
      { key: "etaIonicMv", label: "Ionic (τ_Z)", col: theme === "dark" ? "#6EA8FE" : "#0035F5" },
      { key: "etaConcentrationMv", label: "Salt depletion", col: "#0EA5E9" },
      { key: "etaKineticMv", label: "Kinetic", col: "#F59E0B" },
      { key: "etaElectronicMv", label: "Electronic", col: "#D90429" }
    ];
    const padT = drawTopLegendRow(c, parts, padL, pw, fg);
    const ph = h - padT - padB;

    const curves = run.echem.curves;
    const totals = curves.map((cv) => cv.etaIonicMv + cv.etaElectronicMv + cv.etaKineticMv + cv.etaConcentrationMv);
    const yMax = Math.max(60, Math.ceil((Math.max(...totals) * 1.15) / 50) * 50);

    c.font = "10px IBM Plex Mono, monospace";
    [0, 0.5, 1.0].forEach((f) => {
      const v = Math.round(f * yMax);
      const py = padT + (1 - f) * ph;
      c.strokeStyle = grid; c.beginPath(); c.moveTo(padL, py); c.lineTo(w - padR, py); c.stroke();
      c.fillStyle = muted; c.fillText(`${v}`, 14, py + 3.5);
    });
    c.strokeStyle = "rgba(128,128,128,0.34)";
    c.strokeRect(padL, padT, pw, ph);

    const slotW = pw / curves.length;
    const barW = Math.min(44, slotW * 0.52);
    curves.forEach((cv, i) => {
      const bx = padL + i * slotW + (slotW - barW) * 0.5;
      let accMv = 0;
      parts.forEach((pt) => {
        const mv = cv[pt.key];
        const bh = (mv / yMax) * ph;
        const by = padT + ph - ((accMv + mv) / yMax) * ph;
        c.fillStyle = pt.col;
        c.fillRect(bx, by, barW, Math.max(1, bh));
        accMv += mv;
      });
      c.fillStyle = fg; c.font = "600 10px IBM Plex Mono, monospace";
      c.fillText(`${cv.cRate}C`, bx + barW * 0.5 - 10, h - padB + 14);
    });

    c.save();
    c.translate(11, padT + ph / 2 + 42);
    c.rotate(-Math.PI / 2);
    c.fillStyle = fg; c.font = "10.5px Montserrat, sans-serif";
    c.fillText("Overpotential [mV]", 0, 0);
    c.restore();
    c.fillStyle = fg; c.font = "10.5px Montserrat, sans-serif";
    c.fillText("Discharge C-rate (95 µm electrode)", padL + Math.max(0, pw / 2 - 90), h - 4);
    return;
  }

  // Mode C: Non-electrode 3-axis diffusivity & pore connectivity bars
  const padT = 22;
  const ph = h - padT - padB;
  const items = [
    { lbl: "Connected", pct: run.openFrac * 100, col: theme === "dark" ? "#6EA8FE" : "#0035F5" },
    { lbl: "Trapped", pct: run.trappedFrac * 100, col: "#D90429" },
    { lbl: "Solid", pct: (1 - run.porosity) * 100, col: "#64748B" },
    { lbl: "D_eff,Z", pct: run.dEff * 100, col: "#0EA5E9" },
    { lbl: "D_eff,XY", pct: 0.5 * (run.dEffX + run.dEffY) * 100, col: "#10B981" }
  ];
  c.strokeStyle = grid; c.strokeRect(padL, padT, pw, ph);
  const slot = pw / items.length;
  items.forEach((it, idx) => {
    const bw = Math.min(44, slot * 0.55);
    const bx = padL + idx * slot + (slot - bw) * 0.5;
    const bh = (Math.min(100, it.pct) / 100) * (ph - 18);
    c.fillStyle = it.col;
    c.fillRect(bx, padT + ph - bh, bw, bh);
    c.fillStyle = fg; c.font = "600 10px IBM Plex Mono, monospace";
    c.fillText(`${it.pct.toFixed(1)}%`, bx, padT + ph - bh - 5);
    c.fillStyle = muted; c.font = "10px Montserrat, sans-serif";
    c.fillText(it.lbl, bx - 2, h - padB + 15);
  });
}

function computeNiceAxisTicks(rawMin, rawMax) {
  const span = Math.max(0.25, rawMax - rawMin);
  const rawStep = span / 4.0;
  const steps = [0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0];
  let step = steps[steps.length - 1];
  for (const s of steps) {
    if (s >= rawStep) { step = s; break; }
  }
  const lo = Math.max(0.0, Math.floor((rawMin - 0.08 * span) / step) * step);
  const hi = Math.ceil((rawMax + 0.10 * span) / step) * step;
  const ticks = [];
  for (let v = lo; v <= hi + 1e-6; v += step) ticks.push(Number(v.toFixed(2)));
  return { lo, hi: Math.max(lo + step, hi), ticks };
}

export function drawPlanGpCanvas(canvas, history, theme = "light") {
  const { c, w, h } = prepCanvas(canvas, 330);
  const fg = theme === "dark" ? "#E5DADA" : "#2F3E46";
  const muted = theme === "dark" ? "rgba(229,218,218,0.72)" : "rgba(47,62,70,0.72)";
  const grid = theme === "dark" ? "rgba(229,218,218,0.14)" : "rgba(47,62,70,0.14)";
  const acc = theme === "dark" ? "#6EA8FE" : "#0035F5";
  c.clearRect(0, 0, w, h);

  const padL = 66, padR = 22, padT = 26, padB = 38;
  const pw = w - padL - padR, ph = h - padT - padB;

  const feltRuns = history.filter((r) => r.clampingKpa !== null && r.clampingKpa !== undefined);
  const obsX = feltRuns.map((r) => r.clampingKpa);
  const obsY = feltRuns.map((r) => r.rCell);

  const gridX = Array.from({ length: 97 }, (_, i) => 20 + (480 * i) / 96);
  const gp = fitMatern52GaussianProcess(obsX, obsY, gridX);

  let yMin = Infinity, yMax = -Infinity;
  for (let i = 0; i < gridX.length; i++) {
    yMin = Math.min(yMin, gp.mu[i] - 1.96 * gp.sd[i]);
    yMax = Math.max(yMax, gp.mu[i] + 1.96 * gp.sd[i]);
  }
  obsY.forEach((y) => { yMin = Math.min(yMin, y); yMax = Math.max(yMax, y); });
  if (!Number.isFinite(yMin)) { yMin = 1.0; yMax = 2.4; }
  const { lo: loY, hi: hiY, ticks: yTicks } = computeNiceAxisTicks(yMin, yMax);

  const xPx = (x) => padL + ((x - 20) / 480) * pw;
  const yPx = (y) => padT + ((hiY - y) / Math.max(1e-6, hiY - loY)) * ph;

  c.font = "10.5px IBM Plex Mono, monospace";
  yTicks.forEach((yv) => {
    const py = yPx(yv);
    c.strokeStyle = grid; c.lineWidth = 1;
    c.beginPath(); c.moveTo(padL, py); c.lineTo(w - padR, py); c.stroke();
    c.fillStyle = muted; c.fillText(yv.toFixed(1), 22, py + 3.5);
  });
  [50, 150, 250, 350, 450].forEach((xv) => {
    const px = xPx(xv);
    c.strokeStyle = grid; c.beginPath(); c.moveTo(px, padT); c.lineTo(px, h - padB); c.stroke();
    c.fillStyle = muted; c.fillText(`${xv}`, px - 12, h - padB + 15);
  });
  c.strokeStyle = "rgba(128,128,128,0.36)";
  c.strokeRect(padL, padT, pw, ph);

  // Shaded 95% credible band
  c.beginPath();
  for (let i = 0; i < gridX.length; i++) {
    const px = xPx(gridX[i]), py = yPx(Math.min(hiY, gp.mu[i] + 1.96 * gp.sd[i]));
    if (i === 0) c.moveTo(px, py); else c.lineTo(px, py);
  }
  for (let i = gridX.length - 1; i >= 0; i--) {
    c.lineTo(xPx(gridX[i]), yPx(Math.max(loY, gp.mu[i] - 1.96 * gp.sd[i])));
  }
  c.closePath();
  c.fillStyle = theme === "dark" ? "rgba(110, 168, 254, 0.18)" : "rgba(0, 53, 245, 0.13)";
  c.fill();

  // Posterior mean curve
  c.beginPath(); c.strokeStyle = acc; c.lineWidth = 2.4;
  for (let i = 0; i < gridX.length; i++) {
    const px = xPx(gridX[i]), py = yPx(gp.mu[i]);
    if (i === 0) c.moveTo(px, py); else c.lineTo(px, py);
  }
  c.stroke();

  // Next Expected Improvement (EI) acquisition setpoint vertical line
  const sx = xPx(gp.suggestedX);
  c.save();
  c.strokeStyle = "#10B981"; c.lineWidth = 1.9; c.setLineDash([5, 4]);
  c.beginPath(); c.moveTo(sx, padT); c.lineTo(sx, h - padB); c.stroke();
  c.restore();
  c.fillStyle = "#10B981"; c.font = "600 10.5px Montserrat, sans-serif";
  c.fillText(`Next EI: ${Math.round(gp.suggestedX)} kPa`, Math.min(w - padR - 116, Math.max(padL + 4, sx + 5)), padT + 15);

  // Observed simulation runs in history
  obsX.forEach((ox, i) => {
    const px = xPx(ox), py = yPx(obsY[i]);
    c.fillStyle = "#D90429";
    c.beginPath(); c.arc(px, py, 5, 0, Math.PI * 2); c.fill();
    c.strokeStyle = "#FFFFFF"; c.lineWidth = 1.4; c.stroke();
  });

  c.save();
  c.translate(13, padT + ph / 2 + 68);
  c.rotate(-Math.PI / 2);
  c.fillStyle = fg; c.font = "10.5px Montserrat, sans-serif";
  c.fillText("Effective ASR [Ω·cm²]", 0, 0);
  c.restore();
  c.fillStyle = fg; c.font = "10.5px Montserrat, sans-serif";
  c.fillText("Compression pressure [kPa] · GP mean ± 95% credible band", padL + Math.max(0, pw / 2 - 154), h - 5);

  return gp;
}
