/**
 * Hardware-Accelerated WebGL (`three.js` + `OrbitControls`) Scientific 3D Workbench Renderer
 * with Automatic Software Fallback (`render3d_fallback.js`).
 *
 * Implements:
 * 1. Headline 3D Threshold -> τ(T) Certification Explorer (real-time Marching Cubes surface,
 *    cylindrical `r/R` rim masking, dual-ended `X/Y/Z` GPU clip planes, and open interior void walls,
 *    building directly on Ali Humza Butt's MSc dissertation *The Battery Explorer*, 2026).
 * 2. Dual-phase `Solid & binder` surface mesh with two-sided studio lighting & instant opacity.
 * 3. Converged 3D diffusive flux `RT0` streamlines (`-D∇φ` tubes colored by `|J / J₀|` in `Viridis`)
 *    + peak-throat focus framing inside the full-domain solution.
 * 4. 3-Category `6-connected` Pore & Defect Cluster visualization separating `Through-connected`,
 *    `Boundary-truncated` (ROI-cut), and `Enclosed internal voids` (`Magma` `log10(µm³)`).
 * 5. Validated `SMS` staggered-MAC von Mises stress (`σ_vM` in `MPa`, `Inferno` colormap).
 * 6. Synced 2D `Explore` slice plane overlay, corner `X/Y/Z` orientation triad, calibrated colorbars,
 *    empty-clip/threshold diagnostic banners, `2× PNG` snapshot, and binary `.STL` (`µm`) export.
 */

import * as THREE from "./vendor/three.module.min.js";
import { OrbitControls } from "./vendor/OrbitControls.js";
import {
  extractIsosurface3D,
  labelPoreClusters3D,
  traceFluxStreamlines3D,
  encodeBinaryStl,
  CLUSTER_THROUGH,
  CLUSTER_BOUNDARY_TRUNCATED,
  CLUSTER_ENCLOSED_VOID
} from "./marching_cubes.js?v=0.7.0";
import { renderVolume3D as renderVolume3DFallback } from "./render3d_fallback.js?v=0.7.0";

// Perceptually uniform scientific palettes (Viridis, Inferno, Magma — Crameri / MPL)
const VIRIDIS_STOPS = [
  [0.267, 0.005, 0.329],
  [0.230, 0.322, 0.546],
  [0.128, 0.567, 0.551],
  [0.369, 0.789, 0.383],
  [0.993, 0.906, 0.144]
];

const INFERNO_STOPS = [
  [0.080, 0.044, 0.212],
  [0.388, 0.082, 0.431],
  [0.735, 0.216, 0.330],
  [0.965, 0.553, 0.149],
  [0.988, 0.998, 0.645]
];

const MAGMA_STOPS = [
  [0.145, 0.071, 0.333],
  [0.447, 0.122, 0.506],
  [0.765, 0.235, 0.455],
  [0.973, 0.533, 0.380],
  [0.988, 0.953, 0.745]
];

function samplePalette(stops, t, outRgb, offset = 0) {
  const u = Math.max(0.0, Math.min(1.0, t)) * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(u));
  const f = u - idx;
  const a = stops[idx], b = stops[idx + 1];
  outRgb[offset] = a[0] + (b[0] - a[0]) * f;
  outRgb[offset + 1] = a[1] + (b[1] - a[1]) * f;
  outRgb[offset + 2] = a[2] + (b[2] - a[2]) * f;
}

function buildBufferGeometry(iso, stops = null, sMin = 0.0, sMax = 1.0) {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(iso.positions, 3));
  geom.setAttribute("normal", new THREE.BufferAttribute(iso.normals, 3));
  geom.setIndex(new THREE.BufferAttribute(iso.indices, 1));
  if (stops && iso.scalars && iso.scalars.length === iso.vertexCount) {
    const colors = new Float32Array(iso.vertexCount * 3);
    const span = Math.max(1e-9, sMax - sMin);
    for (let i = 0; i < iso.vertexCount; i++) {
      samplePalette(stops, (iso.scalars[i] - sMin) / span, colors, i * 3);
    }
    geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  }
  geom.computeBoundingSphere();
  return geom;
}

function disposeObject3D(obj) {
  if (!obj) return;
  obj.traverse((child) => {
    if (child.geometry) child.geometry.dispose();
    if (child.material) {
      if (Array.isArray(child.material)) {
        child.material.forEach((m) => {
          if (m.map) m.map.dispose();
          m.dispose();
        });
      } else {
        if (child.material.map) child.material.map.dispose();
        child.material.dispose();
      }
    }
  });
}

class Scientific3DStage {
  constructor(glCanvas, hudCanvas) {
    this.glCanvas = glCanvas;
    this.hudCanvas = hudCanvas;
    this.webglOk = false;
    this.renderer = null;
    this.scene = null;
    this.perspCam = null;
    this.orthoCam = null;
    this.activeCam = null;
    this.controls = null;
    this.useOrtho = false;

    this.rootGroup = null;
    this.meshGroup = null;
    this.boxGroup = null;
    this.sliceGroup = null;

    this.clipPlanes = [
      new THREE.Plane(new THREE.Vector3(1, 0, 0), 0),   // x >= xLo
      new THREE.Plane(new THREE.Vector3(-1, 0, 0), 100),// x <= xHi
      new THREE.Plane(new THREE.Vector3(0, 1, 0), 0),   // y >= yLo
      new THREE.Plane(new THREE.Vector3(0, -1, 0), 100),// y <= yHi
      new THREE.Plane(new THREE.Vector3(0, 0, 1), 0),   // z >= zLo
      new THREE.Plane(new THREE.Vector3(0, 0, -1), 100) // z <= zHi
    ];

    this.lastMeshSignature = "";
    this.lastBoxSignature = "";
    this.lastSliceSignature = "";
    this.lastExportableIso = null;
    this.lastDomainDimsUm = [100, 100, 100]; // [Lx, Ly, Lz]
    this.lastStats = {
      triangleCount: 0,
      vertexCount: 0,
      ssaMeshInvUm: 0,
      emptyReason: null,
      colorbar: null,
      clusterSummary: null,
      streamlineSummary: null
    };
    this.onCameraChange = null;

    this._initWebGL();
  }

  _initWebGL() {
    try {
      this.renderer = new THREE.WebGLRenderer({
        canvas: this.glCanvas,
        antialias: true,
        alpha: false,
        preserveDrawingBuffer: true,
        powerPreference: "high-performance"
      });
      this.renderer.localClippingEnabled = true;
      this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));

      this.scene = new THREE.Scene();

      // Z-up scientific coordinate system (Z = through-plane thickness, XY = in-plane)
      this.perspCam = new THREE.PerspectiveCamera(36, 1.35, 0.1, 50000);
      this.perspCam.up.set(0, 0, 1);

      this.orthoCam = new THREE.OrthographicCamera(-100, 100, 100, -100, -20000, 50000);
      this.orthoCam.up.set(0, 0, 1);

      this.activeCam = this.perspCam;

      this.controls = new OrbitControls(this.activeCam, this.glCanvas);
      this.controls.enableDamping = false;
      this.controls.screenSpacePanning = true;
      this.controls.rotateSpeed = 0.82;
      this.controls.panSpeed = 0.85;
      this.controls.zoomSpeed = 1.08;

      // Balanced 3-point scientific studio lighting + hemisphere fill so internal void walls are clear
      const hemi = new THREE.HemisphereLight(0xf8fafc, 0x334155, 0.88);
      hemi.position.set(0, 0, 1);
      this.scene.add(hemi);

      const keyLight = new THREE.DirectionalLight(0xffffff, 1.05);
      keyLight.position.set(1.6, -1.9, 2.2);
      this.scene.add(keyLight);

      const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.52);
      rimLight.position.set(-2.0, 1.8, -1.1);
      this.scene.add(rimLight);

      this.rootGroup = new THREE.Group();
      this.meshGroup = new THREE.Group();
      this.boxGroup = new THREE.Group();
      this.sliceGroup = new THREE.Group();
      this.rootGroup.add(this.boxGroup);
      this.rootGroup.add(this.meshGroup);
      this.rootGroup.add(this.sliceGroup);
      this.scene.add(this.rootGroup);

      this.controls.addEventListener("change", () => {
        this._renderFrame();
        if (this.onCameraChange) this.onCameraChange();
      });
      this.glCanvas.addEventListener("dblclick", () => {
        this.setCameraPreset("iso");
      });

      this.webglOk = true;
    } catch (_) {
      this.webglOk = false;
    }
  }

  resizeIfNeeded() {
    const parent = this.glCanvas.parentElement;
    const cssW = Math.max(320, Math.floor((parent?.clientWidth || 720) - 2));
    const cssH = Math.max(380, Math.min(540, Math.round(window.innerHeight * 0.56)));
    if (this.webglOk && this.renderer) {
      const curSize = new THREE.Vector2();
      this.renderer.getSize(curSize);
      if (Math.round(curSize.x) !== cssW || Math.round(curSize.y) !== cssH) {
        this.renderer.setSize(cssW, cssH, false);
        this.glCanvas.style.width = `${cssW}px`;
        this.glCanvas.style.height = `${cssH}px`;
        this._syncCameraProjection(cssW, cssH);
      }
    }
    if (this.hudCanvas) {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      if (this.hudCanvas.width !== Math.round(cssW * dpr) || this.hudCanvas.height !== Math.round(cssH * dpr)) {
        this.hudCanvas.width = Math.round(cssW * dpr);
        this.hudCanvas.height = Math.round(cssH * dpr);
        this.hudCanvas.style.width = `${cssW}px`;
        this.hudCanvas.style.height = `${cssH}px`;
      }
    }
    return { cssW, cssH };
  }

  _syncCameraProjection(cssW, cssH) {
    const aspect = Math.max(0.4, cssW / Math.max(1, cssH));
    const [Lx, Ly, Lz] = this.lastDomainDimsUm;
    const diag = Math.max(1.0, Math.hypot(Lx, Ly, Lz));
    this.perspCam.aspect = aspect;
    this.perspCam.near = Math.max(0.05, diag * 0.004);
    this.perspCam.far = diag * 30.0;
    this.perspCam.updateProjectionMatrix();

    const halfH = diag * 0.56;
    const halfW = halfH * aspect;
    this.orthoCam.left = -halfW;
    this.orthoCam.right = halfW;
    this.orthoCam.top = halfH;
    this.orthoCam.bottom = -halfH;
    this.orthoCam.near = -diag * 15.0;
    this.orthoCam.far = diag * 20.0;
    this.orthoCam.updateProjectionMatrix();
  }

  setProjectionMode(useOrtho) {
    if (!this.webglOk || this.useOrtho === Boolean(useOrtho)) return;
    const prevCam = this.activeCam;
    const target = this.controls.target.clone();
    this.useOrtho = Boolean(useOrtho);
    this.activeCam = this.useOrtho ? this.orthoCam : this.perspCam;
    this.activeCam.position.copy(prevCam.position);
    this.activeCam.up.set(0, 0, 1);
    this.controls.object = this.activeCam;
    this.controls.target.copy(target);
    this.controls.update();
    this._renderFrame();
  }

  setCameraPreset(preset, zoomRoi = null, voxUm = 1.0) {
    if (!this.webglOk) return;
    const [Lx, Ly, Lz] = this.lastDomainDimsUm;
    const cx = 0.5 * Lx, cy = 0.5 * Ly, cz = 0.5 * Lz;
    const diag = Math.max(1.0, Math.hypot(Lx, Ly, Lz));
    const dist = diag * 1.48;

    if (preset === "throat" && zoomRoi) {
      const tx = 0.5 * (zoomRoi.x0 + zoomRoi.x1) * voxUm;
      const ty = 0.5 * (zoomRoi.y0 + zoomRoi.y1) * voxUm;
      const tz = 0.5 * (zoomRoi.z0 + zoomRoi.z1) * voxUm;
      const rDiag = Math.max(voxUm * 12, Math.hypot(
        (zoomRoi.x1 - zoomRoi.x0) * voxUm,
        (zoomRoi.y1 - zoomRoi.y0) * voxUm,
        (zoomRoi.z1 - zoomRoi.z0) * voxUm
      ));
      this.controls.target.set(tx, ty, tz);
      this.activeCam.up.set(0, 0, 1);
      this.activeCam.position.set(tx + rDiag * 1.35, ty - rDiag * 1.45, tz + rDiag * 0.95);
    } else if (preset === "xy") {
      this.controls.target.set(cx, cy, cz);
      this.activeCam.up.set(0, 1, 0);
      this.activeCam.position.set(cx, cy, cz + dist * 1.15);
    } else if (preset === "xz") {
      this.controls.target.set(cx, cy, cz);
      this.activeCam.up.set(0, 0, 1);
      this.activeCam.position.set(cx, cy - dist * 1.15, cz);
    } else if (preset === "yz") {
      this.controls.target.set(cx, cy, cz);
      this.activeCam.up.set(0, 0, 1);
      this.activeCam.position.set(cx + dist * 1.15, cy, cz);
    } else {
      // Isometric default (Az ~ 38 deg, El ~ 26 deg)
      this.controls.target.set(cx, cy, cz);
      this.activeCam.up.set(0, 0, 1);
      this.activeCam.position.set(
        cx + dist * 0.72,
        cy - dist * 0.88,
        cz + dist * 0.58
      );
    }
    this.orthoCam.zoom = 1.0;
    this.orthoCam.updateProjectionMatrix();
    this.controls.update();
    this._renderFrame();
  }

  _updatePinnedBoundingBox(Lx, Ly, Lz, clipBoxUm, theme, zoomRoi, voxUm, showThroatBox) {
    const sig = `${Lx.toFixed(2)}|${Ly.toFixed(2)}|${Lz.toFixed(2)}|${JSON.stringify(clipBoxUm)}|${theme}|${showThroatBox ? JSON.stringify(zoomRoi) : "none"}`;
    if (sig === this.lastBoxSignature) return;
    this.lastBoxSignature = sig;

    disposeObject3D(this.boxGroup);
    this.boxGroup.clear();

    // Full-volume pinned wireframe box (never shrinks when clipping — MSc Ch. 6.7.6!)
    const fullBoxGeom = new THREE.BoxGeometry(Lx, Ly, Lz);
    const fullEdges = new THREE.EdgesGeometry(fullBoxGeom);
    fullBoxGeom.dispose();
    const boxMat = new THREE.LineBasicMaterial({
      color: theme === "dark" ? 0x64748b : 0x475569,
      transparent: true,
      opacity: 0.62
    });
    const fullWire = new THREE.LineSegments(fullEdges, boxMat);
    fullWire.position.set(0.5 * Lx, 0.5 * Ly, 0.5 * Lz);
    this.boxGroup.add(fullWire);

    // Subtle inlet (Z = Lz, blue) & outlet (Z = 0, teal) perimeter frames
    const makeZLoop = (zVal, hex) => {
      const pts = new Float32Array([
        0, 0, zVal, Lx, 0, zVal,
        Lx, 0, zVal, Lx, Ly, zVal,
        Lx, Ly, zVal, 0, Ly, zVal,
        0, Ly, zVal, 0, 0, zVal
      ]);
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pts, 3));
      return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: hex, transparent: true, opacity: 0.72 }));
    };
    this.boxGroup.add(makeZLoop(Lz, 0x38bdf8));
    this.boxGroup.add(makeZLoop(0, 0x10b981));

    // Inner clip box wireframe when dual-ended clip is narrower than full extent
    if (clipBoxUm) {
      const [[x0, x1], [y0, y1], [z0, z1]] = clipBoxUm;
      const isClipped = (x0 > 0.01 * Lx || x1 < 0.99 * Lx || y0 > 0.01 * Ly || y1 < 0.99 * Ly || z0 > 0.01 * Lz || z1 < 0.99 * Lz);
      if (isClipped && x1 > x0 && y1 > y0 && z1 > z0) {
        const cg = new THREE.BoxGeometry(x1 - x0, y1 - y0, z1 - z0);
        const ce = new THREE.EdgesGeometry(cg);
        cg.dispose();
        const cw = new THREE.LineSegments(ce, new THREE.LineBasicMaterial({
          color: 0xf59e0b,
          transparent: true,
          opacity: 0.75
        }));
        cw.position.set(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1));
        this.boxGroup.add(cw);
      }
    }

    // Peak-flux throat box overlay in flux mode
    if (showThroatBox && zoomRoi) {
      const wx = (zoomRoi.x1 - zoomRoi.x0) * voxUm;
      const wy = (zoomRoi.y1 - zoomRoi.y0) * voxUm;
      const wz = (zoomRoi.z1 - zoomRoi.z0) * voxUm;
      const tg = new THREE.BoxGeometry(wx, wy, wz);
      const te = new THREE.EdgesGeometry(tg);
      tg.dispose();
      const tw = new THREE.LineSegments(te, new THREE.LineBasicMaterial({
        color: 0xef4444,
        transparent: true,
        opacity: 0.90
      }));
      tw.position.set(
        0.5 * (zoomRoi.x0 + zoomRoi.x1) * voxUm,
        0.5 * (zoomRoi.y0 + zoomRoi.y1) * voxUm,
        0.5 * (zoomRoi.z0 + zoomRoi.z1) * voxUm
      );
      this.boxGroup.add(tw);
    }
  }

  _updateSyncedSlicePlane(opts, Lx, Ly, Lz) {
    const { showSlicePlane, slicePlaneMode = "xz", sliceIdx = 0, run, rawVol3d } = opts;
    if (!showSlicePlane) {
      if (this.sliceGroup.children.length) {
        disposeObject3D(this.sliceGroup);
        this.sliceGroup.clear();
        this.lastSliceSignature = "";
      }
      return;
    }

    const srcId = rawVol3d ? `raw_${rawVol3d.dsKey}_${rawVol3d.nx}` : (run ? run.id : "none");
    const sig = `${srcId}|${slicePlaneMode}|${sliceIdx}`;
    if (sig === this.lastSliceSignature) return;
    this.lastSliceSignature = sig;

    disposeObject3D(this.sliceGroup);
    this.sliceGroup.clear();

    const nz = rawVol3d ? rawVol3d.nz : (run?.nz || 0);
    const ny = rawVol3d ? rawVol3d.ny : (run?.ny || 0);
    const nx = rawVol3d ? rawVol3d.nx : (run?.nx || 0);
    if (!nz || !ny || !nx) return;
    const xy = ny * nx;

    let tw = nx, th = ny;
    if (slicePlaneMode === "xz") { tw = nx; th = nz; }
    else if (slicePlaneMode === "yz") { tw = ny; th = nz; }

    const rgba = new Uint8Array(tw * th * 4);
    const rgbTmp = [0, 0, 0];

    for (let r = 0; r < th; r++) {
      for (let c = 0; c < tw; c++) {
        let vIdx = 0;
        if (slicePlaneMode === "xy") {
          const z = Math.max(0, Math.min(nz - 1, sliceIdx));
          vIdx = z * xy + r * nx + c;
        } else if (slicePlaneMode === "xz") {
          const y = Math.max(0, Math.min(ny - 1, sliceIdx));
          vIdx = r * xy + y * nx + c;
        } else {
          const x = Math.max(0, Math.min(nx - 1, sliceIdx));
          vIdx = r * xy + c * nx + x;
        }
        const o = (r * tw + c) * 4;
        if (rawVol3d) {
          const g = rawVol3d.rawVol[vIdx];
          rgba[o] = g; rgba[o + 1] = g; rgba[o + 2] = g; rgba[o + 3] = 188;
        } else if (run) {
          const ph = run.phase[vIdx];
          if (ph > 0) {
            rgba[o] = 52; rgba[o + 1] = 64; rgba[o + 2] = 84; rgba[o + 3] = 175;
          } else {
            const fNorm = Math.min(1.0, (run.flux ? run.flux[vIdx] : 0.5) / 2.6);
            samplePalette(VIRIDIS_STOPS, fNorm, rgbTmp, 0);
            rgba[o] = Math.round(rgbTmp[0] * 255);
            rgba[o + 1] = Math.round(rgbTmp[1] * 255);
            rgba[o + 2] = Math.round(rgbTmp[2] * 255);
            rgba[o + 3] = 195;
          }
        }
      }
    }

    const tex = new THREE.DataTexture(rgba, tw, th, THREE.RGBAFormat);
    tex.needsUpdate = true;
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;

    let planeGeom;
    const mat = new THREE.MeshBasicMaterial({
      map: tex,
      transparent: true,
      opacity: 0.78,
      side: THREE.DoubleSide,
      depthWrite: false
    });
    let mesh;
    if (slicePlaneMode === "xy") {
      planeGeom = new THREE.PlaneGeometry(Lx, Ly);
      mesh = new THREE.Mesh(planeGeom, mat);
      const zUm = ((Math.max(0, Math.min(nz - 1, sliceIdx)) + 0.5) / nz) * Lz;
      mesh.position.set(0.5 * Lx, 0.5 * Ly, zUm);
    } else if (slicePlaneMode === "xz") {
      planeGeom = new THREE.PlaneGeometry(Lx, Lz);
      mesh = new THREE.Mesh(planeGeom, mat);
      mesh.rotation.x = Math.PI * 0.5;
      const yUm = ((Math.max(0, Math.min(ny - 1, sliceIdx)) + 0.5) / ny) * Ly;
      mesh.position.set(0.5 * Lx, yUm, 0.5 * Lz);
    } else {
      planeGeom = new THREE.PlaneGeometry(Ly, Lz);
      mesh = new THREE.Mesh(planeGeom, mat);
      mesh.rotation.x = Math.PI * 0.5;
      mesh.rotation.y = Math.PI * 0.5;
      const xUm = ((Math.max(0, Math.min(nx - 1, sliceIdx)) + 0.5) / nx) * Lx;
      mesh.position.set(xUm, 0.5 * Ly, 0.5 * Lz);
    }
    this.sliceGroup.add(mesh);
  }

  _applyOpacityOnly(opacity, ghostOpacity) {
    this.meshGroup.traverse((child) => {
      if (!child.isMesh || !child.material) return;
      const role = child.userData?.role;
      if (role === "ghost") {
        child.visible = ghostOpacity > 0.02;
        child.material.opacity = ghostOpacity;
        child.material.transparent = true;
        child.material.depthWrite = false;
      } else if (role === "primary" || role === "binder" || role === "enclosed") {
        child.material.opacity = opacity;
        child.material.transparent = opacity < 0.99;
        child.material.depthWrite = opacity >= 0.85;
      }
      child.material.needsUpdate = true;
    });
  }

  updateAndRender(opts) {
    const {
      theme = "light",
      mode3d = "threshold",
      run = null,
      rawVol3d = null,
      threshold = 128,
      invert = false,
      opacity = 0.96,
      solidGhost = 0.22,
      rimCutoff = 1.0,
      clipFrac = { x: [0, 1], y: [0, 1], z: [0, 1] },
      streamlineCount = 72,
      showThroughPores = true,
      showBoundaryPores = false,
      minClusterUm3 = 0.0
    } = opts;

    const { cssW, cssH } = this.resizeIfNeeded();

    if (!this.webglOk) {
      this.glCanvas.classList.add("hidden");
      this.hudCanvas.style.pointerEvents = "auto";
      if (run) {
        return renderVolume3DFallback(this.hudCanvas, run, {
          azDeg: opts.azDeg ?? 38,
          elDeg: opts.elDeg ?? 26,
          zoom: opts.zoom ?? 1.0,
          clipPct: Math.round((clipFrac.y?.[1] ?? 0.82) * 100),
          mode3d: mode3d === "threshold" ? "solid" : mode3d,
          fluxCutoffPct: opts.fluxCutoffPct ?? 45,
          solidGhostPct: Math.round(solidGhost * 100)
        });
      }
      return { isOpenCube: false, voxelCount: 0, fallback: true };
    }

    this.glCanvas.classList.remove("hidden");
    this.hudCanvas.style.pointerEvents = "none";
    this.renderer.setClearColor(theme === "dark" ? 0x0b111b : 0xf3f6fa, 1.0);

    // Determine active physical volume dimensions [Lx, Ly, Lz] in um
    const useRawSource = (mode3d === "threshold" && rawVol3d) || (!run && rawVol3d);
    const voxUm = useRawSource ? rawVol3d.voxUm : (run?.voxUm || 1.30);
    const nz = useRawSource ? rawVol3d.nz : (run?.nz || 64);
    const ny = useRawSource ? rawVol3d.ny : (run?.ny || 64);
    const nx = useRawSource ? rawVol3d.nx : (run?.nx || 64);
    const Lx = nx * voxUm;
    const Ly = ny * voxUm;
    const Lz = nz * voxUm;

    const dimsChanged = (
      Math.abs(this.lastDomainDimsUm[0] - Lx) > 1e-3 ||
      Math.abs(this.lastDomainDimsUm[1] - Ly) > 1e-3 ||
      Math.abs(this.lastDomainDimsUm[2] - Lz) > 1e-3
    );
    this.lastDomainDimsUm = [Lx, Ly, Lz];
    if (dimsChanged) {
      this._syncCameraProjection(cssW, cssH);
      this.setCameraPreset("iso");
    }

    // Update 6 GPU hardware clip planes in 0 ms!
    const xLo = clipFrac.x[0] * Lx, xHi = clipFrac.x[1] * Lx;
    const yLo = clipFrac.y[0] * Ly, yHi = clipFrac.y[1] * Ly;
    const zLo = clipFrac.z[0] * Lz, zHi = clipFrac.z[1] * Lz;
    this.clipPlanes[0].constant = -xLo;
    this.clipPlanes[1].constant = xHi;
    this.clipPlanes[2].constant = -yLo;
    this.clipPlanes[3].constant = yHi;
    this.clipPlanes[4].constant = -zLo;
    this.clipPlanes[5].constant = zHi;

    const clipBoxUm = [[xLo, xHi], [yLo, yHi], [zLo, zHi]];
    this._updatePinnedBoundingBox(Lx, Ly, Lz, clipBoxUm, theme, run?.zoomRoi, voxUm, mode3d === "flux");
    this._updateSyncedSlicePlane(opts, Lx, Ly, Lz);

    // Check if geometry needs rebuilding
    const srcTag = useRawSource
      ? `raw_${rawVol3d.dsKey}_${nx}x${ny}x${nz}_${rawVol3d.bounds.x0}_${rawVol3d.bounds.y0}_${rawVol3d.bounds.z0}`
      : `run_${run?.id || "none"}_${run?.mechanics ? "sms1" : "sms0"}`;
    const meshSig = [
      srcTag,
      mode3d,
      mode3d === "threshold" ? Math.round(threshold) : 0,
      mode3d === "threshold" ? (invert ? 1 : 0) : 0,
      rimCutoff.toFixed(3),
      mode3d === "flux" ? streamlineCount : 0,
      mode3d === "pores" ? `${showThroughPores ? 1 : 0}_${showBoundaryPores ? 1 : 0}_${minClusterUm3.toFixed(2)}` : ""
    ].join("|");

    if (meshSig !== this.lastMeshSignature) {
      this.lastMeshSignature = meshSig;
      this._rebuildSceneGeometry({
        mode3d,
        useRawSource,
        run,
        rawVol3d,
        nz, ny, nx, voxUm,
        Lx, Ly, Lz,
        threshold,
        invert,
        rimCutoff,
        streamlineCount,
        showThroughPores,
        showBoundaryPores,
        minClusterUm3,
        theme
      });
    }

    this._applyOpacityOnly(opacity, solidGhost);

    // Check if clip box narrowed past all extracted vertices (MSc Table 5 Heuristic 3)
    const clipNarrowEmpty = (xHi - xLo < voxUm * 0.9) || (yHi - yLo < voxUm * 0.9) || (zHi - zLo < voxUm * 0.9);
    this._activeClipEmpty = clipNarrowEmpty;

    this._renderFrame(theme);
    return {
      isOpenCube: Boolean(run && run.porosity >= 0.999 && !useRawSource),
      voxelCount: this.lastStats.vertexCount,
      triangleCount: this.lastStats.triangleCount,
      ssaMeshInvUm: this.lastStats.ssaMeshInvUm,
      clusterSummary: this.lastStats.clusterSummary,
      streamlineSummary: this.lastStats.streamlineSummary,
      emptyReason: clipNarrowEmpty ? "No surface inside current X/Y/Z clip range" : this.lastStats.emptyReason
    };
  }

  _rebuildSceneGeometry(cfg) {
    const {
      mode3d, useRawSource, run, rawVol3d,
      nz, ny, nx, voxUm, Lx, Ly, Lz,
      threshold, invert, rimCutoff,
      streamlineCount, showThroughPores, showBoundaryPores, minClusterUm3
    } = cfg;

    disposeObject3D(this.meshGroup);
    this.meshGroup.clear();
    this.lastExportableIso = null;
    this.lastStats = {
      triangleCount: 0,
      vertexCount: 0,
      ssaMeshInvUm: 0,
      emptyReason: null,
      colorbar: null,
      clusterSummary: null,
      streamlineSummary: null
    };

    const circleUm = useRawSource
      ? rawVol3d.circleUm
      : { cxUm: 0.5 * Lx, cyUm: 0.5 * Ly, rUm: 0.5 * Math.min(Lx, Ly) };

    const makeLitMat = (hex, role = "primary", vertexColors = false) => new THREE.MeshStandardMaterial({
      color: vertexColors ? 0xffffff : hex,
      vertexColors,
      roughness: 0.52,
      metalness: 0.12,
      side: THREE.DoubleSide,
      clippingPlanes: this.clipPlanes,
      clipShadows: false
    });

    // MODE 1: HEADLINE 3D THRESHOLD & CERTIFICATION EXPLORER
    if (mode3d === "threshold") {
      const scalarVol = useRawSource
        ? rawVol3d.rawVol
        : (run?.rawVol || Uint8Array.from(run?.phase || [], (p) => (p > 0 ? 210 : 35)));
      const iso = extractIsosurface3D(scalarVol, nz, ny, nx, {
        threshold,
        spacingUm: voxUm,
        invert,
        rimCutoff,
        circleUm,
        padBoundary: false
      });
      this.lastExportableIso = iso;
      this.lastStats.triangleCount = iso.triangleCount;
      this.lastStats.vertexCount = iso.vertexCount;
      this.lastStats.ssaMeshInvUm = iso.ssaInvUm;

      if (iso.triangleCount === 0) {
        this.lastStats.emptyReason = `No surface at threshold T = ${Math.round(threshold)}${rimCutoff < 0.99 ? ` (rim r/R = ${rimCutoff.toFixed(2)})` : ""}`;
        return;
      }
      const geom = buildBufferGeometry(iso);
      const mesh = new THREE.Mesh(geom, makeLitMat(invert ? 0x38bdf8 : 0x94a3b8, "primary", false));
      mesh.userData.role = "primary";
      this.meshGroup.add(mesh);
      return;
    }

    if (!run) {
      this.lastStats.emptyReason = "Select or solve a 3D sample to view physics fields";
      return;
    }
    this.lastStats.ssaMeshInvUm = run.ssaMeshInvUm ?? run.ssaInvUm ?? 0;

    // Helper: Solid Ghost Mesh for Flux & Pore Cluster modes
    const addSolidGhostMesh = () => {
      const srcField = run.sdf || Uint8Array.from(run.phase, (p) => (p > 0 ? 1 : 0));
      const lvl = run.sdf ? 0.0 : 0.5;
      const gIso = extractIsosurface3D(srcField, nz, ny, nx, {
        threshold: lvl,
        spacingUm: voxUm,
        rimCutoff,
        circleUm,
        padBoundary: false
      });
      if (gIso.triangleCount > 0) {
        const gGeom = buildBufferGeometry(gIso);
        const gMat = new THREE.MeshStandardMaterial({
          color: 0x94a3b8,
          roughness: 0.4,
          metalness: 0.05,
          transparent: true,
          opacity: 0.22,
          depthWrite: false,
          side: THREE.DoubleSide,
          clippingPlanes: this.clipPlanes
        });
        const gMesh = new THREE.Mesh(gGeom, gMat);
        gMesh.userData.role = "ghost";
        this.meshGroup.add(gMesh);
        if (!this.lastExportableIso) this.lastExportableIso = gIso;
      }
    };

    // MODE 2: SOLID & BINDER DUAL SURFACE
    if (mode3d === "solid") {
      const solidField = run.sdfActive || run.sdf || Uint8Array.from(run.phase, (p) => (p === 1 ? 1 : 0));
      const solidLvl = (run.sdfActive || run.sdf) ? 0.0 : 0.5;
      const isoSolid = extractIsosurface3D(solidField, nz, ny, nx, {
        threshold: solidLvl,
        spacingUm: voxUm,
        rimCutoff,
        circleUm,
        padBoundary: false
      });
      this.lastExportableIso = isoSolid;
      this.lastStats.triangleCount = isoSolid.triangleCount;
      this.lastStats.vertexCount = isoSolid.vertexCount;
      this.lastStats.ssaMeshInvUm = run.ssaMeshInvUm ?? isoSolid.ssaInvUm;

      if (isoSolid.triangleCount > 0) {
        const mSolid = new THREE.Mesh(buildBufferGeometry(isoSolid), makeLitMat(0x8fa3b8, "primary", false));
        mSolid.userData.role = "primary";
        this.meshGroup.add(mSolid);
      }

      if (run.cbdFrac > 0.002) {
        const bndBin = Uint8Array.from(run.phase, (p) => (p === 2 ? 1 : 0));
        const isoBnd = extractIsosurface3D(bndBin, nz, ny, nx, {
          threshold: 0.5,
          spacingUm: voxUm,
          rimCutoff,
          circleUm,
          padBoundary: false
        });
        if (isoBnd.triangleCount > 0) {
          this.lastStats.triangleCount += isoBnd.triangleCount;
          const mBnd = new THREE.Mesh(buildBufferGeometry(isoBnd), makeLitMat(0xd97706, "binder", false));
          mBnd.userData.role = "binder";
          this.meshGroup.add(mBnd);
        }
      }

      if (this.lastStats.triangleCount === 0) {
        this.lastStats.emptyReason = run.porosity >= 0.999
          ? "100% open pore channel (0 solid voxels · τ_Z = 1.000)"
          : "No solid surface inside current mask";
      }
      return;
    }

    // MODE 3: CONVERGED 3D DIFFUSIVE FLUX STREAMLINES (-D grad phi)
    if (mode3d === "flux") {
      addSolidGhostMesh();
      const slRes = traceFluxStreamlines3D(run.phase, run.phi, nz, ny, nx, {
        spacingUm: voxUm,
        cbdDiffusivity: run.cbdDiffusivity || 0.0,
        fluxMismatch: run.fluxMismatchZ || 0.0,
        maxFluxMismatch: 3.0e-3,
        numSeeds: streamlineCount
      });
      this.lastStats.streamlineSummary = slRes;

      if (slRes.unconverged) {
        this.lastStats.emptyReason = `Potential unconverged (|ΔJ/J| = ${(run.fluxMismatchZ * 100).toFixed(2)}% > 0.30%) — streamlines suppressed`;
        return;
      }
      if (!slRes.streamlines.length) {
        this.lastStats.emptyReason = "No percolating diffusive pathway from Z = top to Z = 0";
        return;
      }

      // Compute 98th percentile flux speed for Viridis tube coloring
      let fMax = 1.5;
      const sampleMags = [];
      for (const s of slRes.streamlines) {
        for (let i = 0; i < s.fluxMag.length; i += 3) sampleMags.push(s.fluxMag[i]);
      }
      if (sampleMags.length) {
        sampleMags.sort((a, b) => a - b);
        fMax = Math.max(1.0, sampleMags[Math.floor(sampleMags.length * 0.97)]);
      }

      const baseRadius = Math.max(voxUm * 0.24, Math.min(Lx, Ly) * 0.0065);
      const tubeMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.32,
        metalness: 0.08,
        clippingPlanes: this.clipPlanes
      });

      const rgb = [0, 0, 0];
      let totalTubeTris = 0;
      for (const line of slRes.streamlines) {
        const nPts = (line.pointsUm.length / 3) | 0;
        if (nPts < 2) continue;
        const vecPts = [];
        const step = nPts > 90 ? 2 : 1;
        for (let i = 0; i < nPts; i += step) {
          vecPts.push(new THREE.Vector3(line.pointsUm[i * 3], line.pointsUm[i * 3 + 1], line.pointsUm[i * 3 + 2]));
        }
        if (vecPts.length < 2) vecPts.push(new THREE.Vector3(line.pointsUm[(nPts - 1) * 3], line.pointsUm[(nPts - 1) * 3 + 1], line.pointsUm[(nPts - 1) * 3 + 2]));

        const curve = new THREE.CatmullRomCurve3(vecPts);
        const segs = Math.min(96, Math.max(12, vecPts.length * 2));
        const tGeom = new THREE.TubeGeometry(curve, segs, baseRadius, 6, false);
        const posAttr = tGeom.getAttribute("position");
        const cols = new Float32Array(posAttr.count * 3);
        for (let v = 0; v < posAttr.count; v++) {
          const ringIdx = Math.min(line.fluxMag.length - 1, Math.floor((v / posAttr.count) * line.fluxMag.length));
          samplePalette(VIRIDIS_STOPS, line.fluxMag[ringIdx] / fMax, rgb, 0);
          cols[v * 3] = rgb[0]; cols[v * 3 + 1] = rgb[1]; cols[v * 3 + 2] = rgb[2];
        }
        tGeom.setAttribute("color", new THREE.BufferAttribute(cols, 3));
        const tMesh = new THREE.Mesh(tGeom, tubeMat);
        tMesh.userData.role = "streamline";
        this.meshGroup.add(tMesh);
        totalTubeTris += segs * 12;
      }

      this.lastStats.triangleCount = totalTubeTris;
      this.lastStats.colorbar = {
        stops: VIRIDIS_STOPS,
        min: 0.0,
        max: fMax,
        title: "|J / J₀|"
      };
      return;
    }

    // MODE 4: 3-CATEGORY 6-CONNECTED PORE & DEFECT CLUSTERS
    if (mode3d === "pores") {
      addSolidGhostMesh();
      const cl = labelPoreClusters3D(run.phase, nz, ny, nx, voxUm);
      this.lastStats.clusterSummary = cl;

      // 1. Enclosed internal voids (colored by log10(volumeUm3) in Magma)
      const encMask = new Uint8Array(nz * ny * nx);
      const logVolField = new Float32Array(nz * ny * nx);
      let minLv = Infinity, maxLv = -Infinity;
      let keptEnclosedVox = 0;
      for (let i = 0; i < encMask.length; i++) {
        if (cl.categoryVol[i] === CLUSTER_ENCLOSED_VOID && cl.clusterVolumeUm3[i] >= minClusterUm3) {
          encMask[i] = 1;
          keptEnclosedVox++;
          const lv = Math.log10(Math.max(1e-3, cl.clusterVolumeUm3[i]));
          logVolField[i] = lv;
          if (lv < minLv) minLv = lv;
          if (lv > maxLv) maxLv = lv;
        }
      }
      if (keptEnclosedVox > 0) {
        if (!Number.isFinite(minLv)) { minLv = 0; maxLv = 2; }
        if (maxLv - minLv < 0.3) maxLv = minLv + 0.5;
        const isoEnc = extractIsosurface3D(encMask, nz, ny, nx, {
          threshold: 0.5,
          spacingUm: voxUm,
          rimCutoff,
          circleUm,
          padBoundary: true,
          vertexScalarField: logVolField
        });
        if (isoEnc.triangleCount > 0) {
          const encMesh = new THREE.Mesh(
            buildBufferGeometry(isoEnc, MAGMA_STOPS, minLv, maxLv),
            makeLitMat(0xffffff, "enclosed", true)
          );
          encMesh.userData.role = "enclosed";
          this.meshGroup.add(encMesh);
          this.lastExportableIso = isoEnc;
          this.lastStats.triangleCount += isoEnc.triangleCount;
          this.lastStats.colorbar = {
            stops: MAGMA_STOPS,
            min: Math.pow(10, minLv),
            max: Math.pow(10, maxLv),
            isLog: true,
            title: "Void [µm³]"
          };
        }
      }

      // 2. Boundary-truncated pores (optional slate surface — distinct from enclosed internal voids!)
      if (showBoundaryPores && cl.boundaryTruncatedFrac > 0) {
        const bndMask = Uint8Array.from(cl.categoryVol, (c) => (c === CLUSTER_BOUNDARY_TRUNCATED ? 1 : 0));
        const isoBnd = extractIsosurface3D(bndMask, nz, ny, nx, {
          threshold: 0.5,
          spacingUm: voxUm,
          rimCutoff,
          circleUm,
          padBoundary: false
        });
        if (isoBnd.triangleCount > 0) {
          const bMat = new THREE.MeshStandardMaterial({
            color: 0xf59e0b,
            roughness: 0.55,
            transparent: true,
            opacity: 0.42,
            depthWrite: false,
            side: THREE.DoubleSide,
            clippingPlanes: this.clipPlanes
          });
          const bMesh = new THREE.Mesh(buildBufferGeometry(isoBnd), bMat);
          bMesh.userData.role = "boundary_pores";
          this.meshGroup.add(bMesh);
          this.lastStats.triangleCount += isoBnd.triangleCount;
        }
      }

      // 3. Through-connected percolating backbone (translucent cyan/teal)
      if (showThroughPores && cl.throughFrac > 0) {
        const thrMask = Uint8Array.from(cl.categoryVol, (c) => (c === CLUSTER_THROUGH ? 1 : 0));
        const isoThr = extractIsosurface3D(thrMask, nz, ny, nx, {
          threshold: 0.5,
          spacingUm: voxUm,
          rimCutoff,
          circleUm,
          padBoundary: false
        });
        if (isoThr.triangleCount > 0) {
          const tMat = new THREE.MeshStandardMaterial({
            color: 0x0ea5e9,
            roughness: 0.45,
            transparent: true,
            opacity: 0.34,
            depthWrite: false,
            side: THREE.DoubleSide,
            clippingPlanes: this.clipPlanes
          });
          const tMesh = new THREE.Mesh(buildBufferGeometry(isoThr), tMat);
          tMesh.userData.role = "through_pores";
          this.meshGroup.add(tMesh);
          if (!this.lastExportableIso) this.lastExportableIso = isoThr;
          this.lastStats.triangleCount += isoThr.triangleCount;
        }
      }

      if (this.lastStats.triangleCount === 0) {
        this.lastStats.emptyReason = keptEnclosedVox === 0 && !showThroughPores && !showBoundaryPores
          ? `0 strictly enclosed internal voids >= ${minClusterUm3.toFixed(1)} µm³ (toggle through/boundary pores to inspect open network)`
          : "No pore clusters in current view";
      }
      return;
    }

    // MODE 5: VALIDATED SMS 3D VON MISES STRESS (MPa)
    if (mode3d === "stress") {
      if (!run.mechanics || !run.mechanics.vmMpa) {
        this.lastStats.emptyReason = "Solving 3D SMS staggered-MAC linear elasticity...";
        return;
      }
      const solidField = run.sdf || Uint8Array.from(run.phase, (p) => (p > 0 ? 1 : 0));
      const sMax = Math.max(0.05, run.mechanics.peakVonMisesMpa || 1.0);
      const isoStress = extractIsosurface3D(solidField, nz, ny, nx, {
        threshold: run.sdf ? 0.0 : 0.5,
        spacingUm: voxUm,
        rimCutoff,
        circleUm,
        padBoundary: false,
        vertexScalarField: run.mechanics.vmMpa
      });
      this.lastExportableIso = isoStress;
      this.lastStats.triangleCount = isoStress.triangleCount;
      this.lastStats.vertexCount = isoStress.vertexCount;
      if (isoStress.triangleCount > 0) {
        const sMesh = new THREE.Mesh(
          buildBufferGeometry(isoStress, INFERNO_STOPS, 0.0, sMax),
          makeLitMat(0xffffff, "primary", true)
        );
        sMesh.userData.role = "primary";
        this.meshGroup.add(sMesh);
        this.lastStats.colorbar = {
          stops: INFERNO_STOPS,
          min: 0.0,
          max: sMax,
          title: "σ_vM [MPa]"
        };
      }
    }
  }

  _renderFrame(theme = null) {
    if (!this.webglOk || !this.renderer) return;
    const effTheme = theme || (document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light");
    this.renderer.render(this.scene, this.activeCam);
    this._drawHudOverlay(effTheme);
  }

  _drawHudOverlay(theme) {
    if (!this.hudCanvas) return;
    const ctx = this.hudCanvas.getContext("2d");
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = this.hudCanvas.width / dpr;
    const h = this.hudCanvas.height / dpr;

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const [Lx, Ly, Lz] = this.lastDomainDimsUm;
    const fg = theme === "dark" ? "#E2E8F0" : "#1E293B";
    const pillBg = theme === "dark" ? "rgba(11, 17, 27, 0.80)" : "rgba(255, 255, 255, 0.86)";
    const pillBorder = theme === "dark" ? "rgba(148, 163, 184, 0.28)" : "rgba(15, 23, 42, 0.16)";

    // 1. Top-left calibrated physical bounding box badge
    const dimTxt = `Box: ${Lx.toFixed(1)} × ${Ly.toFixed(1)} × ${Lz.toFixed(1)} µm (X×Y×Z)`;
    ctx.font = "600 10.5px IBM Plex Mono, monospace";
    const dw = ctx.measureText(dimTxt).width + 16;
    ctx.fillStyle = pillBg;
    ctx.fillRect(10, 10, dw, 22);
    ctx.strokeStyle = pillBorder;
    ctx.strokeRect(10, 10, dw, 22);
    ctx.fillStyle = fg;
    ctx.fillText(dimTxt, 18, 25);

    // 2. Bottom-left 3D X / Y / Z orientation triad gizmo synced with active camera
    const gx = 42, gy = h - 42, axisLen = 24;
    const invQ = this.activeCam.quaternion.clone().invert();
    const axes = [
      { label: "X", vec: new THREE.Vector3(1, 0, 0), col: "#EF4444" },
      { label: "Y", vec: new THREE.Vector3(0, 1, 0), col: "#10B981" },
      { label: "Z", vec: new THREE.Vector3(0, 0, 1), col: "#38BDF8" }
    ];
    axes.map((a) => {
      const v = a.vec.clone().applyQuaternion(invQ);
      return { ...a, sx: v.x, sy: -v.y, sz: v.z };
    }).sort((a, b) => a.sz - b.sz).forEach((a) => {
      const ex = gx + a.sx * axisLen;
      const ey = gy + a.sy * axisLen;
      ctx.strokeStyle = a.col;
      ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.moveTo(gx, gy); ctx.lineTo(ex, ey); ctx.stroke();
      ctx.fillStyle = a.col;
      ctx.font = "700 10px IBM Plex Mono, monospace";
      ctx.fillText(a.label, ex + (a.sx >= 0 ? 3 : -9), ey + (a.sy >= 0 ? 9 : -3));
    });

    // 3. Bottom-right navigation hint
    const navHint = "Drag: orbit · Right/Shift-drag: pan · Scroll: zoom · Double-click: reset";
    ctx.font = "10px IBM Plex Sans, sans-serif";
    ctx.fillStyle = theme === "dark" ? "rgba(226,232,240,0.68)" : "rgba(30,41,59,0.68)";
    const nw = ctx.measureText(navHint).width;
    ctx.fillText(navHint, Math.max(84, w - nw - 12), h - 10);

    // 4. Right vertical scientific colorbar (Flux, Stress, or Enclosed Void Volume)
    const cb = this.lastStats.colorbar;
    if (cb) {
      const bx = w - 58, by = 48, bw = 11, bh = Math.min(180, h - 110);
      ctx.fillStyle = pillBg;
      ctx.fillRect(bx - 10, by - 22, 62, bh + 40);
      ctx.strokeStyle = pillBorder;
      ctx.strokeRect(bx - 10, by - 22, 62, bh + 40);

      const rgb = [0, 0, 0];
      for (let py = 0; py < bh; py++) {
        samplePalette(cb.stops, 1.0 - py / bh, rgb, 0);
        ctx.fillStyle = `rgb(${Math.round(rgb[0] * 255)},${Math.round(rgb[1] * 255)},${Math.round(rgb[2] * 255)})`;
        ctx.fillRect(bx, by + py, bw, 1.5);
      }
      ctx.strokeStyle = pillBorder;
      ctx.strokeRect(bx, by, bw, bh);

      ctx.font = "600 9.5px IBM Plex Mono, monospace";
      ctx.fillStyle = fg;
      ctx.fillText(cb.title, bx - 6, by - 8);
      const fmtV = (v) => (v >= 100 ? v.toFixed(0) : (v >= 10 ? v.toFixed(1) : v.toFixed(2)));
      ctx.font = "9.5px IBM Plex Mono, monospace";
      ctx.fillText(fmtV(cb.max), bx + bw + 4, by + 8);
      ctx.fillText(fmtV(cb.min), bx + bw + 4, by + bh);
    }

    // 5. Empty-surface / narrow-clip / unconverged diagnostic banner (MSc Table 5 Heuristic 3)
    const emptyMsg = this._activeClipEmpty
      ? "No surface inside current X/Y/Z clip range — widen clip sliders or click Reset cuts"
      : this.lastStats.emptyReason;
    if (emptyMsg) {
      ctx.font = "600 12px IBM Plex Sans, sans-serif";
      const mw = Math.min(w - 36, ctx.measureText(emptyMsg).width + 28);
      const mx = 0.5 * (w - mw), my = 0.5 * h - 18;
      ctx.fillStyle = pillBg;
      ctx.fillRect(mx, my, mw, 36);
      ctx.strokeStyle = "#F59E0B";
      ctx.lineWidth = 1.4;
      ctx.strokeRect(mx, my, mw, 36);
      ctx.fillStyle = fg;
      ctx.fillText(emptyMsg, mx + 14, my + 22);
    }

    ctx.restore();
  }

  exportCompositePngDataUrl() {
    const out = document.createElement("canvas");
    out.width = this.glCanvas.width;
    out.height = this.glCanvas.height;
    const c = out.getContext("2d");
    if (this.webglOk) {
      this._renderFrame();
      c.drawImage(this.glCanvas, 0, 0, out.width, out.height);
    }
    if (this.hudCanvas) {
      c.drawImage(this.hudCanvas, 0, 0, out.width, out.height);
    }
    return out.toDataURL("image/png");
  }

  exportCurrentStlBytes(label = "OpenImpala-Hub v0.7.0") {
    const iso = this.lastExportableIso;
    if (!iso || !iso.triangleCount) return null;
    return encodeBinaryStl(iso.positions, iso.indices, `${label} (units: um)`);
  }
}

let singletonStage = null;

export function getOrCreate3DStage(glCanvas, hudCanvas) {
  if (!singletonStage && glCanvas) {
    singletonStage = new Scientific3DStage(glCanvas, hudCanvas);
  }
  return singletonStage;
}

export function renderVolume3D(glCanvas, run, opts = {}) {
  const hudCanvas = opts.hudCanvas || document.getElementById("canvas-3d-hud");
  const stage = getOrCreate3DStage(glCanvas, hudCanvas);
  return stage.updateAndRender({ ...opts, run });
}
