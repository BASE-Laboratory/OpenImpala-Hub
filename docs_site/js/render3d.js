/**
 * Hardware-Accelerated WebGL2 (`three.js` + `OrbitControls` + `Data3DTexture` `GLSL3`)
 * Scientific 3D Workbench Renderer with Automatic Software Fallback (`render3d_fallback.js`).
 *
 * Supports dual display representations across calibrated `[Lx, Ly, Lz] µm` domains:
 * - `repr3d === "surface"` (default, fast): Marching Cubes triangulated surfaces & `.STL` export.
 * - `repr3d === "volume"`: Direct GPU 3D-texture Beer–Lambert / MIP volumetric ray-marching
 *   honoring dual-ended `X/Y/Z` clip boxes, cylindrical `r/R` rim cutoff, and `Ortho` / `Persp` cameras.
 * - In `mode3d === "flux"`, supports `fluxDisplay`:
 *   `"streamlines"` (discrete `RT0` `-D∇φ` tubes), `"field"` (full 3D volumetric `|J/J₀|` field +
 *   low-flux cutoff + smoked-glass solid silhouette), or `"both"` (3D flux field + streamlines).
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
} from "./marching_cubes.js?v=0.7.2";
import { renderVolume3D as renderVolume3DFallback } from "./render3d_fallback.js?v=0.7.2";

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

const VOLUME_VERT_GLSL3 = /* glsl */ `
out vec3 vWorldPos;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const VOLUME_FRAG_GLSL3 = /* glsl */ `
precision highp float;
precision highp sampler3D;

in vec3 vWorldPos;
out vec4 fragColor;

uniform sampler3D uVolTex;
uniform vec3 uDomainSize;
uniform vec3 uTexDim;
uniform vec3 uClipMin;
uniform vec3 uClipMax;
uniform vec3 uCamPos;
uniform vec3 uCamDir;
uniform int uIsOrtho;
uniform int uVolMode;      // 0: threshold XCT, 1: solid/binder, 2: flux field, 3: pore clusters, 4: SMS stress
uniform int uVolStyle;     // 0: windowed threshold, 1: full X-ray attenuation, 2: MIP
uniform float uThrNorm;
uniform float uBandNorm;
uniform int uInvert;
uniform float uOpacity;
uniform float uGhostOpacity;
uniform float uFluxCutoff;
uniform int uShowThrough;
uniform int uShowBoundary;
uniform int uUseRim;
uniform vec2 uCircleCenter;
uniform float uRimRadSq;
uniform float uRefStep;

vec3 palViridis(float t) {
  float u = clamp(t, 0.0, 1.0) * 4.0;
  int idx = min(3, int(floor(u)));
  float f = u - float(idx);
  vec3 c0 = idx == 0 ? vec3(0.267, 0.005, 0.329) : (idx == 1 ? vec3(0.230, 0.322, 0.546) : (idx == 2 ? vec3(0.128, 0.567, 0.551) : vec3(0.369, 0.789, 0.383)));
  vec3 c1 = idx == 0 ? vec3(0.230, 0.322, 0.546) : (idx == 1 ? vec3(0.128, 0.567, 0.551) : (idx == 2 ? vec3(0.369, 0.789, 0.383) : vec3(0.993, 0.906, 0.144)));
  return mix(c0, c1, f);
}

vec3 palInferno(float t) {
  float u = clamp(t, 0.0, 1.0) * 4.0;
  int idx = min(3, int(floor(u)));
  float f = u - float(idx);
  vec3 c0 = idx == 0 ? vec3(0.080, 0.044, 0.212) : (idx == 1 ? vec3(0.388, 0.082, 0.431) : (idx == 2 ? vec3(0.735, 0.216, 0.330) : vec3(0.965, 0.553, 0.149)));
  vec3 c1 = idx == 0 ? vec3(0.388, 0.082, 0.431) : (idx == 1 ? vec3(0.735, 0.216, 0.330) : (idx == 2 ? vec3(0.965, 0.553, 0.149) : vec3(0.988, 0.998, 0.645)));
  return mix(c0, c1, f);
}

vec3 palMagma(float t) {
  float u = clamp(t, 0.0, 1.0) * 4.0;
  int idx = min(3, int(floor(u)));
  float f = u - float(idx);
  vec3 c0 = idx == 0 ? vec3(0.145, 0.071, 0.333) : (idx == 1 ? vec3(0.447, 0.122, 0.506) : (idx == 2 ? vec3(0.765, 0.235, 0.455) : vec3(0.973, 0.533, 0.380)));
  vec3 c1 = idx == 0 ? vec3(0.447, 0.122, 0.506) : (idx == 1 ? vec3(0.765, 0.235, 0.455) : (idx == 2 ? vec3(0.973, 0.533, 0.380) : vec3(0.988, 0.953, 0.745)));
  return mix(c0, c1, f);
}

vec3 sampleGradNormal(vec3 uvw, int chan) {
  vec3 du = 1.0 / max(uTexDim, vec3(2.0));
  float xp = chan == 1 ? texture(uVolTex, uvw + vec3(du.x, 0.0, 0.0)).g : texture(uVolTex, uvw + vec3(du.x, 0.0, 0.0)).r;
  float xm = chan == 1 ? texture(uVolTex, uvw - vec3(du.x, 0.0, 0.0)).g : texture(uVolTex, uvw - vec3(du.x, 0.0, 0.0)).r;
  float yp = chan == 1 ? texture(uVolTex, uvw + vec3(0.0, du.y, 0.0)).g : texture(uVolTex, uvw + vec3(0.0, du.y, 0.0)).r;
  float ym = chan == 1 ? texture(uVolTex, uvw - vec3(0.0, du.y, 0.0)).g : texture(uVolTex, uvw - vec3(0.0, du.y, 0.0)).r;
  float zp = chan == 1 ? texture(uVolTex, uvw + vec3(0.0, 0.0, du.z)).g : texture(uVolTex, uvw + vec3(0.0, 0.0, du.z)).r;
  float zm = chan == 1 ? texture(uVolTex, uvw - vec3(0.0, 0.0, du.z)).g : texture(uVolTex, uvw - vec3(0.0, 0.0, du.z)).r;
  vec3 g = vec3(xm - xp, ym - yp, zm - zp);
  float gl = length(g);
  return gl > 1e-4 ? (g / gl) : vec3(0.0, 0.0, 1.0);
}

float shadeLit(vec3 N, vec3 V) {
  vec3 L1 = normalize(vec3(0.52, -0.62, 0.72));
  vec3 L2 = normalize(vec3(-0.65, 0.58, -0.36));
  float d1 = abs(dot(N, L1));
  float d2 = max(0.0, dot(N, L2));
  vec3 H = normalize(L1 + V);
  float spec = pow(max(0.0, abs(dot(N, H))), 18.0) * 0.18;
  return 0.42 + 0.48 * d1 + 0.16 * d2 + spec;
}

void main() {
  float diag = length(uDomainSize);
  vec3 rayDir;
  vec3 rayOrigin;
  if (uIsOrtho == 1) {
    rayDir = normalize(uCamDir);
    rayOrigin = vWorldPos - rayDir * (diag * 4.0);
  } else {
    vec3 diff = vWorldPos - uCamPos;
    float dl = length(diff);
    if (dl < 1e-6) discard;
    rayDir = diff / dl;
    rayOrigin = uCamPos;
  }

  vec3 safeDir = vec3(
    abs(rayDir.x) < 1e-7 ? (rayDir.x >= 0.0 ? 1e-7 : -1e-7) : rayDir.x,
    abs(rayDir.y) < 1e-7 ? (rayDir.y >= 0.0 ? 1e-7 : -1e-7) : rayDir.y,
    abs(rayDir.z) < 1e-7 ? (rayDir.z >= 0.0 ? 1e-7 : -1e-7) : rayDir.z
  );
  vec3 invDir = 1.0 / safeDir;
  vec3 t0s = (uClipMin - rayOrigin) * invDir;
  vec3 t1s = (uClipMax - rayOrigin) * invDir;
  vec3 tSm = min(t0s, t1s);
  vec3 tBg = max(t0s, t1s);
  float tNear = max(max(tSm.x, tSm.y), tSm.z);
  float tFar = min(min(tBg.x, tBg.y), tBg.z);
  if (uIsOrtho == 0) {
    tNear = max(tNear, 0.0);
  }
  if (tFar <= tNear) discard;

  float span = tFar - tNear;
  float baseDt = max(uRefStep * 0.62, diag / 185.0);
  int nSteps = clamp(int(ceil(span / baseDt)), 16, 224);
  float dt = span / float(nSteps);
  float stepRatio = dt / max(1e-4, uRefStep);

  // Interleaved gradient noise ray-start jitter (eliminates wood-grain slicing rings)
  float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  float t = tNear + jitter * dt;
  vec3 V = -rayDir;

  vec3 accumCol = vec3(0.0);
  float accumAlpha = 0.0;
  float mipMax = 0.0;
  float mipRaw = 0.0;

  for (int step = 0; step < 224; step++) {
    if (step >= nSteps) break;
    vec3 p = rayOrigin + t * rayDir;
    t += dt;

    if (uUseRim == 1) {
      vec2 dxy = p.xy - uCircleCenter;
      if (dot(dxy, dxy) > uRimRadSq) continue;
    }

    vec3 uvw = clamp(p / uDomainSize, vec3(0.001), vec3(0.999));

    if (uVolMode == 0 && uVolStyle == 2) {
      float rawS = texture(uVolTex, uvw).r;
      float eff = uInvert == 1 ? (1.0 - rawS) : rawS;
      if (eff > mipMax) {
        mipMax = eff;
        mipRaw = rawS;
      }
      continue;
    }

    vec3 sampleCol = vec3(0.0);
    float sigma = 0.0;

    if (uVolMode == 0) {
      float s = texture(uVolTex, uvw).r;
      if (uVolStyle == 1) {
        // Full 3D X-ray greyscale attenuation cloud across [0..255]
        float val = clamp((s - 0.06) / 0.90, 0.0, 1.0);
        if (val > 0.02) {
          vec3 N = sampleGradNormal(uvw, 0);
          float lit = shadeLit(N, V);
          vec3 baseGray = vec3(0.76, 0.83, 0.92) * (0.35 + 0.72 * s) * lit;
          float inBand = 1.0 - smoothstep(uBandNorm * 0.75, uBandNorm * 1.25 + 0.006, abs(s - uThrNorm));
          sampleCol = mix(baseGray, vec3(0.98, 0.76, 0.18) * lit, inBand * 0.55);
          sigma = pow(val, 1.45) * 1.65 * uOpacity;
        }
      } else {
        // Windowed 3D volume around live Threshold T (+ subtle raw X-ray context haze)
        float signedD = uInvert == 1 ? (uThrNorm - s) : (s - uThrNorm);
        if (signedD > -0.02) {
          float w = smoothstep(-0.02, 0.035, signedD);
          vec3 N = sampleGradNormal(uvw, 0);
          float lit = shadeLit(N, V);
          vec3 baseTint = uInvert == 1 ? vec3(0.28, 0.76, 0.96) : vec3(0.72, 0.80, 0.90);
          vec3 litCol = baseTint * (0.52 + 0.52 * s) * lit;
          float inBand = 1.0 - smoothstep(uBandNorm * 0.7, uBandNorm * 1.15 + 0.005, abs(s - uThrNorm));
          sampleCol = mix(litCol, vec3(0.98, 0.75, 0.16) * lit, inBand * 0.45);
          sigma = w * (1.8 + 2.4 * s) * uOpacity;
        } else if (s > 0.14) {
          sampleCol = vec3(0.45, 0.52, 0.62) * s;
          sigma = (s - 0.14) * 0.08 * uOpacity;
        }
      }
    } else if (uVolMode == 1) {
      // Full 3D Voxel Solid & Binder Volume
      vec4 tx = texture(uVolTex, uvw);
      float tot = clamp(tx.r + tx.g, 0.0, 1.0);
      if (tot > 0.06) {
        vec3 N = sampleGradNormal(uvw, 0);
        float lit = shadeLit(N, V);
        float bFrac = tx.g / max(1e-4, tx.r + tx.g);
        vec3 activeCol = vec3(0.60, 0.69, 0.80) * (0.72 + 0.32 * tx.b);
        vec3 binderCol = vec3(0.88, 0.50, 0.08);
        sampleCol = mix(activeCol, binderCol, bFrac) * lit;
        sigma = tot * 3.4 * uOpacity;
      }
    } else if (uVolMode == 2) {
      // Full 3D Diffusive Flux Field |J / J0| + Smoked-Glass Solid Silhouette
      vec4 tx = texture(uVolTex, uvw);
      if (tx.g < 0.48) {
        float fNorm = tx.r;
        if (fNorm > uFluxCutoff) {
          float u = clamp((fNorm - uFluxCutoff) / max(0.05, 1.0 - uFluxCutoff), 0.0, 1.0);
          sampleCol = palViridis(fNorm) * (0.88 + 0.30 * u);
          sigma = (0.18 * u + 1.85 * u * u) * uOpacity;
        }
      } else if (uGhostOpacity > 0.015) {
        vec3 N = sampleGradNormal(uvw, 1);
        float fres = 0.35 + 0.65 * pow(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 1.4);
        sampleCol = vec3(0.56, 0.65, 0.76) * fres;
        sigma = tx.g * 0.65 * uGhostOpacity;
      }
    } else if (uVolMode == 3) {
      // 3-Category Pore & Void Clusters (exact texelFetch prevents trilinear label bleeding!)
      ivec3 ijk = ivec3(clamp(floor(uvw * uTexDim), vec3(0.0), uTexDim - 1.0));
      vec4 tc = texelFetch(uVolTex, ijk, 0);
      int cls = int(round(tc.r * 3.0));
      if (cls == 3) {
        sampleCol = palMagma(tc.g) * 1.08;
        sigma = 3.2 * uOpacity;
      } else if (cls == 2 && uShowBoundary == 1) {
        sampleCol = vec3(0.96, 0.62, 0.05);
        sigma = 0.95 * uOpacity;
      } else if (cls == 1 && uShowThrough == 1) {
        sampleCol = vec3(0.06, 0.65, 0.91);
        sigma = 0.52 * uOpacity;
      } else if (tc.b > 0.5 && uGhostOpacity > 0.015) {
        sampleCol = vec3(0.50, 0.58, 0.68);
        sigma = 0.38 * uGhostOpacity;
      }
    } else if (uVolMode == 4) {
      // Full 3D SMS von Mises Stress Field sigma_vM [MPa]
      vec4 tx = texture(uVolTex, uvw);
      if (tx.g > 0.25) {
        vec3 N = sampleGradNormal(uvw, 1);
        float lit = 0.58 + 0.46 * shadeLit(N, V);
        sampleCol = palInferno(tx.r) * lit;
        sigma = tx.g * (0.28 + 2.65 * pow(tx.r, 1.35)) * uOpacity;
      }
    }

    if (sigma > 1e-4) {
      float stepAlpha = 1.0 - exp(-sigma * stepRatio);
      accumCol += (1.0 - accumAlpha) * sampleCol * stepAlpha;
      accumAlpha += (1.0 - accumAlpha) * stepAlpha;
      if (accumAlpha > 0.985) break;
    }
  }

  if (uVolMode == 0 && uVolStyle == 2) {
    if (mipMax <= 0.02) discard;
    float thrEff = uInvert == 1 ? (1.0 - uThrNorm) : uThrNorm;
    vec3 gCol = vec3(mipRaw * 0.92, mipRaw * 0.95, mipRaw);
    float above = smoothstep(thrEff - 0.02, thrEff + 0.04, mipMax);
    vec3 hiCol = mix(vec3(0.32, 0.75, 0.98), vec3(0.99, 0.86, 0.32), clamp((mipMax - thrEff) / max(0.1, 1.0 - thrEff), 0.0, 1.0));
    vec3 outMip = mix(gCol, hiCol, above * 0.62);
    float aMip = clamp(pow(mipMax, 0.85) * 1.08 * uOpacity, 0.0, 0.98);
    fragColor = vec4(outMip, aMip);
    return;
  }

  if (accumAlpha <= 0.004) discard;
  fragColor = vec4(accumCol / max(1e-5, accumAlpha), accumAlpha);
}
`;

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

function computeFluxRobustMax(run) {
  if (!run || !run.flux || !run.phase) return 1.8;
  const poreVals = [];
  const stride = Math.max(1, Math.floor(run.flux.length / 16000));
  for (let i = 0; i < run.flux.length; i += stride) {
    if (run.phase[i] === 0 && run.flux[i] > 1e-4) poreVals.push(run.flux[i]);
  }
  if (!poreVals.length) return 1.8;
  poreVals.sort((a, b) => a - b);
  return Math.max(1.0, poreVals[Math.floor(poreVals.length * 0.985)]);
}

class Scientific3DStage {
  constructor(glCanvas, hudCanvas) {
    this.glCanvas = glCanvas;
    this.hudCanvas = hudCanvas;
    this.webglOk = false;
    this.webgl2Ok = false;
    this.renderer = null;
    this.scene = null;
    this.perspCam = null;
    this.orthoCam = null;
    this.activeCam = null;
    this.controls = null;
    this.useOrtho = false;

    this.rootGroup = null;
    this.volumeGroup = null;
    this.meshGroup = null;
    this.boxGroup = null;
    this.sliceGroup = null;

    this.volMesh = null;
    this.volMat = null;
    this.volTex = null;
    this.lastVolTexSig = "";
    this.volMeta = { fMax: 1.8, sMax: 1.0, minLv: 0, maxLv: 2, keptEnclosedVox: 0, clusterSummary: null };

    this.clipPlanes = [
      new THREE.Plane(new THREE.Vector3(1, 0, 0), 0),
      new THREE.Plane(new THREE.Vector3(-1, 0, 0), 100),
      new THREE.Plane(new THREE.Vector3(0, 1, 0), 0),
      new THREE.Plane(new THREE.Vector3(0, -1, 0), 100),
      new THREE.Plane(new THREE.Vector3(0, 0, 1), 0),
      new THREE.Plane(new THREE.Vector3(0, 0, -1), 100)
    ];

    this.lastMeshSignature = "";
    this.lastBoxSignature = "";
    this.lastSliceSignature = "";
    this.lastExportableIso = null;
    this.lastRenderOpts = null;
    this.lastDomainDimsUm = [100, 100, 100];
    this.lastStats = {
      triangleCount: 0,
      vertexCount: 0,
      voxelCount: 0,
      isVolumetric: false,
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
      this.webgl2Ok = Boolean(this.renderer.capabilities?.isWebGL2);

      this.scene = new THREE.Scene();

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
      this.boxGroup = new THREE.Group();
      this.volumeGroup = new THREE.Group();
      this.meshGroup = new THREE.Group();
      this.sliceGroup = new THREE.Group();
      this.rootGroup.add(this.boxGroup);
      this.rootGroup.add(this.volumeGroup);
      this.rootGroup.add(this.meshGroup);
      this.rootGroup.add(this.sliceGroup);
      this.scene.add(this.rootGroup);

      if (this.webgl2Ok) {
        this._initVolumeRaycasterMesh();
      }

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

  _initVolumeRaycasterMesh() {
    const dummyData = new Uint8Array(8 * 4);
    this.volTex = new THREE.Data3DTexture(dummyData, 2, 2, 2);
    this.volTex.format = THREE.RGBAFormat;
    this.volTex.type = THREE.UnsignedByteType;
    this.volTex.minFilter = THREE.LinearFilter;
    this.volTex.magFilter = THREE.LinearFilter;
    this.volTex.wrapS = THREE.ClampToEdgeWrapping;
    this.volTex.wrapT = THREE.ClampToEdgeWrapping;
    this.volTex.wrapR = THREE.ClampToEdgeWrapping;
    this.volTex.unpackAlignment = 1;
    this.volTex.needsUpdate = true;

    this.volMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: VOLUME_VERT_GLSL3,
      fragmentShader: VOLUME_FRAG_GLSL3,
      side: THREE.BackSide,
      transparent: true,
      depthWrite: false,
      depthTest: false,
      uniforms: {
        uVolTex: { value: this.volTex },
        uDomainSize: { value: new THREE.Vector3(100, 100, 100) },
        uTexDim: { value: new THREE.Vector3(2, 2, 2) },
        uClipMin: { value: new THREE.Vector3(0, 0, 0) },
        uClipMax: { value: new THREE.Vector3(100, 100, 100) },
        uCamPos: { value: new THREE.Vector3(200, -200, 200) },
        uCamDir: { value: new THREE.Vector3(-1, 1, -1).normalize() },
        uIsOrtho: { value: 0 },
        uVolMode: { value: 0 },
        uVolStyle: { value: 0 },
        uThrNorm: { value: 0.5 },
        uBandNorm: { value: 10 / 255 },
        uInvert: { value: 0 },
        uOpacity: { value: 0.95 },
        uGhostOpacity: { value: 0.22 },
        uFluxCutoff: { value: 0.15 },
        uShowThrough: { value: 1 },
        uShowBoundary: { value: 0 },
        uUseRim: { value: 0 },
        uCircleCenter: { value: new THREE.Vector2(50, 50) },
        uRimRadSq: { value: 1e12 },
        uRefStep: { value: 1.5 }
      }
    });

    const unitBox = new THREE.BoxGeometry(1, 1, 1);
    this.volMesh = new THREE.Mesh(unitBox, this.volMat);
    this.volMesh.visible = false;
    this.volMesh.renderOrder = 1;
    this.volMesh.frustumCulled = false;
    this.volumeGroup.add(this.volMesh);
  }

  _ensureVolumeTexture3D({ srcTag, mode3d, useRawSource, run, rawVol3d, nz, ny, nx, voxUm, minClusterUm3 }) {
    if (!this.webgl2Ok || !this.volMat) return;
    const sig = `${srcTag}|vm_${mode3d}|mc_${mode3d === "pores" ? minClusterUm3.toFixed(2) : "0"}`;
    if (sig === this.lastVolTexSig) return;
    this.lastVolTexSig = sig;

    const nVox = nz * ny * nx;
    const rgba = new Uint8Array(nVox * 4);

    if (mode3d === "threshold") {
      const scalarVol = useRawSource
        ? rawVol3d.rawVol
        : (run?.rawVol || Uint8Array.from(run?.phase || [], (p) => (p > 0 ? 210 : 35)));
      for (let i = 0; i < nVox; i++) {
        const v = scalarVol[i];
        const o = i * 4;
        rgba[o] = v;
        rgba[o + 1] = v;
        rgba[o + 2] = v;
        rgba[o + 3] = 255;
      }
    } else if (mode3d === "solid" && run) {
      const raw = run.rawVol;
      for (let i = 0; i < nVox; i++) {
        const p = run.phase[i];
        const o = i * 4;
        rgba[o] = p === 1 ? 255 : 0;
        rgba[o + 1] = p === 2 ? 255 : 0;
        rgba[o + 2] = raw ? raw[i] : (p > 0 ? 210 : 30);
        rgba[o + 3] = 255;
      }
    } else if (mode3d === "flux" && run) {
      const fMax = computeFluxRobustMax(run);
      this.volMeta.fMax = fMax;
      const flux = run.flux;
      for (let i = 0; i < nVox; i++) {
        const p = run.phase[i];
        const o = i * 4;
        if (p === 0 && flux) {
          rgba[o] = Math.max(0, Math.min(255, Math.round((flux[i] / fMax) * 255)));
          rgba[o + 1] = 0;
        } else {
          rgba[o] = 0;
          rgba[o + 1] = p > 0 ? 255 : 0;
        }
        rgba[o + 2] = 0;
        rgba[o + 3] = 255;
      }
    } else if (mode3d === "pores" && run) {
      const cl = labelPoreClusters3D(run.phase, nz, ny, nx, voxUm);
      this.volMeta.clusterSummary = cl;
      let minLv = Infinity, maxLv = -Infinity, keptEnc = 0;
      for (let i = 0; i < nVox; i++) {
        if (cl.categoryVol[i] === CLUSTER_ENCLOSED_VOID && cl.clusterVolumeUm3[i] >= minClusterUm3) {
          keptEnc++;
          const lv = Math.log10(Math.max(1e-3, cl.clusterVolumeUm3[i]));
          if (lv < minLv) minLv = lv;
          if (lv > maxLv) maxLv = lv;
        }
      }
      if (!Number.isFinite(minLv)) { minLv = 0; maxLv = 2; }
      if (maxLv - minLv < 0.3) maxLv = minLv + 0.5;
      this.volMeta.minLv = minLv;
      this.volMeta.maxLv = maxLv;
      this.volMeta.keptEnclosedVox = keptEnc;
      const lvSpan = Math.max(1e-6, maxLv - minLv);

      for (let i = 0; i < nVox; i++) {
        const o = i * 4;
        const cat = cl.categoryVol[i];
        if (cat === CLUSTER_ENCLOSED_VOID && cl.clusterVolumeUm3[i] >= minClusterUm3) {
          rgba[o] = 255; // class 3
          const lv = Math.log10(Math.max(1e-3, cl.clusterVolumeUm3[i]));
          rgba[o + 1] = Math.max(0, Math.min(255, Math.round(((lv - minLv) / lvSpan) * 255)));
          rgba[o + 2] = 0;
        } else if (cat === CLUSTER_BOUNDARY_TRUNCATED) {
          rgba[o] = 170; // class 2
          rgba[o + 1] = 0;
          rgba[o + 2] = 0;
        } else if (cat === CLUSTER_THROUGH) {
          rgba[o] = 85;  // class 1
          rgba[o + 1] = 0;
          rgba[o + 2] = 0;
        } else {
          rgba[o] = 0;
          rgba[o + 1] = 0;
          rgba[o + 2] = run.phase[i] > 0 ? 255 : 0;
        }
        rgba[o + 3] = 255;
      }
    } else if (mode3d === "stress" && run?.mechanics?.vmMpa) {
      const sMax = Math.max(0.05, run.mechanics.peakVonMisesMpa || 1.0);
      this.volMeta.sMax = sMax;
      const vm = run.mechanics.vmMpa;
      for (let i = 0; i < nVox; i++) {
        const p = run.phase[i];
        const o = i * 4;
        if (p > 0) {
          rgba[o] = Math.max(0, Math.min(255, Math.round((vm[i] / sMax) * 255)));
          rgba[o + 1] = 255;
        } else {
          rgba[o] = 0;
          rgba[o + 1] = 0;
        }
        rgba[o + 2] = 0;
        rgba[o + 3] = 255;
      }
    }

    if (this.volTex) this.volTex.dispose();
    const tex = new THREE.Data3DTexture(rgba, nx, ny, nz);
    tex.format = THREE.RGBAFormat;
    tex.type = THREE.UnsignedByteType;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.wrapR = THREE.ClampToEdgeWrapping;
    tex.unpackAlignment = 1;
    tex.needsUpdate = true;
    this.volTex = tex;
    this.volMat.uniforms.uVolTex.value = tex;
    this.volMat.uniforms.uTexDim.value.set(nx, ny, nz);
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
    mesh.renderOrder = 3;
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
      repr3d = "surface",         // "surface" | "volume"
      volStyle = "windowed",      // "windowed" | "xray" | "mip"
      fluxDisplay = "streamlines",// "streamlines" | "field" | "both"
      fluxCutoff = 0.15,          // 0.0 .. 0.85
      bandDelta = 10,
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

    this.lastRenderOpts = opts;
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
          fluxCutoffPct: Math.round(fluxCutoff * 100),
          solidGhostPct: Math.round(solidGhost * 100)
        });
      }
      return { isOpenCube: false, voxelCount: 0, fallback: true };
    }

    this.glCanvas.classList.remove("hidden");
    this.hudCanvas.style.pointerEvents = "none";
    this.renderer.setClearColor(theme === "dark" ? 0x0b111b : 0xf3f6fa, 1.0);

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

    const circleUm = useRawSource
      ? rawVol3d.circleUm
      : (run?.circleUm || { cxUm: 0.5 * Lx, cyUm: 0.5 * Ly, rUm: 0.5 * Math.min(Lx, Ly) });

    const srcTag = useRawSource
      ? `raw_${rawVol3d.dsKey}_${nx}x${ny}x${nz}_${rawVol3d.bounds.x0}_${rawVol3d.bounds.y0}_${rawVol3d.bounds.z0}`
      : `run_${run?.id || "none"}_${run?.mechanics ? "sms1" : "sms0"}`;

    const wantVolumetric = this.webgl2Ok && (
      mode3d === "flux"
        ? (fluxDisplay === "field" || fluxDisplay === "both")
        : (repr3d === "volume")
    );
    const wantStreamlines = mode3d === "flux" && (fluxDisplay === "streamlines" || fluxDisplay === "both" || !this.webgl2Ok);
    const wantSurfaceMesh = !wantVolumetric || wantStreamlines;

    // 1. Update GPU 3D-Texture Volumetric Ray-Caster when active
    if (this.volMesh && this.volMat) {
      const canRenderVolume = (mode3d === "threshold" && (useRawSource || run))
        || (mode3d !== "threshold" && run && (mode3d !== "stress" || run.mechanics?.vmMpa));
      this.volMesh.visible = Boolean(wantVolumetric && canRenderVolume);

      if (this.volMesh.visible) {
        this._ensureVolumeTexture3D({
          srcTag, mode3d, useRawSource, run, rawVol3d, nz, ny, nx, voxUm, minClusterUm3
        });
        this.volMesh.scale.set(Lx, Ly, Lz);
        this.volMesh.position.set(0.5 * Lx, 0.5 * Ly, 0.5 * Lz);
        this.volMesh.updateMatrixWorld();

        const u = this.volMat.uniforms;
        u.uDomainSize.value.set(Lx, Ly, Lz);
        u.uClipMin.value.set(xLo, yLo, zLo);
        u.uClipMax.value.set(xHi, yHi, zHi);
        const modeIdxMap = { threshold: 0, solid: 1, flux: 2, pores: 3, stress: 4 };
        u.uVolMode.value = modeIdxMap[mode3d] ?? 0;
        u.uVolStyle.value = volStyle === "mip" ? 2 : (volStyle === "xray" ? 1 : 0);
        u.uThrNorm.value = Math.max(0.0, Math.min(1.0, threshold / 255.0));
        u.uBandNorm.value = Math.max(0.005, bandDelta / 255.0);
        u.uInvert.value = invert ? 1 : 0;
        u.uOpacity.value = opacity;
        u.uGhostOpacity.value = solidGhost;
        u.uFluxCutoff.value = fluxCutoff;
        u.uShowThrough.value = showThroughPores ? 1 : 0;
        u.uShowBoundary.value = showBoundaryPores ? 1 : 0;
        const useRim = circleUm && rimCutoff < 0.9999 && circleUm.rUm > 0;
        u.uUseRim.value = useRim ? 1 : 0;
        if (useRim) {
          u.uCircleCenter.value.set(circleUm.cxUm, circleUm.cyUm);
          u.uRimRadSq.value = Math.pow(rimCutoff * circleUm.rUm, 2);
        }
        u.uRefStep.value = Math.max(0.05, voxUm * 1.4);
      }
    }

    // 2. Build or clear triangulated surface / streamline meshes
    if (!wantSurfaceMesh) {
      if (this.meshGroup.children.length) {
        disposeObject3D(this.meshGroup);
        this.meshGroup.clear();
      }
      this.lastMeshSignature = "";
      this._populateVolumetricStats({
        mode3d, useRawSource, run, nz, ny, nx, minClusterUm3, showThroughPores, showBoundaryPores
      });
    } else {
      const meshSig = [
        srcTag,
        mode3d,
        wantVolumetric ? "vol+lines" : "surf",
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
          skipGhostMesh: wantVolumetric && mode3d === "flux",
          showThroughPores,
          showBoundaryPores,
          minClusterUm3
        });
      }
      this._applyOpacityOnly(opacity, solidGhost);
    }

    this.lastStats.isVolumetric = Boolean(wantVolumetric);
    this.lastStats.voxelCount = nz * ny * nx;

    const clipNarrowEmpty = (xHi - xLo < voxUm * 0.9) || (yHi - yLo < voxUm * 0.9) || (zHi - zLo < voxUm * 0.9);
    this._activeClipEmpty = clipNarrowEmpty;

    this._renderFrame(theme);
    return {
      isOpenCube: Boolean(run && run.porosity >= 0.999 && !useRawSource),
      isVolumetric: Boolean(wantVolumetric),
      voxelCount: nz * ny * nx,
      triangleCount: this.lastStats.triangleCount,
      ssaMeshInvUm: this.lastStats.ssaMeshInvUm,
      clusterSummary: this.lastStats.clusterSummary,
      streamlineSummary: this.lastStats.streamlineSummary,
      emptyReason: clipNarrowEmpty ? "No data inside current X/Y/Z clip range" : this.lastStats.emptyReason
    };
  }

  _populateVolumetricStats({ mode3d, useRawSource, run, nz, ny, nx, minClusterUm3, showThroughPores, showBoundaryPores }) {
    this.lastStats = {
      triangleCount: 0,
      vertexCount: 0,
      voxelCount: nz * ny * nx,
      isVolumetric: true,
      ssaMeshInvUm: useRawSource ? 0 : (run?.ssaMeshInvUm ?? run?.ssaInvUm ?? 0),
      emptyReason: null,
      colorbar: null,
      clusterSummary: null,
      streamlineSummary: null
    };
    if (mode3d !== "threshold" && !run) {
      this.lastStats.emptyReason = "Select or solve a 3D sample to view physics fields";
      return;
    }
    if (mode3d === "flux" && run) {
      if ((run.fluxMismatchZ || 0) > 3.0e-3) {
        this.lastStats.emptyReason = `Potential unconverged (|ΔJ/J| = ${(run.fluxMismatchZ * 100).toFixed(2)}%)`;
        return;
      }
      this.lastStats.colorbar = {
        stops: VIRIDIS_STOPS,
        min: 0.0,
        max: this.volMeta.fMax || 1.8,
        title: "|J / J₀|"
      };
    } else if (mode3d === "pores" && run) {
      const cl = this.volMeta.clusterSummary;
      this.lastStats.clusterSummary = cl;
      if (this.volMeta.keptEnclosedVox > 0) {
        this.lastStats.colorbar = {
          stops: MAGMA_STOPS,
          min: Math.pow(10, this.volMeta.minLv),
          max: Math.pow(10, this.volMeta.maxLv),
          isLog: true,
          title: "Void [µm³]"
        };
      } else if (!showThroughPores && !showBoundaryPores) {
        this.lastStats.emptyReason = `0 strictly enclosed internal voids >= ${minClusterUm3.toFixed(1)} µm³`;
      }
    } else if (mode3d === "stress") {
      if (!run?.mechanics?.vmMpa) {
        this.lastStats.emptyReason = "Solving 3D SMS staggered-MAC linear elasticity...";
        return;
      }
      this.lastStats.colorbar = {
        stops: INFERNO_STOPS,
        min: 0.0,
        max: this.volMeta.sMax || Math.max(0.05, run.mechanics.peakVonMisesMpa || 1.0),
        title: "σ_vM [MPa]"
      };
    }
  }

  _rebuildSceneGeometry(cfg) {
    const {
      mode3d, useRawSource, run, rawVol3d,
      nz, ny, nx, voxUm, Lx, Ly, Lz,
      threshold, invert, rimCutoff,
      streamlineCount, skipGhostMesh = false,
      showThroughPores, showBoundaryPores, minClusterUm3
    } = cfg;

    disposeObject3D(this.meshGroup);
    this.meshGroup.clear();
    this.lastExportableIso = null;
    this.lastStats = {
      triangleCount: 0,
      vertexCount: 0,
      voxelCount: nz * ny * nx,
      isVolumetric: false,
      ssaMeshInvUm: 0,
      emptyReason: null,
      colorbar: null,
      clusterSummary: null,
      streamlineSummary: null
    };

    const circleUm = useRawSource
      ? rawVol3d.circleUm
      : (run?.circleUm || { cxUm: 0.5 * Lx, cyUm: 0.5 * Ly, rUm: 0.5 * Math.min(Lx, Ly) });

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

    const addSolidGhostMesh = () => {
      if (skipGhostMesh) return;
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

      let fMax = skipGhostMesh ? (this.volMeta.fMax || 1.8) : 1.5;
      if (!skipGhostMesh) {
        const sampleMags = [];
        for (const s of slRes.streamlines) {
          for (let i = 0; i < s.fluxMag.length; i += 3) sampleMags.push(s.fluxMag[i]);
        }
        if (sampleMags.length) {
          sampleMags.sort((a, b) => a - b);
          fMax = Math.max(1.0, sampleMags[Math.floor(sampleMags.length * 0.97)]);
        }
      }

      const baseRadius = Math.max(voxUm * 0.24, Math.min(Lx, Ly) * 0.0065);
      const tubeMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        vertexColors: true,
        roughness: 0.30,
        metalness: 0.08,
        transparent: skipGhostMesh,
        opacity: skipGhostMesh ? 0.97 : 1.0,
        depthWrite: true,
        depthTest: true,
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
        if (vecPts.length < 2) {
          vecPts.push(new THREE.Vector3(line.pointsUm[(nPts - 1) * 3], line.pointsUm[(nPts - 1) * 3 + 1], line.pointsUm[(nPts - 1) * 3 + 2]));
        }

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
        if (skipGhostMesh) tMesh.renderOrder = 2;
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
    if (this.volMesh?.visible && this.volMat) {
      this.volMat.uniforms.uCamPos.value.copy(this.activeCam.position);
      const dir = new THREE.Vector3().subVectors(this.controls.target, this.activeCam.position);
      if (dir.lengthSq() > 1e-9) dir.normalize(); else dir.set(0, 0, -1);
      this.volMat.uniforms.uCamDir.value.copy(dir);
      this.volMat.uniforms.uIsOrtho.value = this.useOrtho ? 1 : 0;
    }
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

    const modeTag = this.lastStats.isVolumetric ? " · 3D Volume" : "";
    const dimTxt = `Box: ${Lx.toFixed(1)} × ${Ly.toFixed(1)} × ${Lz.toFixed(1)} µm (X×Y×Z)${modeTag}`;
    ctx.font = "600 10.5px IBM Plex Mono, monospace";
    const dw = ctx.measureText(dimTxt).width + 16;
    ctx.fillStyle = pillBg;
    ctx.fillRect(10, 10, dw, 22);
    ctx.strokeStyle = pillBorder;
    ctx.strokeRect(10, 10, dw, 22);
    ctx.fillStyle = fg;
    ctx.fillText(dimTxt, 18, 25);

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

    const navHint = "Drag: orbit · Right/Shift-drag: pan · Scroll: zoom · Double-click: reset";
    ctx.font = "10px IBM Plex Sans, sans-serif";
    ctx.fillStyle = theme === "dark" ? "rgba(226,232,240,0.68)" : "rgba(30,41,59,0.68)";
    const nw = ctx.measureText(navHint).width;
    ctx.fillText(navHint, Math.max(84, w - nw - 12), h - 10);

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

    const emptyMsg = this._activeClipEmpty
      ? "No data inside current X/Y/Z clip range — widen clip sliders or click Reset cuts"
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

  exportCurrentStlBytes(label = "OpenImpala-Hub v0.7.2") {
    let iso = this.lastExportableIso;
    if ((!iso || !iso.triangleCount) && this.lastRenderOpts) {
      const o = this.lastRenderOpts;
      const useRaw = (o.mode3d === "threshold" && o.rawVol3d) || (!o.run && o.rawVol3d);
      if (useRaw) {
        iso = extractIsosurface3D(o.rawVol3d.rawVol, o.rawVol3d.nz, o.rawVol3d.ny, o.rawVol3d.nx, {
          threshold: o.threshold ?? 128,
          spacingUm: o.rawVol3d.voxUm,
          invert: Boolean(o.invert),
          rimCutoff: o.rimCutoff ?? 1.0,
          circleUm: o.rawVol3d.circleUm
        });
      } else if (o.run) {
        const r = o.run;
        const src = r.sdf || Uint8Array.from(r.phase, (p) => (p > 0 ? 1 : 0));
        iso = extractIsosurface3D(src, r.nz, r.ny, r.nx, {
          threshold: r.sdf ? 0.0 : 0.5,
          spacingUm: r.voxUm,
          rimCutoff: o.rimCutoff ?? 1.0,
          circleUm: r.circleUm || null
        });
      }
    }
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
