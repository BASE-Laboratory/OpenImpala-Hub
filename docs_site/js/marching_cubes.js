/**
 * 3D Marching Cubes Isosurface Extractor, Exact Triangulated `SSA_mesh` Integrator,
 * 3-Category `6-Connected` Pore/Void Cluster Analyzer (`Through` / `Boundary-Truncated` / `Enclosed`),
 * Divergence-Free `RT0` Face-Flux 3D Streamline Tracer, and Binary `.STL` (`µm`) Exporter.
 *
 * Incorporates the Marching Cubes threshold/histogram, cylindrical `r/R` rim masking,
 * dual-ended 3-axis clip box, `(Z, Y, X) -> (X, Y, Z)` physical coordinate safeguards,
 * and spatial defect clustering architecture from Ali Humza Butt's MSc dissertation
 * (*The Battery Explorer: Interactive Visualisation of 4D Battery Imaging Data*,
 * University of Greenwich, 2026).
 */

const CASESCLASSIC_B64 =
  "/////////////////////wAIA/////////////////8AAQn/////////////////AQgDCQgB////" +
  "/////////wECCv////////////////8ACAMBAgr/////////////CQIKAAIJ/////////////wII" +
  "AwIKCAoJCP////////8DCwL/////////////////AAsCCAsA/////////////wEJAAIDC///////" +
  "//////8BCwIBCQsJCAv/////////AwoBCwoD/////////////wAKAQAICggLCv////////8DCQAD" +
  "CwkLCgn/////////CQgKCggL/////////////wQHCP////////////////8EAwAHAwT/////////" +
  "////AAEJCAQH/////////////wQBCQQHAQcDAf////////8BAgoIBAf/////////////AwQHAwAE" +
  "AQIK/////////wkCCgkAAggEB/////////8CCgkCCQcCBwMHCQT/////CAQHAwsC////////////" +
  "/wsEBwsCBAIABP////////8JAAEIBAcCAwv/////////BAcLCQQLCQsCCQIB/////wMKAQMLCgcI" +
  "BP////////8BCwoBBAsBAAQHCwT/////BAcICQALCQsKCwAD/////wQHCwQLCQkLCv////////8J" +
  "BQT/////////////////CQUEAAgD/////////////wAFBAEFAP////////////8IBQQIAwUDAQX/" +
  "////////AQIKCQUE/////////////wMACAECCgQJBf////////8FAgoFBAIEAAL/////////AgoF" +
  "AwIFAwUEAwQI/////wkFBAIDC/////////////8ACwIACAsECQX/////////AAUEAAEFAgML////" +
  "/////wIBBQIFCAIICwQIBf////8KAwsKAQMJBQT/////////BAkFAAgBCAoBCAsK/////wUEAAUA" +
  "CwULCgsAA/////8FBAgFCAoKCAv/////////CQcIBQcJ/////////////wkDAAkFAwUHA///////" +
  "//8ABwgAAQcBBQf/////////AQUDAwUH/////////////wkHCAkFBwoBAv////////8KAQIJBQAF" +
  "AwAFBwP/////CAACCAIFCAUHCgUC/////wIKBQIFAwMFB/////////8HCQUHCAkDCwL/////////" +
  "CQUHCQcCCQIAAgcL/////wIDCwABCAEHCAEFB/////8LAgELAQcHAQX/////////CQUICAUHCgED" +
  "CgML/////wUHAAUACQcLAAEACgsKAP8LCgALAAMKBQAIAAcFBwD/CwoFBwsF/////////////woG" +
  "Bf////////////////8ACAMFCgb/////////////CQABBQoG/////////////wEIAwEJCAUKBv//" +
  "//////8BBgUCBgH/////////////AQYFAQIGAwAI/////////wkGBQkABgACBv////////8FCQgF" +
  "CAIFAgYDAgj/////AgMLCgYF/////////////wsACAsCAAoGBf////////8AAQkCAwsFCgb/////" +
  "////BQoGAQkCCQsCCQgL/////wYDCwYFAwUBA/////////8ACAsACwUABQEFCwb/////AwsGAAMG" +
  "AAYFAAUJ/////wYFCQYJCwsJCP////////8FCgYEBwj/////////////BAMABAcDBgUK////////" +
  "/wEJAAUKBggEB/////////8KBgUBCQcBBwMHCQT/////BgECBgUBBAcI/////////wECBQUCBgMA" +
  "BAMEB/////8IBAcJAAUABgUAAgb/////BwMJBwkEAwIJBQkGAgYJ/wMLAgcIBAoGBf////////8F" +
  "CgYEBwIEAgACBwv/////AAEJBAcIAgMLBQoG/////wkCAQkLAgkECwcLBAUKBv8IBAcDCwUDBQEF" +
  "Cwb/////BQELBQsGAQALBwsEAAQL/wAFCQAGBQADBgsGAwgEB/8GBQkGCQsEBwkHCwn/////CgQJ" +
  "BgQK/////////////wQKBgQJCgAIA/////////8KAAEKBgAGBAD/////////CAMBCAEGCAYEBgEK" +
  "/////wEECQECBAIGBP////////8DAAgBAgkCBAkCBgT/////AAIEBAIG/////////////wgDAggC" +
  "BAQCBv////////8KBAkKBgQLAgP/////////AAgCAggLBAkKBAoG/////wMLAgABBgAGBAYBCv//" +
  "//8GBAEGAQoECAECAQsICwH/CQYECQMGCQEDCwYD/////wgLAQgBAAsGAQkBBAYEAf8DCwYDBgAA" +
  "BgT/////////BgQICwYI/////////////wcKBgcICggJCv////////8ABwMACgcACQoGBwr/////" +
  "CgYHAQoHAQcIAQgA/////woGBwoHAQEHA/////////8BAgYBBggBCAkIBgf/////AgYJAgkBBgcJ" +
  "AAkDBwMJ/wcIAAcABgYAAv////////8HAwIGBwL/////////////AgMLCgYICggJCAYH/////wIA" +
  "BwIHCwAJBwYHCgkKB/8BCAABBwgBCgcGBwoCAwv/CwIBCwEHCgYBBgcB/////wgJBggGBwkBBgsG" +
  "AwEDBv8ACQELBgf/////////////BwgABwAGAwsACwYA/////wcLBv////////////////8HBgv/" +
  "////////////////AwAICwcG/////////////wABCQsHBv////////////8IAQkIAwELBwb/////" +
  "////CgECBgsH/////////////wECCgMACAYLB/////////8CCQACCgkGCwf/////////BgsHAgoD" +
  "CggDCgkI/////wcCAwYCB/////////////8HAAgHBgAGAgD/////////AgcGAgMHAAEJ////////" +
  "/wEGAgEIBgEJCAgHBv////8KBwYKAQcBAwf/////////CgcGAQcKAQgHAQAI/////wADBwAHCgAK" +
  "CQYKB/////8HBgoHCggICgn/////////BggECwgG/////////////wMGCwMABgAEBv////////8I" +
  "BgsIBAYJAAH/////////CQQGCQYDCQMBCwMG/////wYIBAYLCAIKAf////////8BAgoDAAsABgsA" +
  "BAb/////BAsIBAYLAAIJAgoJ/////woJAwoDAgkEAwsDBgQGA/8IAgMIBAIEBgL/////////AAQC" +
  "BAYC/////////////wEJAAIDBAIEBgQDCP////8BCQQBBAICBAb/////////CAEDCAYBCAQGBgoB" +
  "/////woBAAoABgYABP////////8EBgMEAwgGCgMAAwkKCQP/CgkEBgoE/////////////wQJBQcG" +
  "C/////////////8ACAMECQULBwb/////////BQABBQQABwYL/////////wsHBggDBAMFBAMBBf//" +
  "//8JBQQKAQIHBgv/////////BgsHAQIKAAgDBAkF/////wcGCwUECgQCCgQAAv////8DBAgDBQQD" +
  "AgUKBQILBwb/BwIDBwYCBQQJ/////////wkFBAAIBgAGAgYIB/////8DBgIDBwYBBQAFBAD/////" +
  "BgIIBggHAgEIBAgFAQUI/wkFBAoBBgEHBgEDB/////8BBgoBBwYBAAcIBwAJBQT/BAAKBAoFAAMK" +
  "BgoHAwcK/wcGCgcKCAUECgQICv////8GCQUGCwkLCAn/////////AwYLAAYDAAUGAAkF/////wAL" +
  "CAAFCwABBQUGC/////8GCwMGAwUFAwH/////////AQIKCQULCQsICwUG/////wALAwAGCwAJBgUG" +
  "CQECCv8LCAULBQYIAAUKBQIAAgX/BgsDBgMFAgoDCgUD/////wUICQUCCAUGAgMIAv////8JBQYJ" +
  "BgAABgL/////////AQUIAQgABQYIAwgCBgII/wEFBgIBBv////////////8BAwYBBgoDCAYFBgkI" +
  "CQb/CgEACgAGCQUABQYA/////wADCAUGCv////////////8KBQb/////////////////CwUKBwUL" +
  "/////////////wsFCgsHBQgDAP////////8FCwcFCgsBCQD/////////CgcFCgsHCQgBCAMB////" +
  "/wsBAgsHAQcFAf////////8ACAMBAgcBBwUHAgv/////CQcFCQIHCQACAgsH/////wcFAgcCCwUJ" +
  "AgMCCAkIAv8CBQoCAwUDBwX/////////CAIACAUCCAcFCgIF/////wkAAQUKAwUDBwMKAv////8J" +
  "CAIJAgEIBwIKAgUHBQL/AQMFAwcF/////////////wAIBwAHAQEHBf////////8JAAMJAwUFAwf/" +
  "////////CQgHBQkH/////////////wUIBAUKCAoLCP////////8FAAQFCwAFCgsLAwD/////AAEJ" +
  "CAQKCAoLCgQF/////woLBAoEBQsDBAkEAQMBBP8CBQECCAUCCwgEBQj/////AAQLAAsDBAULAgsB" +
  "BQEL/wACBQAFCQILBQQFCAsIBf8JBAUCCwP/////////////AgUKAwUCAwQFAwgE/////wUKAgUC" +
  "BAQCAP////////8DCgIDBQoDCAUEBQgAAQn/BQoCBQIEAQkCCQQC/////wgEBQgFAwMFAf//////" +
  "//8ABAUBAAX/////////////CAQFCAUDCQAFAAMF/////wkEBf////////////////8ECwcECQsJ" +
  "Cgv/////////AAgDBAkHCQsHCQoL/////wEKCwELBAEEAAcEC/////8DAQQDBAgBCgQHBAsKCwT/" +
  "BAsHCQsECQILCQEC/////wkHBAkLBwkBCwILAQAIA/8LBwQLBAICBAD/////////CwcECwQCCAME" +
  "AwIE/////wIJCgIHCQIDBwcECf////8JCgcJBwQKAgcIBwACAAf/AwcKAwoCBwQKAQoABAAK/wEK" +
  "AggHBP////////////8ECQEEAQcHAQP/////////BAkBBAEHAAgBCAcB/////wQAAwcEA///////" +
  "//////8ECAf/////////////////CQoICgsI/////////////wMACQMJCwsJCv////////8AAQoA" +
  "CggICgv/////////AwEKCwMK/////////////wECCwELCQkLCP////////8DAAkDCQsBAgkCCwn/" +
  "////AAILCAAL/////////////wMCC/////////////////8CAwgCCAoKCAn/////////CQoCAAkC" +
  "/////////////wIDCAIICgABCAEKCP////8BCgL/////////////////AQMICQEI////////////" +
  "/wAJAf////////////////8AAwj//////////////////////////////////////w==";

function decodeBase64Int8(b64) {
  let rawBytes;
  if (typeof atob === "function") {
    const bin = atob(b64);
    rawBytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) rawBytes[i] = bin.charCodeAt(i);
  } else {
    rawBytes = Uint8Array.from(Buffer.from(b64, "base64"));
  }
  return new Int8Array(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength);
}

const TRI_TABLE = decodeBase64Int8(CASESCLASSIC_B64);

// Edge -> [cA, cB, dx, dy, dz, axis (0=X, 1=Y, 2=Z)]
const EDGE_INFO = [
  [0, 1, 0, 0, 0, 0], // e0
  [1, 2, 1, 0, 0, 1], // e1
  [3, 2, 0, 1, 0, 0], // e2
  [0, 3, 0, 0, 0, 1], // e3
  [4, 5, 0, 0, 1, 0], // e4
  [5, 6, 1, 0, 1, 1], // e5
  [7, 6, 0, 1, 1, 0], // e6
  [4, 7, 0, 0, 1, 1], // e7
  [0, 4, 0, 0, 0, 2], // e8
  [1, 5, 1, 0, 0, 2], // e9
  [2, 6, 1, 1, 0, 2], // e10
  [3, 7, 0, 1, 0, 2]  // e11
];

const CORNER_DX = [0, 1, 1, 0, 0, 1, 1, 0];
const CORNER_DY = [0, 0, 1, 1, 0, 0, 1, 1];
const CORNER_DZ = [0, 0, 0, 0, 1, 1, 1, 1];

export const CLUSTER_THROUGH = 1;
export const CLUSTER_BOUNDARY_TRUNCATED = 2;
export const CLUSTER_ENCLOSED_VOID = 3;

function normalizeSpacing3(spacingUm) {
  if (typeof spacingUm === "number") {
    return [spacingUm, spacingUm, spacingUm];
  }
  if (Array.isArray(spacingUm) && spacingUm.length === 3) {
    return [Number(spacingUm[0]), Number(spacingUm[1]), Number(spacingUm[2])];
  }
  return [1.0, 1.0, 1.0];
}

/**
 * Extract an indexed 3D Marching Cubes triangle mesh from a `(nz, ny, nx)` `(Z, Y, X)` scalar field.
 *
 * World coordinates are returned strictly in `(X, Y, Z)` physical micrometres (`µm`):
 *   `X = x0Um + ix * dx`, `Y = y0Um + iy * dy`, `Z = z0Um + iz * dz`
 * preventing `(Z, Y, X)` axis transposition on shallow electrode disks/sheets and preserving
 * true `aspectmode="data"` physical proportions and surface areas (`areaUm2`).
 */
export function extractIsosurface3D(values, nz, ny, nx, {
  threshold = 128.0,
  spacingUm = 1.0,
  originUm = [0.0, 0.0, 0.0], // [z0Um, y0Um, x0Um]
  invert = false,
  rimCutoff = 1.0,
  circleUm = null,            // { cxUm, cyUm, rUm }
  clipBoxUm = null,           // [[xLo, xHi], [yLo, yHi], [zLo, zHi]]
  padBoundary = false,
  vertexScalarField = null    // optional (nz, ny, nx) field interpolated onto vertices
} = {}) {
  const [dz, dy, dx] = normalizeSpacing3(spacingUm);
  const [z0Um, y0Um, x0Um] = originUm;

  if (nz < 2 || ny < 2 || nx < 2 || !values || values.length < nz * ny * nx) {
    return {
      positions: new Float32Array(0),
      normals: new Float32Array(0),
      scalars: vertexScalarField ? new Float32Array(0) : null,
      indices: new Uint32Array(0),
      vertexCount: 0,
      triangleCount: 0,
      areaUm2: 0.0,
      ssaInvUm: 0.0
    };
  }

  // Work on a clean float32 field (with optional 1-voxel air padding when closing exterior faces)
  const pad = padBoundary ? 1 : 0;
  const gz = nz + 2 * pad;
  const gy = ny + 2 * pad;
  const gx = nx + 2 * pad;
  const gxy = gy * gx;
  const field = new Float32Array(gz * gxy);
  const outsideVal = -1.0e6;
  if (padBoundary) field.fill(outsideVal);

  const thr = Number(threshold);
  const useRim = circleUm && rimCutoff < 0.9999 && circleUm.rUm > 0;
  const rLimitSq = useRim ? Math.pow(rimCutoff * circleUm.rUm, 2) : Infinity;
  const cxUm = useRim ? circleUm.cxUm : 0.0;
  const cyUm = useRim ? circleUm.cyUm : 0.0;

  let xLo = -Infinity, xHi = Infinity;
  let yLo = -Infinity, yHi = Infinity;
  let zLo = -Infinity, zHi = Infinity;
  if (clipBoxUm) {
    xLo = clipBoxUm[0][0]; xHi = clipBoxUm[0][1];
    yLo = clipBoxUm[1][0]; yHi = clipBoxUm[1][1];
    zLo = clipBoxUm[2][0]; zHi = clipBoxUm[2][1];
  }

  let hasBelow = false;
  let hasAbove = false;
  const srcXY = ny * nx;

  for (let z = 0; z < nz; z++) {
    const zPhys = z0Um + (z + 0.5) * dz;
    const zClipped = zPhys < zLo || zPhys > zHi;
    for (let y = 0; y < ny; y++) {
      const yPhys = y0Um + (y + 0.5) * dy;
      const yClipped = zClipped || yPhys < yLo || yPhys > yHi;
      const dyRim = yPhys - cyUm;
      const srcRow = z * srcXY + y * nx;
      const dstRow = (z + pad) * gxy + (y + pad) * gx + pad;
      for (let x = 0; x < nx; x++) {
        const xPhys = x0Um + (x + 0.5) * dx;
        let masked = yClipped || xPhys < xLo || xPhys > xHi;
        if (!masked && useRim) {
          const dxRim = xPhys - cxUm;
          if (dxRim * dxRim + dyRim * dyRim > rLimitSq) masked = true;
        }
        let s;
        if (masked) {
          s = outsideVal;
        } else {
          const rawV = values[srcRow + x];
          // Positive `s` = inside target object
          s = invert ? (thr - rawV) : (rawV - thr);
        }
        field[dstRow + x] = s;
        if (s <= 0.0) hasBelow = true;
        if (s > 0.0) hasAbove = true;
      }
    }
  }

  const totalDomainVolUm3 = Math.max(1e-12, nz * dz * ny * dy * nx * dx);
  if (!hasBelow || !hasAbove) {
    return {
      positions: new Float32Array(0),
      normals: new Float32Array(0),
      scalars: vertexScalarField ? new Float32Array(0) : null,
      indices: new Uint32Array(0),
      vertexCount: 0,
      triangleCount: 0,
      areaUm2: 0.0,
      ssaInvUm: 0.0
    };
  }

  const edgeVertMap = new Int32Array(gz * gy * gx * 3).fill(-1);
  let posCap = Math.max(1024, ((nz * ny + ny * nx + nz * nx) * 2) | 0);
  let idxCap = posCap * 2;
  let posBuf = new Float32Array(posCap * 3);
  let sclBuf = vertexScalarField ? new Float32Array(posCap) : null;
  let idxBuf = new Uint32Array(idxCap * 3);
  let nVerts = 0;
  let nTris = 0;

  const ensureVertCap = () => {
    if (nVerts < posCap) return;
    posCap *= 2;
    const np = new Float32Array(posCap * 3);
    np.set(posBuf);
    posBuf = np;
    if (sclBuf) {
      const ns = new Float32Array(posCap);
      ns.set(sclBuf);
      sclBuf = ns;
    }
  };
  const ensureTriCap = () => {
    if (nTris < idxCap) return;
    idxCap *= 2;
    const ni = new Uint32Array(idxCap * 3);
    ni.set(idxBuf);
    idxBuf = ni;
  };

  const sampleOrigScalar = (gxPos, gyPos, gzPos) => {
    const sx = Math.max(0, Math.min(nx - 1, Math.round(gxPos - pad)));
    const sy = Math.max(0, Math.min(ny - 1, Math.round(gyPos - pad)));
    const sz = Math.max(0, Math.min(nz - 1, Math.round(gzPos - pad)));
    return vertexScalarField[sz * srcXY + sy * nx + sx];
  };

  const cv = new Float32Array(8);
  const vertOnEdge = new Int32Array(12);

  for (let z = 0; z < gz - 1; z++) {
    const zOff0 = z * gxy;
    const zOff1 = (z + 1) * gxy;
    for (let y = 0; y < gy - 1; y++) {
      const r00 = zOff0 + y * gx;
      const r10 = zOff0 + (y + 1) * gx;
      const r01 = zOff1 + y * gx;
      const r11 = zOff1 + (y + 1) * gx;
      for (let x = 0; x < gx - 1; x++) {
        cv[0] = field[r00 + x];
        cv[1] = field[r00 + x + 1];
        cv[2] = field[r10 + x + 1];
        cv[3] = field[r10 + x];
        cv[4] = field[r01 + x];
        cv[5] = field[r01 + x + 1];
        cv[6] = field[r11 + x + 1];
        cv[7] = field[r11 + x];

        let cubeIdx = 0;
        if (cv[0] > 0.0) cubeIdx |= 1;
        if (cv[1] > 0.0) cubeIdx |= 2;
        if (cv[2] > 0.0) cubeIdx |= 4;
        if (cv[3] > 0.0) cubeIdx |= 8;
        if (cv[4] > 0.0) cubeIdx |= 16;
        if (cv[5] > 0.0) cubeIdx |= 32;
        if (cv[6] > 0.0) cubeIdx |= 64;
        if (cv[7] > 0.0) cubeIdx |= 128;

        if (cubeIdx === 0 || cubeIdx === 255) continue;
        const lutBase = cubeIdx * 16;
        if (TRI_TABLE[lutBase] < 0) continue;

        for (let t = 0; t < 16; t++) {
          const e = TRI_TABLE[lutBase + t];
          if (e < 0) break;
          const info = EDGE_INFO[e];
          const ex = x + info[2];
          const ey = y + info[3];
          const ez = z + info[4];
          const eKey = (ez * gxy + ey * gx + ex) * 3 + info[5];
          let vId = edgeVertMap[eKey];
          if (vId < 0) {
            const cA = info[0], cB = info[1];
            const vA = cv[cA], vB = cv[cB];
            // Clamp interpolation when one endpoint is an artificial mask/pad sentinel
            let mu = 0.5;
            if (vA > outsideVal * 0.5 && vB > outsideVal * 0.5) {
              const denom = vA - vB;
              mu = Math.abs(denom) > 1e-12 ? Math.max(0.0, Math.min(1.0, vA / denom)) : 0.5;
            }
            const gxPos = x + CORNER_DX[cA] + mu * (CORNER_DX[cB] - CORNER_DX[cA]);
            const gyPos = y + CORNER_DY[cA] + mu * (CORNER_DY[cB] - CORNER_DY[cA]);
            const gzPos = z + CORNER_DZ[cA] + mu * (CORNER_DZ[cB] - CORNER_DZ[cA]);

            // Cell-centred physical coordinates in (X, Y, Z) [um]
            const px = x0Um + (gxPos - pad + 0.5) * dx;
            const py = y0Um + (gyPos - pad + 0.5) * dy;
            const pz = z0Um + (gzPos - pad + 0.5) * dz;

            ensureVertCap();
            vId = nVerts++;
            posBuf[vId * 3] = px;
            posBuf[vId * 3 + 1] = py;
            posBuf[vId * 3 + 2] = pz;
            if (sclBuf) {
              sclBuf[vId] = sampleOrigScalar(gxPos, gyPos, gzPos);
            }
            edgeVertMap[eKey] = vId;
          }
          vertOnEdge[e] = vId;
        }

        for (let t = 0; t < 15; t += 3) {
          const e0 = TRI_TABLE[lutBase + t];
          if (e0 < 0) break;
          const i0 = vertOnEdge[e0];
          const i1 = vertOnEdge[TRI_TABLE[lutBase + t + 1]];
          const i2 = vertOnEdge[TRI_TABLE[lutBase + t + 2]];
          if (i0 === i1 || i1 === i2 || i2 === i0) continue;
          ensureTriCap();
          const b = nTris * 3;
          idxBuf[b] = i0;
          idxBuf[b + 1] = i1;
          idxBuf[b + 2] = i2;
          nTris++;
        }
      }
    }
  }

  const positions = posBuf.slice(0, nVerts * 3);
  const indices = idxBuf.slice(0, nTris * 3);
  const scalars = sclBuf ? sclBuf.slice(0, nVerts) : null;
  const normals = new Float32Array(nVerts * 3);

  // Accumulate area-weighted smooth vertex normals AND exact triangulated surface area [um^2]
  let areaUm2 = 0.0;
  for (let t = 0; t < nTris; t++) {
    const b = t * 3;
    const i0 = indices[b] * 3;
    const i1 = indices[b + 1] * 3;
    const i2 = indices[b + 2] * 3;
    const ux = positions[i1] - positions[i0];
    const uy = positions[i1 + 1] - positions[i0 + 1];
    const uz = positions[i1 + 2] - positions[i0 + 2];
    const vx = positions[i2] - positions[i0];
    const vy = positions[i2 + 1] - positions[i0 + 1];
    const vz = positions[i2 + 2] - positions[i0 + 2];
    const cx = uy * vz - uz * vy;
    const cy = uz * vx - ux * vz;
    const cz = ux * vy - uy * vx;
    areaUm2 += 0.5 * Math.hypot(cx, cy, cz);
    normals[i0] += cx; normals[i0 + 1] += cy; normals[i0 + 2] += cz;
    normals[i1] += cx; normals[i1 + 1] += cy; normals[i1 + 2] += cz;
    normals[i2] += cx; normals[i2 + 1] += cy; normals[i2 + 2] += cz;
  }

  for (let v = 0; v < nVerts; v++) {
    const b = v * 3;
    const len = Math.hypot(normals[b], normals[b + 1], normals[b + 2]);
    if (len > 1e-12) {
      normals[b] /= len;
      normals[b + 1] /= len;
      normals[b + 2] /= len;
    } else {
      normals[b + 2] = 1.0;
    }
  }

  return {
    positions,
    normals,
    scalars,
    indices,
    vertexCount: nVerts,
    triangleCount: nTris,
    areaUm2,
    ssaInvUm: areaUm2 / totalDomainVolUm3
  };
}

/**
 * Fast exact Marching Cubes internal solid-pore specific surface area `SSA_mesh` [`µm⁻¹`],
 * eliminating the 6-face voxel staircase orientation bias while leaving outer box boundaries uncapped.
 */
export function computeMarchingCubesSsa(phase, nz, ny, nx, spacingUm = 1.0, sdf = null) {
  if (sdf && sdf.length === nz * ny * nx) {
    const m = extractIsosurface3D(sdf, nz, ny, nx, {
      threshold: 0.0,
      spacingUm,
      padBoundary: false
    });
    return { ssaMeshInvUm: m.ssaInvUm, areaUm2: m.areaUm2 };
  }
  const binSolid = new Uint8Array(nz * ny * nx);
  for (let i = 0; i < binSolid.length; i++) binSolid[i] = phase[i] === 0 ? 0 : 1;
  const m = extractIsosurface3D(binSolid, nz, ny, nx, {
    threshold: 0.5,
    spacingUm,
    padBoundary: false
  });
  return { ssaMeshInvUm: m.ssaInvUm, areaUm2: m.areaUm2 };
}

/**
 * 3-Category `6-Connected` Pore & Defect Cluster Labeling (`phase === 0`).
 *
 * Strictly separates:
 * 1. `CLUSTER_THROUGH (1)`: Spans `z = 0` to `z = nz - 1` (through-connected flux backbone).
 * 2. `CLUSTER_BOUNDARY_TRUNCATED (2)`: Does not span `Z`, AND touches at least one of the 6 outer
 *    domain boundary faces (`x in {0, nx-1}`, `y in {0, ny-1}`, `z in {0, nz-1}`). Never miscounted
 *    as an enclosed void when an ROI box slices open pores!
 * 3. `CLUSTER_ENCLOSED_VOID (3)`: Touches ZERO outer boundary faces (strictly interior void/crack pocket).
 */
export function labelPoreClusters3D(phase, nz, ny, nx, spacingUm = 1.0) {
  const [dz, dy, dx] = normalizeSpacing3(spacingUm);
  const voxVolUm3 = dz * dy * dx;
  const nTot = nz * ny * nx;
  const xy = ny * nx;

  const compId = new Int32Array(nTot);
  const queue = new Int32Array(nTot);
  const compMeta = []; // index 0 unused; compId starts at 1
  compMeta.push(null);

  let nextId = 0;
  for (let i = 0; i < nTot; i++) {
    if (phase[i] !== 0 || compId[i] !== 0) continue;
    const cid = ++nextId;
    compId[i] = cid;
    let qh = 0, qt = 0;
    queue[qt++] = i;

    let count = 0;
    let touchesZ0 = false;
    let touchesZTop = false;
    let touchesAnyBoundary = false;

    while (qh < qt) {
      const cur = queue[qh++];
      count++;
      const z = (cur / xy) | 0;
      const rem = cur - z * xy;
      const y = (rem / nx) | 0;
      const x = rem - y * nx;

      if (z === 0) { touchesZ0 = true; touchesAnyBoundary = true; }
      if (z === nz - 1) { touchesZTop = true; touchesAnyBoundary = true; }
      if (y === 0 || y === ny - 1 || x === 0 || x === nx - 1) {
        touchesAnyBoundary = true;
      }

      if (z > 0 && phase[cur - xy] === 0 && compId[cur - xy] === 0) {
        compId[cur - xy] = cid; queue[qt++] = cur - xy;
      }
      if (z + 1 < nz && phase[cur + xy] === 0 && compId[cur + xy] === 0) {
        compId[cur + xy] = cid; queue[qt++] = cur + xy;
      }
      if (y > 0 && phase[cur - nx] === 0 && compId[cur - nx] === 0) {
        compId[cur - nx] = cid; queue[qt++] = cur - nx;
      }
      if (y + 1 < ny && phase[cur + nx] === 0 && compId[cur + nx] === 0) {
        compId[cur + nx] = cid; queue[qt++] = cur + nx;
      }
      if (x > 0 && phase[cur - 1] === 0 && compId[cur - 1] === 0) {
        compId[cur - 1] = cid; queue[qt++] = cur - 1;
      }
      if (x + 1 < nx && phase[cur + 1] === 0 && compId[cur + 1] === 0) {
        compId[cur + 1] = cid; queue[qt++] = cur + 1;
      }
    }

    const volumeUm3 = count * voxVolUm3;
    let category;
    if (touchesZ0 && touchesZTop) {
      category = CLUSTER_THROUGH;
    } else if (touchesAnyBoundary) {
      category = CLUSTER_BOUNDARY_TRUNCATED;
    } else {
      category = CLUSTER_ENCLOSED_VOID;
    }
    compMeta.push({
      id: cid,
      category,
      voxCount: count,
      volumeUm3,
      logVolUm3: Math.log10(Math.max(1e-6, volumeUm3))
    });
  }

  const categoryVol = new Uint8Array(nTot);
  const clusterVolumeUm3 = new Float32Array(nTot);
  let throughVox = 0;
  let boundaryTruncatedVox = 0;
  let enclosedVoidVox = 0;
  let throughClusterCount = 0;
  let boundaryClusterCount = 0;
  let enclosedClusterCount = 0;
  let largestEnclosedUm3 = 0.0;

  for (let cid = 1; cid <= nextId; cid++) {
    const m = compMeta[cid];
    if (m.category === CLUSTER_THROUGH) {
      throughVox += m.voxCount;
      throughClusterCount++;
    } else if (m.category === CLUSTER_BOUNDARY_TRUNCATED) {
      boundaryTruncatedVox += m.voxCount;
      boundaryClusterCount++;
    } else {
      enclosedVoidVox += m.voxCount;
      enclosedClusterCount++;
      if (m.volumeUm3 > largestEnclosedUm3) largestEnclosedUm3 = m.volumeUm3;
    }
  }

  for (let i = 0; i < nTot; i++) {
    const cid = compId[i];
    if (cid > 0) {
      const m = compMeta[cid];
      categoryVol[i] = m.category;
      clusterVolumeUm3[i] = m.volumeUm3;
    }
  }

  return {
    categoryVol,
    clusterVolumeUm3,
    throughFrac: throughVox / nTot,
    boundaryTruncatedFrac: boundaryTruncatedVox / nTot,
    enclosedVoidFrac: enclosedVoidVox / nTot,
    throughClusterCount,
    boundaryClusterCount,
    enclosedClusterCount,
    largestEnclosedUm3
  };
}

/**
 * Divergence-free Raviart–Thomas `RT0` / Pollock 3D diffusive flux streamline integrator.
 *
 * Uses exact harmonic finite-volume face fluxes `Jx`, `Jy`, `Jz` derived from converged `phi`
 * (`fluxMismatch <= maxFluxMismatch`). Because normal face flux vanishes identically on every
 * `6-connected` solid wall (`J_face = 0`), normal velocity decays linearly to zero at solid walls,
 * guaranteeing zero solid penetration while preserving inlet-to-outlet flux conservation.
 */
export function traceFluxStreamlines3D(phase, phi, nz, ny, nx, {
  spacingUm = 1.0,
  originUm = [0.0, 0.0, 0.0],
  cbdDiffusivity = 0.0,
  fluxMismatch = 0.0,
  maxFluxMismatch = 2.5e-3,
  numSeeds = 72
} = {}) {
  if (!phi || phi.length < nz * ny * nx || fluxMismatch > maxFluxMismatch) {
    return {
      streamlines: [],
      unconverged: fluxMismatch > maxFluxMismatch,
      inletFluxTotal: 0.0,
      midPlaneFluxRatio: 0.0
    };
  }

  const [dz, dy, dx] = normalizeSpacing3(spacingUm);
  const [z0Um, y0Um, x0Um] = originUm;
  const nTot = nz * ny * nx;
  const xy = ny * nx;

  // Identify 6-connected through-conducting cells matching solveAxisLaplacePCG
  const dCell = new Float64Array(nTot);
  for (let i = 0; i < nTot; i++) {
    dCell[i] = phase[i] === 0 ? 1.0 : (phase[i] === 2 && cbdDiffusivity > 0 ? cbdDiffusivity : 0.0);
  }
  const reach0 = new Uint8Array(nTot);
  const reach1 = new Uint8Array(nTot);
  const q = new Int32Array(nTot);
  const bfsZ = (zSeed, mark) => {
    let qh = 0, qt = 0;
    const base = zSeed * xy;
    for (let i = 0; i < xy; i++) {
      if (dCell[base + i] > 0) { mark[base + i] = 1; q[qt++] = base + i; }
    }
    while (qh < qt) {
      const c = q[qh++];
      const z = (c / xy) | 0, rem = c - z * xy, y = (rem / nx) | 0, x = rem - y * nx;
      if (z > 0 && dCell[c - xy] > 0 && !mark[c - xy]) { mark[c - xy] = 1; q[qt++] = c - xy; }
      if (z + 1 < nz && dCell[c + xy] > 0 && !mark[c + xy]) { mark[c + xy] = 1; q[qt++] = c + xy; }
      if (y > 0 && dCell[c - nx] > 0 && !mark[c - nx]) { mark[c - nx] = 1; q[qt++] = c - nx; }
      if (y + 1 < ny && dCell[c + nx] > 0 && !mark[c + nx]) { mark[c + nx] = 1; q[qt++] = c + nx; }
      if (x > 0 && dCell[c - 1] > 0 && !mark[c - 1]) { mark[c - 1] = 1; q[qt++] = c - 1; }
      if (x + 1 < nx && dCell[c + 1] > 0 && !mark[c + 1]) { mark[c + 1] = 1; q[qt++] = c + 1; }
    }
  };
  bfsZ(0, reach0);
  bfsZ(nz - 1, reach1);
  const act = new Uint8Array(nTot);
  for (let i = 0; i < nTot; i++) {
    if (dCell[i] > 0 && reach0[i] && reach1[i]) act[i] = 1;
    else dCell[i] = 0.0;
  }

  // Build exact finite-volume face velocities v = -D * grad(phi) / (1 / nz)
  // Flowing from high potential (z = nz, phi = 1) toward low potential (z = 0, phi = 0), so v_z < 0 on average.
  const gradMacro = 1.0 / nz;
  const vxFace = new Float32Array(nz * ny * (nx + 1)); // [z][y][xFace]
  const vyFace = new Float32Array(nz * (ny + 1) * nx); // [z][yFace][x]
  const vzFace = new Float32Array((nz + 1) * ny * nx); // [zFace][y][x]

  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const i = z * xy + y * nx + x;
        if (!act[i]) continue;
        const di = dCell[i];
        const pi = phi[i];
        if (x + 1 < nx && act[i + 1]) {
          const g = (2.0 * di * dCell[i + 1]) / (di + dCell[i + 1]);
          vxFace[z * ny * (nx + 1) + y * (nx + 1) + (x + 1)] = (-g * (phi[i + 1] - pi)) / gradMacro;
        }
        if (y + 1 < ny && act[i + nx]) {
          const g = (2.0 * di * dCell[i + nx]) / (di + dCell[i + nx]);
          vyFace[z * (ny + 1) * nx + (y + 1) * nx + x] = (-g * (phi[i + nx] - pi)) / gradMacro;
        }
        if (z + 1 < nz && act[i + xy]) {
          const g = (2.0 * di * dCell[i + xy]) / (di + dCell[i + xy]);
          vzFace[(z + 1) * xy + y * nx + x] = (-g * (phi[i + xy] - pi)) / gradMacro;
        }
        if (z === 0) {
          vzFace[y * nx + x] = (-2.0 * di * (pi - 0.0)) / gradMacro;
        }
        if (z === nz - 1) {
          vzFace[nz * xy + y * nx + x] = (-2.0 * di * (1.0 - pi)) / gradMacro;
        }
      }
    }
  }

  // Stratified flux-weighted importance sampling across the inlet plane z = nz
  const inletCells = [];
  let totalInletFlux = 0.0;
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const qIn = -vzFace[nz * xy + y * nx + x];
      if (qIn > 1e-6 && act[(nz - 1) * xy + y * nx + x]) {
        totalInletFlux += qIn;
        inletCells.push({ x, y, qIn, cum: totalInletFlux });
      }
    }
  }
  if (inletCells.length === 0 || totalInletFlux <= 1e-8) {
    return { streamlines: [], unconverged: false, inletFluxTotal: 0.0, midPlaneFluxRatio: 0.0 };
  }

  const nLines = Math.max(1, Math.min(numSeeds, inletCells.length * 4));
  const seedFluxWeight = totalInletFlux / nLines;
  const evalRT0 = (px, py, pz, out) => {
    const ix = Math.max(0, Math.min(nx - 1, Math.floor(px)));
    const iy = Math.max(0, Math.min(ny - 1, Math.floor(py)));
    const iz = Math.max(0, Math.min(nz - 1, Math.floor(pz)));
    if (!act[iz * xy + iy * nx + ix]) {
      out[0] = 0; out[1] = 0; out[2] = 0;
      return false;
    }
    const xi = Math.max(0.0, Math.min(1.0, px - ix));
    const eta = Math.max(0.0, Math.min(1.0, py - iy));
    const zeta = Math.max(0.0, Math.min(1.0, pz - iz));
    const vx0 = vxFace[iz * ny * (nx + 1) + iy * (nx + 1) + ix];
    const vx1 = vxFace[iz * ny * (nx + 1) + iy * (nx + 1) + ix + 1];
    const vy0 = vyFace[iz * (ny + 1) * nx + iy * nx + ix];
    const vy1 = vyFace[iz * (ny + 1) * nx + (iy + 1) * nx + ix];
    const vz0 = vzFace[iz * xy + iy * nx + ix];
    const vz1 = vzFace[(iz + 1) * xy + iy * nx + ix];
    out[0] = (1.0 - xi) * vx0 + xi * vx1;
    out[1] = (1.0 - eta) * vy0 + eta * vy1;
    out[2] = (1.0 - zeta) * vz0 + zeta * vz1;
    return true;
  };

  // Clamp candidate position strictly inside active cells (never crossing zero-flux solid walls)
  const stepSafe = (px, py, pz, dxStep, dyStep, dzStep, outP) => {
    let nxP = Math.max(1e-4, Math.min(nx - 1e-4, px + dxStep));
    let nyP = Math.max(1e-4, Math.min(ny - 1e-4, py + dyStep));
    let nzP = Math.max(0.0, Math.min(nz - 1e-4, pz + dzStep));
    const cx0 = Math.floor(px), cy0 = Math.floor(py), cz0 = Math.floor(pz);
    let cx1 = Math.min(nx - 1, Math.floor(nxP));
    let cy1 = Math.min(ny - 1, Math.floor(nyP));
    let cz1 = Math.min(nz - 1, Math.floor(Math.max(0, nzP)));

    if (!act[cz1 * xy + cy1 * nx + cx1]) {
      // Slide tangentially along solid walls axis-by-axis
      if (cx1 !== cx0 && !act[cz0 * xy + cy0 * nx + cx1]) {
        nxP = dxStep > 0 ? (cx0 + 1 - 1e-4) : (cx0 + 1e-4);
        cx1 = cx0;
      }
      if (cy1 !== cy0 && !act[cz0 * xy + cy1 * nx + cx1]) {
        nyP = dyStep > 0 ? (cy0 + 1 - 1e-4) : (cy0 + 1e-4);
        cy1 = cy0;
      }
      if (cz1 !== cz0 && !act[cz1 * xy + cy1 * nx + cx1]) {
        nzP = dzStep > 0 ? (cz0 + 1 - 1e-4) : (cz0 + 1e-4);
      }
    }
    outP[0] = nxP; outP[1] = nyP; outP[2] = nzP;
  };

  const streamlines = [];
  const v0 = [0, 0, 0], vMid = [0, 0, 0], pMid = [0, 0, 0], pNext = [0, 0, 0];
  const maxSteps = Math.max(320, (nz + ny + nx) * 8);
  const zMidPlane = 0.5 * nz;
  let midPlaneCrossings = 0;

  let cellCursor = 0;
  for (let s = 0; s < nLines; s++) {
    const targetCum = ((s + 0.5) / nLines) * totalInletFlux;
    while (cellCursor + 1 < inletCells.length && inletCells[cellCursor].cum < targetCum) {
      cellCursor++;
    }
    const seed = inletCells[cellCursor];
    // Deterministic Halton sub-cell jitter inside seed cell [0.18, 0.82]^2
    const jx = 0.18 + 0.64 * (((s * 0.61803398875) % 1 + 1) % 1);
    const jy = 0.18 + 0.64 * (((s * 0.75487766625) % 1 + 1) % 1);

    let px = seed.x + jx;
    let py = seed.y + jy;
    let pz = nz - 0.04;

    const pts = [];
    const mags = [];
    let crossedMid = false;

    for (let step = 0; step < maxSteps; step++) {
      if (!evalRT0(px, py, pz, v0)) break;
      const speed = Math.hypot(v0[0], v0[1], v0[2]);
      pts.push(x0Um + px * dx, y0Um + py * dy, z0Um + pz * dz);
      mags.push(speed);

      if (pz <= 0.06 || speed < 1e-6) break;
      const ds = 0.28 / speed;
      stepSafe(px, py, pz, 0.5 * ds * v0[0], 0.5 * ds * v0[1], 0.5 * ds * v0[2], pMid);
      if (!evalRT0(pMid[0], pMid[1], pMid[2], vMid)) break;
      const speedMid = Math.hypot(vMid[0], vMid[1], vMid[2]);
      if (speedMid < 1e-6) break;
      const dsFull = 0.28 / speedMid;
      const prevZ = pz;
      stepSafe(px, py, pz, dsFull * vMid[0], dsFull * vMid[1], dsFull * vMid[2], pNext);

      if (Math.hypot(pNext[0] - px, pNext[1] - py, pNext[2] - pz) < 1e-4) {
        // Fallback steepest-descent potential hop across 6-connected active neighbor if at saddle corner
        const ix = Math.floor(px), iy = Math.floor(py), iz = Math.floor(pz);
        const curIdx = iz * xy + iy * nx + ix;
        let bestPhi = phi[curIdx];
        let bx = ix, by = iy, bz = iz;
        const tryN = (nxI, nyI, nzI) => {
          const ni = nzI * xy + nyI * nx + nxI;
          if (act[ni] && phi[ni] < bestPhi - 1e-7) {
            bestPhi = phi[ni]; bx = nxI; by = nyI; bz = nzI;
          }
        };
        if (iz > 0) tryN(ix, iy, iz - 1);
        if (ix > 0) tryN(ix - 1, iy, iz);
        if (ix + 1 < nx) tryN(ix + 1, iy, iz);
        if (iy > 0) tryN(ix, iy - 1, iz);
        if (iy + 1 < ny) tryN(ix, iy + 1, iz);
        if (iz + 1 < nz) tryN(ix, iy, iz + 1);
        if (bx === ix && by === iy && bz === iz) break;
        pNext[0] = bx + 0.5; pNext[1] = by + 0.5; pNext[2] = bz + 0.5;
      }

      if (!crossedMid && prevZ >= zMidPlane && pNext[2] < zMidPlane) {
        crossedMid = true;
        midPlaneCrossings++;
      }
      px = pNext[0]; py = pNext[1]; pz = pNext[2];
    }

    if (pts.length >= 6) {
      streamlines.push({
        pointsUm: new Float32Array(pts),
        fluxMag: new Float32Array(mags),
        fluxWeight: seedFluxWeight,
        reachedOutlet: pz <= 0.6
      });
    }
  }

  return {
    streamlines,
    unconverged: false,
    inletFluxTotal: totalInletFlux,
    carriedFluxMidPlane: midPlaneCrossings * seedFluxWeight,
    midPlaneFluxRatio: (midPlaneCrossings * seedFluxWeight) / totalInletFlux
  };
}

/**
 * Serialize `(positions, indices)` (in physical `µm`) to a binary IEEE-754 little-endian `.STL` `Uint8Array`.
 */
export function encodeBinaryStl(positions, indices, headerLabel = "OpenImpala-Hub v0.7.2 3D Mesh (units: um)") {
  const nTris = (indices.length / 3) | 0;
  const buf = new ArrayBuffer(84 + nTris * 50);
  const u8 = new Uint8Array(buf);
  const hdrBytes = new TextEncoder().encode(headerLabel.slice(0, 79));
  u8.set(hdrBytes, 0);

  const dv = new DataView(buf);
  dv.setUint32(80, nTris, true);

  let off = 84;
  for (let t = 0; t < nTris; t++) {
    const i0 = indices[t * 3] * 3;
    const i1 = indices[t * 3 + 1] * 3;
    const i2 = indices[t * 3 + 2] * 3;
    const x0 = positions[i0], y0 = positions[i0 + 1], z0 = positions[i0 + 2];
    const x1 = positions[i1], y1 = positions[i1 + 1], z1 = positions[i1 + 2];
    const x2 = positions[i2], y2 = positions[i2 + 1], z2 = positions[i2 + 2];
    const ux = x1 - x0, uy = y1 - y0, uz = z1 - z0;
    const vx = x2 - x0, vy = y2 - y0, vz = z2 - z0;
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-12) { nx /= len; ny /= len; nz /= len; }

    dv.setFloat32(off, nx, true); dv.setFloat32(off + 4, ny, true); dv.setFloat32(off + 8, nz, true);
    dv.setFloat32(off + 12, x0, true); dv.setFloat32(off + 16, y0, true); dv.setFloat32(off + 20, z0, true);
    dv.setFloat32(off + 24, x1, true); dv.setFloat32(off + 28, y1, true); dv.setFloat32(off + 32, z1, true);
    dv.setFloat32(off + 36, x2, true); dv.setFloat32(off + 40, y2, true); dv.setFloat32(off + 44, z2, true);
    dv.setUint16(off + 48, 0, true);
    off += 50;
  }
  return u8;
}
