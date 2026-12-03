/**
 * Material-locked Coupled Electrochemistry & Bayesian Experiment Planner (`v0.6.0`).
 *
 * Strictly separates material physics so flow-cell concepts never leak onto Li-ion cathodes or vice versa:
 * 1. `evaluateVrfbFlowElectrode`: Vanadium Redox Flow (`VRFB`) compressed carbon felt (`mm`-scale thickness,
 *    area-specific resistance `ASR` in `Ω·cm²`, polarization `0–300 mA/cm²`, voltage efficiency `%`,
 *    Carman–Kozeny permeability `µm²`, and Darcy pressure gradient `kPa/cm`).
 * 2. `evaluateElectrochemistry`: Li-ion intercalation cathode (`NMC811` / `LFP`, `95 µm` coating,
 *    `0.5C–4C` galvanostatic discharge, electrolyte salt-depletion `C_lim`, and overpotential waterfall `mV`).
 * 3. `computePorousBedEstimates`: Non-electrode porous media Carman–Kozeny hydraulic permeability (`µm²`, `Darcy`).
 * 4. `fitMatern52GaussianProcess`: Matérn-5/2 GP posterior + Expected Improvement (`EI`) over `ASR_eff [Ω·cm²]`.
 */

import { strainFromClampingKpa } from "./generators.js?v=0.7.0";

const FARADAY = 96485.3321;
const THERMAL_V = (8.3144626 * 298.15) / FARADAY; // ~0.025693 V

export const CHEMISTRIES = {
  nmc811_li_ion: {
    key: "nmc811_li_ion",
    title: "NMC811 | Graphite Li-Ion (1 M LiPF6)",
    shortTitle: "NMC811 Li-Ion",
    vCutoffLow: 3.00,
    vPlotTop: 4.30,
    vPlotBot: 2.90,
    yTicks: [4.2, 3.8, 3.4, 3.0],
    c0: 1000.0,
    d0: 2.55e-10,
    kappa0: 0.96,
    sigma0: 45.0,
    tPlus: 0.37,
    i0: 1.7,
    arealCapMahCm2: 3.6,
    coatingThickUm: 95.0,
    ocv: (soc) => {
      const s = Math.min(0.995, Math.max(0.005, soc));
      return 3.42 + 0.76 * s - 0.12 * s * (1.0 - s) - 0.28 * Math.exp(-20.0 * s) + 0.07 * Math.exp(-16.0 * (1.0 - s));
    }
  },
  lfp_high_rate: {
    key: "lfp_high_rate",
    title: "LFP | Graphite Li-Ion (1.2 M LiPF6)",
    shortTitle: "LFP Li-Ion",
    vCutoffLow: 2.50,
    vPlotTop: 3.60,
    vPlotBot: 2.40,
    yTicks: [3.5, 3.2, 2.9, 2.6],
    c0: 1150.0,
    d0: 2.85e-10,
    kappa0: 1.08,
    sigma0: 52.0,
    tPlus: 0.38,
    i0: 2.1,
    arealCapMahCm2: 3.2,
    coatingThickUm: 90.0,
    ocv: (soc) => {
      const s = Math.min(0.995, Math.max(0.005, soc));
      return 3.32 + 0.045 * (s - 0.5) - 0.52 * Math.exp(-26.0 * s) + 0.16 * Math.exp(-22.0 * (1.0 - s));
    }
  }
};

/**
 * Evaluate Vanadium Redox Flow Battery (`VRFB`) performance for a compressed carbon felt electrode.
 * Uses realistic mm-scale felt thickness (`L_0 = 4.2 mm` uncompressed) and returns ASR in `Ω·cm²`.
 */
export function evaluateVrfbFlowElectrode({
  porosity,
  dEffZ,
  ssaInvUm,
  sigmaEffZ,
  clampingKpa = 195.0
}) {
  const kpa = Math.max(15.0, Number(clampingKpa) || 195.0);
  const strain = Math.min(0.75, Math.max(0.05, strainFromClampingKpa(kpa)));
  const uncompressedMm = 4.2;
  const feltThickMm = Math.max(0.95, uncompressedMm * (1.0 - strain));
  const lCm = feltThickMm * 0.1; // cm

  const eps = Math.max(0.15, porosity);
  const dRel = Math.max(0.02, dEffZ);
  const sigRel = Math.max(0.006, sigmaEffZ);
  const aS_cmInv = Math.max(80.0, (ssaInvUm || 0.065) * 1.0e4); // 1 µm^-1 = 1e4 cm^-1

  // Carman-Kozeny hydraulic permeability k [µm²] and Darcy pressure gradient at v_s = 2 mm/s (mu = 4.2 mPa·s)
  const permUm2 = ssaInvUm > 1e-4 ? (dRel * eps * eps) / (5.0 * ssaInvUm * ssaInvUm) : 10.0;
  const darcyKpaPerCm = (4.2e-3 * 0.002) / Math.max(1e-16, permUm2 * 1e-12) * 1e-5; // kPa/cm

  // 1.6 M V in 2 M H2SO4: kappa_0 = 0.28 S/cm; Nafion membrane ASR = 0.20 Ω·cm²
  const kappaEffScm = 0.28 * dRel;
  const asrMembrane = 0.20;
  const asrIonic = asrMembrane + lCm / (2.0 * Math.max(1e-4, kappaEffScm));

  // Intrinsic solid PAN carbon fibre sigma_0 ~ 55 S/cm -> felt sigma_eff ~ 0.5-4.5 S/cm + bipolar-plate contact resistance
  const sigmaEffScm = 55.0 * sigRel;
  const rContact = 0.035 + 0.62 * Math.exp(-kpa / 78.0);
  const asrElectronic = lCm / (2.0 * Math.max(1e-3, sigmaEffScm)) + rContact;

  // Exchange current density i_0 = 2.2 mA/cm² on activated carbon fibre surface
  const activeRoughness = aS_cmInv * lCm; // cm²/cm²
  const i0AreaAcm2 = activeRoughness * 2.2e-3;

  // Convective-diffusive limiting current density [A/cm²] scales with D_eff and hydraulic permeability
  const jLimAcm2 = Math.max(0.28, 0.95 * dRel * Math.pow(Math.max(0.5, permUm2) / 16.0, 0.22));

  const ocvV = 1.40;
  const jGridMa = Array.from({ length: 31 }, (_, k) => k * 10); // 0 .. 300 mA/cm²
  const polPts = jGridMa.map((jMa) => {
    const jA = jMa * 1e-3;
    const dvIon = jA * asrIonic;
    const dvElec = jA * asrElectronic;
    const dvKin = jA > 0 ? 2.0 * THERMAL_V * Math.asinh(jA / Math.max(1e-5, 2.0 * i0AreaAcm2)) : 0.0;
    const theta = Math.min(0.95, jA / jLimAcm2);
    const dvMt = jA > 0 ? 2.0 * THERMAL_V * Math.abs(Math.log(1.0 - theta)) + 0.028 * theta / Math.max(0.18, dRel) : 0.0;
    return {
      jMaCm2: jMa,
      vDis: Math.max(0.65, ocvV - dvIon - dvElec - dvKin - dvMt),
      vChg: Math.min(1.95, ocvV + dvIon + dvElec + dvKin + dvMt),
      etaIonicMv: dvIon * 1000.0,
      etaElectronicMv: dvElec * 1000.0,
      etaKineticMv: dvKin * 1000.0,
      etaMassTransMv: dvMt * 1000.0
    };
  });

  const barCurrents = [50, 100, 150, 250];
  const bars = barCurrents.map((jMa) => polPts.find((p) => p.jMaCm2 === jMa) || polPts[15]);
  const ref150 = polPts[15]; // 150 mA/cm² operating point
  const totalEta150V = (ref150.etaIonicMv + ref150.etaElectronicMv + ref150.etaKineticMv + ref150.etaMassTransMv) * 1e-3;
  const asrCellOhmCm2 = totalEta150V / 0.150;
  // Effective objective including equivalent hydraulic pumping loss across compressed felt
  const pumpPenaltyOhmCm2 = 0.18 * darcyKpaPerCm * lCm;
  const asrEffectiveOhmCm2 = asrCellOhmCm2 + pumpPenaltyOhmCm2;
  const voltEff150Pct = (ref150.vDis / ref150.vChg) * 100.0;

  return {
    mode: "vrfb",
    title: "Vanadium Redox Flow (1.6 M V, H₂SO₄)",
    shortTitle: "Vanadium Flow (VRFB)",
    feltThickMm,
    permUm2,
    darcyKpaPerCm,
    asrCellOhmCm2,
    asrEffectiveOhmCm2,
    asrIonicOhmCm2: asrIonic,
    asrElectronicOhmCm2: asrElectronic,
    voltEff150Pct,
    ocvV,
    polPts,
    bars
  };
}

export function evaluateElectrochemistry({
  porosity,
  dEffZ,
  ssaInvUm,
  sigmaEffZ,
  thicknessUm,
  chemistryKey = "nmc811_li_ion",
  cRates = [0.5, 1.0, 2.0, 4.0]
}) {
  const chem = CHEMISTRIES[chemistryKey] || CHEMISTRIES.nmc811_li_ion;
  const effThickUm = Math.min(220.0, Math.max(chem.coatingThickUm, Number(thicknessUm) || chem.coatingThickUm));
  const lEffM = effThickUm * 1.0e-6;

  const epsEff = Math.max(0.02, porosity);
  const dRel = Math.max(1.0e-4, dEffZ);
  const sigRel = Math.max(0.015, sigmaEffZ);
  const aS = Math.max(2.5e4, (ssaInvUm || 0.08) * 1.0e6); // m^-1

  const dEffM2S = chem.d0 * dRel;
  const kappaEff = chem.kappa0 * dRel;
  const sigmaEff = chem.sigma0 * sigRel;

  const jLimAM2 = (2.4 * FARADAY * dEffM2S * chem.c0) / (Math.max(0.05, 1.0 - chem.tPlus) * lEffM);
  const i1CAM2 = chem.arealCapMahCm2 * 10.0;
  const jLimMaCm2 = jLimAM2 / 10.0;
  const cLim = jLimAM2 / Math.max(1e-9, i1CAM2);
  const lStackM = 2.6 * lEffM;
  const tauDiffS = (epsEff * lStackM * lStackM) / Math.max(1e-18, Math.PI * Math.PI * dEffM2S);

  const nPts = 64;
  const curves = cRates.map((cRate) => {
    const cr = Math.max(0.05, cRate);
    const iApp = cr * i1CAM2;
    const dvIon = (iApp * lEffM) / (2.2 * Math.max(1e-6, kappaEff));
    const dvElec = (iApp * lEffM) / (3.0 * Math.max(1e-6, sigmaEff));
    const jBv = iApp / Math.max(1e-6, 2.0 * lEffM * aS * chem.i0);
    const dvKin = 2.0 * THERMAL_V * Math.asinh(jBv);

    const capPts = [];
    const voltPts = [];
    let midDvConc = 0.0;

    for (let k = 0; k <= nPts; k++) {
      const u = (0.99 * k) / nPts;
      const tS = (3600.0 * u) / cr;
      const relax = 1.0 - Math.exp(-tS / Math.max(0.25, tauDiffS));
      const thetaDep = (iApp / Math.max(1e-6, jLimAM2)) * relax;
      if (thetaDep >= 0.985) {
        if (capPts.length > 0) {
          capPts.push(u * 100.0);
          voltPts.push(chem.vCutoffLow);
        }
        break;
      }
      const dvConc = 3.2 * THERMAL_V * (1.0 - chem.tPlus) * Math.abs(Math.log(Math.max(0.008, 1.0 - thetaDep)));
      if (Math.abs(u - 0.50) < 0.025) midDvConc = dvConc;
      const vTerm = chem.ocv(1.0 - u) - dvIon - dvElec - dvKin - dvConc;
      if (vTerm <= chem.vCutoffLow) {
        capPts.push(u * 100.0);
        voltPts.push(chem.vCutoffLow);
        break;
      }
      capPts.push(u * 100.0);
      voltPts.push(vTerm);
    }
    if (capPts.length === 0) {
      capPts.push(0.0);
      voltPts.push(chem.vCutoffLow);
    }
    if (midDvConc === 0.0) {
      const thEnd = Math.min(0.975, iApp / Math.max(1e-6, jLimAM2));
      midDvConc = 3.2 * THERMAL_V * (1.0 - chem.tPlus) * Math.abs(Math.log(Math.max(0.015, 1.0 - thEnd)));
    }
    return {
      cRate: cr,
      currentMaCm2: iApp / 10.0,
      accessibleCapPct: capPts[capPts.length - 1],
      etaIonicMv: dvIon * 1000.0,
      etaElectronicMv: dvElec * 1000.0,
      etaKineticMv: dvKin * 1000.0,
      etaConcentrationMv: midDvConc * 1000.0,
      capPts,
      voltPts
    };
  });

  const cap4C = curves[curves.length - 1]?.accessibleCapPct ?? 0.0;

  return {
    mode: "li_ion",
    chemistryKey: chem.key,
    chemistryTitle: chem.title,
    shortTitle: chem.shortTitle,
    effectiveThicknessUm: effThickUm,
    limitingCurrentMaCm2: jLimMaCm2,
    limitingCRate: Math.min(18.0, Math.max(0.15, cLim)),
    accessibleCap4CPct: cap4C,
    diffusionRelaxationS: tauDiffS,
    vPlotTop: chem.vPlotTop,
    vPlotBot: chem.vPlotBot,
    yTicks: chem.yTicks,
    curves
  };
}

export function computePorousBedEstimates({ porosity, dEffZ, ssaInvUm }) {
  const permUm2 = ssaInvUm > 1e-4 && dEffZ > 1e-6
    ? (dEffZ * porosity * porosity) / (5.0 * ssaInvUm * ssaInvUm)
    : 0.0;
  const permDarcy = permUm2 / 0.986923;
  return { permUm2, permDarcy };
}

function erfApprox(x) {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return sign * y;
}

export function fitMatern52GaussianProcess(obsX, obsY, gridX) {
  const n = obsX.length;
  if (n === 0) {
    return {
      mu: gridX.map(() => 0.85),
      sd: gridX.map(() => 0.18),
      ei: gridX.map(() => 0.05),
      suggestedX: 195.0,
      bestObsX: null,
      bestObsY: null
    };
  }
  let bestIdx = 0;
  for (let i = 1; i < n; i++) if (obsY[i] < obsY[bestIdx]) bestIdx = i;
  const bestObsX = obsX[bestIdx];
  const bestObsY = obsY[bestIdx];

  const yMean = obsY.reduce((a, b) => a + b, 0) / n;
  const yCent = obsY.map((v) => v - yMean);
  const yVar = Math.max(0.015, yCent.reduce((a, b) => a + b * b, 0) / Math.max(1, n));
  const sf2 = yVar * 1.35;
  const span = Math.max(1e-6, gridX[gridX.length - 1] - gridX[0]);
  const ell = 0.28 * span;
  const sn2 = sf2 * 0.015;

  const matern52 = (a, b) => {
    const r = Math.abs(a - b) / ell;
    const s5 = Math.sqrt(5.0) * r;
    return sf2 * (1.0 + s5 + (5.0 / 3.0) * r * r) * Math.exp(-s5);
  };

  const aug = Array.from({ length: n }, (_, r) => [
    ...Array.from({ length: n }, (__, c) => matern52(obsX[r], obsX[c]) + (r === c ? sn2 : 0.0)),
    yCent[r],
    ...Array.from({ length: n }, (__, c) => (r === c ? 1.0 : 0.0))
  ]);
  const totalCols = 2 * n + 1;
  for (let i = 0; i < n; i++) {
    let piv = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(aug[r][i]) > Math.abs(aug[piv][i])) piv = r;
    [aug[i], aug[piv]] = [aug[piv], aug[i]];
    const div = Math.abs(aug[i][i]) < 1e-10 ? 1e-10 : aug[i][i];
    for (let c = i; c < totalCols; c++) aug[i][c] /= div;
    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const fac = aug[r][i];
      for (let c = i; c < totalCols; c++) aug[r][c] -= fac * aug[i][c];
    }
  }
  const alpha = aug.map((row) => row[n]);
  const kInv = aug.map((row) => row.slice(n + 1));

  const mu = new Array(gridX.length);
  const sd = new Array(gridX.length);
  const ei = new Array(gridX.length);
  let bestEi = -1.0;
  let suggestedX = 195.0;

  for (let g = 0; g < gridX.length; g++) {
    const x = gridX[g];
    const kx = obsX.map((ox) => matern52(x, ox));
    let m = yMean;
    for (let i = 0; i < n; i++) m += kx[i] * alpha[i];

    let vRed = 0.0;
    for (let r = 0; r < n; r++) {
      let rowDot = 0.0;
      for (let c = 0; c < n; c++) rowDot += kInv[r][c] * kx[c];
      vRed += kx[r] * rowDot;
    }
    const s = Math.sqrt(Math.max(1e-6, sf2 - vRed));
    mu[g] = m;
    sd[g] = s;

    const imp = bestObsY - m - 0.005;
    const z = imp / s;
    const cdf = 0.5 * (1.0 + erfApprox(z / Math.SQRT2));
    const pdf = Math.exp(-0.5 * z * z) / Math.sqrt(2.0 * Math.PI);
    const eiVal = Math.max(0.0, imp * cdf + s * pdf);
    ei[g] = eiVal;

    const minDist = Math.min(...obsX.map((ox) => Math.abs(x - ox)));
    if (minDist > 12.0 && eiVal > bestEi) {
      bestEi = eiVal;
      suggestedX = x;
    }
  }

  return { mu, sd, ei, suggestedX, bestObsX, bestObsY };
}
