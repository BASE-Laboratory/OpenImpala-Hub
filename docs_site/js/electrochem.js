/**
 * Coupled Cell Electrochemistry (`electrochem.py` port) & Autonomous Experiment Steering (`steering.py` port).
 *
 * Computes:
 * 1. Salt-depletion limiting current density `J_lim` [mA/cm^2] & critical C-rate `C_lim`,
 * 2. Newman porous-electrode ohmic (`eta_ionic`, `eta_electronic`), Butler-Volmer (`eta_kinetic`),
 *    and transient Nernst-Planck concentration (`eta_concentration`) overpotentials across 0.5C-4C,
 * 3. Non-electrode Carman-Kozeny hydraulic permeability (`k` [um^2, Darcy]) + Gibson-Ashby stiffness,
 * 4. Series cell resistance `R_cell` & Matérn-5/2 Gaussian Process posterior + Expected Improvement (`EI`).
 */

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
    d0: 2.6e-10,
    kappa0: 1.05,
    sigma0: 42.0,
    tPlus: 0.38,
    i0: 1.5,
    arealCapMahCm2: 3.5,
    minThickUm: 65.0,
    ocv: (soc) => {
      const s = Math.min(0.995, Math.max(0.005, soc));
      return 3.42 + 0.76 * s - 0.12 * s * (1.0 - s) - 0.28 * Math.exp(-20.0 * s) + 0.07 * Math.exp(-16.0 * (1.0 - s));
    }
  },
  lfp_high_rate: {
    key: "lfp_high_rate",
    title: "LFP | Graphite High-Rate (1.2 M LiPF6)",
    shortTitle: "LFP High-Rate",
    vCutoffLow: 2.50,
    vPlotTop: 3.60,
    vPlotBot: 2.40,
    yTicks: [3.5, 3.2, 2.9, 2.6],
    c0: 1200.0,
    d0: 3.2e-10,
    kappa0: 1.18,
    sigma0: 55.0,
    tPlus: 0.38,
    i0: 2.1,
    arealCapMahCm2: 2.8,
    minThickUm: 55.0,
    ocv: (soc) => {
      const s = Math.min(0.995, Math.max(0.005, soc));
      return 3.32 + 0.045 * (s - 0.5) - 0.52 * Math.exp(-26.0 * s) + 0.16 * Math.exp(-22.0 * (1.0 - s));
    }
  },
  vanadium_flow_felt: {
    key: "vanadium_flow_felt",
    title: "Vanadium Redox Flow Carbon Felt (1.6 M V)",
    shortTitle: "Vanadium Flow (VRFB)",
    vCutoffLow: 0.90,
    vPlotTop: 1.58,
    vPlotBot: 0.86,
    yTicks: [1.5, 1.3, 1.1, 0.9],
    c0: 1600.0,
    d0: 3.9e-10,
    kappa0: 24.0,
    sigma0: 380.0,
    tPlus: 0.70,
    i0: 4.2,
    arealCapMahCm2: 8.0,
    minThickUm: 95.0,
    ocv: (soc) => {
      const s = Math.min(0.99, Math.max(0.01, soc));
      return 1.39 + 2.0 * THERMAL_V * Math.log(s / (1.0 - s));
    }
  }
};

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
  const effThickUm = Math.min(800.0, Math.max(chem.minThickUm, Number(thicknessUm) || 96.0));
  const lEffM = effThickUm * 1.0e-6;

  const epsEff = Math.max(0.02, porosity);
  const dRel = Math.max(1.0e-4, dEffZ);
  const sigRel = Math.max(0.012, sigmaEffZ);
  const aS = Math.max(2.5e4, (ssaInvUm || 0.08) * 1.0e6); // m^-1

  const dEffM2S = chem.d0 * dRel;
  const kappaEff = chem.kappa0 * dRel;
  const sigmaEff = chem.sigma0 * sigRel;

  const jLimAM2 = (3.0 * FARADAY * dEffM2S * chem.c0) / (Math.max(0.05, 1.0 - chem.tPlus) * lEffM);
  const i1CAM2 = chem.arealCapMahCm2 * 10.0;
  const jLimMaCm2 = jLimAM2 / 10.0;
  const cLim = jLimAM2 / Math.max(1e-9, i1CAM2);
  const tauDiffS = (epsEff * lEffM * lEffM) / Math.max(1e-18, Math.PI * Math.PI * dEffM2S);

  const nPts = 64;
  const curves = cRates.map((cRate) => {
    const cr = Math.max(0.05, cRate);
    const iApp = cr * i1CAM2;
    const dvIon = (iApp * lEffM) / (3.0 * Math.max(1e-6, kappaEff));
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
      if (thetaDep >= 0.992) {
        if (capPts.length > 0) {
          capPts.push(u * 100.0);
          voltPts.push(chem.vCutoffLow);
        }
        break;
      }
      const dvConc = 2.0 * THERMAL_V * (1.0 - chem.tPlus) * Math.abs(Math.log(Math.max(0.008, 1.0 - thetaDep)));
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
      const thEnd = Math.min(0.985, iApp / Math.max(1e-6, jLimAM2));
      midDvConc = 2.0 * THERMAL_V * (1.0 - chem.tPlus) * Math.abs(Math.log(Math.max(0.015, 1.0 - thEnd)));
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

  return {
    chemistryKey: chem.key,
    chemistryTitle: chem.title,
    shortTitle: chem.shortTitle,
    effectiveThicknessUm: effThickUm,
    limitingCurrentMaCm2: jLimMaCm2,
    limitingCRate: Math.min(18.0, Math.max(0.15, cLim)),
    diffusionRelaxationS: tauDiffS,
    vPlotTop: chem.vPlotTop,
    vPlotBot: chem.vPlotBot,
    yTicks: chem.yTicks,
    curves
  };
}

export function computePorousBedEstimates({ porosity, dEffZ, ssaInvUm, solidYoungsGpa = 68.0 }) {
  const solidFrac = Math.max(0.0, 1.0 - porosity);
  const eGpa = solidFrac > 1e-4 ? solidYoungsGpa * Math.pow(solidFrac, 1.85) : 0.0;
  // Carman-Kozeny hydraulic permeability: k = (D_eff * eps^2) / (5 * SSA^2) [um^2]
  const permUm2 = ssaInvUm > 1e-4 && dEffZ > 1e-6
    ? (dEffZ * porosity * porosity) / (5.0 * ssaInvUm * ssaInvUm)
    : 0.0;
  const permDarcy = permUm2 / 0.986923;
  return { eGpa, permUm2, permDarcy };
}

export function computeCellResistance({
  dEffZ,
  sigmaEffZ,
  ssaInvUm,
  thicknessRatio = 1.0,
  wIon = 0.54,
  wElec = 0.34,
  wKin = 0.12
}) {
  const dTilde = Math.max(0.004, dEffZ);
  const sigTilde = Math.max(0.012, sigmaEffZ * 7.5);
  const aTilde = Math.max(0.004, ((ssaInvUm || 0.08) * 1.0e6) / 1.2e5);
  const lRatio = Math.max(0.22, thicknessRatio);
  return wIon / Math.pow(dTilde, 1.42) + (wElec * lRatio) / sigTilde + wKin / aTilde;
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
      mu: gridX.map(() => 2.2),
      sd: gridX.map(() => 0.45),
      ei: gridX.map(() => 0.1),
      suggestedX: 215.0,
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
  const yVar = Math.max(0.10, yCent.reduce((a, b) => a + b * b, 0) / Math.max(1, n));
  const sf2 = yVar * 1.35;
  const span = Math.max(1e-6, gridX[gridX.length - 1] - gridX[0]);
  const ell = 0.26 * span;
  const sn2 = sf2 * 0.012;

  const matern52 = (a, b) => {
    const r = Math.abs(a - b) / ell;
    const s5 = Math.sqrt(5.0) * r;
    return sf2 * (1.0 + s5 + (5.0 / 3.0) * r * r) * Math.exp(-s5);
  };

  // Gauss-Jordan symmetric solve (n <= 36)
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
      const f = aug[r][i];
      for (let c = i; c < totalCols; c++) aug[r][c] -= f * aug[i][c];
    }
  }
  const alpha = aug.map((row) => row[n]);
  const Kinv = aug.map((row) => row.slice(n + 1));

  const mu = [];
  const sd = [];
  const ei = [];
  let maxEi = -1.0;
  let suggestedX = gridX[Math.floor(gridX.length / 2)];
  const minDist = 0.03 * span;

  for (const gx of gridX) {
    const ks = obsX.map((ox) => matern52(gx, ox));
    let m = yMean;
    for (let i = 0; i < n; i++) m += ks[i] * alpha[i];
    let vRed = 0.0;
    for (let i = 0; i < n; i++) {
      let s = 0.0;
      for (let j = 0; j < n; j++) s += Kinv[i][j] * ks[j];
      vRed += ks[i] * s;
    }
    const sigma = Math.sqrt(Math.max(1e-6, sf2 - vRed));
    mu.push(m);
    sd.push(sigma);

    // Expected Improvement for minimization: EI(x) = (y_best - mu) Phi(Z) + sigma phi(Z)
    const imp = bestObsY - m - 0.01;
    const z = imp / sigma;
    const pdf = Math.exp(-0.5 * z * z) / Math.sqrt(2.0 * Math.PI);
    const cdf = 0.5 * (1.0 + erfApprox(z / Math.SQRT2));
    const eiVal = Math.max(0.0, imp * cdf + sigma * pdf);
    ei.push(eiVal);

    const tooClose = obsX.some((ox) => Math.abs(ox - gx) < minDist);
    if (!tooClose && eiVal > maxEi) {
      maxEi = eiVal;
      suggestedX = gx;
    }
  }

  return { mu, sd, ei, suggestedX, bestObsX, bestObsY };
}
