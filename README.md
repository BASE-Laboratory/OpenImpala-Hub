---
title: The OpenImpala Hub
emoji: 🔋
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
license: bsd-3-clause
---

# The OpenImpala Hub (`v0.8.0`)

[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)
[![Layer 4: Service](https://img.shields.io/badge/BASE_Lab-Layer_4_Service-0d9488)](AGENTS.md)
[![OpenImpala](https://img.shields.io/badge/Solver-OpenImpala_v5.4-2563eb)](https://github.com/BASE-Laboratory/OpenImpala)
[![SMS Mechanics](https://img.shields.io/badge/Mechanics-SMS_Fortran_3D-7c3aed)](https://github.com/BASE-Laboratory/structural_mechanics_solver)
[![Live Browser App](https://img.shields.io/badge/Live_Demo-GitHub_Pages-0035F5)](https://base-laboratory.github.io/OpenImpala-Hub/)

**The OpenImpala Hub** is an interactive research workbench for **3D X-ray tomogram threshold-to-$\tau$ sensitivity certification**, **hardware-accelerated WebGL2 3D surface, volumetric & streamline inspection**, **ring-artefact screened 3D/4D synchrotron tomography streaming (`basecoat` + `BatteryExplorer`)**, **converged 3-axis steady-state transport simulation (`OpenImpala`)**, **3D finite-volume linear elasticity (`SMS`)**, and **Bayesian Matérn-5/2 compression experiment planning**.

- **Always-On Browser Workbench (£0/mo GitHub Pages + Web Worker `MG-PCG` 3D Solver + OME-Zarr Streaming):** [https://base-laboratory.github.io/OpenImpala-Hub/](https://base-laboratory.github.io/OpenImpala-Hub/)

Developed by the **[BASE Laboratory](https://beamline.science/)** at the University of Greenwich ([GitHub](https://github.com/BASE-Laboratory)).

- **Maintainer:** Dr. James Le Houx (`j.lehoux@greenwich.ac.uk`)
- **Contributors & Research Lineage:**
  - **James Le Houx** (PI — [`OpenImpala`](https://github.com/BASE-Laboratory/OpenImpala), [`basecoat`](https://github.com/BASE-Laboratory/basecoat), [`SMS`](https://github.com/BASE-Laboratory/structural_mechanics_solver) multiphysics architecture, tomogram certification & workbench design)
  - **Peter Soar** ([`structural_mechanics_solver` (`SMS`)](https://github.com/BASE-Laboratory/structural_mechanics_solver) & [`basecoat`](https://github.com/BASE-Laboratory/basecoat) — 3D staggered-MAC voxel finite-volume linear elasticity, homogenised effective stiffness, and von Mises stress fields)
  - **Ali Humza Butt** ([`BatteryExplorer`](https://github.com/BASE-Laboratory/BatteryExplorer) & MSc dissertation *The Battery Explorer: Interactive Visualisation of 4D Battery Imaging Data*, University of Greenwich, 2026 — Marching Cubes 3D threshold/histogram workflow, cylindrical `r/R` rim masking, dual-ended 3-axis clip box, spatial defect clustering, and lazy chunked TIFF/Zarr streaming)
  - **Asif Ali** ([`PorousDiff`](https://github.com/BASE-Laboratory/PorousDiff) — 3D load-conditioned diffusion synthesis & Diamond `I12` carbon-felt compression dataset curation)
  - **Calum Green** ([`basecoat`](https://github.com/BASE-Laboratory/basecoat), [`X-FUSE`](https://github.com/BASE-Laboratory/X-FUSE), [`OpenLSR-X`](https://github.com/BASE-Laboratory/OpenLSR-X) & Diamond `I13-2` Zeolite 13X benchmark dataset)

---

## Key Capabilities (`v0.8.0`)

1. **Headline 3D Threshold $\rightarrow \tau(T)$ Sensitivity & Tomogram Certification Workbench**
   - Sweep segmentation thresholds interactively on raw 3D X-ray CT scans (`Full scan 2×` or `Native 1×`) alongside the 3D intensity histogram, cylindrical `r/R` rim cutoff, and dual-ended `X/Y/Z` clip planes, then evaluate a converged `MG-PCG` $\tau_Z(T)$ sensitivity curve across a plausible threshold band `[T - ΔT .. T + ΔT]` to see how segmentation uncertainty propagates into tortuosity factor and pinching throats.
   - Hardware-accelerated WebGL2 (`three.js` + `OrbitControls` + `THREE.Data3DTexture` `GLSL3` volumetric ray-marching, with automatic software fallback) supporting 60 fps orbit, pan, zoom, `Surface` vs `Full volume` (`Thresholded`, `Full X-ray`, `MIP`), 3-category 6-connected pore/void cluster analysis (`Through-connected`, `Boundary-truncated`, and `Enclosed internal voids` in `µm³`), continuous 3D `|J / J₀|` flux fields & converged `-D∇φ` 3D streamlines, Marching Cubes `SSA_mesh` consistency, `SMS` von Mises stress maps, and binary `.STL` (`µm`) export.
2. **Three Calibrated Sample Sources (`Generate 3D` · `Real XCT` · `Upload`)**
   - **`Generate 3D` (Shared `Mulberry32` JS/Python Mass-Conserving Periodic DEM & Elastica Engine):** Periodic elastica-draped PAN carbon felt (`45–451 kPa`, calibrated to DLS `I12`), mass-conserving calendered 3-phase Li-ion cathodes (`NMC811 / LFP` with disjoint Laguerre flat contact facets & patchy floc `CBD`), and calendered oblate-platelet Flake Graphite Li-ion anodes ($\mathbf{n} \propto \mathbf{F}^{-T}\mathbf{n}_0$ alignment + negative-electrode `BPX v1.0` export), each paired with a synthetic 8-bit `Pseudo-XCT` forward attenuation volume.
   - **`Real XCT` (Curated OME-Zarr v0.4 Library, `radial_ring_r2 < 0.08`):**
     - **Diamond Light Source `I12` Virgin PAN Carbon Felt (`451 kPa` @ `1.30 µm/px`, Optical Module 4, `128 × 192 × 192`, 3D Paganin + tubular axial-closed `labels/phase`)**
     - **Commercial Cracked Polycrystalline NMC Li-Ion Cathode Nano-CT (`0.26 µm/px`, `96 × 176 × 192`, Zenodo [`10.5281/zenodo.12633623`](https://doi.org/10.5281/zenodo.12633623), Tang et al., *Nat. Commun.* 16, 11293 (2025))**
     - **Toray Carbon-Paper Gas Diffusion Layer Micro-CT (`2.25 µm/px`, `40 × 256 × 256`, Zenodo [`10.5281/zenodo.12633623`](https://doi.org/10.5281/zenodo.12633623))**
     - **Diamond Light Source `I13-2` Zeolite 13X Capillary + `500 µm` Ruby Fiducial (`3.25 µm/px`, `48 × 400 × 400`, Zenodo [`10.5281/zenodo.14245751`](https://doi.org/10.5281/zenodo.14245751), Green et al., *Sci. Data* 12, 329 (2025))**
     - **Canonical `OpenImpala` 2-Phase Porous Reference (`SampleData_2Phase_stack_3d_1bit.tif`, `1.0 µm/px`, `100 × 100 × 100`)**
   - **`Upload`:** Spec-compliant `.npy`, `.tif`, `.ome.zarr.zip`, and `.h5` ingestion with physical `µm` calibration.
3. **Analytical Transport & Mechanics Validation Suite**
   - Five executable benchmarks verifying straight parallel Z channels (`τ_Z = 1.000`), BCC sphere lattice vs Maxwell bound, constricted pinhole flux conservation & streamline threading, DLS `I12` vs C++ AMReX `OpenImpala`, and analytical `SMS` uniaxial column stiffness & Hashin–Shtrikman bounds.

---

## Run Locally in Under 10 Minutes

### Option A — Docker Compose

```bash
git clone https://github.com/BASE-Laboratory/OpenImpala-Hub.git
cd OpenImpala-Hub
docker compose up --build
```

### Option B — Python Virtual Environment (`Linux x86_64` C++/MPI + Optional Fortran `SMS`)

```bash
git clone https://github.com/BASE-Laboratory/OpenImpala-Hub.git
cd OpenImpala-Hub
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[mpi,sms,dev]"  # omit ,sms if gfortran or private SMS access is unavailable

# Verify Layer 4 boundaries, voxel scale consistency, & analytical sanity gate (tau = 1.0000)
python -m basecoat.layers .
python scripts/verify_nexus_voxel_size.py
openimpala-hub verify

# Launch interactive web workbench on port 7860
openimpala-hub serve --host 0.0.0.0 --port 7860
```

---

## CLI & JSON REST API Contract

### Command-Line Interface

```bash
openimpala-hub --help
openimpala-hub presets
openimpala-hub verify
openimpala-hub run --preset carbon_felt_compression --clamping-kpa 180 --mechanics --chemistry vrfb_carbon_felt --output-bundle report_180kpa.zip
openimpala-hub run --preset composite_cathode_3phase --electrode-role positive --virtual-compress-strain 0.20 --chemistry nmc811_li_ion --json
```

### HTTP JSON Endpoints

- `GET /healthz` — Container health, `hub_version` (`0.7.2`), `openimpala` / `basecoat` versions, and active solver backend.
- `GET /api/v1/presets` — Machine-readable preset catalogue.
- `POST /api/v1/upload` — Stage `.tif`, `.npy`, `.h5`, or `.ome.zarr.zip` into UUID-isolated storage with zip-slip validation and return pre-solve histogram & calibration metadata.
- `POST /api/v1/solve` — Execute a preset or custom `{"microstructure": {...}, "solve": {...}}` payload and return `SolveRunSummary` JSON.
- `GET /api/v1/bundle/<run_id>.zip` — Stream the reproducible `.zip` report bundle (`manifest.json`, `metrics.json`, `bpx_parameters.json`, `reproduce.py`, publication PNGs, and `microstructure.ome.zarr`).

---

## Cloud, GitHub Pages & Serverless GPU Deployment

- **Always-On Static Browser Workbench (£0/month GitHub Pages):** Built via [`scripts/build_pages_zarr_demo.py`](scripts/build_pages_zarr_demo.py) and deployed from [`docs_site/`](docs_site/) by [`.github/workflows/pages.yml`](.github/workflows/pages.yml) to `https://base-laboratory.github.io/OpenImpala-Hub/`.
- **Container PaaS / VPS (`Dockerfile`):** Listens on `PORT=7860` as non-root `uid=1000` with `/healthz` healthchecks.
- **Zero-Idle-Cost Serverless + Per-Second L4 GPU Burst (`deploy/modal_app.py`):**
  ```bash
  pip install -e ".[modal]"
  python deploy/modal_app.py --check
  modal deploy deploy/modal_app.py
  ```

---

## Ecosystem Governance & Licence

`OpenImpala-Hub` is a **Layer 4 Service** in the BASE Laboratory 4-layer architecture ([`ECOSYSTEM.md`](https://github.com/BASE-Laboratory/basecoat/blob/main/ECOSYSTEM.md)) and is released under the **BSD 3-Clause License** ([`LICENSE`](LICENSE)).
