# Changelog

## `v0.7.2` — 2026-12-09

### Ecosystem Attribution & Live-Presentation Polish
- **Contributors & Attribution:** Added **Peter Soar** (`SMS` 3D staggered-MAC voxel finite-volume linear elasticity solver & `basecoat`) and **Calum Green** (`basecoat`, `X-FUSE`, `OpenLSR-X`, and the bundled DLS `I13-2` Zeolite 13X dataset) across the persistent footer, `Cite & Credits` modal (including `@software{Soar2026SMS}` BibTeX), `CITATION.cff`, `pyproject.toml`, and `README.md`.
- **Seamless 3D XCT Mode Switching & Capillary Rim Commit:** Switching from `Threshold & τ(T)` to `3D flux & streamlines`, `Pore & void clusters`, `3D stress σ_vM`, or `Solid & binder` while inspecting a public XCT scan now auto-solves that scan on demand in the Web Worker (keeping `#sample-subtitle` and `#sel-3d-source` strictly synced), and `Solve & commit T →` now preserves the cylindrical `r/R` capillary rim mask.
- **Modal & Validation Polish:** Replaced raw markdown backticks in `#quickstart-modal` with `<code>` tags, synced `OpenImpala 5.4.0` / `Hub 0.7.2` across exported Python scripts and BPX/metrics JSON, and added a 1-click `Run all 5 checks` action to the `Validation` tab.

## `v0.7.1` — 2026-12-03

### GPU WebGL2 Full 3D Volumetric Ray-Casting & Continuous 3D Flux Field
- **Full 3D Volumetric Display Toggle (`Surface` vs `Full volume`):** Keeps fast Marching Cubes surface extraction as the default while adding 1-click WebGL2 `THREE.Data3DTexture` + `GLSL3` Beer–Lambert volumetric ray-marching across all 3D modes (`Threshold & τ(T)` with `Thresholded`, `Full X-ray`, and `MIP` transfer modes; `Solid & binder`; `Pore & void clusters`; and `3D stress σ_vM`), honoring dual-ended `X/Y/Z` clip boxes, cylindrical `r/R` rim masking, and both perspective & orthographic cameras.
- **Continuous 3D Diffusive Flux Field (`Streamlines` | `Full flux field` | `Field + lines`):** Added full 3D volumetric `|J / J₀|` flux rendering with interactive `Low-flux cutoff` (`0–80%`) and Fresnel smoked-glass solid silhouettes, optionally overlaid with `RT0` `-D∇φ` streamline tubes.

## `v0.7.0` — 2026-12-03

### Headline 3D Threshold $\rightarrow \tau(T)$ Certification & WebGL Workbench
- **Interactive 3D Threshold & $\tau(T)$ Sensitivity Explorer:** Added pre-segmentation 3D X-ray CT threshold exploration paired with a 256-bin 3D intensity histogram, live Marching Cubes surface extraction, cylindrical rim cutoff (`r / R`), dual-ended `X / Y / Z` clip planes, and one-click `MG-PCG` $\tau_Z(T)$ sensitivity sweeps across plausible threshold bands `[T - ΔT .. T + ΔT]`.
- **Hardware-Accelerated WebGL2 Scene + Preserved Fallback:** Integrated vendored zero-CDN `three.module.min.js` + `OrbitControls` (`MIT`) for 60 fps orbit, pan, zoom, GPU clipping planes, synced 2D slice plane overlay, and binary `.STL` (`µm`) export, keeping the existing CPU ray-caster (`render3d_fallback.js`) untouched for software/headless environments.
- **Research Lineage & Attribution:** Credited **Ali Humza Butt** (*The Battery Explorer: Interactive Visualisation of 4D Battery Imaging Data*, MSc Dissertation COMP1252, University of Greenwich, 2026) across the `Cite & Credits` modal, `CITATION.cff`, `README.md`, and automated test suite for the Marching Cubes 3D threshold/histogram workflow, cylindrical `r/R` rim masking, dual-ended 3-axis clip box, lazy tab gating, and 3D spatial defect clustering design.

### Solver Convergence, Metrology & Validation Fixes
- **Single Source of Truth for Voxel Pitch (`1.30 µm/px` on DLS `I12`):** Unified all stale `1.6 µm` references on DLS `I12` carbon felt to `1.30 µm/px` (Optical Module 4) across Python presets, `README.md`, `manifest.json`, OME-Zarr `.zattrs`, and `zarr_io.js`, enforced by `scripts/verify_nexus_voxel_size.py` and `pytest`.
- **Converged `Float64Array` `MG-PCG` Solver (`|ΔJ / J| < 0.1%`):** Replaced the 64-sweep `Float32` SOR clamp in `pcg_solver.js` with multigrid-warm-started `Float64Array` Preconditioned Conjugate Gradient (`MG-PCG`), eliminating the `5.5–19%` real-scan flux imbalance before streamline integration.
- **Unified `6-Connected` Topology & 3-Way Pore Cluster Classification:** Unified solid conduction, pore percolation, and 3D cluster labeling onto 6-connected face-sharing, separating pores into `Through-connected backbone`, `Boundary-truncated` (touching ROI box faces), and `Enclosed internal voids` (`µm³`).
- **Marching Cubes `SSA_mesh` Consistency:** Unified table, permeability, electrochemistry, and 3D surface readouts onto triangulated Marching Cubes `SSA_mesh` (`µm⁻¹`), eliminating 6-face voxel staircase anisotropy bias while retaining `SSA_voxel` for reference.
- **Analytical `SMS` Mechanics & Non-Trivial Streamline Benchmarks:** Added Validation Benchmark #5 testing exact uniaxial column modulus ($E_{\text{eff}}/E_0 = 1 - \varepsilon$), Poisson expansion, and Hashin–Shtrikman bounds, plus BCC and pinhole 3D streamline conservation tests.

## `v0.6.6` — 2026-12-02
- Synced `OpenImpala >= 5.4.0` blocking-electrode tortuosity and upgraded `DLS I12` 3D Paganin + Hessian cylinder-axis closing (`z = 52` & `z = 53`).
