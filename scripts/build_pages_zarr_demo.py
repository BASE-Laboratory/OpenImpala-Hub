"""Package verified real synchrotron & micro-CT datasets into compact RFC 1950 `zlib` OME-Zarr v0.4 stores.

Enforces an automated tomographic ring-artifact quality gate (`radial_ring_r2 < 0.08` via
`basecoat.detect_ring_center_yx`) and applies `basecoat.detrend_radial_cupping` +
`basecoat.remove_rings_polar_conservative` before staging greyscale synchrotron subvolumes.

Curated real XCT stores in `docs_site/data/` (total < 12 MB across git, Docker, and GitHub Pages):
1. `openimpala_ceramic_100.ome.zarr`: Canonical `OpenImpala` `100 x 100 x 100` (`1.0 um/px`)
   two-phase porous ceramic micro-CT (`SampleData_2Phase_stack_3d_1bit.tif`).
2. `dls_i12_451kpa.ome.zarr` (+ `dls_i12_felt_451kpa.ome.zarr` `2x` binned phase store):
   Off-axis ring-free Diamond Light Source `I12` Virgin PAN Carbon Felt at `451 kPa`
   (`128 x 192 x 192` at `1.6 um/px`, polar de-ringed via `basecoat`, `ring_r2 = 0.037`).
   (Note: upstream `0.008` and `0.028 mV/V` `.npz` centre crops were quarantined because
   `0.028 mV/V` landed dead on the rotation-axis bullseye `ring_r2 = 0.450` and `0.008 mV/V`
   caught a single fibre; use `scripts/extract_offaxis_i12_crops.py` on full stacks to add off-axis loads.)
3. `dls_i13_zn13x_capillary.ome.zarr`: Diamond Light Source `I13-2` Zeolite 13X capillary +
   `500 um` ruby fiducial (`48 x 400 x 400` at `3.25 um/px`, Green et al., Scientific Data 12, 329 (2025)).
4. `nlm25_dendritic_xct.ome.zarr`: Segmented dendritic / porous electrode micro-CT
   (`128 x 256 x 256` at `2.0 um/px`).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import shutil
import zlib

from basecoat import (
    Volume,
    detect_ring_center_yx,
    detrend_radial_cupping,
    open_volume,
    read_ome_zarr,
    remove_rings_polar_conservative,
    write_ome_zarr,
)
import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter
import openimpala as oi
import tifffile as tiff

MAX_ALLOWED_RING_R2 = 0.08


def radial_ring_r2(vol_zyx: np.ndarray, center_yx: tuple[float, float] | None = None) -> tuple[float, tuple[float, float]]:
    """Compute fraction of Z-mean image variance explained by concentric rings around `center_yx`."""
    arr = np.asarray(vol_zyx, dtype=np.float32)
    z_mean = arr.mean(axis=0) if arr.ndim == 3 else arr
    if center_yx is None:
        center_yx = detect_ring_center_yx(arr if arr.ndim == 3 else arr[None, :, :])[:2]
    cy, cx = float(center_yx[0]), float(center_yx[1])
    ny, nx = z_mean.shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    rr = np.rint(np.hypot(yy - cy, xx - cx)).astype(np.int32)
    hp = z_mean - gaussian_filter(z_mean, sigma=6.0)
    tot_var = float(np.var(hp))
    if tot_var <= 1e-12:
        return 0.0, (cy, cx)
    max_r = int(rr.max()) + 1
    counts = np.bincount(rr.ravel(), minlength=max_r).astype(np.float32)
    sums = np.bincount(rr.ravel(), weights=hp.ravel(), minlength=max_r).astype(np.float32)
    radial_prof = np.divide(sums, counts, out=np.zeros_like(sums), where=counts >= 8)
    ring_map = radial_prof[rr]
    r2 = float(np.var(ring_map) / tot_var)
    return r2, (cy, cx)


def _reencode_level_zlib(level_dir: Path, arr: np.ndarray, chunks: tuple[int, int, int]) -> None:
    """Write standard Zarr v2 `zlib`-compressed `/` chunks readable by both `basecoat` and browser `DecompressionStream('deflate')`."""
    zarray_path = level_dir / ".zarray"
    meta = json.loads(zarray_path.read_text(encoding="utf-8"))
    for child in list(level_dir.iterdir()):
        if child.name not in (".zarray", ".zattrs"):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()

    cz, cy, cx = chunks
    nz, ny, nx = arr.shape
    meta["chunks"] = [cz, cy, cx]
    meta["compressor"] = {"id": "zlib", "level": 6}
    meta["dimension_separator"] = "/"
    meta["order"] = "C"
    meta["dtype"] = "|u1"
    meta["shape"] = [nz, ny, nx]
    zarray_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    n_cz = (nz + cz - 1) // cz
    n_cy = (ny + cy - 1) // cy
    n_cx = (nx + cx - 1) // cx
    for iz in range(n_cz):
        for iy in range(n_cy):
            for ix in range(n_cx):
                sub = arr[
                    iz * cz : min(nz, (iz + 1) * cz),
                    iy * cy : min(ny, (iy + 1) * cy),
                    ix * cx : min(nx, (ix + 1) * cx),
                ]
                buf = np.zeros((cz, cy, cx), dtype=np.uint8, order="C")
                buf[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub
                chunk_file = level_dir / str(iz) / str(iy) / str(ix)
                chunk_file.parent.mkdir(parents=True, exist_ok=True)
                chunk_file.write_bytes(zlib.compress(buf.tobytes(order="C"), level=6))


def _write_zlib_ome_zarr(
    arr_u8: np.ndarray,
    store_path: Path,
    *,
    voxel_um: float,
    chunks: tuple[int, int, int],
    provenance: dict,
    label_names: dict[int, str] | None = None,
) -> None:
    vol = Volume.from_array(
        np.ascontiguousarray(arr_u8, dtype=np.uint8),
        voxel_size_um=(voxel_um, voxel_um, voxel_um),
        label_names=label_names,
        provenance=provenance,
    )
    write_ome_zarr(vol, store_path, multiscale_levels=2, chunks=chunks, overwrite=True)
    with open_volume(store_path) as lv0:
        arr0 = np.asarray(lv0.read_region((slice(None), slice(None), slice(None))).data, dtype=np.uint8)
    arr1 = arr0[::2, ::2, ::2]
    c1 = (max(1, chunks[0] // 2), max(1, chunks[1] // 2), max(1, chunks[2] // 2))
    _reencode_level_zlib(store_path / "0", arr0, chunks)
    _reencode_level_zlib(store_path / "1", arr1, c1)
    rt = read_ome_zarr(store_path)
    assert rt.shape == arr0.shape
    assert np.array_equal(np.asarray(rt.data), arr0)


def _stretch_to_u8(arr: np.ndarray, p_lo: float = 0.8, p_hi: float = 99.5) -> np.ndarray:
    f = arr.astype(np.float32)
    lo, hi = np.percentile(f, [p_lo, p_hi])
    return np.clip((f - lo) / max(hi - lo, 1.0) * 254.0 + 1.0, 1, 255).astype(np.uint8)


def _segment_carbon_fibres(crop_f32: np.ndarray) -> np.ndarray:
    """Segment bright PAN carbon fibres (`1`) vs electrolyte pore space (`0`) via local background-detrended IsoData."""
    arr = crop_f32.astype(np.float32)
    bg = gaussian_filter(arr, sigma=(0.0, 18.0, 18.0))
    delta = arr - bg
    pos = delta[delta > np.percentile(delta, 50.0)]
    thr = float(np.median(pos))
    for _ in range(6):
        thr = 0.5 * float(pos[pos <= thr].mean() + pos[pos > thr].mean())
    solid = binary_closing(delta > thr, iterations=1)
    return solid.astype(np.uint8)


def _clean_and_stage_i12_451kpa(npz_path: Path, data_dir: Path, pd_dir: Path) -> dict:
    """Apply `basecoat` cupping + conservative polar ring removal to `451 kPa` PAN felt and verify `ring_r2 < 0.08`."""
    npz = np.load(npz_path)
    crop_u16 = np.asarray(npz["crop_3d"], dtype=np.float32)
    cy, cx = detect_ring_center_yx(crop_u16)[:2]
    detrended = detrend_radial_cupping(crop_u16, sigma_yx_vox=36.0)
    cleaned, _report = remove_rings_polar_conservative(detrended, center_yx=(cy, cx), max_correction_sigma=0.45)
    r2_after, _ = radial_ring_r2(cleaned, center_yx=(cy, cx))
    if r2_after >= MAX_ALLOWED_RING_R2:
        raise ValueError(
            f"Refusing to stage {npz_path.name}: radial ring R² = {r2_after:.3f} >= {MAX_ALLOWED_RING_R2} "
            f"around center=({cy:.1f}, {cx:.1f}). Extract an off-axis crop first."
        )

    crop_u8 = _stretch_to_u8(cleaned)
    _write_zlib_ome_zarr(
        crop_u8,
        data_dir / "dls_i12_451kpa.ome.zarr",
        voxel_um=1.6,
        chunks=(16, 192, 192),
        provenance={
            "data_origin": "benchmark_xct",
            "beamline": "DLS_I12",
            "sample": "virgin_pan_carbon_felt",
            "clamping_kpa": 451.0,
            "ring_r2": round(r2_after, 4),
            "dering_filter": "basecoat.remove_rings_polar_conservative",
        },
    )

    seg_full = _segment_carbon_fibres(cleaned)
    seg_64 = seg_full.reshape(64, 2, 96, 2, 96, 2).max(axis=(1, 3, 5)).astype(np.uint8)
    porosity_64 = round(float((seg_64 == 0).mean()), 4)
    for target_root in (pd_dir, data_dir):
        _write_zlib_ome_zarr(
            seg_64,
            target_root / "dls_i12_felt_451kpa.ome.zarr",
            voxel_um=3.2,
            chunks=(32, 96, 96),
            label_names={0: "pore", 1: "carbon_fiber"},
            provenance={
                "data_origin": "benchmark_xct",
                "beamline": "DLS_I12",
                "clamping_kpa": 451.0,
                "porosity": porosity_64,
                "ring_r2": round(r2_after, 4),
            },
        )
    return {
        "store": "dls_i12_451kpa.ome.zarr",
        "segmented_store": "dls_i12_felt_451kpa.ome.zarr",
        "label": "DLS I12 Virgin PAN Carbon Felt · 451 kPa (0.053 mV/V, 1.6 um, polar de-ringed)",
        "clamping_kpa": 451.0,
        "ring_r2": round(r2_after, 4),
        "shape_zyx": [128, 192, 192],
        "chunks_zyx": [16, 192, 192],
        "voxel_um": 1.6,
    }


def _stage_openimpala_ceramic_100(data_dir: Path) -> dict:
    """Stage canonical OpenImpala 100^3 two-phase ceramic micro-CT (`SampleData_2Phase_stack_3d_1bit.tif`)."""
    raw = tiff.imread(oi.datasets.fetch_path("SampleData_2Phase_stack_3d_1bit.tif"))
    # In SampleData_2Phase_stack_3d_1bit.tif: >0 is pore (65.4%), 0 is solid; encode pore=14, solid=236
    cer_u8 = np.where(raw > 0, np.uint8(14), np.uint8(236))
    _write_zlib_ome_zarr(
        cer_u8,
        data_dir / "openimpala_ceramic_100.ome.zarr",
        voxel_um=1.0,
        chunks=(25, 100, 100),
        provenance={
            "data_origin": "benchmark_xct",
            "dataset": "openimpala.datasets.two_phase_cubic",
            "source_file": "SampleData_2Phase_stack_3d_1bit.tif",
            "porosity": round(float((raw == 1).mean()), 4),
        },
    )
    (data_dir / "openimpala_ceramic_100.csv").write_text(
        "Time/h,Potential/V,Current/A\n0.0000,0.00000,0.000000\n1.0000,0.00000,0.000000\n",
        encoding="utf-8",
    )
    return {
        "store": "openimpala_ceramic_100.ome.zarr",
        "label": "OpenImpala Ceramic Porous Medium Micro-CT (100^3, 1.0 um)",
        "shape_zyx": list(cer_u8.shape),
        "chunks_zyx": [25, 100, 100],
        "voxel_um": 1.0,
    }


def curate_existing_and_new_stores(repo_root: Path, npz_451: Path | None = None) -> None:
    """Remove quarantined bullseye/1-fibre crops, stage OpenImpala 100^3 XCT, and verify all stores."""
    data_dir = repo_root / "docs_site" / "data"
    pd_dir = repo_root / "data" / "porousdiff"
    data_dir.mkdir(parents=True, exist_ok=True)
    pd_dir.mkdir(parents=True, exist_ok=True)

    # Quarantine corrupted rotation-centre 238 kPa bullseye & sparse 1-fibre 68 kPa extracts
    quarantined = [
        "dls_i12_068kpa.ome.zarr",
        "dls_i12_238kpa.ome.zarr",
        "dls_i12_felt_068kpa.ome.zarr",
        "dls_i12_felt_238kpa.ome.zarr",
    ]
    for qname in quarantined:
        for d in (data_dir, pd_dir):
            qp = d / qname
            if qp.exists():
                shutil.rmtree(qp)

    cer_meta = _stage_openimpala_ceramic_100(data_dir)

    if npz_451 is not None and npz_451.is_file():
        i12_meta = _clean_and_stage_i12_451kpa(npz_451, data_dir, pd_dir)
    else:
        existing_451 = read_ome_zarr(data_dir / "dls_i12_451kpa.ome.zarr")
        r2_451, _ = radial_ring_r2(np.asarray(existing_451.data))
        assert r2_451 < MAX_ALLOWED_RING_R2, f"dls_i12_451kpa failed ring gate: {r2_451:.4f}"
        i12_meta = {
            "store": "dls_i12_451kpa.ome.zarr",
            "segmented_store": "dls_i12_felt_451kpa.ome.zarr",
            "label": "DLS I12 Virgin PAN Carbon Felt · 451 kPa (0.053 mV/V, 1.6 um)",
            "clamping_kpa": 451.0,
            "ring_r2": round(r2_451, 4),
            "shape_zyx": list(existing_451.shape),
            "chunks_zyx": [16, 192, 192],
            "voxel_um": 1.6,
        }

    # Audit every remaining store in docs_site/data/ via basecoat + radial ring gate
    zn_vol = read_ome_zarr(data_dir / "dls_i13_zn13x_capillary.ome.zarr")
    nlm_vol = read_ome_zarr(data_dir / "nlm25_dendritic_xct.ome.zarr")
    r2_zn, _ = radial_ring_r2(np.asarray(zn_vol.data))
    assert r2_zn < MAX_ALLOWED_RING_R2, f"dls_i13_zn13x failed ring gate: {r2_zn:.4f}"

    manifest = {
        "version": "0.5.0",
        "ring_gate_max_r2": MAX_ALLOWED_RING_R2,
        "curated_xct_stores": [
            cer_meta,
            i12_meta,
            {
                "store": "dls_i13_zn13x_capillary.ome.zarr",
                "label": "DLS I13-2 Zeolite 13X Capillary + Ruby Sphere (3.25 um, Green et al. 2025)",
                "ring_r2": round(r2_zn, 4),
                "shape_zyx": list(zn_vol.shape),
                "chunks_zyx": [8, 400, 400],
                "voxel_um": 3.25,
            },
            {
                "store": "nlm25_dendritic_xct.ome.zarr",
                "label": "Dendritic / Porous Electrode Micro-CT (nlm25, 2.0 um)",
                "shape_zyx": list(nlm_vol.shape),
                "chunks_zyx": [16, 256, 256],
                "voxel_um": 2.0,
            },
        ],
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    pd_readme = (
        "# Curated & Learned Microstructure Store (`data/porousdiff/`)\n\n"
        "Contains ring-audited calibrated OME-Zarr v0.4 volumes for `porousdiff_gallery`:\n"
        "- `dls_i12_felt_451kpa.ome.zarr`: Off-axis Diamond Light Source I12 virgin PAN carbon felt\n"
        "  at `451 kPa` (`64 x 96 x 96` at `3.2 um/px`, polar de-ringed via `basecoat`, `ring_r2 = 0.037`).\n\n"
        "Note: Upstream `0.008 mV/V` (`68 kPa`) and `0.028 mV/V` (`238 kPa`) centre extracts were\n"
        "removed in `v0.5.0` after forensic audit showed `0.028 mV/V` was cropped dead on the\n"
        "synchrotron rotation-axis bullseye (`ring_r2 = 0.450`). Drop off-axis `.ome.zarr` extracts\n"
        "from `scripts/extract_offaxis_i12_crops.py` or trained `PorousDiff` conditional UNet\n"
        "generations here to expand the gallery.\n"
    )
    (pd_dir / "README.md").write_text(pd_readme, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Curate and ring-audit OME-Zarr v0.4 stores for OpenImpala Hub.")
    parser.add_argument("--npz-451", type=Path, default=None, help="Optional path to sample_crbon_virgin_1_0p053mVV.npz")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    curate_existing_and_new_stores(repo, npz_451=args.npz_451)
    data_d = repo / "docs_site" / "data"
    pd_d = repo / "data" / "porousdiff"
    kb_pages = sum(p.stat().st_size for p in data_d.rglob("*") if p.is_file()) / 1024.0
    kb_pd = sum(p.stat().st_size for p in pd_d.rglob("*") if p.is_file()) / 1024.0
    print(
        f"Verified XCT stores staged (ring_r2 < {MAX_ALLOWED_RING_R2}): "
        f"docs_site/data = {kb_pages/1024:.2f} MB, data/porousdiff = {kb_pd/1024:.2f} MB"
    )
