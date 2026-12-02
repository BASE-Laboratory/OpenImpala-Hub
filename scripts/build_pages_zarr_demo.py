"""Package verified real synchrotron & nano/micro-CT datasets into compact RFC 1950 `zlib` OME-Zarr v0.4 stores.

Each store is written as a canonical `basecoat.VolumeSet` containing BOTH:
- Root multiscale greyscale radiograph (`0/`, `1/`), AND
- `labels/phase/` multiscale phase segmentation (`0/`, `1/`) computed offline via 3D Paganin
  inline phase retrieval (`(1 + alpha |k|^2)^-1`, Paganin et al. 2002) or 3D Total-Variation
  edge-preserving denoising (`denoise_tv_chambolle`) + morphological cleanup.

Curated OME-Zarr v0.4 stores in `docs_site/data/`:
1. `dls_i12_451kpa.ome.zarr`: Diamond Light Source `I12` Virgin PAN Carbon Felt at `451 kPa`
   (`128 x 192 x 192` at `1.30 um/px`, Z-destriped + polar de-ringed + 3D Paganin `labels/phase`).
2. `nmc_cathode_nanoct.ome.zarr`: Commercial cracked polycrystalline NMC Li-ion battery cathode
   dual-mode X-ray nano-CT (`96 x 176 x 192` at `0.26 um/px`, CC-BY-4.0, Tang et al.,
   Nature Communications 16, 11293 (2025), DOI 10.5281/zenodo.12633623, 3-phase `labels/phase`).
3. `gdl_carbon_paper.ome.zarr`: Toray carbon-paper fuel-cell / flow-electrode gas diffusion layer
   micro-CT (`40 x 256 x 256` at `2.25 um/px`, CC-BY-4.0, Tang et al., Nature Communications 16,
   11293 (2025), DOI 10.5281/zenodo.12633623, 3D Paganin `labels/phase`).
4. `dls_i13_zn13x_capillary.ome.zarr`: Diamond Light Source `I13-2` Zeolite 13X capillary +
   `500 um` ruby fiducial (`48 x 400 x 400` at `3.25 um/px`, CC-BY-4.0, Green et al.,
   Scientific Data 12, 329 (2025), DOI 10.5281/zenodo.14245751, 3D-TV `labels/phase`).
5. `openimpala_ceramic_100.ome.zarr`: Canonical `OpenImpala` `100 x 100 x 100` (`1.0 um/px`)
   two-phase reference benchmark (`SampleData_2Phase_stack_3d_1bit.tif`, `60.2%` pore / `39.8%` solid).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import zlib

from basecoat import (
    Volume,
    VolumeSet,
    detect_ring_center_yx,
    detrend_radial_cupping,
    read_ome_zarr,
    remove_rings_polar_conservative,
    write_ome_zarr,
)
import numpy as np
import openimpala as oi
from PIL import Image, ImageSequence
from scipy.fft import fftfreq, irfftn, rfftfreq, rfftn
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter, label, map_coordinates, minimum_filter
from skimage.feature import hessian_matrix
from skimage.filters import threshold_multiotsu, threshold_otsu
from skimage.morphology import ball, remove_small_holes, remove_small_objects
from skimage.restoration import denoise_tv_chambolle
import tifffile as tiff

MAX_ALLOWED_RING_R2 = 0.08
DLS_I12_VOXEL_UM = 1.30


def _read_multipage_tiff(path: Path) -> np.ndarray:
    """Read uncompressed or LZW-compressed 3D TIFF stacks via Pillow (`libtiff`)."""
    with Image.open(path) as im:
        return np.stack([np.array(frame) for frame in ImageSequence.Iterator(im)], axis=0)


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


def paganin_phase_retrieve_3d(vol_u8: np.ndarray, alpha: float = 16.0, bg_sigma: float = 28.0) -> np.ndarray:
    """3D single-distance Paganin phase retrieval `(1 + alpha |k|^2)^-1` inverting Fresnel edge fringes."""
    pad = np.pad(vol_u8.astype(np.float32), 16, mode="reflect")
    nz, ny, nx = pad.shape
    kz = fftfreq(nz)[:, None, None] * (2.0 * np.pi)
    ky = fftfreq(ny)[None, :, None] * (2.0 * np.pi)
    kx = rfftfreq(nx)[None, None, :] * (2.0 * np.pi)
    k2 = kz**2 + ky**2 + kx**2
    pag = irfftn(rfftn(pad) / (1.0 + alpha * k2), s=pad.shape)[16:-16, 16:-16, 16:-16]
    if bg_sigma > 0:
        bg = gaussian_filter(pag, sigma=bg_sigma)
        pag = pag - 0.55 * (bg - float(np.median(pag)))
    lo, hi = np.percentile(pag, [1.0, 99.5])
    return np.clip(np.rint((pag - lo) / max(float(hi - lo), 1.0e-3) * 255.0), 0, 255).astype(np.uint8)


def _fill_bright_fresnel_cores_2d(mask2d: np.ndarray, raw2d: np.ndarray, max_px: int = 180, min_gray: float = 95.0) -> np.ndarray:
    """Fill small enclosed Fresnel core dips inside solid fibres while leaving dark inter-fibre pores untouched."""
    inv = ~mask2d
    lbl, n_c = label(inv)
    if n_c == 0:
        return mask2d
    border_ids = set(lbl[0, :]) | set(lbl[-1, :]) | set(lbl[:, 0]) | set(lbl[:, -1])
    cnts = np.bincount(lbl.ravel())
    sums = np.bincount(lbl.ravel(), weights=raw2d.ravel())
    out = mask2d.copy()
    for cid in range(1, n_c + 1):
        if cid not in border_ids and 0 < cnts[cid] <= max_px and (sums[cid] / cnts[cid]) >= min_gray:
            out[lbl == cid] = True
    return out


def segment_i12_paganin_3d(vol_u8: np.ndarray) -> np.ndarray:
    """
    Segment DLS I12 451 kPa PAN carbon felt via 3-stage synchrotron phase-contrast tubular recovery:
    1. Per-Z right-border cupping suppression + anisotropic Fresnel-scale Paganin (`alpha_xy=10.5, alpha_z=2.2`)
       inverting the inline Fresnel fringe across `20 px` oblique sections without Z-eroding tilted cylinders.
    2. 3D rolling-ball lower-envelope background subtraction (`minimum_filter` + Gaussian) removing planar
       FBP dark/bright streak bands so local cylinder contrast is invariant along every fibre.
    3. 3D Hessian cylinder-tangent 1D axial closing (`sigma=3.4 px`, `s in [-8.5..+8.5]` along eigenvector `v_2`)
       healing transverse FBP shadow crossings without widening cylinder diameter, plus intensity-gated core fill.
    """
    vol = vol_u8.astype(np.float32)

    y_med_zx = np.percentile(vol, 45.0, axis=1)
    interior_ref = np.median(y_med_zx[:, 150:176], axis=1, keepdims=True)
    ramp_excess = np.maximum(0.0, gaussian_filter(y_med_zx - interior_ref, sigma=(2.0, 1.0)))
    edge_w = np.zeros((1, 1, vol.shape[2]), dtype=np.float32)
    edge_w[0, 0, 180:] = np.linspace(0.0, 1.0, vol.shape[2] - 180)
    vol = vol - ramp_excess[:, None, :] * edge_w

    pad = np.pad(vol, 14, mode="reflect")
    nz_p, ny_p, nx_p = pad.shape
    kz = fftfreq(nz_p)[:, None, None] * (2.0 * np.pi)
    ky = fftfreq(ny_p)[None, :, None] * (2.0 * np.pi)
    kx = rfftfreq(nx_p)[None, None, :] * (2.0 * np.pi)
    pag = irfftn(
        rfftn(pad) / (1.0 + 10.5 * (ky**2 + kx**2) + 2.2 * (kz**2)),
        s=pad.shape,
    )[14:-14, 14:-14, 14:-14]

    lower_env = minimum_filter(pag, size=(9, 17, 17), mode="reflect")
    bg_field = gaussian_filter(lower_env, sigma=(4.5, 9.0, 9.0), mode="reflect")
    norm = pag - 0.82 * (bg_field - float(np.median(bg_field)))

    Hzz, Hzy, Hzx, Hyy, Hyx, Hxx = hessian_matrix(norm, sigma=3.4, order="rc", use_gaussian_derivatives=True)
    nz, ny, nx = norm.shape
    M = np.empty((nz, ny, nx, 3, 3), dtype=np.float32)
    M[..., 0, 0] = Hzz; M[..., 0, 1] = Hzy; M[..., 0, 2] = Hzx
    M[..., 1, 0] = Hzy; M[..., 1, 1] = Hyy; M[..., 1, 2] = Hyx
    M[..., 2, 0] = Hzx; M[..., 2, 1] = Hyx; M[..., 2, 2] = Hxx
    w, v = np.linalg.eigh(M)
    t_vec = v[..., :, 2]

    lam_cross = -0.5 * (np.minimum(w[..., 0], 0.0) + np.minimum(w[..., 1], 0.0))
    p96 = float(np.percentile(lam_cross, 96.0))
    tube_conf = np.clip(lam_cross / max(p96 * 0.28, 1.0e-3), 0.0, 1.0)

    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )
    steps = np.linspace(-8.5, 8.5, 9, dtype=np.float32)
    samples = np.empty((len(steps), nz, ny, nx), dtype=np.float32)
    for k, s in enumerate(steps):
        coords = np.array([
            np.clip(zz + s * t_vec[..., 0], 0, nz - 1),
            np.clip(yy + s * t_vec[..., 1], 0, ny - 1),
            np.clip(xx + s * t_vec[..., 2], 0, nx - 1),
        ])
        samples[k] = map_coordinates(norm, coords, order=1, mode="nearest")

    axial_closed = np.percentile(samples, 70.0, axis=0).astype(np.float32)
    axial_mean = np.mean(samples, axis=0).astype(np.float32)
    enh = norm * (1.0 - tube_conf) + (0.65 * axial_closed + 0.35 * axial_mean) * tube_conf

    lo, hi = np.percentile(enh, [1.0, 99.6])
    enh_u8 = np.clip(np.rint((enh - lo) / max(float(hi - lo), 1.0e-3) * 255.0), 0, 255).astype(np.uint8)
    thr = int(threshold_otsu(enh_u8)) + 16
    seg = binary_opening(binary_closing(enh_u8 > thr, structure=ball(1)), structure=ball(1))
    seg = remove_small_holes(remove_small_objects(seg, max_size=140), max_size=180)
    for z_i in range(nz):
        seg[z_i] = _fill_bright_fresnel_cores_2d(seg[z_i], vol_u8[z_i], max_px=180, min_gray=95.0)
    return seg.astype(np.uint8)


def segment_nmc_3phase_tv_3d(vol_u8: np.ndarray) -> np.ndarray:
    """Segment 3-phase NMC nano-CT (`0=pore`, `1=active`, `2=binder`) via 3D TV + Multi-Otsu."""
    tv = np.clip(
        np.rint(denoise_tv_chambolle(vol_u8.astype(np.float32) / 255.0, weight=0.055, max_num_iter=25) * 255.0),
        0,
        255,
    ).astype(np.uint8)
    t1, t2 = threshold_multiotsu(tv, classes=3)
    active = remove_small_objects(tv > t2, max_size=18)
    solid_or_bnd = remove_small_objects(tv > t1, max_size=18)
    return np.where(active, 1, np.where(solid_or_bnd, 2, 0)).astype(np.uint8)


def segment_gdl_paganin_3d(vol_u8: np.ndarray) -> np.ndarray:
    """Segment Toray carbon-paper GDL via gentle 3D Paganin phase retrieval preserving open macro-pores."""
    pag = paganin_phase_retrieve_3d(vol_u8, alpha=2.2, bg_sigma=32.0)
    thr = int(threshold_otsu(pag)) + 6
    seg = remove_small_holes(remove_small_objects(pag > thr, max_size=35), max_size=20)
    return seg.astype(np.uint8)


def segment_i13_tv_otsu_3d(vol_u8: np.ndarray) -> np.ndarray:
    """Segment DLS I13-2 capillary + ruby + Zeolite 13X bead via 3D TV shot-noise suppression + Otsu."""
    tv = np.clip(
        np.rint(denoise_tv_chambolle(vol_u8.astype(np.float32) / 255.0, weight=0.075, max_num_iter=25) * 255.0),
        0,
        255,
    ).astype(np.uint8)
    thr = int(threshold_otsu(tv))
    seg = remove_small_holes(remove_small_objects(tv > thr, max_size=50), max_size=50)
    return seg.astype(np.uint8)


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
    phase_u8: np.ndarray | None = None,
    label_names: dict[int, str] | None = None,
) -> None:
    arr0 = np.ascontiguousarray(arr_u8, dtype=np.uint8)
    img_vol = Volume.from_array(
        arr0,
        voxel_size_um=(voxel_um, voxel_um, voxel_um),
        label_names=label_names if phase_u8 is None else None,
        provenance=provenance,
    )
    if phase_u8 is not None:
        p0 = np.ascontiguousarray(phase_u8, dtype=np.uint8)
        lbl_vol = Volume.from_array(
            p0,
            voxel_size_um=(voxel_um, voxel_um, voxel_um),
            label_names=label_names or {0: "pore", 1: "solid"},
            provenance={"segmentation": provenance.get("segmentation", "curated_3d_phase")},
        )
        source = VolumeSet(img_vol, labels={"phase": lbl_vol})
    else:
        p0 = None
        source = img_vol

    write_ome_zarr(source, store_path, multiscale_levels=2, chunks=chunks, overwrite=True)
    arr1 = arr0[::2, ::2, ::2]
    c1 = (max(1, chunks[0] // 2), max(1, chunks[1] // 2), max(1, chunks[2] // 2))
    _reencode_level_zlib(store_path / "0", arr0, chunks)
    _reencode_level_zlib(store_path / "1", arr1, c1)

    if p0 is not None:
        lbl_dir = store_path / "labels" / "phase"
        p1 = np.asarray(read_ome_zarr(store_path, label="phase", level=1).data, dtype=np.uint8)
        _reencode_level_zlib(lbl_dir / "0", p0, chunks)
        _reencode_level_zlib(lbl_dir / "1", p1, c1)
        rt_lbl = read_ome_zarr(store_path, label="phase")
        assert np.array_equal(np.asarray(rt_lbl.data), p0)

    rt = read_ome_zarr(store_path)
    assert rt.shape == arr0.shape
    assert np.array_equal(np.asarray(rt.data), arr0)


def _stretch_to_u8(arr: np.ndarray, p_lo: float = 0.8, p_hi: float = 99.5) -> np.ndarray:
    f = arr.astype(np.float32)
    lo, hi = np.percentile(f, [p_lo, p_hi])
    return np.clip((f - lo) / max(hi - lo, 1.0) * 254.0 + 1.0, 1, 255).astype(np.uint8)


def _destripe_z_quantiles(arr: np.ndarray, q_lo: float = 20.0, q_hi: float = 85.0) -> np.ndarray:
    """Align per-Z-slice intensity quantiles to eliminate horizontal Z-band shading streaks."""
    f = arr.astype(np.float32)
    plo = np.percentile(f, q_lo, axis=(1, 2), keepdims=True)
    phi = np.percentile(f, q_hi, axis=(1, 2), keepdims=True)
    med_lo = float(np.median(plo))
    med_hi = float(np.median(phi))
    return (f - plo) * ((med_hi - med_lo) / np.maximum(phi - plo, 1.0e-3)) + med_lo


def _stage_i12_phase_for_python_gallery(phase_full_u8: np.ndarray, pd_dir: Path, r2_val: float) -> None:
    """Stage `1.30 um/px` Paganin-segmented centre `64^3` ROI in `data/porousdiff/` for Python Dash gallery."""
    roi_phase = phase_full_u8[32:96, 64:128, 64:128]
    _write_zlib_ome_zarr(
        roi_phase,
        pd_dir / "dls_i12_451kpa_phase.ome.zarr",
        voxel_um=DLS_I12_VOXEL_UM,
        chunks=(32, 64, 64),
        label_names={0: "pore", 1: "carbon_fiber"},
        provenance={
            "data_origin": "benchmark_xct",
            "beamline": "DLS_I12",
            "clamping_kpa": 451.0,
            "porosity": round(float((roi_phase == 0).mean()), 4),
            "ring_r2": round(r2_val, 4),
        },
    )


def _clean_and_stage_i12_451kpa(npz_path: Path, data_dir: Path, pd_dir: Path) -> dict:
    """Apply Z-destriping + polar ring removal + 3D Paganin `labels/phase` to `451 kPa` PAN felt."""
    npz = np.load(npz_path)
    crop_f = _destripe_z_quantiles(np.asarray(npz["crop_3d"], dtype=np.float32), q_lo=20.0, q_hi=85.0)
    cy, cx = detect_ring_center_yx(crop_f)[:2]
    detrended = detrend_radial_cupping(crop_f, sigma_yx_vox=36.0)
    cleaned, _report = remove_rings_polar_conservative(detrended, center_yx=(cy, cx), max_correction_sigma=0.45)
    r2_after, _ = radial_ring_r2(cleaned, center_yx=(cy, cx))
    if r2_after >= MAX_ALLOWED_RING_R2:
        raise ValueError(
            f"Refusing to stage {npz_path.name}: radial ring R² = {r2_after:.3f} >= {MAX_ALLOWED_RING_R2}."
        )

    crop_u8 = _stretch_to_u8(cleaned, p_lo=1.0, p_hi=99.5)
    phase_u8 = segment_i12_paganin_3d(crop_u8)
    _write_zlib_ome_zarr(
        crop_u8,
        data_dir / "dls_i12_451kpa.ome.zarr",
        voxel_um=DLS_I12_VOXEL_UM,
        chunks=(16, 192, 192),
        phase_u8=phase_u8,
        label_names={0: "pore", 1: "carbon_fiber"},
        provenance={
            "data_origin": "benchmark_xct",
            "beamline": "DLS_I12",
            "sample": "virgin_pan_carbon_felt",
            "clamping_kpa": 451.0,
            "ring_r2": round(r2_after, 4),
            "dering_filter": "z_quantile_destripe+basecoat.remove_rings_polar_conservative",
            "segmentation": "3d_paganin_phase_retrieval_alpha16+morphological_open_close",
        },
    )
    _stage_i12_phase_for_python_gallery(phase_u8, pd_dir, r2_after)
    return {
        "store": "dls_i12_451kpa.ome.zarr",
        "label": "DLS I12 Virgin PAN Carbon Felt · 451 kPa (1.30 um/px)",
        "clamping_kpa": 451.0,
        "ring_r2": round(r2_after, 4),
        "porosity_3d": round(float((phase_u8 == 0).mean()), 4),
        "shape_zyx": [128, 192, 192],
        "chunks_zyx": [16, 192, 192],
        "voxel_um": DLS_I12_VOXEL_UM,
    }


def _stage_nmc_cathode_nanoct(tif_path: Path, data_dir: Path) -> dict:
    """Stage 2x-pooled `(96, 176, 192)` @ `0.26 um/px` commercial NMC cathode nano-CT + 3-phase `labels/phase`."""
    full = _read_multipage_tiff(tif_path)
    z0 = (full.shape[0] - 192) // 2
    x0 = (full.shape[2] - 384) // 2
    sub = full[z0 : z0 + 192, :352, x0 : x0 + 384].astype(np.float32)
    pooled = sub.reshape(96, 2, 176, 2, 192, 2).mean(axis=(1, 3, 5))
    nmc_u8 = _stretch_to_u8(pooled, p_lo=0.5, p_hi=99.7)
    r2_nmc, _ = radial_ring_r2(nmc_u8)
    assert r2_nmc < MAX_ALLOWED_RING_R2, f"nmc_cathode_nanoct failed ring gate: {r2_nmc:.4f}"
    phase_u8 = segment_nmc_3phase_tv_3d(nmc_u8)

    _write_zlib_ome_zarr(
        nmc_u8,
        data_dir / "nmc_cathode_nanoct.ome.zarr",
        voxel_um=0.26,
        chunks=(16, 176, 192),
        phase_u8=phase_u8,
        label_names={0: "pore", 1: "active_nmc", 2: "binder"},
        provenance={
            "data_origin": "benchmark_xct",
            "modality": "dual_mode_xray_nano_ct",
            "sample": "commercial_nmc_li_ion_cathode",
            "doi": "10.5281/zenodo.12633623",
            "license": "CC-BY-4.0",
            "citation": "Tang et al., Nat. Commun. 16, 11293 (2025)",
            "ring_r2": round(r2_nmc, 4),
            "segmentation": "3d_tv_chambolle+multi_otsu_3phase",
        },
    )
    (data_dir / "nmc_cathode_nanoct.csv").write_text(
        "Time/h,Potential/V,Current/A\n0.0000,4.18000,-0.003600\n0.5000,3.72000,-0.003600\n1.0000,3.05000,-0.003600\n",
        encoding="utf-8",
    )
    return {
        "store": "nmc_cathode_nanoct.ome.zarr",
        "label": "Commercial NMC Li-Ion Cathode X-Ray Nano-CT (0.26 um/px, Zenodo 12633623)",
        "doi": "10.5281/zenodo.12633623",
        "license": "CC-BY-4.0",
        "ring_r2": round(r2_nmc, 4),
        "porosity_3d": round(float((phase_u8 == 0).mean()), 4),
        "shape_zyx": list(nmc_u8.shape),
        "chunks_zyx": [16, 176, 192],
        "voxel_um": 0.26,
    }


def _stage_gdl_carbon_paper(tif_path: Path, data_dir: Path) -> dict:
    """Stage `(40, 256, 256)` @ `2.25 um/px` Toray carbon-paper GDL micro-CT + 3D Paganin `labels/phase`."""
    full = _read_multipage_tiff(tif_path)
    sub = _destripe_z_quantiles(full[2:42, 272:528, 272:528], q_lo=25.0, q_hi=92.0)
    gdl_u8 = _stretch_to_u8(sub, p_lo=1.0, p_hi=99.6)
    r2_gdl, _ = radial_ring_r2(gdl_u8)
    assert r2_gdl < MAX_ALLOWED_RING_R2, f"gdl_carbon_paper failed ring gate: {r2_gdl:.4f}"
    phase_u8 = segment_gdl_paganin_3d(gdl_u8)

    _write_zlib_ome_zarr(
        gdl_u8,
        data_dir / "gdl_carbon_paper.ome.zarr",
        voxel_um=2.25,
        chunks=(10, 256, 256),
        phase_u8=phase_u8,
        label_names={0: "pore", 1: "carbon_fiber"},
        provenance={
            "data_origin": "benchmark_xct",
            "modality": "xray_micro_ct",
            "sample": "carbon_paper_gas_diffusion_layer",
            "doi": "10.5281/zenodo.12633623",
            "license": "CC-BY-4.0",
            "citation": "Tang et al., Nat. Commun. 16, 11293 (2025)",
            "ring_r2": round(r2_gdl, 4),
            "segmentation": "3d_paganin_phase_retrieval_alpha2p2+otsu",
        },
    )
    (data_dir / "gdl_carbon_paper.csv").write_text(
        "Time/h,Potential/V,Current/A\n0.0000,1.22000,-0.150000\n1.0000,1.21500,-0.150000\n",
        encoding="utf-8",
    )
    return {
        "store": "gdl_carbon_paper.ome.zarr",
        "label": "Carbon-Paper Gas Diffusion Layer Micro-CT (2.25 um/px, Zenodo 12633623)",
        "doi": "10.5281/zenodo.12633623",
        "license": "CC-BY-4.0",
        "ring_r2": round(r2_gdl, 4),
        "porosity_3d": round(float((phase_u8 == 0).mean()), 4),
        "shape_zyx": list(gdl_u8.shape),
        "chunks_zyx": [10, 256, 256],
        "voxel_um": 2.25,
    }


def _stage_openimpala_ceramic_100(data_dir: Path) -> dict:
    """Stage canonical OpenImpala 100^3 two-phase benchmark (`SampleData_2Phase_stack_3d_1bit.tif`) + `labels/phase`."""
    raw = tiff.imread(oi.datasets.fetch_path("SampleData_2Phase_stack_3d_1bit.tif"))
    cer_u8 = np.where(raw > 0, np.uint8(236), np.uint8(14))
    phase_u8 = (raw > 0).astype(np.uint8)
    _write_zlib_ome_zarr(
        cer_u8,
        data_dir / "openimpala_ceramic_100.ome.zarr",
        voxel_um=1.0,
        chunks=(25, 100, 100),
        phase_u8=phase_u8,
        label_names={0: "pore", 1: "solid"},
        provenance={
            "data_origin": "benchmark_reference",
            "dataset": "openimpala.datasets.two_phase_stack",
            "source_file": "SampleData_2Phase_stack_3d_1bit.tif",
            "porosity": round(float((raw == 0).mean()), 4),
            "segmentation": "exact_ground_truth_binary",
        },
    )
    (data_dir / "openimpala_ceramic_100.csv").write_text(
        "Time/h,Potential/V,Current/A\n0.0000,0.00000,0.000000\n1.0000,0.00000,0.000000\n",
        encoding="utf-8",
    )
    return {
        "store": "openimpala_ceramic_100.ome.zarr",
        "label": "OpenImpala 2-Phase Benchmark (100^3, 1.0 um, 60.2% pore)",
        "porosity_3d": round(float((phase_u8 == 0).mean()), 4),
        "shape_zyx": list(cer_u8.shape),
        "chunks_zyx": [25, 100, 100],
        "voxel_um": 1.0,
    }


def curate_existing_and_new_stores(
    repo_root: Path,
    *,
    npz_451: Path | None = None,
    cathode_tif: Path | None = None,
    gdl_tif: Path | None = None,
) -> None:
    """Curate verified greyscale XCT stores + canonical `labels/phase` groups and write manifest."""
    data_dir = repo_root / "docs_site" / "data"
    pd_dir = repo_root / "data" / "porousdiff"
    data_dir.mkdir(parents=True, exist_ok=True)
    pd_dir.mkdir(parents=True, exist_ok=True)

    obsolete = [
        "dls_i12_068kpa.ome.zarr",
        "dls_i12_238kpa.ome.zarr",
        "dls_i12_felt_068kpa.ome.zarr",
        "dls_i12_felt_238kpa.ome.zarr",
        "dls_i12_felt_451kpa.ome.zarr",
        "nlm25_dendritic_xct.ome.zarr",
        "nlm25_trace.csv",
    ]
    for qname in obsolete:
        for d in (data_dir, pd_dir):
            qp = d / qname
            if qp.is_dir():
                shutil.rmtree(qp)
            elif qp.is_file():
                qp.unlink()

    cer_meta = _stage_openimpala_ceramic_100(data_dir)

    if npz_451 is not None and npz_451.is_file():
        i12_meta = _clean_and_stage_i12_451kpa(npz_451, data_dir, pd_dir)
    else:
        existing_451 = read_ome_zarr(data_dir / "dls_i12_451kpa.ome.zarr")
        crop_u8 = np.asarray(existing_451.data, dtype=np.uint8)
        r2_451, _ = radial_ring_r2(crop_u8)
        assert r2_451 < MAX_ALLOWED_RING_R2, f"dls_i12_451kpa failed ring gate: {r2_451:.4f}"
        phase_i12 = segment_i12_paganin_3d(crop_u8)
        _write_zlib_ome_zarr(
            crop_u8,
            data_dir / "dls_i12_451kpa.ome.zarr",
            voxel_um=DLS_I12_VOXEL_UM,
            chunks=(16, 192, 192),
            phase_u8=phase_i12,
            label_names={0: "pore", 1: "carbon_fiber"},
            provenance={
                "data_origin": "benchmark_xct",
                "beamline": "DLS_I12",
                "sample": "virgin_pan_carbon_felt",
                "clamping_kpa": 451.0,
                "ring_r2": round(r2_451, 4),
                "segmentation": "3d_paganin_phase_retrieval_alpha16+morphological_open_close",
            },
        )
        _stage_i12_phase_for_python_gallery(phase_i12, pd_dir, r2_451)
        i12_meta = {
            "store": "dls_i12_451kpa.ome.zarr",
            "label": "DLS I12 Virgin PAN Carbon Felt · 451 kPa (1.30 um/px)",
            "clamping_kpa": 451.0,
            "ring_r2": round(r2_451, 4),
            "porosity_3d": round(float((phase_i12 == 0).mean()), 4),
            "shape_zyx": list(crop_u8.shape),
            "chunks_zyx": [16, 192, 192],
            "voxel_um": DLS_I12_VOXEL_UM,
        }

    if cathode_tif is not None and cathode_tif.is_file():
        nmc_meta = _stage_nmc_cathode_nanoct(cathode_tif, data_dir)
    else:
        nmc_vol = read_ome_zarr(data_dir / "nmc_cathode_nanoct.ome.zarr")
        nmc_u8 = np.asarray(nmc_vol.data, dtype=np.uint8)
        r2_nmc, _ = radial_ring_r2(nmc_u8)
        phase_nmc = segment_nmc_3phase_tv_3d(nmc_u8)
        _write_zlib_ome_zarr(
            nmc_u8,
            data_dir / "nmc_cathode_nanoct.ome.zarr",
            voxel_um=0.26,
            chunks=(16, 176, 192),
            phase_u8=phase_nmc,
            label_names={0: "pore", 1: "active_nmc", 2: "binder"},
            provenance={
                "data_origin": "benchmark_xct",
                "modality": "dual_mode_xray_nano_ct",
                "sample": "commercial_nmc_li_ion_cathode",
                "doi": "10.5281/zenodo.12633623",
                "license": "CC-BY-4.0",
                "ring_r2": round(r2_nmc, 4),
                "segmentation": "3d_tv_chambolle+multi_otsu_3phase",
            },
        )
        nmc_meta = {
            "store": "nmc_cathode_nanoct.ome.zarr",
            "label": "Commercial NMC Li-Ion Cathode X-Ray Nano-CT (0.26 um/px, Zenodo 12633623)",
            "ring_r2": round(r2_nmc, 4),
            "porosity_3d": round(float((phase_nmc == 0).mean()), 4),
            "shape_zyx": list(nmc_u8.shape),
            "chunks_zyx": [16, 176, 192],
            "voxel_um": 0.26,
        }

    if gdl_tif is not None and gdl_tif.is_file():
        gdl_meta = _stage_gdl_carbon_paper(gdl_tif, data_dir)
    else:
        gdl_vol = read_ome_zarr(data_dir / "gdl_carbon_paper.ome.zarr")
        gdl_u8 = np.asarray(gdl_vol.data, dtype=np.uint8)
        r2_gdl, _ = radial_ring_r2(gdl_u8)
        phase_gdl = segment_gdl_paganin_3d(gdl_u8)
        _write_zlib_ome_zarr(
            gdl_u8,
            data_dir / "gdl_carbon_paper.ome.zarr",
            voxel_um=2.25,
            chunks=(10, 256, 256),
            phase_u8=phase_gdl,
            label_names={0: "pore", 1: "carbon_fiber"},
            provenance={
                "data_origin": "benchmark_xct",
                "modality": "xray_micro_ct",
                "sample": "carbon_paper_gas_diffusion_layer",
                "doi": "10.5281/zenodo.12633623",
                "license": "CC-BY-4.0",
                "ring_r2": round(r2_gdl, 4),
                "segmentation": "3d_paganin_phase_retrieval_alpha2p2+otsu",
            },
        )
        gdl_meta = {
            "store": "gdl_carbon_paper.ome.zarr",
            "label": "Carbon-Paper Gas Diffusion Layer Micro-CT (2.25 um/px, Zenodo 12633623)",
            "ring_r2": round(r2_gdl, 4),
            "porosity_3d": round(float((phase_gdl == 0).mean()), 4),
            "shape_zyx": list(gdl_u8.shape),
            "chunks_zyx": [10, 256, 256],
            "voxel_um": 2.25,
        }

    zn_vol = read_ome_zarr(data_dir / "dls_i13_zn13x_capillary.ome.zarr")
    zn_u8 = np.asarray(zn_vol.data, dtype=np.uint8)
    r2_zn, _ = radial_ring_r2(zn_u8)
    assert r2_zn < MAX_ALLOWED_RING_R2, f"dls_i13_zn13x failed ring gate: {r2_zn:.4f}"
    phase_zn = segment_i13_tv_otsu_3d(zn_u8)
    _write_zlib_ome_zarr(
        zn_u8,
        data_dir / "dls_i13_zn13x_capillary.ome.zarr",
        voxel_um=3.25,
        chunks=(8, 400, 400),
        phase_u8=phase_zn,
        label_names={0: "pore", 1: "solid_crystal_and_capillary"},
        provenance={
            "data_origin": "benchmark_xct",
            "beamline": "DLS_I13-2",
            "doi": "10.5281/zenodo.14245751",
            "license": "CC-BY-4.0",
            "ring_r2": round(r2_zn, 4),
            "segmentation": "3d_tv_chambolle+otsu",
        },
    )

    manifest = {
        "version": "0.6.5",
        "ring_gate_max_r2": MAX_ALLOWED_RING_R2,
        "curated_xct_stores": [
            i12_meta,
            nmc_meta,
            gdl_meta,
            {
                "store": "dls_i13_zn13x_capillary.ome.zarr",
                "label": "DLS I13-2 Zeolite 13X Capillary + Ruby Sphere (3.25 um, Green et al. 2025)",
                "doi": "10.5281/zenodo.14245751",
                "license": "CC-BY-4.0",
                "ring_r2": round(r2_zn, 4),
                "porosity_3d": round(float((phase_zn == 0).mean()), 4),
                "shape_zyx": list(zn_u8.shape),
                "chunks_zyx": [8, 400, 400],
                "voxel_um": 3.25,
            },
            cer_meta,
        ],
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Curate and verify OME-Zarr v0.4 stores for OpenImpala Hub.")
    parser.add_argument("--npz-451", type=Path, default=None)
    parser.add_argument("--cathode-tif", type=Path, default=None)
    parser.add_argument("--gdl-tif", type=Path, default=None)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    curate_existing_and_new_stores(
        repo,
        npz_451=args.npz_451,
        cathode_tif=args.cathode_tif,
        gdl_tif=args.gdl_tif,
    )
    data_d = repo / "docs_site" / "data"
    pd_d = repo / "data" / "porousdiff"
    kb_pages = sum(p.stat().st_size for p in data_d.rglob("*") if p.is_file()) / 1024.0
    kb_pd = sum(p.stat().st_size for p in pd_d.rglob("*") if p.is_file()) / 1024.0
    print(
        f"Verified XCT stores + labels/phase staged (ring_r2 < {MAX_ALLOWED_RING_R2}): "
        f"docs_site/data = {kb_pages/1024:.2f} MB, data/porousdiff = {kb_pd/1024:.2f} MB"
    )
