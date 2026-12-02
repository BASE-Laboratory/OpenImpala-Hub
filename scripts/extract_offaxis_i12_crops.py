"""Extract ring-free off-axis 3D subvolumes from full DLS I12 `(2160, 2560, 2560)` reconstructions.

Usage on Isambard-AI / Diamond workstation where the full TIFF stacks or HDF5 volumes are mounted:
    python scripts/extract_offaxis_i12_crops.py /path/to/full_0p028mVV.tif --kpa 238 --out sample_offaxis_238kpa.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

from basecoat import detect_ring_center_yx, detrend_radial_cupping, open_volume, remove_rings_polar_conservative
import numpy as np

from build_pages_zarr_demo import MAX_ALLOWED_RING_R2, radial_ring_r2


def extract_clean_offaxis_crop(
    input_path: Path,
    *,
    crop_shape: tuple[int, int, int] = (128, 192, 192),
    min_radius_px: float = 650.0,
) -> tuple[np.ndarray, dict]:
    """Locate an off-axis fibre-rich subvolume (`r > min_radius_px` from rotation axis) with `ring_r2 < 0.08`."""
    cz, cy_sz, cx_sz = crop_shape
    with open_volume(input_path) as lv:
        nz, ny, nx = lv.shape
        z0 = max(0, nz // 2 - cz // 2)
        mid_slab = np.asarray(
            lv.read_region((slice(z0, min(nz, z0 + 16)), slice(None), slice(None))).data,
            dtype=np.float32,
        )
        rot_y, rot_x = detect_ring_center_yx(mid_slab)[:2]

        best_score = -1.0
        best_yx = (max(0, ny // 4), max(0, nx // 4))
        # Candidate off-axis quadrants inside the sample disc (r_rot in [min_radius_px, 0.42 * min(ny, nx)])
        max_r = max(min_radius_px + 120.0, 0.40 * float(min(ny, nx)))
        for ang_deg in (35, 75, 125, 165, 215, 255, 305, 345):
            rad = np.deg2rad(ang_deg)
            for r_cand in np.linspace(min_radius_px, max_r, 3):
                yc = int(round(rot_y + r_cand * np.sin(rad) - cy_sz / 2))
                xc = int(round(rot_x + r_cand * np.cos(rad) - cx_sz / 2))
                if yc < 32 or xc < 32 or yc + cy_sz > ny - 32 or xc + cx_sz > nx - 32:
                    continue
                patch = mid_slab[:, yc : yc + cy_sz, xc : xc + cx_sz]
                r2_loc, _ = radial_ring_r2(patch, center_yx=(rot_y - yc, rot_x - xc))
                if r2_loc >= MAX_ALLOWED_RING_R2:
                    continue
                # Score by high-frequency fibre contrast divided by residual ring score
                fibre_std = float(np.std(patch))
                score = fibre_std / (0.02 + r2_loc)
                if score > best_score:
                    best_score = score
                    best_yx = (yc, xc)

        if best_score < 0:
            raise RuntimeError(f"No off-axis window in {input_path} passed ring_r2 < {MAX_ALLOWED_RING_R2}.")

        y0, x0 = best_yx
        raw_crop = np.asarray(
            lv.read_region((slice(z0, z0 + cz), slice(y0, y0 + cy_sz), slice(x0, x0 + cx_sz))).data,
            dtype=np.float32,
        )

    local_center = (rot_y - y0, rot_x - x0)
    detrended = detrend_radial_cupping(raw_crop, sigma_yx_vox=36.0)
    cleaned, _report = remove_rings_polar_conservative(detrended, center_yx=local_center, max_correction_sigma=0.40)
    r2_final, _ = radial_ring_r2(cleaned, center_yx=local_center)
    out_u16 = np.clip(np.rint(cleaned), 0, 65535).astype(np.uint16)
    meta = {
        "full_shape": [int(nz), int(ny), int(nx)],
        "crop_origin_zyx": [int(z0), int(y0), int(x0)],
        "rotation_center_yx": [round(float(rot_y), 2), round(float(rot_x), 2)],
        "ring_r2": round(float(r2_final), 4),
    }
    return out_u16, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Extract clean off-axis 3D crop from full synchrotron stack.")
    ap.add_argument("input", type=Path, help="Full 3D .tif / .h5 / .ome.zarr reconstruction")
    ap.add_argument("--kpa", type=float, required=True, help="Clamping load [kPa]")
    ap.add_argument("--out", type=Path, required=True, help="Output .npz path")
    args = ap.parse_args()

    crop_u16, info = extract_clean_offaxis_crop(args.input)
    np.savez_compressed(args.out, crop_3d=crop_u16, clamping_kpa=args.kpa, **info)
    print(f"Saved {args.out}: shape={crop_u16.shape}, info={info}")
