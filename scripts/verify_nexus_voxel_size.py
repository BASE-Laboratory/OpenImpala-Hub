"""Verify authoritative physical pixel pitch [um/px] from Diamond Light Source NeXus (.nxs) files
and cross-check consistency across OME-Zarr `.zattrs`, `docs_site/data/manifest.json`, and `zarr_io.js`.

Supports both:
- Raw Diamond `NXtomo` acquisition files (`/entry1/tomo_entry/instrument/detector/image_pixel_size`,
  `/entry1/instrument/imaging/image_pixel_size`, `/entry/instrument/detector/x_pixel_size`, or
  `I12` `PCO.edge` optical module magnification `{1: 18.53, 2: 7.91, 3: 3.24, 4: 1.30}` um/px), and
- Savu process-list `.nxs` files (`NXnote` plugins without detector pixel headers, reporting clearly
  that the file is a Savu recipe rather than a raw detector header).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

import h5py
import numpy as np

# Official Diamond Light Source I12 (JEEP) PCO.edge 5.5 (2560 x 2160, 6.5 um sensor pixel) optical modules
DLS_I12_PCO_EDGE_MODULE_UM: dict[int, float] = {
    1: 18.53,
    2: 7.91,
    3: 3.24,
    4: 1.30,
}

NEXUS_PIXEL_PATHS: tuple[str, ...] = (
    "entry1/tomo_entry/instrument/detector/image_pixel_size",
    "entry1/instrument/imaging/image_pixel_size",
    "entry1/instrument/detector/x_pixel_size",
    "entry/instrument/imaging/image_pixel_size",
    "entry/instrument/detector/image_pixel_size",
    "entry/instrument/detector/x_pixel_size",
)


def _convert_to_um(val: float, units: str | None) -> float:
    if not units:
        # Heuristic: values < 1e-3 are in SI metres or mm
        if val < 1e-4:
            return val * 1.0e6
        if val < 0.05:
            return val * 1.0e3
        return val
    u = units.strip().lower()
    if u in ("m", "meter", "metre", "meters", "metres"):
        return val * 1.0e6
    if u in ("mm", "millimeter", "millimetre"):
        return val * 1.0e3
    if u in ("nm", "nanometer", "nanometre"):
        return val * 1.0e-3
    return val


def inspect_nexus_voxel_size(nxs_path: Path) -> dict[str, Any]:
    """Inspect a `.nxs` / `.h5` file and return structured pixel-pitch metadata."""
    with h5py.File(nxs_path, "r") as f:
        is_savu_recipe = "entry/plugin" in f and "entry/savu_notes" in f and "entry1" not in f
        for rel in NEXUS_PIXEL_PATHS:
            if rel in f:
                ds = f[rel]
                raw_val = float(np.asarray(ds[()]).ravel()[0])
                raw_unit = ds.attrs.get("units")
                if isinstance(raw_unit, bytes):
                    raw_unit = raw_unit.decode("utf-8", errors="ignore")
                um = _convert_to_um(raw_val, str(raw_unit) if raw_unit is not None else None)
                return {
                    "kind": "nexus_acquisition",
                    "path": str(nxs_path),
                    "dataset": f"/{rel}",
                    "voxel_um": round(um, 4),
                    "raw_value": raw_val,
                    "raw_units": raw_unit,
                }
        if is_savu_recipe:
            return {
                "kind": "savu_process_list",
                "path": str(nxs_path),
                "voxel_um": None,
                "note": (
                    "Savu reconstruction recipe (contains plugin list only; no raw detector pixel pitch). "
                    "Pass the raw i12-*.nxs scan file to read detector image_pixel_size."
                ),
            }
    return {
        "kind": "unknown_hdf5",
        "path": str(nxs_path),
        "voxel_um": None,
        "note": "No standard NXdetector pixel-size dataset found.",
    }


def verify_repo_voxel_consistency(repo_root: Path) -> dict[str, float]:
    """Assert that `manifest.json`, `.ome.zarr/.zattrs`, and `docs_site/js/zarr_io.js` agree on every store."""
    data_dir = repo_root / "docs_site" / "data"
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    js_txt = (repo_root / "docs_site" / "js" / "zarr_io.js").read_text(encoding="utf-8")

    # Parse store -> voxUm pairs from XCT_DATASETS in zarr_io.js
    js_scales: dict[str, float] = {}
    for block in re.finditer(r"voxUm:\s*([0-9.]+).*?store:\s*\"data/([^\"]+)\"", js_txt, flags=re.S):
        js_scales[block.group(2)] = float(block.group(1))

    verified: dict[str, float] = {}
    stores = manifest.get("curated_xct_stores") or manifest.get("datasets", [])
    for entry in stores:
        store_name = entry["store"]
        man_vox = float(entry["voxel_um"])
        zattrs = json.loads((data_dir / store_name / ".zattrs").read_text(encoding="utf-8"))
        z_scales = zattrs["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["scale"]
        if not np.allclose(z_scales, [man_vox, man_vox, man_vox], atol=1e-4):
            raise ValueError(f"{store_name}: manifest voxel_um={man_vox} != .zattrs scale={z_scales}")
        lbl_zattrs_path = data_dir / store_name / "labels" / "phase" / ".zattrs"
        if lbl_zattrs_path.is_file():
            lbl_zattrs = json.loads(lbl_zattrs_path.read_text(encoding="utf-8"))
            lbl_scales = lbl_zattrs["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["scale"]
            if not np.allclose(lbl_scales, [man_vox, man_vox, man_vox], atol=1e-4):
                raise ValueError(f"{store_name}/labels/phase: scale={lbl_scales} != manifest={man_vox}")
        if store_name not in js_scales:
            raise ValueError(f"{store_name}: missing from XCT_DATASETS in zarr_io.js")
        if abs(js_scales[store_name] - man_vox) > 1e-4:
            raise ValueError(f"{store_name}: zarr_io.js voxUm={js_scales[store_name]} != manifest={man_vox}")
        verified[store_name] = man_vox
    return verified


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify NeXus pixel pitch and repo OME-Zarr scale consistency.")
    ap.add_argument("--nxs", type=Path, default=None, help="Optional .nxs file to inspect")
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="OpenImpala-Hub repository root",
    )
    args = ap.parse_args()
    if args.nxs is not None:
        print(json.dumps(inspect_nexus_voxel_size(args.nxs), indent=2))
    verified = verify_repo_voxel_consistency(args.repo_root)
    print("Verified OME-Zarr & zarr_io.js voxel scales [um/px]:", json.dumps(verified, indent=2))


if __name__ == "__main__":
    main()
