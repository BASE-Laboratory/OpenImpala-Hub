#!/usr/bin/env python3
"""Offline inference-only CLI and validator for staging `PorousDiff` 3D DDPM OME-Zarr stores.

Runs on standard CPU or a single workstation GPU (zero Isambard-AI GH200 dependency).
Every staged OME-Zarr v0.4 directory store carries a mandatory `.zattrs["porousdiff_provenance"]`
dictionary certifying that the volume is generated (`is_generated: true`, `not_measured_xct: true`)
and recording `model_name`, `model_version`, `checkpoint_name`, `checkpoint_sha256`,
`sampling_parameters`, and `seed`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping

import basecoat as bc
import numpy as np

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

REQUIRED_PROVENANCE_KEYS = (
    "data_origin",
    "is_generated",
    "not_measured_xct",
    "model_name",
    "model_version",
    "checkpoint_name",
    "checkpoint_sha256",
    "sampling_parameters",
    "seed",
)


def compute_file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a checkpoint or weight file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def validate_porousdiff_provenance(prov: Mapping[str, Any]) -> dict[str, Any]:
    """Validate `.zattrs["porousdiff_provenance"]` and reject uncertified or measured-XCT stores."""
    if not isinstance(prov, Mapping):
        raise ValueError("porousdiff_provenance must be a JSON object / mapping.")
    missing = [k for k in REQUIRED_PROVENANCE_KEYS if k not in prov]
    if missing:
        raise ValueError(f"porousdiff_provenance missing required keys: {missing}")
    if prov.get("data_origin") != "porousdiff":
        raise ValueError(f"Expected data_origin='porousdiff', got {prov.get('data_origin')!r}.")
    if prov.get("is_generated") is not True or prov.get("not_measured_xct") is not True:
        raise ValueError(
            "PorousDiff gallery stores must have is_generated=True and not_measured_xct=True; "
            "measured synchrotron/lab XCT volumes belong in docs_site/data/ under Real XCT."
        )
    sha = str(prov.get("checkpoint_sha256", "")).strip().lower()
    if not _SHA256_RE.match(sha):
        raise ValueError(f"checkpoint_sha256 must be a 64-character hex SHA-256 digest, got {sha!r}.")
    samp = prov.get("sampling_parameters")
    if not isinstance(samp, Mapping) or "conditioning" not in samp:
        raise ValueError("sampling_parameters must be a mapping containing 'conditioning'.")
    out = dict(prov)
    out["checkpoint_sha256"] = sha
    out["seed"] = int(prov["seed"])
    return out


def build_porousdiff_provenance(
    *,
    checkpoint_name: str,
    checkpoint_sha256: str,
    target_porosity: float,
    clamping_kpa: float,
    seed: int = 42,
    model_name: str = "PorousDiff-3D-DDPM-UNet",
    model_version: str = "0.2.0",
    scheduler: str = "DDPM",
    num_inference_steps: int = 1000,
) -> dict[str, Any]:
    """Construct and validate a canonical `porousdiff_provenance` metadata dictionary."""
    prov = {
        "data_origin": "porousdiff",
        "is_generated": True,
        "not_measured_xct": True,
        "model_name": str(model_name),
        "model_version": str(model_version),
        "checkpoint_name": str(checkpoint_name),
        "checkpoint_sha256": str(checkpoint_sha256).lower(),
        "sampling_parameters": {
            "scheduler": str(scheduler),
            "num_inference_steps": int(num_inference_steps),
            "conditioning": {
                "target_porosity": round(float(target_porosity), 4),
                "clamping_kpa": round(float(clamping_kpa), 2),
            },
        },
        "seed": int(seed),
    }
    return validate_porousdiff_provenance(prov)


def stage_porousdiff_store(
    phase_zyx: np.ndarray,
    store_path: str | Path,
    *,
    voxel_size_um: float | tuple[float, float, float] = 1.30,
    provenance: Mapping[str, Any],
    update_manifest: bool = True,
) -> Path:
    """Write a generated `{0, 1}` or `{0, 1, 2}` phase volume to OME-Zarr v0.4 with certified provenance."""
    validated = validate_porousdiff_provenance(provenance)
    arr = np.ascontiguousarray(phase_zyx, dtype=np.uint8)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (z, y, x) phase array, got shape {arr.shape}.")

    out_path = Path(store_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    unique_vals = set(int(v) for v in np.unique(arr))
    label_names = {0: "pore", 1: "solid"}
    if 2 in unique_vals:
        label_names[2] = "binder"

    vol = bc.Volume.from_array(
        arr,
        voxel_size_um=voxel_size_um,
        label_names=label_names,
        provenance=validated,
    )
    bc.write_ome_zarr(vol, out_path, multiscale_levels=2, overwrite=True)

    zattrs_path = out_path / ".zattrs"
    zattrs = json.loads(zattrs_path.read_text(encoding="utf-8")) if zattrs_path.is_file() else {}
    zattrs["porousdiff_provenance"] = validated
    zattrs_path.write_text(json.dumps(zattrs, indent=2) + "\n", encoding="utf-8")

    if update_manifest:
        _upsert_gallery_manifest(out_path.parent, out_path.name, arr, voxel_size_um, validated)
    return out_path


def _upsert_gallery_manifest(
    gallery_dir: Path,
    store_name: str,
    arr: np.ndarray,
    voxel_size_um: float | tuple[float, float, float],
    provenance: dict[str, Any],
) -> None:
    manifest_path = gallery_dir / "gallery_manifest.json"
    items: list[dict[str, Any]] = []
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                items = [e for e in loaded if e.get("path") != store_name]
        except (OSError, ValueError):
            items = []

    cond = provenance["sampling_parameters"]["conditioning"]
    kpa = float(cond.get("clamping_kpa", 150.0))
    eps_achieved = float(np.mean(arr == 0))
    vox = float(voxel_size_um[0]) if isinstance(voxel_size_um, tuple) else float(voxel_size_um)
    stem = store_name.removesuffix(".ome.zarr").removesuffix(".zarr")
    items.append(
        {
            "id": stem,
            "path": store_name,
            "label": f"PorousDiff Generated ({kpa:.0f} kPa, eps={eps_achieved*100:.1f}%) — Not Measured XCT",
            "ui_badge": "Generated (PorousDiff 3D DDPM — not measured XCT)",
            "clamping_kpa": kpa,
            "target_porosity": float(cond.get("target_porosity", eps_achieved)),
            "achieved_porosity": round(eps_achieved, 5),
            "shape_zyx": [int(s) for s in arr.shape],
            "voxel_size_um": vox,
            "porousdiff_provenance": provenance,
        }
    )
    items.sort(key=lambda e: (float(e.get("clamping_kpa", 0.0)), str(e.get("id", ""))))
    manifest_path.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")


def _sample_with_checkpoint(
    checkpoint_path: Path,
    *,
    shape: tuple[int, int, int],
    target_porosity: float,
    clamping_kpa: float,
    num_inference_steps: int,
    seed: int,
) -> np.ndarray:
    """Run offline CPU / single-GPU DDPM inference using MONAI DiffusionModelUNet."""
    import torch
    from monai.networks.nets import DiffusionModelUNet
    from monai.networks.schedulers import DDPMScheduler

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(seed))
    model = DiffusionModelUNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        num_channels=(32, 64, 128),
        attention_levels=(False, False, True),
        num_res_blocks=2,
        num_head_channels=32,
        with_conditioning=True,
        cross_attention_dim=2,
    ).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    scheduler = DDPMScheduler(num_train_timesteps=1000)
    scheduler.set_timesteps(int(num_inference_steps))
    cond = torch.tensor([[[float(target_porosity), float(clamping_kpa) / 500.0]]], dtype=torch.float32, device=device)
    x = torch.randn((1, 1, *shape), dtype=torch.float32, device=device)
    with torch.no_grad():
        for t in scheduler.timesteps:
            t_b = torch.tensor([t], device=device, dtype=torch.long)
            eps_pred = model(x, timesteps=t_b, context=cond)
            x, _ = scheduler.step(eps_pred, int(t), x)
    arr = x[0, 0].detach().cpu().numpy()
    thr = float(np.quantile(arr, float(target_porosity)))
    return (arr > thr).astype(np.uint8)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage offline-sampled PorousDiff 3D DDPM volumes as provenance-certified OME-Zarr v0.4 stores."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/porousdiff"),
        help="Destination directory for .ome.zarr stores and gallery_manifest.json.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to PorousDiff .pth/.pt checkpoint.")
    parser.add_argument("--input-npy", type=Path, default=None, help="Pre-sampled PorousDiff 3D .npy phase array.")
    parser.add_argument("--checkpoint-name", type=str, default=None, help="Checkpoint filename when staging --input-npy.")
    parser.add_argument("--checkpoint-sha256", type=str, default=None, help="64-hex SHA-256 of the PorousDiff checkpoint.")
    parser.add_argument("--clamping-kpa", type=float, default=195.0, help="Conditioned clamping pressure [kPa].")
    parser.add_argument("--target-porosity", type=float, default=0.78, help="Conditioned target porosity [0..1].")
    parser.add_argument("--voxel-size-um", type=float, default=1.30, help="Isotropic voxel spacing [um].")
    parser.add_argument("--steps", type=int, default=1000, help="Number of DDPM reverse inference steps.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed.")
    parser.add_argument("--side", type=int, default=64, help="Cubic grid side when running --checkpoint inference.")
    args = parser.parse_args(argv)

    if args.input_npy is not None:
        arr = np.load(args.input_npy)
        ckpt_name = args.checkpoint_name or (args.checkpoint.name if args.checkpoint else "porousdiff_ddpm_3d.pth")
        ckpt_sha = args.checkpoint_sha256 or (
            compute_file_sha256(args.checkpoint) if args.checkpoint and args.checkpoint.is_file() else ""
        )
    elif args.checkpoint is not None:
        if not args.checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
        ckpt_name = args.checkpoint.name
        ckpt_sha = compute_file_sha256(args.checkpoint)
        arr = _sample_with_checkpoint(
            args.checkpoint,
            shape=(args.side, args.side, args.side),
            target_porosity=args.target_porosity,
            clamping_kpa=args.clamping_kpa,
            num_inference_steps=args.steps,
            seed=args.seed,
        )
    else:
        parser.error("Supply either --checkpoint (offline inference) or --input-npy + --checkpoint-sha256.")
        return 2

    prov = build_porousdiff_provenance(
        checkpoint_name=ckpt_name,
        checkpoint_sha256=ckpt_sha,
        target_porosity=args.target_porosity,
        clamping_kpa=args.clamping_kpa,
        num_inference_steps=args.steps,
        seed=args.seed,
    )
    store_name = f"porousdiff_gen_{int(round(args.clamping_kpa))}kpa_s{args.seed}.ome.zarr"
    out = stage_porousdiff_store(
        arr,
        args.output_dir / store_name,
        voxel_size_um=args.voxel_size_um,
        provenance=prov,
    )
    print(f"Staged certified PorousDiff store: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
