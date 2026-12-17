"""Microstructure synthesis, benchmark loading, out-of-core uploads, and PorousDiff gallery loader.

Supports four honest `data_origin` provenance categories:
- `'synthetic'`: Physics-based periodic DEM / elastica 3D generators (`carbon_felt`,
  `multiphase_electrode`, `flake_graphite_anode`, `gaussian_blobs`, `overlapping_spheres`, `open_cube`).
- `'porousdiff'`: Offline-sampled conditional 3D DDPM `.ome.zarr` stores staged via
  `scripts/stage_porousdiff_gallery.py` (CPU or single GPU, zero Isambard-AI GH200 dependency).
- `'benchmark_xct'`: Curated SHA-256 verified volumes from `openimpala.datasets`.
- `'user_upload'`: User-supplied `.ome.zarr`, `.tif`/`.tiff`, `.npy`, or `.h5`/`.hdf5` files
  ingested via `basecoat` out-of-core `open_volume` / `read_ome_zarr`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from basecoat import Volume, VolumeSet, open_volume, read_ome_zarr
import openimpala as oi

from ..contracts import DataOrigin, MicrostructureSpec


def make_mulberry32(seed: int = 42) -> tuple[Callable[[], float], Callable[[], float]]:
    """Bit-exact Python implementation of `docs_site/js/generators.js::makeRng` (`Mulberry32` + Box-Muller)."""
    state = [(int(seed) & 0xFFFFFFFF) or 1]
    spare: list[float | None] = [None]

    def _imul(x: int, y: int) -> int:
        return ((x & 0xFFFFFFFF) * (y & 0xFFFFFFFF)) & 0xFFFFFFFF

    def unif() -> float:
        a = (state[0] + 0x6D2B79F5) & 0xFFFFFFFF
        state[0] = a
        t = _imul(a ^ (a >> 15), 1 | a)
        t = ((t + _imul(t ^ (t >> 7), 61 | t)) ^ t) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    def randn() -> float:
        if spare[0] is not None:
            v = spare[0]
            spare[0] = None
            return v
        u = 0.0
        while u <= 1e-12:
            u = unif()
        v = unif()
        mag = math.sqrt(-2.0 * math.log(u))
        spare[0] = mag * math.sin(2.0 * math.pi * v)
        return mag * math.cos(2.0 * math.pi * v)

    return unif, randn


def _periodic_largest_6comp(mask: np.ndarray) -> np.ndarray:
    """Return boolean mask of the largest periodic 6-connected component in `mask`."""
    comp, n_comp = ndimage.label(mask)
    if n_comp <= 1:
        return mask.copy()
    parent = np.arange(n_comp + 1, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union_pairs(a: np.ndarray, b: np.ndarray) -> None:
        sel = (a > 0) & (b > 0) & (a != b)
        if not np.any(sel):
            return
        for u, v in zip(a[sel].ravel(), b[sel].ravel()):
            ru, rv = find(int(u)), find(int(v))
            if ru != rv:
                parent[rv] = ru

    union_pairs(comp[0, :, :], comp[-1, :, :])
    union_pairs(comp[:, 0, :], comp[:, -1, :])
    union_pairs(comp[:, :, 0], comp[:, :, -1])
    roots = np.array([find(i) for i in range(n_comp + 1)], dtype=np.int32)
    mapped = roots[comp]
    counts = np.bincount(mapped.ravel())
    counts[0] = 0
    best = int(np.argmax(counts))
    return mapped == best


def _periodic_phase2_attached_to_phase1(solid: np.ndarray, cand2: np.ndarray) -> np.ndarray:
    """Retain only `cand2` voxels reachable via periodic 6-connected paths from `solid`."""
    if not np.any(cand2) or not np.any(solid):
        return np.zeros_like(cand2, dtype=bool)
    union_mask = solid | cand2
    comp, n_comp = ndimage.label(union_mask)
    if n_comp == 0:
        return np.zeros_like(cand2, dtype=bool)
    parent = np.arange(n_comp + 1, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union_pairs(a: np.ndarray, b: np.ndarray) -> None:
        sel = (a > 0) & (b > 0) & (a != b)
        if not np.any(sel):
            return
        for u, v in zip(a[sel].ravel(), b[sel].ravel()):
            ru, rv = find(int(u)), find(int(v))
            if ru != rv:
                parent[rv] = ru

    union_pairs(comp[0, :, :], comp[-1, :, :])
    union_pairs(comp[:, 0, :], comp[:, -1, :])
    union_pairs(comp[:, :, 0], comp[:, :, -1])
    roots = np.array([find(i) for i in range(n_comp + 1)], dtype=np.int32)
    mapped = roots[comp]
    solid_roots = np.unique(mapped[solid])
    return cand2 & np.isin(mapped, solid_roots)


def _mulberry_floc_field(shape: tuple[int, int, int], seed: int) -> np.ndarray:
    """Generate a periodic smoothed 3D random field matching JS `makeRng(seed ^ 0xa5a55a5a)`."""
    nz, ny, nx = shape
    _, randn = make_mulberry32((int(seed) & 0xFFFFFFFF) ^ 0xA5A55A5A)
    floc = np.fromiter((randn() for _ in range(nz * ny * nx)), dtype=np.float32, count=nz * ny * nx).reshape(shape)
    for _ in range(2):
        floc = 0.25 * np.roll(floc, 1, axis=2) + 0.50 * floc + 0.25 * np.roll(floc, -1, axis=2)
        floc = 0.25 * np.roll(floc, 1, axis=1) + 0.50 * floc + 0.25 * np.roll(floc, -1, axis=1)
        floc = 0.25 * np.roll(floc, 1, axis=0) + 0.50 * floc + 0.25 * np.roll(floc, -1, axis=0)
    return floc


def synthesize_pseudo_xct_greyscale(
    phase: np.ndarray,
    sdf: np.ndarray | None = None,
    *,
    seed: int = 42,
) -> np.ndarray:
    """Synthesise an 8-bit `uint8` pseudo-XCT attenuation volume matching JS `synthesizePseudoXctGreyscale3D`."""
    arr = np.asarray(phase)
    shape = arr.shape
    n_tot = int(arr.size)
    _, randn = make_mulberry32((int(seed) & 0xFFFFFFFF) ^ 0x9E3779B9)
    noise = np.fromiter((randn() for _ in range(n_tot)), dtype=np.float32, count=n_tot).reshape(shape)
    mu = np.where(arr == 1, 194.0, np.where(arr == 2, 116.0, 38.0)).astype(np.float32)
    if sdf is not None:
        s = np.asarray(sdf, dtype=np.float32)
        lap = (
            np.roll(s, 1, axis=2)
            + np.roll(s, -1, axis=2)
            + np.roll(s, 1, axis=1)
            + np.roll(s, -1, axis=1)
            + np.roll(s, 1, axis=0)
            + np.roll(s, -1, axis=0)
            - 6.0 * s
        )
        mu = np.where(np.abs(s) < 1.8, mu - 9.0 * lap, mu)
    return np.clip(np.rint(mu + 5.2 * noise), 0, 255).astype(np.uint8)


def _read_zattrs_provenance(store_path: Path) -> dict[str, Any] | None:
    zattrs = store_path / ".zattrs"
    if not zattrs.is_file():
        return None
    try:
        data = json.loads(zattrs.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("porousdiff_provenance"), dict):
            return dict(data["porousdiff_provenance"])
    except (OSError, ValueError):
        return None
    return None


def _repo_porousdiff_dir() -> Path:
    env_dir = os.environ.get("OPENIMPALA_HUB_POROUSDIFF_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return Path(__file__).resolve().parents[3] / "data" / "porousdiff"


def list_porousdiff_gallery(gallery_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Discover drop-in `PorousDiff` `.ome.zarr`, `.tif`, or `.npy` realisations on disk."""
    root = Path(gallery_dir) if gallery_dir is not None else _repo_porousdiff_dir()
    if not root.is_dir():
        return []

    entries: list[dict[str, Any]] = []
    manifest_file = root / "gallery_manifest.json"
    if manifest_file.is_file():
        try:
            raw = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    rel = Path(str(item.get("path", "")))
                    full = (root / rel).resolve() if not rel.is_absolute() else rel
                    if full.exists():
                        prov = item.get("porousdiff_provenance") or _read_zattrs_provenance(full)
                        entries.append(
                            {
                                **item,
                                "resolved_path": str(full),
                                "porousdiff_provenance": prov,
                            }
                        )
                if entries:
                    return entries
        except (OSError, ValueError):
            pass

    for candidate in sorted(root.iterdir()):
        name_low = candidate.name.lower()
        if candidate.is_dir() and (name_low.endswith(".ome.zarr") or name_low.endswith(".zarr")):
            kpa_match = re.search(r"(\d+(?:\.\d+)?)\s*kpa", name_low)
            prov = _read_zattrs_provenance(candidate)
            cond_kpa = (
                prov.get("sampling_parameters", {}).get("conditioning", {}).get("clamping_kpa")
                if isinstance(prov, dict)
                else None
            )
            kpa_val = float(cond_kpa) if cond_kpa is not None else (float(kpa_match.group(1)) if kpa_match else 150.0)
            entries.append(
                {
                    "id": candidate.stem.removesuffix(".ome"),
                    "label": f"PorousDiff Generated ({kpa_val:.0f} kPa) — Not Measured XCT",
                    "ui_badge": "Generated (PorousDiff 3D DDPM — not measured XCT)",
                    "clamping_kpa": kpa_val,
                    "resolved_path": str(candidate.resolve()),
                    "porousdiff_provenance": prov,
                }
            )
        elif candidate.is_file() and name_low.endswith((".tif", ".tiff", ".npy")):
            kpa_match = re.search(r"(\d+(?:\.\d+)?)\s*kpa", name_low)
            kpa_val = float(kpa_match.group(1)) if kpa_match else 150.0
            entries.append(
                {
                    "id": candidate.stem,
                    "label": f"PorousDiff Generated ({kpa_val:.0f} kPa) — Not Measured XCT",
                    "ui_badge": "Generated (PorousDiff 3D DDPM — not measured XCT)",
                    "clamping_kpa": kpa_val,
                    "resolved_path": str(candidate.resolve()),
                    "porousdiff_provenance": None,
                }
            )
    return entries


def strain_from_clamping_kpa(clamping_kpa: float) -> float:
    """Map physical clamping load `P` [kPa] to compressive strain `eps_z` (`0..0.76`).

    Matches `docs_site/js/generators.js::strainFromClampingKpa`, calibrated to the
    Diamond Light Source Beamline I12 `451 kPa` PAN carbon felt scan (`eps = 62.1%` from `89.2%`).
    """
    p = max(0.0, float(clamping_kpa))
    return float(0.785 * (1.0 - math.exp(-p / 186.0)))


def generate_carbon_felt(
    shape: tuple[int, int, int] = (64, 64, 64),
    *,
    base_porosity: float = 0.892,
    compression_strain: float | None = None,
    clamping_kpa: float = 195.0,
    fiber_radius_vox: float = 2.865,
    in_plane_bias: float = 0.23,
    coating_fraction: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Synthesise a periodic elastica-draped 3D non-woven PAN carbon-felt microstructure `(Nz, Ny, Nx)`.

    Shares the exact `Mulberry32` + periodic chord + elastica contact/bending + 3-pass post-pruning
    solid mass-conservation specification with `docs_site/js/generators.js::generateCarbonFelt3D`:
    - Continuous periodic fibres wrap across integer lattice chords (`0` mid-volume stub ends)
      together with through-thickness needle-punched Z-tie fibres.
    - Conserves post-pruning solid mass `1 - eps = (1 - base_porosity) / (1 - eps_z)` with
      `0` floating solid fibres and `0` floating `phase = 2` coating voxels.
    """
    nz, ny, nx = (int(shape[0]), int(shape[1]), int(shape[2]))
    n_tot = nz * ny * nx
    unif, randn = make_mulberry32(seed)
    eps_z = (
        min(max(float(compression_strain), 0.0), 0.76)
        if compression_strain is not None
        else min(max(strain_from_clamping_kpa(clamping_kpa), 0.0), 0.76)
    )
    r_fib = max(1.25, float(fiber_radius_vox))

    base_solid = min(max(1.0 - float(base_porosity), 0.05), 0.45)
    compaction = 1.0 / max(1.0 - eps_z, 0.22)
    target_solid_frac = min(0.76, base_solid * compaction)
    target_solid_vox = round(target_solid_frac * n_tot)

    Lx, Ly, Lz = float(nx), float(ny), float(nz)
    Lz0 = Lz * compaction
    chords = ((1, 0), (0, 1), (1, 1), (1, -1))
    len_factor = max(0.84, 1.03 - 0.50 * target_solid_frac)
    target_len_tot = ((target_solid_frac * Lx * Ly * Lz) / (math.pi * r_fib * r_fib)) * len_factor
    M = 18
    f_rad_list: list[float] = []
    f_wrap_list: list[tuple[float, float, float]] = []
    nodes_list: list[np.ndarray] = []
    acc_len = 0.0
    f_count = 0
    z_amp_scale = max(0.6, min(1.6, float(in_plane_bias) / 0.23))
    ts = np.arange(M, dtype=np.float64) / float(M)

    while acc_len < target_len_tot and f_count < 320:
        is_tie = (f_count == 0 or f_count == 2 or (f_count % 6 == 0))
        if is_tie:
            mx, my, mz = 0, 0, 1
        else:
            mx, my = chords[int(math.floor(unif() * len(chords)))]
            mz = 0
        r_loc = r_fib * min(1.40, max(0.82, math.exp(0.04 + randn() * 0.15)))
        x0 = (0.18 + 0.64 * unif()) * Lx if is_tie else unif() * Lx
        y0 = (0.18 + 0.64 * unif()) * Ly if is_tie else unif() * Ly
        z0 = 0.0 if is_tie else unif() * Lz0
        hxy = math.hypot(mx, my) or 1.0
        amp_xy = (0.9 if is_tie else 2.2) * r_fib * randn()
        amp_z = 0.0 if is_tie else (1.5 * z_amp_scale * r_fib * randn())
        ph1, ph2 = unif() * 2.0 * math.pi, unif() * 2.0 * math.pi
        wz, wy, wx = mz * Lz, my * Ly, mx * Lx
        s1 = np.sin(2.0 * math.pi * ts + ph1)
        s2 = np.sin(2.0 * math.pi * ts + ph2)
        if is_tie:
            pz = ts * Lz
            py = y0 + amp_xy * s2
            px = x0 + amp_xy * s1
        else:
            pz = (z0 + amp_z * s2) * (1.0 - eps_z)
            py = y0 + ts * wy + (mx / hxy) * amp_xy * s1
            px = x0 + ts * wx - (my / hxy) * amp_xy * s1
        f_rad_list.append(r_loc)
        f_wrap_list.append((wz, wy, wx))
        nodes_list.append(np.column_stack([pz, py, px]))
        acc_len += math.hypot(wx, wy, wz) * ((r_loc / r_fib) ** 2)
        f_count += 1

    f_rad = np.asarray(f_rad_list, dtype=np.float64)
    W = np.asarray(f_wrap_list, dtype=np.float64)
    P = np.stack(nodes_list, axis=0)  # (f_count, M, 3)
    box_vec = np.array([Lz, Ly, Lx], dtype=np.float64)
    fid_grid = np.repeat(np.arange(f_count, dtype=np.int32), M)
    r_node = np.repeat(f_rad, M)
    r_search = max(2.5, 2.35 * r_fib)
    contact_factor = 0.82 - 0.14 * eps_z

    for _ in range(14):
        pts_mod = np.mod(P.reshape(-1, 3), box_vec)
        pts_mod = np.where(pts_mod >= box_vec, 0.0, pts_mod)
        tree = cKDTree(pts_mod, boxsize=box_vec)
        pairs = tree.query_pairs(r=r_search, output_type="ndarray")
        if len(pairs) > 0:
            pairs = pairs[fid_grid[pairs[:, 0]] != fid_grid[pairs[:, 1]]]
            if len(pairs) > 0:
                ii, jj = pairs[:, 0], pairs[:, 1]
                dvec = pts_mod[ii] - pts_mod[jj]
                dvec -= box_vec * np.round(dvec / box_vec)
                dist = np.linalg.norm(dvec, axis=1) + 1e-9
                min_d = contact_factor * (r_node[ii] + r_node[jj])
                ov = dist < min_d
                if np.any(ov):
                    ii, jj, dvec, dist, min_d = ii[ov], jj[ov], dvec[ov], dist[ov], min_d[ov]
                    push = (0.32 * (min_d - dist) / dist)[:, None] * dvec
                    disp = np.zeros((f_count * M, 3), dtype=np.float64)
                    np.add.at(disp, ii, push)
                    np.add.at(disp, jj, -push)
                    P += np.clip(disp.reshape(f_count, M, 3), -1.1, 1.1)
        P_prev = np.roll(P, 1, axis=1)
        P_prev[:, 0, :] -= W
        P_next = np.roll(P, -1, axis=1)
        P_next[:, -1, :] += W
        P += 0.22 * (P_prev - 2.0 * P + P_next)

    # Seat any un-contacted fibre onto the Z-tie-anchored network
    f_conn = W[:, 0] != 0.0
    if not np.any(f_conn) and f_count > 0:
        f_conn[0] = True
    for _ in range(f_count):
        if np.all(f_conn):
            break
        any_new = False
        conn_idx = np.where(f_conn)[0]
        unconn_idx = np.where(~f_conn)[0]
        conn_pts = P[conn_idx]  # (Nc, M, 3)
        for f in unconn_idx:
            dvec = P[f][:, None, None, :] - conn_pts[None, :, :, :]
            dvec -= box_vec * np.round(dvec / box_vec)
            dists = np.linalg.norm(dvec, axis=-1)  # (M, Nc, M)
            lim = 0.72 * (f_rad[f] + f_rad[conn_idx])[None, :, None]
            if np.any(dists <= lim):
                f_conn[f] = True
                any_new = True
        if not any_new:
            orphan = int(np.where(~f_conn)[0][0])
            conn_idx = np.where(f_conn)[0]
            conn_pts = P[conn_idx]
            dvec = conn_pts[None, :, :, :] - P[orphan][:, None, None, :]
            dvec -= box_vec * np.round(dvec / box_vec)
            dists = np.linalg.norm(dvec, axis=-1) + 1e-9
            r_sum = 0.68 * (f_rad[orphan] + f_rad[conn_idx])[None, :, None]
            gaps = dists - r_sum
            idx_min = np.unravel_index(int(np.argmin(gaps)), gaps.shape)
            best_gap = float(gaps[idx_min])
            if best_gap > 0.0:
                best_vec = dvec[idx_min]
                best_dist = float(dists[idx_min])
                P[orphan] += best_vec * (best_gap / best_dist)
            f_conn[orphan] = True

    rho1 = np.full((nz, ny, nx), 32.0, dtype=np.float32)
    rho2 = np.full((nz, ny, nx), 32.0, dtype=np.float32)
    z_squash = np.float32(1.0 + 0.04 * eps_z)
    xy_inv = np.float32(1.0 / float(z_squash))

    for f in range(f_count):
        r_loc = float(f_rad[f])
        inv_r = np.float32(1.0 / r_loc)
        pad = math.ceil(r_loc * 1.65 + 2.2)
        P_next = np.roll(P[f], -1, axis=0)
        P_next[-1] += W[f]
        for k in range(M):
            a = P[f, k]
            b = P_next[k]
            mid = 0.5 * (a + b)
            ab = b - a
            ab2 = float(np.dot(ab, ab)) + 1e-12
            half = 0.5 * np.abs(ab)
            rz, ry, rx = math.ceil(half[0] + pad), math.ceil(half[1] + pad), math.ceil(half[2] + pad)
            cm = np.floor(mid + 0.5).astype(np.int32)
            oz = np.arange(-rz, rz + 1, dtype=np.float32)
            oy = np.arange(-ry, ry + 1, dtype=np.float32)
            ox = np.arange(-rx, rx + 1, dtype=np.float32)
            iz = ((cm[0] + oz.astype(np.int32)) % nz)[:, None, None]
            iy = ((cm[1] + oy.astype(np.int32)) % ny)[None, :, None]
            ix = ((cm[2] + ox.astype(np.int32)) % nx)[None, None, :]
            qz = (cm[0] + oz + 0.5 - a[0])[:, None, None]
            qy = (cm[1] + oy + 0.5 - a[1])[None, :, None]
            qx = (cm[2] + ox + 0.5 - a[2])[None, None, :]
            t_seg = np.clip((qz * ab[0] + qy * ab[1] + qx * ab[2]) / ab2, 0.0, 1.0)
            dz = (qz - t_seg * ab[0]) * z_squash
            dy = (qy - t_seg * ab[1]) * xy_inv
            dx = (qx - t_seg * ab[2]) * xy_inv
            rn = np.sqrt(dz * dz + dy * dy + dx * dx) * inv_r
            sub1 = rho1[iz, iy, ix]
            sub2 = rho2[iz, iy, ix]
            m1 = rn < sub1
            if np.any(m1):
                sub2 = np.where(m1, sub1, np.where(rn < sub2, rn, sub2))
                sub1 = np.where(m1, rn, sub1)
                rho1[iz, iy, ix] = sub1
                rho2[iz, iy, ix] = sub2
            else:
                m2 = rn < sub2
                if np.any(m2):
                    rho2[iz, iy, ix] = np.where(m2, rn, sub2)

    lam = float(np.quantile(rho1, target_solid_frac))
    solid = np.zeros((nz, ny, nx), dtype=bool)
    for p_idx in range(3):
        raw_solid = rho1 <= lam
        solid = _periodic_largest_6comp(raw_solid)
        kept = int(solid.sum())
        pruned = int(raw_solid.sum()) - kept
        if abs(target_solid_vox - kept) <= max(4, round(0.0005 * n_tot)) or p_idx == 2:
            break
        lam = float(np.quantile(rho1, min(0.85, (target_solid_vox + pruned) / n_tot)))

    vol = np.where(solid, 1, 0).astype(np.int32)
    coat_target = min(0.18, max(0.0, float(coating_fraction)))
    if coat_target > 1e-4:
        sdf_out = (rho1 - lam) * np.float32(r_fib)
        max_shell_dist = max(2.0, 0.90 * r_fib)
        cand_mask = (~solid) & (sdf_out <= max_shell_dist)
        cand_count = int(np.count_nonzero(cand_mask))
        target_coat_vox = round(coat_target * n_tot)
        if cand_count > 0 and target_coat_vox > 0:
            s2 = np.clip((rho2 - lam) * r_fib, 0.0, 4.5 * r_fib)
            scores_all = sdf_out + 0.58 * s2
            cand_scores = scores_all[cand_mask]
            want_coat = min(cand_count, target_coat_vox)
            for p_idx in range(2):
                thr = float(np.quantile(cand_scores, min(1.0, want_coat / cand_count)))
                coat_raw = cand_mask & (scores_all <= thr)
                coat_kept = _periodic_phase2_attached_to_phase1(solid, coat_raw)
                kept_c = int(coat_kept.sum())
                pruned_c = int(coat_raw.sum()) - kept_c
                if abs(target_coat_vox - kept_c) <= max(4, round(0.001 * n_tot)) or p_idx == 1:
                    vol[coat_kept] = 2
                    break
                want_coat = min(cand_count, target_coat_vox + pruned_c)

    return np.ascontiguousarray(vol, dtype=np.int32)


def _generate_calendered_granular_core(
    shape: tuple[int, int, int] = (64, 64, 64),
    *,
    porosity: float | None = None,
    uncalendered_porosity: float | None = None,
    calender_strain: float = 0.20,
    binder_fraction: float | None = None,
    binder_solid_share: float | None = None,
    median_radius_vox: float = 4.2,
    aspect_ob: float = 1.0,
    seed: int = 108,
) -> np.ndarray:
    """Shared Periodic DEM + Z-Calendering + Disjoint Laguerre Flat Contacts + Patchy Floc CBD."""
    nz, ny, nx = (int(shape[0]), int(shape[1]), int(shape[2]))
    n_tot = nz * ny * nx
    unif, randn = make_mulberry32(seed)
    strain = min(max(float(calender_strain), 0.0), 0.42)
    Lx, Ly, Lz = float(nx), float(ny), float(nz)
    Lz0 = Lz / (1.0 - strain)

    if uncalendered_porosity is not None:
        eps0 = min(max(float(uncalendered_porosity), 0.25), 0.78)
        solid0 = 1.0 - eps0
        if binder_solid_share is not None:
            share = min(max(float(binder_solid_share), 0.0), 0.42)
        elif binder_fraction is not None:
            share = min(max(float(binder_fraction), 0.0) / max(1e-6, solid0), 0.42)
        else:
            share = 0.08 if aspect_ob > 1.2 else 0.16
        active0 = solid0 * (1.0 - share)
        cbd0 = solid0 * share
        target_active_frac = min(0.88, active0 / (1.0 - strain))
        target_cbd_frac = min(0.92 - target_active_frac, cbd0 / (1.0 - strain))
    else:
        pore_target = min(max(float(0.35 if porosity is None else porosity), 0.12), 0.80)
        solid_at_strain = 1.0 - pore_target
        if binder_solid_share is not None:
            cbd_at_strain = solid_at_strain * min(max(float(binder_solid_share), 0.0), 0.42)
        else:
            cbd_at_strain = min(solid_at_strain * 0.42, max(0.0, float(0.12 if binder_fraction is None else binder_fraction)))
        target_active_frac = max(0.08, solid_at_strain - cbd_at_strain)
        target_cbd_frac = max(0.0, cbd_at_strain)
        active0 = target_active_frac * (1.0 - strain)
        cbd0 = target_cbd_frac * (1.0 - strain)

    target_active_vox = round(target_active_frac * n_tot)
    target_cbd_vox = round(target_cbd_frac * n_tot)

    r_med = max(2.2, float(median_radius_vox))
    vol0 = Lx * Ly * Lz0
    target_act_vol0 = active0 * vol0
    radii: list[float] = []
    normals: list[tuple[float, float, float]] = []
    sum_vol = 0.0

    while sum_vol < target_act_vol0 and len(radii) < 15000:
        is_fine = (len(radii) % 4 == 0)
        s = math.exp(-0.28 + randn() * 0.14) if is_fine else math.exp(0.05 + randn() * 0.16)
        r_eq = r_med * min(1.45, max(0.55, s))
        v = (4.0 / 3.0) * math.pi * (r_eq**3)
        if sum_vol + v > target_act_vol0 * 1.015 and len(radii) > 12:
            break
        radii.append(r_eq)
        tilt0 = (0.55 if aspect_ob > 1.2 else 1.57) * randn()
        phi0 = unif() * math.pi * 2.0
        nz0 = math.cos(tilt0) / (1.0 - strain)
        ny0 = math.sin(tilt0) * math.sin(phi0)
        nx0 = math.sin(tilt0) * math.cos(phi0)
        nn = math.hypot(nz0, ny0, nx0) + 1e-12
        normals.append((nz0 / nn, ny0 / nn, nx0 / nn))
        sum_vol += v

    n_part = len(radii)
    v_scale = (target_act_vol0 / max(1e-9, sum_vol)) ** (1.0 / 3.0)
    rad = np.asarray(radii, dtype=np.float64) * v_scale
    norm_arr = np.asarray(normals, dtype=np.float64)
    r_max = float(rad.max())

    g_side = max(1, math.ceil(n_part ** (1.0 / 3.0)))
    total_cells = g_side**3
    order = list(range(total_cells))
    for k in range(total_cells - 1, 0, -1):
        j = int(math.floor(unif() * (k + 1)))
        order[k], order[j] = order[j], order[k]

    cz = np.empty(n_part, dtype=np.float64)
    cy = np.empty(n_part, dtype=np.float64)
    cx = np.empty(n_part, dtype=np.float64)
    for i in range(n_part):
        cell = order[i % total_cells]
        iz = cell // (g_side * g_side)
        iy = (cell // g_side) % g_side
        ix = cell % g_side
        cz[i] = ((iz + 0.15 + 0.70 * unif()) / g_side) * Lz0
        cy[i] = ((iy + 0.15 + 0.70 * unif()) / g_side) * Ly
        cx[i] = ((ix + 0.15 + 0.70 * unif()) / g_side) * Lx

    def relax_periodic_dem(box_z: float, steps: int, overlap_tol: float) -> None:
        r_search = max(3.0, 2.15 * r_max * (aspect_ob ** (1.0 / 3.0)))
        z_metric = 1.35 if aspect_ob > 1.2 else 1.0
        xy_metric = 0.86 if aspect_ob > 1.2 else 1.0
        box_vec = np.array([box_z, Ly, Lx], dtype=np.float64)
        for _ in range(steps):
            pts = np.mod(np.column_stack([cz, cy, cx]), box_vec)
            pts = np.where(pts >= box_vec, 0.0, pts)
            tree = cKDTree(pts, boxsize=box_vec)
            pairs = tree.query_pairs(r=r_search, output_type="ndarray")
            if len(pairs) == 0:
                break
            ii, jj = pairs[:, 0], pairs[:, 1]
            dz = cz[ii] - cz[jj]
            dz -= box_z * np.round(dz / box_z)
            dy = cy[ii] - cy[jj]
            dy -= Ly * np.round(dy / Ly)
            dx = cx[ii] - cx[jj]
            dx -= Lx * np.round(dx / Lx)
            d_eff = np.sqrt((dz * z_metric) ** 2 + (dy * xy_metric) ** 2 + (dx * xy_metric) ** 2) + 1e-9
            r_sum = (rad[ii] + rad[jj]) * (1.0 - overlap_tol)
            ov = d_eff < r_sum
            if not np.any(ov):
                break
            ii, jj = ii[ov], jj[ov]
            dz, dy, dx, d_eff, r_sum = dz[ov], dy[ov], dx[ov], d_eff[ov], r_sum[ov]
            push = 0.34 * (r_sum - d_eff) / d_eff
            fz = np.bincount(ii, weights=dz * push, minlength=n_part) - np.bincount(jj, weights=dz * push, minlength=n_part)
            fy = np.bincount(ii, weights=dy * push, minlength=n_part) - np.bincount(jj, weights=dy * push, minlength=n_part)
            fx = np.bincount(ii, weights=dx * push, minlength=n_part) - np.bincount(jj, weights=dx * push, minlength=n_part)
            cz[:] = (cz + np.clip(fz, -1.5, 1.5)) % box_z
            cy[:] = (cy + np.clip(fy, -1.5, 1.5)) % Ly
            cx[:] = (cx + np.clip(fx, -1.5, 1.5)) % Lx

    relax_periodic_dem(Lz0, 16, 0.015)
    cz *= (1.0 - strain)
    relax_periodic_dem(Lz, 22, 0.025 + 0.22 * strain)

    # Seat any under-coordinated rattler onto its nearest neighbour
    if n_part > 1:
        box_f = np.array([Lz, Ly, Lx], dtype=np.float64)
        pts = np.mod(np.column_stack([cz, cy, cx]), box_f)
        pts = np.where(pts >= box_f, 0.0, pts)
        tree = cKDTree(pts, boxsize=box_f)
        _, nn_idx = tree.query(pts, k=min(8, n_part))
        for i in range(n_part):
            best_gap = 1e9
            best_j = -1
            for j_raw in np.atleast_1d(nn_idx[i])[1:]:
                j = int(j_raw)
                dz = cz[j] - cz[i]
                dz -= Lz * round(dz / Lz)
                dy = cy[j] - cy[i]
                dy -= Ly * round(dy / Ly)
                dx = cx[j] - cx[i]
                dx -= Lx * round(dx / Lx)
                gap = math.hypot(dz, dy, dx) - (rad[i] + rad[j])
                if gap < best_gap:
                    best_gap = gap
                    best_j = j
            if best_gap > -0.22 and best_j >= 0:
                dz = cz[best_j] - cz[i]
                dz -= Lz * round(dz / Lz)
                dy = cy[best_j] - cy[i]
                dy -= Ly * round(dy / Ly)
                dx = cx[best_j] - cx[i]
                dx -= Lx * round(dx / Lx)
                d = math.hypot(dz, dy, dx) + 1e-9
                shift = best_gap + 0.26
                cz[i] = (cz[i] + (dz / d) * shift) % Lz
                cy[i] = (cy[i] + (dy / d) * shift) % Ly
                cx[i] = (cx[i] + (dx / d) * shift) % Lx

    # Disjoint Laguerre Power-Diagram Rasterisation
    power1 = np.full((nz, ny, nx), 1e9, dtype=np.float32)
    power2 = np.full((nz, ny, nx), 1e9, dtype=np.float32)
    rho1 = np.full((nz, ny, nx), 32.0, dtype=np.float32)
    rho2 = np.full((nz, ny, nx), 32.0, dtype=np.float32)
    r_own = np.full((nz, ny, nx), r_med, dtype=np.float32)

    is_oblate = aspect_ob > 1.05
    ob_short = aspect_ob ** (2.0 / 3.0)
    ob_long = 1.0 / (aspect_ob ** (1.0 / 3.0))
    max_stretch = (1.0 / ob_long) if is_oblate else 1.0

    for i in range(n_part):
        Ri = float(rad[i])
        Ri2 = np.float32(Ri * Ri)
        inv_Ri = np.float32(1.0 / Ri)
        nz_u, ny_u, nx_u = float(norm_arr[i, 0]), float(norm_arr[i, 1]), float(norm_arr[i, 2])
        if is_oblate:
            a_long = Ri * max_stretch * 1.18 + 2.0
            a_short = (Ri / ob_short) * 1.18 + 2.0
            rz = math.ceil(math.hypot(nz_u * a_short, math.sqrt(max(0.0, 1.0 - nz_u * nz_u)) * a_long))
            ry = math.ceil(math.hypot(ny_u * a_short, math.sqrt(max(0.0, 1.0 - ny_u * ny_u)) * a_long))
            rx = math.ceil(math.hypot(nx_u * a_short, math.sqrt(max(0.0, 1.0 - nx_u * nx_u)) * a_long))
        else:
            rz = ry = rx = math.ceil(Ri * 1.18 + 2.2)

        czi, cyi, cxi = float(cz[i]), float(cy[i]), float(cx[i])
        rzi, ryi, rxi = int(math.floor(czi + 0.5)), int(math.floor(cyi + 0.5)), int(math.floor(cxi + 0.5))
        oz = np.arange(-rz, rz + 1, dtype=np.float32)
        oy = np.arange(-ry, ry + 1, dtype=np.float32)
        ox = np.arange(-rx, rx + 1, dtype=np.float32)
        iz = ((rzi + oz.astype(np.int32)) % nz)[:, None, None]
        iy = ((ryi + oy.astype(np.int32)) % ny)[None, :, None]
        ix = ((rxi + ox.astype(np.int32)) % nx)[None, None, :]
        dz = (rzi + oz + 0.5 - czi)[:, None, None]
        dy = (ryi + oy + 0.5 - cyi)[None, :, None]
        dx = (rxi + ox + 0.5 - cxi)[None, None, :]

        if is_oblate:
            dot_n = dz * nz_u + dy * ny_u + dx * nx_u
            pz = dz - dot_n * nz_u
            py = dy - dot_n * ny_u
            px = dx - dot_n * nx_u
            r2 = (dot_n * ob_short) ** 2 + (pz * pz + py * py + px * px) * (ob_long * ob_long)
        else:
            r2 = dz * dz + dy * dy + dx * dx

        pwr = r2 - Ri2
        p1_sub = power1[iz, iy, ix]
        p2_sub = power2[iz, iy, ix]
        m1 = pwr < p1_sub
        if np.any(m1):
            rho_new = np.sqrt(r2) * inv_Ri
            r1_sub = rho1[iz, iy, ix]
            r2_sub = rho2[iz, iy, ix]
            ro_sub = r_own[iz, iy, ix]
            p2_new = np.where(m1, p1_sub, np.where(pwr < p2_sub, pwr, p2_sub))
            r2_new = np.where(m1, r1_sub, np.where(pwr < p2_sub, rho_new, r2_sub))
            p1_new = np.where(m1, pwr, p1_sub)
            r1_new = np.where(m1, rho_new, r1_sub)
            ro_new = np.where(m1, np.float32(Ri), ro_sub)
            power1[iz, iy, ix] = p1_new
            power2[iz, iy, ix] = p2_new
            rho1[iz, iy, ix] = r1_new
            rho2[iz, iy, ix] = r2_new
            r_own[iz, iy, ix] = ro_new
        else:
            m2 = pwr < p2_sub
            if np.any(m2):
                rho_new = np.sqrt(r2) * inv_Ri
                power2[iz, iy, ix] = np.where(m2, pwr, p2_sub)
                rho2[iz, iy, ix] = np.where(m2, rho_new, rho2[iz, iy, ix])

    # Two-pass post-pruning mass conservation for active solid (`phase == 1`)
    lam = float(np.quantile(rho1, target_active_frac))
    solid = np.zeros((nz, ny, nx), dtype=bool)
    for p_idx in range(2):
        raw_solid = rho1 <= lam
        solid = _periodic_largest_6comp(raw_solid)
        kept = int(solid.sum())
        pruned = int(raw_solid.sum()) - kept
        if abs(target_active_vox - kept) <= max(4, round(0.0005 * n_tot)) or p_idx == 1:
            break
        adj_frac = min(0.92, (target_active_vox + pruned) / n_tot)
        lam = float(np.quantile(rho1, adj_frac))

    s_sphere = (rho1 - lam) * r_own
    seam = 0.25 * (power2 - power1) / np.maximum(1.5, r_own)
    sdf_active = np.where(solid, np.maximum(s_sphere, -0.10 - seam), np.maximum(0.04, s_sphere)).astype(np.float32)

    vol = np.where(solid, 1, 0).astype(np.int32)
    if target_cbd_vox > 0:
        floc = _mulberry_floc_field((nz, ny, nx), seed)
        max_reach = max(2.2, 0.68 * r_med)
        cand_mask = (~solid) & (sdf_active <= max_reach)
        cand_count = int(np.count_nonzero(cand_mask))
        if cand_count > 0:
            s2 = np.clip((rho2 - lam) * r_own, 0.0, 3.5 * r_med)
            scores_all = sdf_active + 0.55 * s2 - 1.85 * floc
            cand_scores = scores_all[cand_mask]
            want_cbd = min(cand_count, target_cbd_vox)
            for p_idx in range(2):
                thr = float(np.quantile(cand_scores, min(1.0, want_cbd / cand_count)))
                cbd_raw = cand_mask & (scores_all <= thr)
                cbd_kept = _periodic_phase2_attached_to_phase1(solid, cbd_raw)
                kept_c = int(cbd_kept.sum())
                pruned_c = int(cbd_raw.sum()) - kept_c
                if abs(target_cbd_vox - kept_c) <= max(4, round(0.001 * n_tot)) or p_idx == 1:
                    vol[cbd_kept] = 2
                    break
                want_cbd = min(cand_count, target_cbd_vox + pruned_c)

    return np.ascontiguousarray(vol, dtype=np.int32)


def generate_calendered_cathode(
    shape: tuple[int, int, int] = (64, 64, 64),
    *,
    porosity: float | None = None,
    uncalendered_porosity: float | None = None,
    binder_fraction: float | None = None,
    binder_solid_share: float | None = None,
    median_radius_vox: float = 3.03,
    calender_strain: float = 0.18,
    seed: int = 108,
) -> np.ndarray:
    """Synthesise a 3-phase calendered granular NMC / LFP battery cathode `(Nz, Ny, Nx)`.

    - `0`: Electrolyte pore network
    - `1`: Polydisperse active-material secondary particles with periodic DEM Z-calendering,
      disjoint Laguerre flat radical-plane contact facets, and 2-pass post-pruning mass conservation
      (`0` floating particles).
    - `2`: Patchy flocculated interstitial Carbon-Binder Domain (`CBD`) strictly `6-connected` to `phase = 1`.
    """
    use_uncal = uncalendered_porosity if uncalendered_porosity is not None else (0.50 if porosity is None else None)
    return _generate_calendered_granular_core(
        shape,
        porosity=porosity,
        uncalendered_porosity=use_uncal,
        calender_strain=calender_strain,
        binder_fraction=binder_fraction,
        binder_solid_share=binder_solid_share,
        median_radius_vox=median_radius_vox,
        aspect_ob=1.0,
        seed=seed,
    )


def generate_flake_graphite_anode(
    shape: tuple[int, int, int] = (64, 64, 64),
    *,
    porosity: float | None = None,
    uncalendered_porosity: float | None = None,
    binder_fraction: float | None = None,
    binder_solid_share: float | None = None,
    median_radius_vox: float = 3.125,
    calender_strain: float = 0.22,
    aspect_ratio: float = 2.8,
    seed: int = 208,
) -> np.ndarray:
    """Synthesise a 3-phase calendered oblate-platelet Flake Graphite battery anode `(Nz, Ny, Nx)`.

    Uses inverse-transpose normal alignment `n <- F^-T n_0 / ||F^-T n_0||` under Z-calendering
    `z_i <- z_i * (1 - calender_strain)`, disjoint Laguerre contact flats, and patchy floc `CBD`.
    """
    use_uncal = uncalendered_porosity if uncalendered_porosity is not None else (0.50 if porosity is None else None)
    use_share = binder_solid_share if binder_solid_share is not None else (0.08 if binder_fraction is None else None)
    return _generate_calendered_granular_core(
        shape,
        porosity=porosity,
        uncalendered_porosity=use_uncal,
        calender_strain=calender_strain,
        binder_fraction=binder_fraction,
        binder_solid_share=use_share,
        median_radius_vox=median_radius_vox,
        aspect_ob=max(1.2, float(aspect_ratio)),
        seed=seed,
    )


def _binarize_uploaded_volume(
    vol: Volume,
    *,
    threshold: float | str | None,
    dark_is_pore: bool,
) -> tuple[Volume, str]:
    """Convert an uploaded Volume into an integer phase Volume while preserving axes."""
    arr = vol.data
    thr_mode = threshold.strip().lower() if isinstance(threshold, str) else None

    if thr_mode == "labels":
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(
                f"Cannot treat floating-point volume ({arr.dtype.name}) directly as integer phase labels; "
                "choose Otsu or Manual threshold."
            )
        int_arr = np.ascontiguousarray(arr, dtype=np.int32)
        return (
            Volume(
                int_arr,
                vol.axes,
                space=vol.space,
                centering=vol.centering,
                label_names=vol.label_names or {0: "pore", 1: "solid"},
                provenance=vol.provenance,
            ),
            f"integer phase labels ({arr.dtype.name})",
        )

    if np.issubdtype(arr.dtype, np.integer) and threshold is None:
        unique_vals = np.unique(arr)
        if unique_vals.size <= 8:
            int_arr = np.ascontiguousarray(arr, dtype=np.int32)
            return (
                Volume(
                    int_arr,
                    vol.axes,
                    space=vol.space,
                    centering=vol.centering,
                    label_names=vol.label_names or {0: "pore", 1: "solid"},
                    provenance=vol.provenance,
                ),
                f"integer phase labels ({arr.dtype.name})",
            )

    if threshold is None or thr_mode == "otsu":
        seg, thr_val = oi.binarize_otsu(
            arr,
            pore_value=0,
            solid_value=1,
            dark_is_pore=dark_is_pore,
        )
        precision = f"{arr.dtype.name} -> Otsu threshold ({thr_val:.4g})"
    else:
        thr_val = float(threshold)
        if dark_is_pore:
            seg = np.where(arr <= thr_val, 0, 1).astype(np.int32)
        else:
            seg = np.where(arr > thr_val, 0, 1).astype(np.int32)
        precision = f"{arr.dtype.name} -> manual threshold ({thr_val:.4g})"

    return (
        Volume(
            np.ascontiguousarray(seg, dtype=np.int32),
            vol.axes,
            space=vol.space,
            centering=vol.centering,
            label_names={0: "pore", 1: "solid"},
            provenance={**vol.provenance, "segmentation": precision},
        ),
        precision,
    )


def load_or_generate_microstructure(
    spec: MicrostructureSpec,
) -> tuple[Volume, DataOrigin, str, tuple[int, int, int]]:
    """Build or load a calibrated (or explicitly uncalibrated) `basecoat.Volume` from `spec`.

    Returns `(phase_volume, data_origin, precision_tag, original_shape_zyx)`.
    """
    kind = spec.source_kind

    if kind == "open_cube":
        arr = np.full(spec.shape, int(0), dtype=np.int32)
        vol = Volume.from_array(
            arr,
            voxel_size_um=spec.voxel_size_um,
            label_names={0: "pore"},
            provenance={"generator": "open_cube", "seed": spec.seed, "data_origin": "synthetic"},
        )
        return vol, "synthetic", "int32 analytical uniform open domain", arr.shape

    if kind == "carbon_felt":
        strain = (
            spec.compression_strain
            if spec.compression_strain >= 0.0
            else strain_from_clamping_kpa(spec.clamping_kpa)
        )
        arr = generate_carbon_felt(
            spec.shape,
            base_porosity=max(spec.porosity, 0.78),
            compression_strain=strain,
            fiber_radius_vox=spec.fiber_radius_vox,
            in_plane_bias=max(0.08, float(spec.anisotropy_zyx[0]) * 0.45),
            coating_fraction=spec.coating_fraction,
            seed=spec.seed,
        )
        labels = {0: "pore", 1: "carbon_fiber"}
        if spec.coating_fraction > 0.0:
            labels[2] = "active_coating"
        vol = Volume.from_array(
            arr,
            voxel_size_um=spec.voxel_size_um,
            label_names=labels,
            provenance={
                "generator": "carbon_felt",
                "seed": spec.seed,
                "compression_strain": strain,
                "clamping_kpa": spec.clamping_kpa,
                "data_origin": "synthetic",
            },
        )
        return vol, "synthetic", "int32 periodic elastica 3D fibrous mat", arr.shape

    if kind == "gaussian_blobs":
        arr = oi.synthetic.gaussian_blobs(
            shape=spec.shape,
            porosity=spec.porosity,
            blobiness=spec.blobiness,
            anisotropy=spec.anisotropy_zyx,
            pore_value=0,
            solid_value=1,
            seed=spec.seed,
        )
        vol = Volume.from_array(
            np.ascontiguousarray(arr, dtype=np.int32),
            voxel_size_um=spec.voxel_size_um,
            label_names={0: "pore", 1: "solid"},
            provenance={"generator": "openimpala.synthetic.gaussian_blobs", "seed": spec.seed},
        )
        return vol, "synthetic", "int32 synthetic Gaussian random field", arr.shape

    if kind == "overlapping_spheres":
        arr = oi.synthetic.overlapping_spheres(
            shape=spec.shape,
            porosity=spec.porosity,
            radius=spec.sphere_radius_vox,
            pore_value=0,
            solid_value=1,
            seed=spec.seed,
        )
        vol = Volume.from_array(
            np.ascontiguousarray(arr, dtype=np.int32),
            voxel_size_um=spec.voxel_size_um,
            label_names={0: "pore", 1: "solid_particles"},
            provenance={"generator": "openimpala.synthetic.overlapping_spheres", "seed": spec.seed},
        )
        return vol, "synthetic", "int32 synthetic Boolean sphere pack", arr.shape

    if kind == "multiphase_electrode":
        strain = spec.calender_strain if spec.calender_strain > 0.0 else max(0.0, float(spec.compression_strain))
        if spec.uncalendered_porosity is not None:
            arr = generate_calendered_cathode(
                shape=spec.shape,
                uncalendered_porosity=spec.uncalendered_porosity,
                binder_fraction=float(spec.binder_fraction),
                median_radius_vox=max(2.6, float(spec.sphere_radius_vox)),
                calender_strain=strain,
                seed=spec.seed,
            )
        else:
            pore_f = max(0.12, min(0.80, float(spec.porosity)))
            rem = 1.0 - pore_f
            binder_share = min(float(spec.binder_fraction), rem * 0.42)
            arr = generate_calendered_cathode(
                shape=spec.shape,
                porosity=pore_f,
                binder_fraction=binder_share,
                median_radius_vox=max(2.6, float(spec.sphere_radius_vox)),
                calender_strain=strain,
                seed=spec.seed,
            )
        vol = Volume.from_array(
            np.ascontiguousarray(arr, dtype=np.int32),
            voxel_size_um=spec.voxel_size_um,
            label_names={0: "pore_electrolyte", 1: "active_material", 2: "carbon_binder_domain"},
            provenance={
                "generator": "generate_calendered_cathode",
                "seed": spec.seed,
                "calender_strain": strain,
                "data_origin": "synthetic",
            },
        )
        return vol, "synthetic", "int32 periodic DEM Laguerre 3-phase cathode", arr.shape

    if kind == "flake_graphite_anode":
        strain = spec.calender_strain if spec.calender_strain > 0.0 else max(0.0, float(spec.compression_strain))
        aspect = spec.particle_aspect_ratio if spec.particle_aspect_ratio > 1.05 else 2.8
        arr = generate_flake_graphite_anode(
            shape=spec.shape,
            porosity=None if spec.uncalendered_porosity is not None else spec.porosity,
            uncalendered_porosity=spec.uncalendered_porosity if spec.uncalendered_porosity is not None else 0.50,
            binder_fraction=float(spec.binder_fraction),
            median_radius_vox=max(2.6, float(spec.sphere_radius_vox)),
            calender_strain=strain,
            aspect_ratio=aspect,
            seed=spec.seed,
        )
        vol = Volume.from_array(
            np.ascontiguousarray(arr, dtype=np.int32),
            voxel_size_um=spec.voxel_size_um,
            label_names={0: "pore_electrolyte", 1: "graphite_active", 2: "carbon_binder_domain"},
            provenance={
                "generator": "generate_flake_graphite_anode",
                "seed": spec.seed,
                "calender_strain": strain,
                "particle_aspect_ratio": aspect,
                "data_origin": "synthetic",
            },
        )
        return vol, "synthetic", "int32 periodic DEM oblate-platelet 3-phase graphite anode", arr.shape

    if kind == "benchmark_dataset":
        ds_name = spec.dataset_name or "two_phase_cubic"
        raw_arr = oi.datasets.fetch_example(ds_name)
        orig_shape = tuple(int(s) for s in raw_arr.shape)
        # Note: openimpala.datasets uses phase 1 = pore, phase 0 = solid; remap to Hub convention 0=pore, 1=solid
        remapped = np.where(raw_arr == 1, 0, 1).astype(np.int32)
        if spec.roi_zyx is not None:
            (z0, z1), (y0, y1), (x0, x1) = spec.roi_zyx
            remapped = remapped[z0:z1, y0:y1, x0:x1]
        vol = Volume.from_array(
            np.ascontiguousarray(remapped, dtype=np.int32),
            voxel_size_um=spec.voxel_size_um,
            label_names={0: "pore", 1: "solid"},
            provenance={
                "dataset": f"openimpala.datasets.{ds_name}",
                "remapped_conducting_phase": "1->0",
            },
        )
        return vol, "benchmark_xct", f"int32 benchmark ({ds_name})", orig_shape

    if kind == "porousdiff_gallery":
        entries = list_porousdiff_gallery()
        if entries:
            target_kpa = float(spec.clamping_kpa)
            chosen = min(
                entries,
                key=lambda e: abs(float(e.get("clamping_kpa", 150.0)) - target_kpa),
            )
            base_kpa = float(chosen.get("clamping_kpa", 150.0))
            p = Path(str(chosen["resolved_path"]))
            prov_meta = chosen.get("porousdiff_provenance") or _read_zattrs_provenance(p) or {
                "data_origin": "porousdiff",
                "is_generated": True,
                "not_measured_xct": True,
                "provenance_status": "drop_in_store",
            }
            vol_out, orig_out, prec_out, shp_out = _load_path_microstructure(
                p,
                spec=spec,
                origin="porousdiff",
                default_precision=f"Generated (PorousDiff 3D DDPM — not measured XCT, {base_kpa:.0f} kPa)",
            )
            if spec.roi_zyx is None and any(
                cur > tgt for cur, tgt in zip(vol_out.shape, spec.shape)
            ):
                sz = min(vol_out.shape[0], spec.shape[0])
                sy = min(vol_out.shape[1], spec.shape[1])
                sx = min(vol_out.shape[2], spec.shape[2])
                arr_full = np.asarray(vol_out.data)
                bulk_eps = float(np.mean(arr_full == 0))
                cz0 = max(0, (vol_out.shape[0] - sz) // 2)
                best_yx = (max(0, (vol_out.shape[1] - sy) // 2), max(0, (vol_out.shape[2] - sx) // 2))
                best_err = 1e9
                for y_cand in range(0, max(1, vol_out.shape[1] - sy + 1), 8):
                    for x_cand in range(0, max(1, vol_out.shape[2] - sx + 1), 8):
                        sub_eps = float(np.mean(arr_full[cz0 : cz0 + sz, y_cand : y_cand + sy, x_cand : x_cand + sx] == 0))
                        err = abs(sub_eps - bulk_eps)
                        if err < best_err:
                            best_err = err
                            best_yx = (y_cand, x_cand)
                cy0, cx0 = best_yx
                vol_out = vol_out[cz0 : cz0 + sz, cy0 : cy0 + sy, cx0 : cx0 + sx]
            # Never apply kinematic_compress_volume to gallery stores; propagate certified provenance verbatim.
            vol_out = Volume(
                np.ascontiguousarray(vol_out.data, dtype=np.int32),
                vol_out.axes,
                space=vol_out.space,
                centering=vol_out.centering,
                label_names=vol_out.label_names,
                provenance={**(vol_out.provenance or {}), "porousdiff_provenance": prov_meta},
            )
            return vol_out, orig_out, prec_out, shp_out

        # No .ome.zarr gallery staged yet: run stress-conditioned CPU surrogate with honest synthetic provenance
        strain = (
            spec.compression_strain
            if spec.compression_strain >= 0.0
            else strain_from_clamping_kpa(spec.clamping_kpa)
        )
        arr = generate_carbon_felt(
            spec.shape,
            base_porosity=max(spec.porosity, 0.76),
            compression_strain=strain,
            fiber_radius_vox=spec.fiber_radius_vox,
            in_plane_bias=max(0.06, float(spec.anisotropy_zyx[0]) * 0.40),
            coating_fraction=spec.coating_fraction,
            seed=spec.seed + 101,
        )
        labels = {0: "pore", 1: "carbon_fiber"}
        if spec.coating_fraction > 0.0:
            labels[2] = "active_coating"
        vol = Volume.from_array(
            arr,
            voxel_size_um=spec.voxel_size_um,
            label_names=labels,
            provenance={
                "generator": "porousdiff_cpu_surrogate",
                "seed": spec.seed,
                "compression_strain": strain,
                "clamping_kpa": spec.clamping_kpa,
                "data_origin": "synthetic",
                "is_generated": True,
                "not_measured_xct": True,
            },
        )
        return (
            vol,
            "synthetic",
            "PorousDiff stress-conditioned CPU surrogate (stage .ome.zarr via scripts/stage_porousdiff_gallery.py)",
            arr.shape,
        )

    if kind == "user_upload":
        if not spec.upload_path:
            raise ValueError("`upload_path` is required when `source_kind='user_upload'`.")
        return _load_path_microstructure(
            Path(spec.upload_path),
            spec=spec,
            origin="user_upload",
            default_precision="user uploaded volume",
        )

    raise ValueError(f"Unsupported source_kind={kind!r}.")


def _load_path_microstructure(
    path: Path,
    *,
    spec: MicrostructureSpec,
    origin: DataOrigin,
    default_precision: str,
) -> tuple[Volume, DataOrigin, str, tuple[int, int, int]]:
    """Read a volume or bounded ROI out-of-core via `basecoat` without full-RAM spikes."""
    name_low = path.name.lower()
    is_zarr = path.is_dir() and (
        name_low.endswith((".zarr", ".ome.zarr"))
        or (path / ".zgroup").exists()
        or (path / ".zarray").exists()
    )

    if is_zarr:
        loaded = read_ome_zarr(path, level=0, as_set=True)
        if isinstance(loaded, VolumeSet) and loaded.labels:
            lbl_key = "phase" if "phase" in loaded.labels else sorted(loaded.labels.keys())[0]
            base_vol = loaded.labels[lbl_key]
            precision = f"{default_precision} [labels/{lbl_key}]"
        else:
            img_vol = loaded.image if isinstance(loaded, VolumeSet) else loaded
            base_vol, seg_desc = _binarize_uploaded_volume(
                img_vol, threshold=spec.threshold, dark_is_pore=spec.dark_is_pore
            )
            precision = f"{default_precision} ({seg_desc})"
        orig_shape = tuple(int(s) for s in base_vol.shape)
        if spec.roi_zyx is not None:
            (z0, z1), (y0, y1), (x0, x1) = spec.roi_zyx
            base_vol = base_vol[z0:z1, y0:y1, x0:x1]
        if (spec.override_calibrated_spacing or not base_vol.is_calibrated) and (
            spec.voxel_size_um is not None
        ):
            base_vol = base_vol.with_voxel_size_um(spec.voxel_size_um)
        return base_vol, origin, precision, orig_shape

    init_vox_um = spec.voxel_size_um if spec.override_calibrated_spacing else None
    with open_volume(path, voxel_size_um=init_vox_um) as lv:
        orig_shape = tuple(int(s) for s in lv.shape)
        if spec.roi_zyx is not None:
            (z0, z1), (y0, y1), (x0, x1) = spec.roi_zyx
            region = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
            raw_vol = lv.read_region(region)
        else:
            # Protect RAM on multi-GB uploads by reading up to 256^3 centre slab if uncapped
            max_preload = 256
            if any(s > max_preload for s in orig_shape):
                slices = tuple(
                    slice((s - max_preload) // 2, (s - max_preload) // 2 + max_preload)
                    if s > max_preload
                    else slice(0, s)
                    for s in orig_shape
                )
                raw_vol = lv.read_region(slices)
            else:
                raw_vol = lv.to_volume(max_bytes=512 * 1024**2)

    seg_vol, seg_desc = _binarize_uploaded_volume(
        raw_vol, threshold=spec.threshold, dark_is_pore=spec.dark_is_pore
    )
    if (spec.override_calibrated_spacing or not seg_vol.is_calibrated) and (
        spec.voxel_size_um is not None
    ):
        seg_vol = seg_vol.with_voxel_size_um(spec.voxel_size_um)
    return seg_vol, origin, f"{default_precision} ({seg_desc})", orig_shape
