# Offline-Sampled `PorousDiff` Microstructure Gallery (`data/porousdiff/`)

Stage **offline-sampled `PorousDiff` 3D DDPM** OME-Zarr v0.4 stores here using
`scripts/stage_porousdiff_gallery.py` (inference-only on CPU or single GPU).

- **Generated-only provenance:** Never place measured synchrotron/lab XCT tomograms in
  `data/porousdiff/` (measured datasets belong in `docs_site/data/` under `Real XCT`).
- Every store in `data/porousdiff/` must carry `.zattrs["porousdiff_provenance"]` with
  `is_generated: true`, `not_measured_xct: true`, `model_name`, `model_version`,
  `checkpoint_name`, `checkpoint_sha256`, `sampling_parameters`, and `seed`.
- Virtual affine/level-set compression (`kinematic_compress_volume`) is never applied to
  gallery stores.
