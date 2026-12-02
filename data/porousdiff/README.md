# Curated & Learned Microstructure Store (`data/porousdiff/`)

Contains ring-audited calibrated OME-Zarr v0.4 volumes for `porousdiff_gallery`:
- `dls_i12_felt_451kpa.ome.zarr`: Off-axis Diamond Light Source I12 virgin PAN carbon felt
  at `451 kPa` (`64 x 96 x 96` at `3.2 um/px`, polar de-ringed via `basecoat`, `ring_r2 = 0.037`).

Note: Upstream `0.008 mV/V` (`68 kPa`) and `0.028 mV/V` (`238 kPa`) centre extracts were
removed in `v0.5.0` after forensic audit showed `0.028 mV/V` was cropped dead on the
synchrotron rotation-axis bullseye (`ring_r2 = 0.450`). Drop off-axis `.ome.zarr` extracts
from `scripts/extract_offaxis_i12_crops.py` or trained `PorousDiff` conditional UNet
generations here to expand the gallery.
