"""Map prepared fMRI time series onto a declared 3D reference grid."""
from pathlib import Path

import nibabel as nib
from nilearn.image import resample_to_img
import numpy as np


class VolumePreprocessor:
    """Use temporal standard deviation as a simple functional summary.

    Input must already be spatially registered and nuisance-corrected when working
    with real fMRI. Resampling changes a grid, not registration. This intentionally
    discards temporal ordering and is not a clinical acquisition pipeline.
    """
    def __init__(self, reference: Path, mask: Path):
        self.reference = nib.load(str(reference))
        if len(self.reference.shape) != 3 or min(self.reference.shape) < 8:
            raise ValueError("Reference must be a 3D grid with all sides >= 8.")
        mask_img = nib.load(str(mask))
        if len(mask_img.shape) != 3:
            raise ValueError("Mask must be 3D.")
        mask_aligned = resample_to_img(mask_img, self.reference, interpolation="nearest",
                                       force_resample=True, copy_header=True)
        self.mask = mask_aligned.get_fdata() > 0
        if not self.mask.any():
            raise ValueError("The reference-space mask is empty.")

    def transform(self, path: Path) -> np.ndarray:
        scan = nib.load(str(path))
        if len(scan.shape) != 4 or scan.shape[-1] < 2:
            raise ValueError("Input must be a 4D fMRI time series (X, Y, Z, T>=2).")
        values = scan.get_fdata(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Input contains NaN or infinity; perform acquisition QC first.")
        summary = np.std(values, axis=-1, ddof=1, dtype=np.float32)
        summary_img = nib.Nifti1Image(summary, scan.affine)
        aligned = resample_to_img(summary_img, self.reference, interpolation="linear",
                                  force_resample=True, copy_header=True)
        field = aligned.get_fdata(dtype=np.float32)
        inside = field[self.mask]
        if not np.isfinite(inside).all() or inside.std() < 1e-6:
            raise ValueError("Invalid or near-constant within-mask temporal variability.")
        standardized = np.zeros(field.shape, dtype=np.float32)
        standardized[self.mask] = (inside - inside.mean()) / inside.std()
        # PyTorch: (channels, spatial axes); axes retain reference-grid order.
        return np.ascontiguousarray(standardized[None, ...])
