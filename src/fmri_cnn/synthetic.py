"""Generate artificial NIfTI time series; no human data or anatomical atlas."""
from pathlib import Path
import csv
import json

import nibabel as nib
import numpy as np


def generate_dataset(out: Path, n_subjects: int = 48, side: int = 24,
                     n_frames: int = 16, seed: int = 42) -> Path:
    """Two balanced phantom classes differ in location of a temporal signal.

    The sphere and blobs are geometric, not models of disease or human anatomy.
    Each subject is generated independently, with randomized noise and amplitude.
    """
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty directory: {out}")
    if n_subjects < 20 or n_subjects % 2:
        raise ValueError("Use an even number of subjects, at least 20.")
    if side < 16 or n_frames < 8:
        raise ValueError("Use side >= 16 and n_frames >= 8.")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    coords = np.linspace(-1, 1, side, dtype=np.float32)
    x, y, z = np.meshgrid(coords, coords, coords, indexing="ij")
    mask = x*x + y*y + z*z <= 0.9**2
    affine = np.diag([2., 2., 2., 1.])
    affine[:3, 3] = -(side - 1)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), out / "mask.nii.gz")
    nib.save(nib.Nifti1Image(np.zeros(mask.shape, dtype=np.float32), affine),
             out / "reference.nii.gz")
    labels = np.repeat([0, 1], n_subjects // 2)
    rng.shuffle(labels)
    t = np.arange(n_frames, dtype=np.float32)
    rows = []
    for i, label in enumerate(labels):
        center = np.array([-0.40 if label == 0 else 0.40, 0.12, -0.08])
        center += rng.normal(0, 0.065, size=3)
        blob = np.exp(-((x-center[0])**2 + (y-center[1])**2 +
                        (z-center[2])**2) / (2 * 0.17**2)).astype(np.float32)
        oscillation = np.sin(2*np.pi*t/8 + rng.uniform(0, 2*np.pi))
        background = 100 + 1.5*rng.normal(size=mask.shape + (n_frames,))
        volume = (background + rng.uniform(5, 9)*blob[..., None]*oscillation)
        volume = (volume * mask[..., None]).astype(np.float32)
        subject = f"phantom-{i:03d}"
        filename = f"{subject}.nii.gz"
        nib.save(nib.Nifti1Image(volume, affine), out / filename)
        rows.append({"subject_id": subject, "path": filename, "label": int(label)})
    with (out / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["subject_id", "path", "label"])
        writer.writeheader()
        writer.writerows(rows)
    (out / "synthetic_metadata.json").write_text(json.dumps({
        "data_kind": "synthetic", "n_subjects": n_subjects, "side": side,
        "n_frames": n_frames, "seed": seed,
        "class_0": "negative first-axis signal", "class_1": "positive first-axis signal",
        "disclaimer": "Artificial geometric phantoms, not patient scans."
    }, indent=2) + "\n")
    return out / "manifest.csv"
