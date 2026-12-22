from pathlib import Path
import json

import nibabel as nib
import numpy as np
import pytest
import torch

from fmri_cnn.cli import main
from fmri_cnn.data import Record, read_manifest, stratified_split
from fmri_cnn.evaluation import classification_metrics
from fmri_cnn.gradcam import gradcam
from fmri_cnn.model import VolumeCNN
from fmri_cnn.preprocessing import VolumePreprocessor
from fmri_cnn.synthetic import generate_dataset


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    torch.set_num_threads(2)


@pytest.fixture
def phantom_data(tmp_path):
    root = tmp_path / "phantoms"
    manifest = generate_dataset(root, n_subjects=20, side=16, n_frames=8, seed=7)
    return root, manifest


def test_synthetic_is_seeded(tmp_path, phantom_data):
    root, manifest = phantom_data
    other = tmp_path / "other"
    second = generate_dataset(other, 20, 16, 8, 7)
    scan1, scan2 = read_manifest(manifest)[0], read_manifest(second)[0]
    assert scan1.label == scan2.label
    np.testing.assert_array_equal(nib.load(scan1.path).get_fdata(),
                                  nib.load(scan2.path).get_fdata())
    assert json.loads((root / "synthetic_metadata.json").read_text())["data_kind"] == "synthetic"


def test_preprocess_shape_mask_and_normalization(phantom_data):
    root, manifest = phantom_data
    processor = VolumePreprocessor(root / "reference.nii.gz", root / "mask.nii.gz")
    x = processor.transform(read_manifest(manifest)[0].path)
    assert x.shape == (1, 16, 16, 16)
    assert x.dtype == np.float32
    assert np.isfinite(x).all()
    assert np.all(x[0, ~processor.mask] == 0)
    assert abs(x[0, processor.mask].mean()) < 1e-5
    assert abs(x[0, processor.mask].std()-1) < 1e-5


def test_preprocessor_rejects_3d(phantom_data):
    root, _ = phantom_data
    processor = VolumePreprocessor(root / "reference.nii.gz", root / "mask.nii.gz")
    with pytest.raises(ValueError, match="4D"):
        processor.transform(root / "mask.nii.gz")


def test_preprocessor_resamples_to_reference(phantom_data, tmp_path):
    root, manifest = phantom_data
    reference = tmp_path / "grid.nii.gz"
    original = nib.load(root / "reference.nii.gz")
    new_affine = original.affine.copy()
    new_affine[:3, :3] *= 2
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 8), np.float32), new_affine), reference)
    processor = VolumePreprocessor(reference, root / "mask.nii.gz")
    x = processor.transform(read_manifest(manifest)[0].path)
    assert x.shape == (1, 8, 8, 8)
    assert np.isfinite(x).all()


def test_subject_disjoint_stratified_and_repeatable(phantom_data):
    _, manifest = phantom_data
    records = read_manifest(manifest)
    a = stratified_split(records, seed=3)
    b = stratified_split(records, seed=3)
    ids = []
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
        subset = [records[i] for i in a[key]]
        assert {r.label for r in subset} == {0, 1}
        ids.extend(r.subject_id for r in subset)
    assert len(ids) == len(set(ids)) == len(records)


def test_duplicate_subject_and_duplicate_scan_rejected(phantom_data, tmp_path):
    _, manifest = phantom_data
    a, b = read_manifest(manifest)[:2]
    duplicate = tmp_path / "bad.csv"
    duplicate.write_text(f"subject_id,path,label\n{a.subject_id},{a.path},0\n{a.subject_id},{b.path},1\n")
    with pytest.raises(ValueError, match="one 4D scan"):
        read_manifest(duplicate)
    duplicate.write_text(f"subject_id,path,label\n{a.subject_id},{a.path},0\n{b.subject_id},{a.path},1\n")
    with pytest.raises(ValueError, match="more than once"):
        read_manifest(duplicate)


def test_model_forward_and_gradient():
    model = VolumeCNN()
    logits = model(torch.randn(2, 1, 16, 16, 16))
    assert logits.shape == (2, 2)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
    assert model.features[0].weight.grad is not None
    assert torch.isfinite(model.features[0].weight.grad).all()


def test_gradcam_is_bounded_and_restores_mode():
    model = VolumeCNN().train()
    cam, target, probabilities = gradcam(model, torch.randn(1, 1, 16, 16, 16), target_class=1)
    assert model.training
    assert target == 1 and cam.shape == (16, 16, 16)
    assert np.isfinite(cam).all() and cam.min() >= 0 and cam.max() <= 1.00001
    assert np.isclose(probabilities.sum(), 1.0)
    assert all(p.grad is None for p in model.parameters())


def test_gradcam_zero_map_safe():
    model = VolumeCNN()
    for p in model.parameters():
        p.data.zero_()
    cam, _, _ = gradcam(model, torch.zeros(1, 1, 16, 16, 16))
    assert np.all(cam == 0)


def test_known_metrics():
    m = classification_metrics([0, 0, 1, 1], [0.1, 0.9, 0.2, 0.8])
    assert m["confusion_matrix"] == [[1, 1], [1, 1]]
    assert m["accuracy"] == m["sensitivity_class_1"] == m["specificity_class_0"] == 0.5
    assert m["roc_auc"] == 0.5


def test_demo_end_to_end(tmp_path):
    out = tmp_path / "smoke"
    main(["demo", "--work-dir", str(out), "--subjects", "20", "--side", "16",
          "--frames", "8", "--epochs", "1"])
    results = out / "results"
    for name in ["metrics.json", "history.json", "predictions.csv", "splits.csv",
                 "model.pt", "evaluation.png", "gradcam.png", "gradcam.nii.gz"]:
        assert (results / name).stat().st_size > 0
    metrics = json.loads((results / "metrics.json").read_text())
    assert metrics["data_kind"] == "synthetic"
    assert metrics["clinical_validation"] is False
    assert metrics["test_cnn"]["n"] == 4
    assert metrics["test_logistic_baseline"]["n"] == 4
    assert nib.load(results / "gradcam.nii.gz").shape == (16, 16, 16)
    ckpt = torch.load(results / "model.pt", map_location="cpu", weights_only=True)
    VolumeCNN().load_state_dict(ckpt["model_state"])
