"""Run a reproducible train/validation/test experiment with a simple baseline."""
from dataclasses import asdict, dataclass
from pathlib import Path
import copy
import csv
import json
import platform
import random

import nibabel as nib
import nilearn
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import FMRIDataset, read_manifest, stratified_split
from .evaluation import classification_metrics, plot_evaluation, plot_gradcam
from .gradcam import gradcam
from .model import VolumeCNN
from .preprocessing import VolumePreprocessor


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    epochs: int = 10
    batch_size: int = 6
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    threads: int = 2
    device: str = "cpu"


def _loader(volumes, labels, idx, config, shuffle=False):
    return DataLoader(FMRIDataset(volumes[idx], labels[idx]),
                      batch_size=config.batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(config.seed))


def _epoch(model, loader, loss_fn, device, optimizer=None):
    model.train(optimizer is not None)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            if optimizer:
                loss.backward()
                optimizer.step()
            n += len(y)
            total_loss += loss.item()*len(y)
            correct += int((logits.argmax(1) == y).sum().item())
    return total_loss / n, correct / n


def run_experiment(manifest: Path, reference: Path, mask: Path, out: Path,
                   config: TrainConfig, data_kind: str) -> dict:
    if data_kind not in {"synthetic", "authorized-local"}:
        raise ValueError("Explicitly declare synthetic or authorized-local data.")
    if config.epochs < 1 or config.batch_size < 1 or config.threads < 1:
        raise ValueError("Epochs, batch size and thread count must be positive.")
    if config.learning_rate <= 0 or config.weight_decay < 0:
        raise ValueError("Invalid optimizer settings.")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty directory: {out}")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.threads)
    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    device = torch.device(config.device)
    torch.use_deterministic_algorithms(True, warn_only=True)

    records = read_manifest(manifest)
    splits = stratified_split(records, config.seed)
    preprocessor = VolumePreprocessor(reference, mask)
    # Per-scan operations use only that scan and a fixed, supplied reference.
    # There is no dataset-level preprocessing fit before splitting.
    volumes = np.stack([preprocessor.transform(r.path) for r in records])
    labels = np.asarray([r.label for r in records], dtype=np.int64)
    train_idx, val_idx, test_idx = (splits[k] for k in ("train", "validation", "test"))
    train_loader = _loader(volumes, labels, train_idx, config, shuffle=True)
    val_loader = _loader(volumes, labels, val_idx, config)
    model = VolumeCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    best_loss, best_state, best_epoch = float("inf"), None, 0
    history = []
    for epoch in range(1, config.epochs+1):
        train_loss, train_acc = _epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_acc = _epoch(model, val_loader, loss_fn, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                        "validation_loss": val_loss, "validation_accuracy": val_acc})
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        print(f"Epoch {epoch:02d} | train loss {train_loss:.4f} | validation loss {val_loss:.4f}", flush=True)
    if best_state is None:
        raise RuntimeError("Training failed to produce a finite validation loss.")
    model.load_state_dict(best_state)
    model.eval()
    test_loader = _loader(volumes, labels, test_idx, config)
    with torch.no_grad():
        cnn_probs = np.concatenate([model(x.to(device)).softmax(1)[:, 1].cpu().numpy()
                                    for x, _ in test_loader])

    # A deliberately transparent spatial baseline: 8 octant-average features.
    # StandardScaler and logistic weights are fit exclusively on training data.
    with torch.no_grad():
        octants = F.adaptive_avg_pool3d(torch.from_numpy(volumes), (2, 2, 2))
        features = octants.flatten(1).numpy()
    baseline = make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=1000, random_state=config.seed))
    baseline.fit(features[train_idx], labels[train_idx])
    baseline_probs = baseline.predict_proba(features[test_idx])[:, 1]

    out.mkdir(parents=True, exist_ok=True)
    result = {
        "data_kind": data_kind, "clinical_validation": False,
        "config": asdict(config),
        "input_shape": list(volumes.shape[1:]),
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "split_counts": {key: {"subjects": len(idx), "class_0": int((labels[idx]==0).sum()),
                               "class_1": int((labels[idx]==1).sum())}
                         for key, idx in splits.items()},
        "best_epoch_by_validation_loss": best_epoch,
        "test_cnn": classification_metrics(labels[test_idx], cnn_probs),
        "test_logistic_baseline": classification_metrics(labels[test_idx], baseline_probs),
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "numpy": np.__version__, "nilearn": nilearn.__version__,
                        "nibabel": nib.__version__, "scikit_learn": sklearn.__version__},
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    with (out / "splits.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject_id", "split"])
        for split_name, idx in splits.items():
            writer.writerows((records[i].subject_id, split_name) for i in idx)
    with (out / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject_id", "label", "cnn_probability_class_1",
                         "baseline_probability_class_1"])
        for i, c, b in zip(test_idx, cnn_probs, baseline_probs):
            writer.writerow([records[i].subject_id, labels[i], float(c), float(b)])
    torch.save({"model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "input_shape": list(volumes.shape[1:]), "best_epoch": best_epoch,
                "data_kind": data_kind}, out / "model.pt")
    plot_evaluation(history, labels[test_idx], cnn_probs, baseline_probs,
                    out / "evaluation.png", data_kind)
    # Select the first test subject before looking at correctness or saliency.
    example_idx = int(test_idx[0])
    volume = torch.from_numpy(volumes[example_idx:example_idx+1]).to(device)
    cam, target, probs = gradcam(model, volume)
    nib.save(nib.Nifti1Image(cam.astype(np.float32), preprocessor.reference.affine),
             out / "gradcam.nii.gz")
    plot_gradcam(volumes[example_idx, 0], cam, out / "gradcam.png",
                 int(labels[example_idx]), target, float(probs[target]), data_kind)
    print(json.dumps(result, indent=2))
    return result
