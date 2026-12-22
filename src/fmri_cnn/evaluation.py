"""Binary classifier metrics and figures (no clinical interpretation)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, roc_auc_score, roc_curve)


def classification_metrics(labels, probabilities) -> dict:
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    pred = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "f1_class_1": float(f1_score(labels, pred, zero_division=0)),
        "sensitivity_class_1": float(tp / (tp + fn)) if tp + fn else None,
        "specificity_class_0": float(tn / (tn + fp)) if tn + fp else None,
        "roc_auc": float(roc_auc_score(labels, probabilities)) if len(set(labels)) == 2 else None,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def plot_evaluation(history, labels, cnn_probs, baseline_probs, out: Path, kind: str):
    label = "ARTIFICIAL PHANTOMS — NOT CLINICAL RESULTS" if kind == "synthetic" else "LOCAL RESEARCH ONLY — DO NOT PUBLISH"
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7), layout="constrained")
    fig.suptitle(label, fontsize=11, fontweight="bold")
    ax = axes[0]
    epochs = range(1, len(history)+1)
    ax.plot(epochs, [h["train_loss"] for h in history], label="Train", color="#2670ad")
    ax.plot(epochs, [h["validation_loss"] for h in history], label="Validation", color="#d17b32")
    ax.set(title="Cross-entropy", xlabel="Epoch", ylabel="Loss")
    ax.legend(frameon=False)
    ax = axes[1]
    cm = np.array(classification_metrics(labels, cnn_probs)["confusion_matrix"])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
    for (i, j), count in np.ndenumerate(cm):
        ax.text(j, i, str(count), ha="center", va="center",
                color="white" if count > cm.max()/2 else "#172d44", fontweight="bold")
    ax.set(title="CNN held-out test", xlabel="Predicted class", ylabel="True class",
           xticks=[0, 1], yticks=[0, 1])
    ax = axes[2]
    for probs, name, color in [(cnn_probs, "3D CNN", "#2670ad"),
                               (baseline_probs, "Logistic baseline", "#d17b32")]:
        fpr, tpr, _ = roc_curve(labels, probs)
        ax.plot(fpr, tpr, color=color, label=f"{name}: {roc_auc_score(labels, probs):.2f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.set(title="Held-out ROC", xlabel="False positive rate", ylabel="True positive rate",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_gradcam(volume: np.ndarray, heatmap: np.ndarray, out: Path,
                 true_class: int, target_class: int, probability: float, kind: str):
    """Orthogonal reference-grid slices through CAM peak; no anatomical labels."""
    peak = np.unravel_index(heatmap.argmax(), heatmap.shape)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), layout="constrained")
    fig.suptitle(("SYNTHETIC PHANTOM" if kind == "synthetic" else "LOCAL RESEARCH ONLY") +
                 f" | True class {true_class} | CAM target {target_class} (p={probability:.2f})",
                 fontweight="bold", fontsize=11)
    for axis, ax in enumerate(axes):
        index = peak[axis] if heatmap.max() > 0 else volume.shape[axis]//2
        sl = np.take(volume, index, axis=axis).T
        cam_sl = np.take(heatmap, index, axis=axis).T
        ax.imshow(sl, cmap="gray", origin="lower", vmin=-2, vmax=4)
        overlay = ax.imshow(cam_sl, cmap="magma", origin="lower", vmin=0, vmax=1,
                            alpha=np.where(cam_sl > 0.05, cam_sl*0.75, 0))
        ax.set(title=f"Axis {axis+1} · slice {index}")
        ax.axis("off")
    fig.colorbar(overlay, ax=axes, shrink=0.7, label="Relative Grad-CAM intensity")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
