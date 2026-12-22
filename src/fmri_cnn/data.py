"""Manifest validation, subject-disjoint splits and PyTorch dataset."""
from dataclasses import dataclass
from pathlib import Path
import csv

import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Record:
    subject_id: str
    path: Path
    label: int


def read_manifest(path: Path) -> list[Record]:
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not {"subject_id", "path", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("Manifest must contain subject_id, path, label.")
        records = []
        for row in reader:
            subject = row["subject_id"].strip()
            if not subject or row["label"].strip() not in {"0", "1"}:
                raise ValueError("Provide a nonempty subject ID and label 0 or 1.")
            scan = (path.parent / row["path"]).resolve()
            if not scan.is_file():
                raise FileNotFoundError(scan)
            records.append(Record(subject, scan, int(row["label"])))
    if not records:
        raise ValueError("Manifest is empty.")
    if len({r.subject_id for r in records}) != len(records):
        raise ValueError("Exactly one 4D scan per subject is required to prevent leakage.")
    if len({r.path for r in records}) != len(records):
        raise ValueError("A scan appears more than once in the manifest.")
    return records


def stratified_split(records: list[Record], seed: int = 42) -> dict[str, np.ndarray]:
    if len({r.subject_id for r in records}) != len(records):
        raise ValueError("Split requires one unique subject per record.")
    y = np.asarray([r.label for r in records])
    if len(y) < 20 or min(np.bincount(y, minlength=2)) < 5:
        raise ValueError("Need >=20 subjects and >=5 subjects in each class.")
    all_idx = np.arange(len(y))
    train, holdout = train_test_split(all_idx, test_size=0.4, stratify=y,
                                      random_state=seed)
    val, test = train_test_split(holdout, test_size=0.5, stratify=y[holdout],
                                 random_state=seed)
    splits = {"train": train, "validation": val, "test": test}
    if any(len(set(y[idx])) != 2 for idx in splits.values()):
        raise ValueError("Each split must contain both classes.")
    return splits


class FMRIDataset(Dataset):
    def __init__(self, volumes: np.ndarray, labels: np.ndarray):
        if len(volumes) != len(labels):
            raise ValueError("Features and labels must have equal lengths.")
        self.volumes = torch.from_numpy(np.ascontiguousarray(volumes, dtype=np.float32))
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.int64))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.volumes[idx], self.labels[idx]
