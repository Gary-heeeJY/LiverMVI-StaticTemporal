"""Input schema, fold-specific standardization, and batching."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .model import SEQUENCES

FEATURE_DIM = 1488


def _find_feature(values):
    if isinstance(values, dict):
        if "local_global_feat" in values:
            return values["local_global_feat"]
        for child in values.values():
            found = _find_feature(child)
            if found is not None:
                return found
    return None


def read_features(path: Path) -> dict[str, torch.Tensor]:
    """Read per-sequence MARS stage 0–4 features as float32 matrices."""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as contents:
            values = {seq: contents[seq] for seq in SEQUENCES if seq in contents}
    elif path.suffix == ".pt":
        structure = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(structure, dict):
            raise ValueError(f"Expected a feature dictionary in {path}")
        phases = structure.get("sequences", structure)
        if not isinstance(phases, dict):
            raise ValueError(f"Expected a sequence dictionary in {path}")
        values = {seq: _find_feature(phases.get(seq)) for seq in SEQUENCES}
    else:
        raise ValueError(f"Expected a .npz or .pt feature file: {path}")
    result = {}
    for seq in SEQUENCES:
        value = values.get(seq)
        if value is None:
            raise ValueError(f"Missing {seq} feature in {path}")
        feat = torch.as_tensor(value, dtype=torch.float32)
        if feat.ndim == 1:
            feat = feat.unsqueeze(0)
        if feat.ndim != 2 or feat.shape[0] == 0 or feat.shape[1] != FEATURE_DIM:
            raise ValueError(f"{path} {seq} must have shape [N, {FEATURE_DIM}], got {tuple(feat.shape)}")
        if not torch.isfinite(feat).all():
            raise ValueError(f"{path} {seq} contains non-finite features")
        result[seq] = feat.contiguous()
    return result


@dataclass(frozen=True)
class Case:
    case_id: str
    label: int
    features: dict[str, torch.Tensor]


def read_manifest(path: Path) -> dict[str, Case]:
    """Read a CSV with case_id, label (0/1), and feature_path columns."""
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"case_id", "label", "feature_path"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Expected case_id,label,feature_path in {path}")
        for row in reader:
            case_id = row["case_id"].strip()
            label = row["label"].strip()
            feature_path = row["feature_path"].strip()
            if not case_id or case_id in result or label not in {"0", "1"} or not feature_path:
                raise ValueError(f"Invalid or duplicate case at line {reader.line_num} in {path}")
            result[case_id] = Case(case_id, int(label), read_features(path.parent / feature_path))
    if not result:
        raise ValueError(f"No cases in {path}")
    return result


def read_folds(folder: Path, cases: dict[str, Case]) -> list[tuple[list[str], list[str]]]:
    all_ids = set(cases)
    validation_ids = set()
    folds = []
    for index in range(5):
        path = folder / f"fold_{index}.csv"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"train", "val"}.issubset(reader.fieldnames or []):
                raise ValueError(f"Expected train,val columns in {path}")
            rows = list(reader)
        train, val = [[row[key].strip() for row in rows if row[key] and row[key].strip()] for key in ("train", "val")]
        t_ids, v_ids = set(train), set(val)
        if len(t_ids) != len(train) or len(v_ids) != len(val) or t_ids & v_ids or t_ids | v_ids != all_ids:
            raise ValueError(f"Train and validation must partition the development manifest in {path}")
        if v_ids & validation_ids:
            raise ValueError(f"Repeated validation cases in {path}")
        if any({cases[case_id].label for case_id in members} != {0, 1} for members in (train, val)):
            raise ValueError(f"Both training and validation must contain both classes in {path}")
        validation_ids.update(v_ids)
        folds.append((train, val))
    if validation_ids != all_ids:
        raise ValueError("The five validation folds must cover each development case once")
    return folds


def fit_standardizer(cases: list[Case]) -> dict:
    """Fit per-sequence population mean and standard deviation on training rows."""
    stats = {}
    for seq in SEQUENCES:
        total = torch.zeros(FEATURE_DIM, dtype=torch.float64)
        squares = torch.zeros_like(total)
        count = 0
        for case in cases:
            values = case.features[seq].to(torch.float64)
            total += values.sum(dim=0)
            squares += (values ** 2).sum(dim=0)
            count += len(values)
        mean = total / count
        variance = squares / count - mean ** 2
        stats[seq] = {
            "mean": mean.float().tolist(),
            "std": torch.sqrt(variance.clamp(min=1e-6)).float().tolist(),
            "count": count,
        }
    return stats


class Standardizer:
    def __init__(self, stats: dict):
        self.params = {}
        for seq in SEQUENCES:
            mean = torch.as_tensor(stats[seq]["mean"], dtype=torch.float32)
            std = torch.as_tensor(stats[seq]["std"], dtype=torch.float32)
            if mean.shape != (FEATURE_DIM,) or std.shape != (FEATURE_DIM,):
                raise ValueError(f"Invalid standardizer dimensions for {seq}")
            if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
                raise ValueError(f"Invalid standardizer values for {seq}")
            self.params[seq] = (mean, std)

    def __call__(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {seq: (features[seq] - mean) / std.clamp(min=1e-6)
                for seq, (mean, std) in self.params.items()}


def batch_features(rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {f"{seq}_local_feat": pad_sequence([row[seq] for row in rows], batch_first=True)
            for seq in SEQUENCES}


class FoldDataset(Dataset):
    def __init__(self, cases: list[Case], normalization: Standardizer):
        self.rows = [(case.case_id, case.label, normalization(case.features)) for case in cases]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def _collate_labelled(rows):
    ids, labels, feats = zip(*rows)
    return ids, torch.tensor(labels, dtype=torch.float32).view(-1, 1), batch_features(list(feats))


def data_loader(cases: list[Case], normalization: Standardizer, batch_size: int, device: torch.device, *, train=False):
    return DataLoader(FoldDataset(cases, normalization), batch_size=batch_size, shuffle=train,
                      drop_last=train, num_workers=0, pin_memory=device.type == "cuda",
                      collate_fn=_collate_labelled)
