"""Save, verify and run complete five-model inference bundles."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .features import FEATURE_DIM, Standardizer, batch_features
from .model import MARS_STAGES, SEQUENCES, build_model

MODEL_TYPE = "static_change_identity_pool"


def write_json(path: Path, values) -> None:
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fold_artifacts(fold: int) -> dict[str, str]:
    return {
        "weights": f"fold_{fold}/model.safetensors",
        "standardizer": f"fold_{fold}/standardizer.json",
    }


def make_config(threshold: float, *, split_seed: int, train_seed: int) -> dict:
    return {
        "format_version": 1,
        "model_type": MODEL_TYPE,
        "feature_dim": FEATURE_DIM,
        "mars_stages": MARS_STAGES,
        "sequences": SEQUENCES,
        "threshold": float(threshold),
        "split_seed": split_seed,
        "train_seed": train_seed,
        "folds": [fold_artifacts(fold) for fold in range(5)],
    }


def save_weights(path: Path, model: torch.nn.Module) -> None:
    save_file({key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}, str(path))


def load_weights(path: Path, model: torch.nn.Module) -> None:
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"CUDA was requested but is unavailable: {device}")
    return device


def _bundle_file(root: Path, value: str) -> Path:
    candidate = Path(value)
    resolved = (root / candidate).resolve(strict=True)
    if candidate.is_absolute() or not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"Bundle artifact must be contained within {root}")
    return resolved


class Ensemble:
    def __init__(self, root: Path, device: torch.device):
        self.root = root.resolve(strict=True)
        self.device = device
        self.config = json.loads((self.root / "config.json").read_text(encoding="utf-8"))
        expected = make_config(0.5, split_seed=0, train_seed=0)
        for key in ("format_version", "model_type", "feature_dim", "mars_stages", "sequences"):
            if self.config.get(key) != expected[key]:
                raise ValueError(f"Incompatible inference bundle field: {key}")
        self.threshold = float(self.config["threshold"])
        folds = self.config["folds"]
        if not math.isfinite(self.threshold) or not 0.0 <= self.threshold <= 1.0 or len(folds) != 5:
            raise ValueError("Expected a finite threshold and five folds")
        self.folds = [
            (_bundle_file(self.root, fold["weights"]), _bundle_file(self.root, fold["standardizer"]))
            for fold in folds
        ]
        if len({weights for weights, _ in self.folds}) != 5 or len({std for _, std in self.folds}) != 5:
            raise ValueError("Each fold must have a distinct checkpoint and standardizer")

    @torch.inference_mode()
    def predict(self, cases: list[dict[str, torch.Tensor]], batch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
        if not cases or batch_size < 1:
            raise ValueError("Prediction requires at least one feature file and a positive batch size")
        model = build_model(FEATURE_DIM).to(self.device).eval()
        probabilities = []
        for weights, stats in self.folds:
            load_weights(weights, model)
            standardize = Standardizer(json.loads(stats.read_text(encoding="utf-8")))
            fold_probs = []
            for begin in range(0, len(cases), batch_size):
                features = batch_features([standardize(row) for row in cases[begin:begin + batch_size]])
                tensors = {key: value.to(self.device) for key, value in features.items()}
                fold_probs.append(model(tensors)["prob"].cpu().numpy().reshape(-1))
            probabilities.append(np.concatenate(fold_probs).astype(np.float64))
        averaged = np.mean(np.stack(probabilities), axis=0)
        if not np.isfinite(averaged).all():
            raise ValueError("The ensemble returned non-finite probabilities")
        return averaged, (averaged >= self.threshold).astype(int)
