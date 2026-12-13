"""Train one five-fold Static + Temporal ensemble from prepared MARS features."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from .bundle import choose_device, fold_artifacts, load_weights, make_config, save_weights, write_json
from .features import FEATURE_DIM, Standardizer, data_loader, fit_standardizer, read_folds, read_manifest
from .metrics import compute_metrics_from_prob, find_best_stable_threshold, safe_auc
from .model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    total_loss = 0.0
    seen = 0
    for _, labels, features in loader:
        features = {name: feat.to(device, non_blocking=True) for name, feat in features.items()}
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(features)["logits"], labels.to(device, non_blocking=True))
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(labels)
        seen += len(labels)
    return total_loss / seen


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ids, labels, probs = [], [], []
    for keys, target, data in loader:
        batch = {name: feat.to(device, non_blocking=True) for name, feat in data.items()}
        ids.extend(keys)
        labels.extend(target.numpy().astype(int).reshape(-1))
        probs.extend(model(batch)["prob"].cpu().numpy().reshape(-1))
    scores = np.asarray(probs, dtype=np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("Model returned non-finite scores")
    return ids, np.asarray(labels, dtype=int), scores


def fit_fold(index, train_cases, val_cases, holdout, args, device):
    parts = fold_artifacts(index)
    weight_path = args.output_dir / parts["weights"]
    weight_path.parent.mkdir()
    stats = fit_standardizer(train_cases)
    write_json(args.output_dir / parts["standardizer"], stats)
    normalize = Standardizer(stats)
    train_loader = data_loader(train_cases, normalize, args.batch_size, device, train=True)
    train_eval_loader = data_loader(train_cases, normalize, args.batch_size, device)
    val_loader = data_loader(val_cases, normalize, args.batch_size, device)
    test_loader = data_loader(holdout, normalize, args.batch_size, device) if holdout else None
    model = build_model(FEATURE_DIM).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    positives = sum(case.label for case in train_cases)
    weight = torch.tensor([(len(train_cases) - positives) / positives], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
    best_auc = -1.0
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        loss = run_epoch(model, train_loader, optimizer, criterion, device)
        _, labels, probabilities = evaluate(model, val_loader, device)
        auc = safe_auc(labels, probabilities)
        history.append({"epoch": epoch, "train_loss": loss, "val_auc": auc})
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            save_weights(weight_path, model)
    if not best_epoch:
        raise RuntimeError(f"No validation checkpoint was selected for fold {index}")
    write_csv(weight_path.parent / "history.csv", history)
    load_weights(weight_path, model)
    _, y_train, p_train = evaluate(model, train_eval_loader, device)
    ids, y_val, p_val = evaluate(model, val_loader, device)
    test_result = evaluate(model, test_loader, device) if test_loader is not None else None
    print(f"Fold {index}: epoch {best_epoch}, train AUC {safe_auc(y_train, p_train):.4f}, validation AUC {best_auc:.4f}",
          flush=True)
    predictions = [{"case_id": key, "label": int(y), "probability": float(p), "fold": index}
                   for key, y, p in zip(ids, y_val, p_val)]
    return predictions, test_result


def train(args) -> None:
    device = choose_device(args.device)
    dev = read_manifest(args.manifest)
    folds = read_folds(args.splits, dev)
    held = read_manifest(args.holdout_manifest) if args.holdout_manifest else {}
    if dev.keys() & held.keys():
        raise ValueError("The development and holdout manifests contain overlapping cases")
    if held and {case.label for case in held.values()} != {0, 1}:
        raise ValueError("The optional holdout needs both classes")
    if args.batch_size < 2 or args.epochs < 1 or any(len(train) < args.batch_size for train, _ in folds):
        raise ValueError("Each training fold needs at least one full batch of size ≥ 2 and at least one epoch")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    set_seed(args.train_seed)
    oof = []
    test_results = []
    for index, (train_ids, val_ids) in enumerate(folds):
        records, test = fit_fold(index, [dev[key] for key in train_ids], [dev[key] for key in val_ids],
                                 list(held.values()), args, device)
        oof.extend(records)
        if test is not None:
            test_results.append(test)
    threshold, metrics = find_best_stable_threshold(np.asarray([row["label"] for row in oof]),
                                                   np.asarray([row["probability"] for row in oof]))
    write_csv(args.output_dir / "oof_predictions.csv", oof)
    report = {"oof_validation": metrics}
    if test_results:
        ids, labels, _ = test_results[0]
        probability = np.stack([score for _, _, score in test_results]).astype(np.float64).mean(axis=0)
        report["internal_test_ensemble"] = compute_metrics_from_prob(labels, probability, threshold)
        test_rows = [{"case_id": key, "label": int(y), "probability": float(p), "prediction": int(p >= threshold)}
                     for key, y, p in zip(ids, labels, probability)]
        write_csv(args.output_dir / "holdout_predictions.csv", test_rows)
    write_json(args.output_dir / "metrics.json", report)
    write_json(args.output_dir / "config.json", make_config(threshold, split_seed=args.split_seed, train_seed=args.train_seed))
    print(f"Saved five-fold ensemble to {args.output_dir} with OOF threshold {threshold:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-3)
    parser.add_argument("--train-seed", type=int, default=262144)
    parser.add_argument("--split-seed", type=int, default=16384, help="Record the seed used to generate the input folds")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
