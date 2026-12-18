"""Predict from a clinical CSV, optionally combining MRI and clinical probabilities."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .bundle import Ensemble, choose_device
from .clinical import table, design, clinical_probability, load_clinical, fuse
from .features import read_features


def predict(bundle, path, with_mri=False, device="auto", batch_size=16):
    records = table(path)
    x = design(records.values())
    states, head = load_clinical(bundle, with_mri)
    clinical = np.mean([clinical_probability(x, state) for state in states], axis=0)
    results = {"case_id": list(records), "clinical_probability": clinical,
               "clinical_prediction": (clinical >= head["clinical_threshold"]).astype(int)}
    if with_mri:
        ensemble = Ensemble(bundle, choose_device(device))
        paths = [row.get("feature_path", "").strip() for row in records.values()]
        if any(not p for p in paths):
            raise ValueError("Fusion requires feature_path in each clinical row")
        files = [(path.parent / p).resolve(strict=True) for p in paths]
        if len(set(files)) != len(files):
            raise ValueError("Each patient must have a distinct MRI feature file")
        mri, decisions = ensemble.predict([read_features(p) for p in files], batch_size)
        combined = fuse(mri, clinical, head)
        results.update(mri_probability=mri, mri_prediction=decisions,
                       fusion_probability=combined,
                       fusion_prediction=(combined >= head["threshold"]).astype(int))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--clinical", type=Path, required=True)
    parser.add_argument("--with-mri", action="store_true", help="Read MRI features from feature_path")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = predict(args.bundle, args.clinical, args.with_mri, args.device, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(result.keys())
        writer.writerows(zip(*result.values()))
    print(f"Wrote {len(result['case_id'])} predictions to {args.output}")


if __name__ == "__main__":
    main()
