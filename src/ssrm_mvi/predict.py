"""Run an existing five-fold ensemble on unlabelled MARS features."""
import argparse
import csv
from pathlib import Path

from .bundle import Ensemble, choose_device
from .features import read_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Local directory containing config.json and fold files")
    parser.add_argument("--features", type=Path, nargs="+", required=True, help="Case-level .npz or .pt feature files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    ensemble = Ensemble(args.bundle, choose_device(args.device))
    probabilities, predictions = ensemble.predict([read_features(path) for path in args.features], args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["feature_file", "mvi_probability", "mvi_prediction"])
        writer.writerows((str(path), prob, pred) for path, prob, pred in zip(args.features, probabilities, predictions))
    print(f"Wrote {len(probabilities)} predictions to {args.output}")


if __name__ == "__main__":
    main()
