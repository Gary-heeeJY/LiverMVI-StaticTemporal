"""Generate a small, deterministic six-sequence feature fixture for CLI smoke tests."""

import argparse
import csv
from pathlib import Path

import numpy as np


PHASES = ("ap", "pvp", "tp", "hbp", "t1", "t2")
FEATURE_DIM = 1488
CASE_COUNT = 20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the generated fixture")
    args = parser.parse_args()

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    features = output / "features"
    features.mkdir()
    rng = np.random.default_rng(2026)

    with (output / "manifest.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case_id", "label", "feature_path"))
        for index in range(CASE_COUNT):
            case_id = f"synthetic_{index:03d}"
            label = index % 2
            arrays = {
                phase: rng.standard_normal((1, FEATURE_DIM), dtype=np.float32)
                for phase in PHASES
            }
            for phase in ("ap", "pvp", "tp", "hbp"):
                arrays[phase][:, :32] += 0.7 * (2 * label - 1)
            feature = features / f"{case_id}.npz"
            np.savez(feature, **arrays)
            writer.writerow((case_id, label, feature.relative_to(output).as_posix()))

    print(f"Wrote {CASE_COUNT} synthetic cases to {output / 'manifest.csv'}")


if __name__ == "__main__":
    main()
