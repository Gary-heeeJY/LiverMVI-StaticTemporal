"""Create five stratified folds from a CSV of development cases.

The input order is preserved before seeded shuffling. Each development case
appears in the validation set once. Provide only development cases in the CSV.
"""

import argparse
import csv
from itertools import zip_longest
from pathlib import Path

from sklearn.model_selection import StratifiedKFold


FOLD_COUNT = 5


def read_development_manifest(path):
    case_ids = []
    labels = []
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        if not rows.fieldnames or not {"case_id", "label"}.issubset(rows.fieldnames):
            raise ValueError("The manifest must have case_id and label columns.")
        for row in rows:
            case_id = (row["case_id"] or "").strip()
            label = (row["label"] or "").strip()
            if not case_id or case_id in seen:
                raise ValueError(f"Blank or repeated case_id on manifest line {rows.line_num}.")
            if label not in {"0", "1"}:
                raise ValueError(f"Expected a binary label (0 or 1) on manifest line {rows.line_num}.")
            seen.add(case_id)
            case_ids.append(case_id)
            labels.append(int(label))
    if any(labels.count(label) < FOLD_COUNT for label in (0, 1)):
        raise ValueError(f"At least {FOLD_COUNT} cases of each class are needed for stratified folds.")
    return case_ids, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Development-only CSV")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the fold CSVs")
    parser.add_argument("--split-seed", type=int, default=16384, help="Seed for membership shuffling")
    args = parser.parse_args()

    case_ids, labels = read_development_manifest(args.manifest)
    splitter = StratifiedKFold(n_splits=FOLD_COUNT, shuffle=True, random_state=args.split_seed)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for fold, (train_indices, val_indices) in enumerate(splitter.split(case_ids, labels)):
        train = (case_ids[index] for index in train_indices)
        val = (case_ids[index] for index in val_indices)
        with (args.output_dir / f"fold_{fold}.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("train", "val"))
            writer.writerows(zip_longest(train, val, fillvalue=""))

    print(f"Wrote {FOLD_COUNT} stratified folds for {len(case_ids)} development cases to {args.output_dir}")


if __name__ == "__main__":
    main()
