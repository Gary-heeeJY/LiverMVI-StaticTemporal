"""Fit five clinical models and, optionally, a stack from matched MRI OOF scores."""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .bundle import write_json
from .clinical import COLUMNS, CONTINUOUS, clinical_probability, design, digest, filenames, stack_features, table
from .features import read_folds

EPS = 1e-6
CONT_IDX = [COLUMNS.index(k) for k in CONTINUOUS]


class Clip(BaseEstimator, TransformerMixin):
    def fit(self, x, y=None):
        self.low, self.high = np.nanquantile(x[:, CONT_IDX], [.01, .99], axis=0)
        if not np.isfinite([self.low, self.high]).all():
            raise ValueError("A continuous clinical feature is missing for a whole training fold")
        return self

    def transform(self, x):
        result = x.copy()
        result[:, CONT_IDX] = np.clip(result[:, CONT_IDX], self.low, self.high)
        return result


def threshold(y, p):
    fpr, tpr, th = roc_curve(y, p)
    valid = np.isfinite(th)
    return float(th[valid][np.argmax((tpr - fpr)[valid])])


def fit_clinical(x, y, seed, fold):
    model = Pipeline([
        ("clip", Clip()),
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="saga", penalty="elasticnet", max_iter=12000,
                                     tol=1e-3, random_state=seed + fold)),
    ])
    space = {"model__C": [.03, .1, .3, 1., 3., 10.], "model__l1_ratio": [0., .25, .5, .75, 1.]}
    cv = StratifiedKFold(3, shuffle=True, random_state=seed + 1000 + fold)
    search = RandomizedSearchCV(model, space, n_iter=12, cv=cv, scoring="roc_auc",
                                random_state=seed + 100 * fold, error_score="raise")
    pipe = search.fit(x, y).best_estimator_
    clip, imp, scale, lr = [pipe.named_steps[k] for k in ("clip", "impute", "scale", "model")]
    if lr.n_iter_.max() >= lr.max_iter:
        raise RuntimeError("Clinical optimizer did not converge")
    state = dict(columns=list(COLUMNS), clip_columns=list(CONTINUOUS),
                 low=clip.low.tolist(), high=clip.high.tolist(), medians=imp.statistics_.tolist(),
                 missing_flags=imp.indicator_.features_.tolist(), center=scale.mean_.tolist(),
                 scale=scale.scale_.tolist(), coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))
    return state, pipe


def fit_stack(x, y, seed):
    choices = [.01, .03, .1, .3, 1., 3., 10.]
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    def loss(c):
        values = []
        for tr, va in cv.split(x, y):
            fit = LogisticRegression(C=c, max_iter=2000).fit(x[tr], y[tr])
            values.append(np.mean((fit.predict_proba(x[va])[:, 1] - y[va]) ** 2))
        return np.mean(values)
    return LogisticRegression(C=min(choices, key=loss), max_iter=2000).fit(x, y)


def stack_settings(path, cases, validation, scores, seed):
    # Preserve the MRI OOF row order for deterministic inner stratification.
    with (path / "oof_predictions.csv").open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    ids = [r["case_id"] for r in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(cases):
        raise ValueError("Clinical and MRI development cases differ")
    fold = np.array([int(r["fold"]) for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    if any(validation[k] != f or cases[k].label != z for k, f, z in zip(ids, fold, y)):
        raise ValueError("MRI validation folds or labels differ from the clinical table")
    mri = np.array([float(r["probability"]) for r in rows])
    if not ((mri >= 0) & (mri <= 1)).all():
        raise ValueError("Invalid MRI probability")
    x = stack_features(mri, [scores[k] for k in ids], EPS)
    crossfit = np.empty(len(y))
    for f in range(5):
        tr = fold != f
        stack = fit_stack(x[tr], y[tr], seed + f)
        crossfit[~tr] = stack.predict_proba(x[~tr])[:, 1]
    final = fit_stack(x, y, seed)
    return dict(eps=EPS, logit_inputs=["mri", "clinical"], coefficients=final.coef_[0].tolist(),
                intercept=float(final.intercept_[0]), threshold=threshold(y, crossfit))


def train(args):
    rows = table(args.clinical)
    cases = {}
    for k, r in rows.items():
        if r.get("label", "").strip() not in ("0", "1"):
            raise ValueError("Require a binary label for each development case")
        cases[k] = SimpleNamespace(label=int(r["label"]))
    folds = read_folds(args.splits, cases)
    features = design(rows.values())
    index = {k: i for i, k in enumerate(rows)}
    labels = np.array([item.label for item in cases.values()])
    validation, scores, states = {}, {}, []
    for i, (tr, va) in enumerate(folds):
        fit, valid = [index[k] for k in tr], [index[k] for k in va]
        if np.bincount(labels[fit], minlength=2).min() < 3:
            raise ValueError("Every training fold needs at least three cases per class")
        state, pipe = fit_clinical(features[fit], labels[fit], args.train_seed, i)
        p = clinical_probability(features[valid], state)
        np.testing.assert_allclose(p, pipe.predict_proba(features[valid])[:, 1], atol=1e-10, rtol=0)
        states.append(state)
        validation.update({k: i for k in va})
        scores.update(zip(va, p))
    head = dict(format_version=1, clinical_threshold=threshold(labels, [scores[k] for k in rows]))
    if args.mri_bundle:
        head.update(stack_settings(args.mri_bundle, cases, validation, scores, args.train_seed))
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    for i, state in enumerate(states):
        target = root / f"fold_{i}"
        target.mkdir()
        write_json(target / "clinical.json", state)
    for name in filenames(bool(args.mri_bundle)):
        if not name.endswith("clinical.json"):
            shutil.copyfile(args.mri_bundle / name, root / name)
    head["sha256"] = {name: digest(root / name) for name in filenames(bool(args.mri_bundle))}
    write_json(root / "fusion.json", head)
    print(f"Saved inference parameters in {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinical", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--mri-bundle", type=Path, help="MRI training directory containing oof_predictions.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-seed", type=int, default=512)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
