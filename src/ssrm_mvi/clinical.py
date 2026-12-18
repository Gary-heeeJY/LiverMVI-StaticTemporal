"""Inference utilities for five tabular models and a paired MRI stack."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

FIELDS = ("age", "sex", "hbv", "plt", "albumin", "ast", "ggt", "afp",
          "alt", "alp", "tbil", "pt", "ca199")
COLUMNS = FIELDS + ("ast_alt_ratio",)
LOG_FIELDS = ("afp", "ca199", "ggt", "alt", "ast", "alp", "tbil")
CONTINUOUS = tuple(k for k in COLUMNS if k not in ("sex", "hbv"))


def table(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if len(set(names)) != len(names) or not {"case_id", *FIELDS} <= set(names):
            raise ValueError("Expected case_id and all 13 clinical columns without duplicate headers")
        records = {}
        for r in reader:
            case = (r["case_id"] or "").strip()
            if not case or case in records or None in r or None in r.values():
                raise ValueError(f"Invalid or duplicate row at line {reader.line_num}")
            records[case] = r
    if not records:
        raise ValueError("Empty clinical table")
    return records


def numeric(value, column):
    text = value.strip()
    if text.lower() in {"", "na", "n/a", "nan"}:
        return np.nan
    if text.startswith(("<", ">")):
        text = text[1:].lstrip("= ")
    x = float(text)
    if not np.isfinite(x) or x < 0 or (column in ("sex", "hbv") and x not in (0, 1)):
        raise ValueError(f"Invalid {column}")
    return x


def design(records):
    x = np.asarray([[numeric(row[name], name) for name in FIELDS] for row in records], dtype=float)
    if np.isnan(x).all(axis=1).any():
        raise ValueError("Provide at least one clinical measurement for every case")
    ast, alt = x[:, FIELDS.index("ast")], x[:, FIELDS.index("alt")]
    ratio = np.divide(ast, alt, out=np.full_like(ast, np.nan), where=alt > 0)
    for name in LOG_FIELDS:
        j = FIELDS.index(name)
        x[:, j] = np.log1p(x[:, j])
    return np.column_stack([x, np.log1p(ratio)])


def clinical_probability(x, state):
    if tuple(state["columns"]) != COLUMNS or tuple(state["clip_columns"]) != CONTINUOUS:
        raise ValueError("Incompatible clinical feature order")
    values = x.copy()
    ix = [COLUMNS.index(name) for name in CONTINUOUS]
    values[:, ix] = np.clip(values[:, ix], state["low"], state["high"])
    missing = np.isnan(values)
    flags = missing[:, state["missing_flags"]]
    filled = np.column_stack([np.where(missing, state["medians"], values), flags])
    if np.any(np.asarray(state["scale"]) <= 0) or len(state["coef"]) != filled.shape[1]:
        raise ValueError("Incompatible standardizer or coefficients")
    z = (filled - state["center"]) / state["scale"]
    p = expit(z @ np.asarray(state["coef"]) + state["intercept"])
    if not np.isfinite(p).all():
        raise ValueError("Non-finite clinical probability")
    return p


def stack_features(mri, clinical, eps):
    return logit(np.clip(np.column_stack([mri, clinical]), eps, 1.0 - eps))


def fuse(mri, clinical, head):
    if head["logit_inputs"] != ["mri", "clinical"] or not 0 < head["eps"] < 0.5:
        raise ValueError("Invalid fusion input specification")
    x = stack_features(mri, clinical, head["eps"])
    p = expit(x @ np.asarray(head["coefficients"]) + head["intercept"])
    if not np.isfinite(p).all():
        raise ValueError("Non-finite fusion probability")
    return p


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def filenames(with_mri):
    names = [f"fold_{i}/clinical.json" for i in range(5)]
    if with_mri:
        names.append("config.json")
        for i in range(5):
            names.extend([f"fold_{i}/model.safetensors", f"fold_{i}/standardizer.json"])
    return names


def load_clinical(root: Path, with_mri: bool):
    head = json.loads((root / "fusion.json").read_text(encoding="utf-8"))
    if head["format_version"] != 1:
        raise ValueError("Unsupported model format")
    for name in filenames(with_mri):
        if digest(root / name) != head["sha256"].get(name):
            raise ValueError(f"Missing or mismatched component: {name}")
    keys = ["clinical_threshold"] + (["threshold"] if with_mri else [])
    if any(not 0 <= head[k] <= 1 for k in keys):
        raise ValueError("Invalid decision threshold")
    states = [json.loads((root / f"fold_{i}/clinical.json").read_text(encoding="utf-8"))
              for i in range(5)]
    return states, head
