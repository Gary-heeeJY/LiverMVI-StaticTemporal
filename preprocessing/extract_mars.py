"""Extract frozen MARS features from HBP-registered images and six reviewed ROIs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import zipfile
from contextlib import nullcontext
from datetime import datetime, timezone
from dataclasses import dataclass
from itertools import product
from importlib.metadata import version
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F


ROI_NAMES = dict(ap="A", pvp="P", tp="T", hbp="HBP", t1="T1", t2="T2")
COHORT_DIRECTORY = dict(internal="main", external="main", prospective="prospective")
REGISTERED_FOLDERS = {name: name for name in COHORT_DIRECTORY}
FEATURE_DIM = 1488

CONFIG = {'runtime': {'device': 'cuda:0',
             'use_amp': True,
             'seed': 42,
             'mars_patch_batch_size': 16},
 'preprocess': {'target_spacing_zyx': [1.0, 1.0, 1.0],
                'roi_size_zyx': [96, 96, 96],
                'bbox_margin_mm_zyx': [5.0, 5.0, 5.0],
                'min_nonzero_for_normalization': 16,
                'patch_feature_pool': 'mean',
                'max_patches_per_sequence': 64},
 'mars': {'in_channels': 1,
          'feature_size': 48,
          'patch_size': 2,
          'window_size': 7,
          'depths': [2, 2, 2, 2],
          'num_heads': [3, 6, 12, 24],
          'dropout_path_rate': 0.0,
          'use_checkpoint': False,
          'min_loaded_fraction': 0.98}}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def read_sitk(path: str | Path, pixel_type: int = sitk.sitkFloat32) -> sitk.Image:
    img = sitk.ReadImage(str(path))
    if img.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f"Only scalar images are supported: {path}")
    if img.GetDimension() == 4 and img.GetSize()[3] == 1:
        img = sitk.Extract(
            img, list(img.GetSize()[:3]) + [0], [0, 0, 0, 0],
            sitk.ExtractImageFilter.DIRECTIONCOLLAPSETOSUBMATRIX,
        )
    if img.GetDimension() != 3:
        raise ValueError(f"Expected a 3D image or single 3D volume, got {img.GetSize()} for {path}")
    if pixel_type is not None:
        img = sitk.Cast(img, pixel_type)
    return img

def geometry_summary(img: sitk.Image) -> Dict:
    spacing_xyz = tuple(float(x) for x in img.GetSpacing())
    return {
        "size_xyz": [int(x) for x in img.GetSize()],
        "spacing_xyz": list(spacing_xyz),
        "spacing_zyx": [spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]],
        "origin_xyz": [float(x) for x in img.GetOrigin()],
        "direction": [float(x) for x in img.GetDirection()],
    }

def geometry_matches(
    a: sitk.Image,
    b: sitk.Image,
    spacing_tol: float = 1e-5,
    origin_tol: float = 1e-3,
    direction_tol: float = 1e-5,
) -> bool:
    return (
        tuple(a.GetSize()) == tuple(b.GetSize())
        and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=spacing_tol, rtol=0.0)
        and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=origin_tol, rtol=0.0)
        and np.allclose(a.GetDirection(), b.GetDirection(), atol=direction_tol, rtol=0.0)
    )

def summarize_array(arr: np.ndarray) -> Dict:
    x = np.asarray(arr)
    if x.size == 0:
        return {"shape": list(x.shape), "dtype": str(x.dtype), "num_nonzero": 0}

    finite = np.isfinite(x)
    if not finite.any():
        return {
            "shape": list(x.shape),
            "dtype": str(x.dtype),
            "num_nonzero": 0,
            "finite_fraction": 0.0,
        }

    xf = x[finite]
    return {
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "min": float(np.min(xf)),
        "max": float(np.max(xf)),
        "mean": float(np.mean(xf)),
        "std": float(np.std(xf)),
        "num_nonzero": int(np.count_nonzero(x)),
        "finite_fraction": float(finite.mean()),
    }

def compute_3d_bbox(
    mask_zyx: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    margin_mm_zyx: Tuple[float, float, float],
) -> Tuple[int, int, int, int, int, int]:
    pos = np.argwhere(mask_zyx > 0)
    if pos.size == 0:
        raise ValueError("empty mask for bbox")

    z1, y1, x1 = pos.min(axis=0)
    z2, y2, x2 = pos.max(axis=0) + 1

    shape_z, shape_y, shape_x = mask_zyx.shape
    margins_vox = [
        int(round(float(margin_mm) / max(float(spacing), 1e-6)))
        for margin_mm, spacing in zip(margin_mm_zyx, spacing_zyx)
    ]
    mz, my, mx = margins_vox

    z1 = max(0, int(z1) - mz)
    y1 = max(0, int(y1) - my)
    x1 = max(0, int(x1) - mx)
    z2 = min(shape_z, int(z2) + mz)
    y2 = min(shape_y, int(y2) + my)
    x2 = min(shape_x, int(x2) + mx)

    return z1, y1, x1, z2, y2, x2

def crop_3d(vol_zyx: np.ndarray, bbox_zyxzyx: Sequence[int]) -> np.ndarray:
    z1, y1, x1, z2, y2, x2 = [int(v) for v in bbox_zyxzyx]
    crop = np.asarray(vol_zyx)[z1:z2, y1:y2, x1:x2]
    if crop.size == 0 or any(s <= 0 for s in crop.shape):
        raise ValueError(f"Empty crop for bbox={tuple(bbox_zyxzyx)}, volume_shape={vol_zyx.shape}")
    return crop

def _axis_patch_starts(length: int, patch: int) -> List[int]:
    if length <= 0 or patch <= 0:
        raise ValueError(f"Invalid length/patch: length={length}, patch={patch}")
    if length <= patch:
        return [0]

    # Minimum number of fixed-size patches needed to cover this axis.
    n = int(math.ceil(length / patch))
    starts = np.rint(np.linspace(0, length - patch, n)).astype(int).tolist()
    starts = sorted(set(int(s) for s in starts))

    if starts[0] != 0:
        starts.insert(0, 0)
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts

def build_patch_layout(
    crop_shape_zyx: Sequence[int],
    patch_size_zyx: Sequence[int],
) -> List[Dict]:
    crop_shape = tuple(int(v) for v in crop_shape_zyx)
    patch_size = tuple(int(v) for v in patch_size_zyx)

    if len(crop_shape) != 3 or len(patch_size) != 3:
        raise ValueError("crop_shape_zyx and patch_size_zyx must both have length 3")

    starts_per_axis = [_axis_patch_starts(L, P) for L, P in zip(crop_shape, patch_size)]
    layout: List[Dict] = []

    for z1, y1, x1 in product(*starts_per_axis):
        z2 = min(z1 + patch_size[0], crop_shape[0])
        y2 = min(y1 + patch_size[1], crop_shape[1])
        x2 = min(x1 + patch_size[2], crop_shape[2])

        valid_shape = (z2 - z1, y2 - y1, x2 - x1)
        pad_total = tuple(P - V for P, V in zip(patch_size, valid_shape))
        pad_before = tuple(p // 2 for p in pad_total)
        pad_after = tuple(p - b for p, b in zip(pad_total, pad_before))

        layout.append(
            {
                "valid_bbox_crop_zyxzyx": [z1, y1, x1, z2, y2, x2],
                "valid_shape_zyx": list(valid_shape),
                "pad_before_zyx": list(pad_before),
                "pad_after_zyx": list(pad_after),
            }
        )

    return layout

def extract_patches_with_layout(
    crop_zyx: np.ndarray,
    patch_layout: Sequence[Dict],
    patch_size_zyx: Sequence[int],
    pad_value: float = 0.0,
) -> torch.Tensor:
    crop = np.asarray(crop_zyx, dtype=np.float32)
    patch_size = tuple(int(v) for v in patch_size_zyx)
    patches: List[np.ndarray] = []

    for spec in patch_layout:
        z1, y1, x1, z2, y2, x2 = [int(v) for v in spec["valid_bbox_crop_zyxzyx"]]
        pbz, pby, pbx = [int(v) for v in spec["pad_before_zyx"]]
        valid = crop[z1:z2, y1:y2, x1:x2]

        patch = np.full(patch_size, float(pad_value), dtype=np.float32)
        patch[
            pbz : pbz + valid.shape[0],
            pby : pby + valid.shape[1],
            pbx : pbx + valid.shape[2],
        ] = valid
        patches.append(patch)

    if not patches:
        raise ValueError("No patches were generated")

    arr = np.stack(patches, axis=0)[:, None, ...]  # [N, 1, D, H, W]
    return torch.from_numpy(arr).float()

def layout_to_full_grid(
    patch_layout: Sequence[Dict],
    bbox_zyxzyx: Sequence[int],
) -> List[Dict]:
    bz1, by1, bx1, _, _, _ = [int(v) for v in bbox_zyxzyx]
    output: List[Dict] = []

    for spec in patch_layout:
        z1, y1, x1, z2, y2, x2 = [int(v) for v in spec["valid_bbox_crop_zyxzyx"]]
        output.append(
            {
                **spec,
                "valid_bbox_resampled_zyxzyx": [
                    bz1 + z1,
                    by1 + y1,
                    bx1 + x1,
                    bz1 + z2,
                    by1 + y2,
                    bx1 + x2,
                ],
            }
        )
    return output

def get_positive_slice_stats(mask_zyx: np.ndarray) -> Dict:
    area_per_slice = mask_zyx.reshape(mask_zyx.shape[0], -1).sum(axis=1)
    pos_slices = np.where(area_per_slice > 0)[0]
    if pos_slices.size == 0:
        raise ValueError("empty ROI after binarization")

    max_area_slice = int(pos_slices[np.argmax(area_per_slice[pos_slices])])
    return {
        "positive_slice_indices": [int(x) for x in pos_slices.tolist()],
        "num_positive_slices": int(pos_slices.size),
        "max_area_slice_index": max_area_slice,
        "max_area": float(area_per_slice[max_area_slice]),
        "roi_volume_voxels": int(mask_zyx.sum()),
    }

class MARS3DEncoder(nn.Module):
    """Frozen MARS-pretrained 3D Swin Transformer feature encoder."""

    def __init__(self, cfg: Dict, device: torch.device):
        super().__init__()
        self.cfg = cfg
        self.device = device

        mars_cfg = cfg["mars"]
        ckpt_path = Path(mars_cfg["ckpt_path"])
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"MARS checkpoint not found: {ckpt_path}")

        from monai.networks.nets.swin_unetr import SwinTransformer
        from monai.utils import ensure_tuple_rep

        spatial_dims = 3
        patch_size = ensure_tuple_rep(int(mars_cfg.get("patch_size", 2)), spatial_dims)
        window_size = ensure_tuple_rep(int(mars_cfg.get("window_size", 7)), spatial_dims)

        kwargs = dict(
            in_chans=int(mars_cfg.get("in_channels", 1)),
            embed_dim=int(mars_cfg.get("feature_size", 48)),
            window_size=window_size,
            patch_size=patch_size,
            depths=tuple(mars_cfg.get("depths", [2, 2, 2, 2])),
            num_heads=tuple(mars_cfg.get("num_heads", [3, 6, 12, 24])),
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=float(mars_cfg.get("dropout_path_rate", 0.0)),
            norm_layer=torch.nn.LayerNorm,
            use_checkpoint=bool(mars_cfg.get("use_checkpoint", False)),
            spatial_dims=3,
            use_v2=True,
        )

        try:
            self.swinViT = SwinTransformer(**kwargs)
        except TypeError as e:
            raise RuntimeError(
                "The installed MONAI SwinTransformer does not support the MARS architecture "
                "arguments (especially use_v2=True). Install the MONAI version compatible with "
                "the official MARS repository instead of silently falling back to another architecture."
            ) from e

        self._load_mars_weights(ckpt_path)
        self.to(device)
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def _load_mars_weights(self, weight_file: Path, model_vit_key: str = "swinViT") -> None:
        ckpt = torch.load(str(weight_file), map_location="cpu", weights_only=True)

        weight = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        if not isinstance(weight, dict):
            raise TypeError(f"Unsupported MARS checkpoint object: {type(weight)}")

        current = self.state_dict()
        new_state = {}
        loaded = 0
        missing_or_mismatch: List[str] = []

        for k, v in current.items():
            suffix = model_vit_key + k.split(model_vit_key)[-1] if model_vit_key in k else k
            source_key = None

            if suffix in weight:
                source_key = suffix
            else:
                matches = [wk for wk in weight.keys() if wk.endswith(suffix)]
                if len(matches) == 1:
                    source_key = matches[0]

            if source_key is None:
                new_state[k] = v.clone()
                missing_or_mismatch.append(k)
                continue

            src = weight[source_key]
            if tuple(src.shape) != tuple(v.shape):
                new_state[k] = v.clone()
                missing_or_mismatch.append(k)
                continue

            new_state[k] = src.clone()
            loaded += 1

        self.load_state_dict(new_state, strict=True)

        fraction = loaded / max(len(current), 1)
        required_fraction = float(self.cfg["mars"].get("min_loaded_fraction", 0.98))
        print(f"[MARS] Loaded {loaded}/{len(current)} tensors ({fraction:.1%}) from {weight_file}")

        if fraction < required_fraction:
            raise RuntimeError(
                f"Only {fraction:.1%} of MARS Swin tensors were loaded; required >= {required_fraction:.1%}. "
                f"Checkpoint/MONAI architecture mismatch. First mismatches: {missing_or_mismatch[:10]}"
            )

    @staticmethod
    def _gap(hidden: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool3d(hidden, (1, 1, 1)).flatten(start_dim=1)

    def _pool_hidden_states(self, hidden_states) -> torch.Tensor:
        if torch.is_tensor(hidden_states):
            hidden_states = [hidden_states]
        if not hidden_states:
            raise ValueError("MARS SwinTransformer returned no hidden states")

        # Keep the established project feature definition for this key-fix version.
        return torch.cat([self._gap(h) for h in hidden_states], dim=1)

    @torch.inference_mode()
    def extract_features(
        self,
        x: torch.Tensor,
        *,
        amp_enabled: bool,
        micro_batch_size: int,
    ) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected [N,C,D,H,W], got shape={tuple(x.shape)}")
        if tuple(x.shape[2:]) != (96, 96, 96):
            raise ValueError(f"MARS input must be 96^3, got spatial shape={tuple(x.shape[2:])}")

        feats: List[torch.Tensor] = []
        micro_batch_size = max(1, int(micro_batch_size))

        for start in range(0, x.shape[0], micro_batch_size):
            xb = x[start : start + micro_batch_size].to(self.device, non_blocking=True)
            amp_context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if bool(amp_enabled and self.device.type == "cuda")
                else nullcontext()
            )

            with amp_context:
                # Official MARS encoder forward uses SwinTransformer(..., normalize=True).
                hidden_states = self.swinViT(xb, True)
                feat = self._pool_hidden_states(hidden_states)

            feats.append(feat.detach().cpu().float())
            del xb, hidden_states, feat

        return torch.cat(feats, dim=0)


@dataclass(frozen=True)
class Grid:
    size: tuple
    spacing: tuple
    origin: tuple
    direction: tuple

    def summary(self):
        return dict(size_xyz=list(self.size), spacing_xyz=list(self.spacing),
                    spacing_zyx=list(reversed(self.spacing)), origin_xyz=list(self.origin),
                    direction=list(self.direction))


def hbp_reference(hbp_ras):
    """Build the historical 1 mm grid from RAS HBP voxel centres."""
    extent = (np.asarray(hbp_ras.GetSize(), dtype=np.float64) - 1) * hbp_ras.GetSpacing()
    size = tuple(int(n) + 1 for n in np.rint(extent))
    return Grid(size, (1., 1., 1.), hbp_ras.GetOrigin(), hbp_ras.GetDirection())


def resample_on_reference(image, grid, *, mask=False):
    return sitk.Resample(
        image, list(grid.size), sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkNearestNeighbor if mask else sitk.sitkLinear,
        grid.origin, grid.spacing, grid.direction, 0.0,
        sitk.sitkUInt8 if mask else sitk.sitkFloat32,
    )


def resample_registered_phase(image, roi, hbp_ras, reference):
    image_ras = sitk.DICOMOrient(image, "RAS")
    if not geometry_matches(image_ras, hbp_ras, spacing_tol=1e-4):
        raise ValueError("Registered image does not share the HBP grid")
    if not np.isfinite(sitk.GetArrayViewFromImage(roi)).all():
        raise ValueError("Reviewed ROI contains nonfinite values")
    # Keep the ROI's physical coordinates, including legacy axis flips.
    roi_ras = sitk.DICOMOrient(roi, "RAS")
    binary = sitk.Cast(roi_ras > 0, sitk.sitkUInt8)
    image_iso = resample_on_reference(image_ras, reference)
    roi_iso = resample_on_reference(binary, reference, mask=True)
    return image_iso, roi_iso


def normalize_nonzero_zscore(
    vol: np.ndarray,
    min_nonzero: int = 16,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, Dict]:
    """Whole-volume nonzero z-score normalization.

    This is intentionally performed after 1-mm resampling and before lesion crop.
    Zero background remains zero, which also matches zero padding used later.
    """
    x = np.asarray(vol, dtype=np.float32)
    finite = np.isfinite(x)
    nonzero = finite & (np.abs(x) > 1e-8)
    n_nonzero = int(nonzero.sum())

    if n_nonzero < int(min_nonzero):
        raise ValueError(f"Too few nonzero finite voxels for normalization: {n_nonzero} < {min_nonzero}")

    vals = x[nonzero].astype(np.float64)
    mean = float(vals.mean())
    std = float(vals.std())
    if not np.isfinite(std) or std < eps:
        raise ValueError(f"Invalid intensity std for normalization: {std}")

    out = np.zeros_like(x, dtype=np.float32)
    out[nonzero] = ((x[nonzero] - mean) / std).astype(np.float32)
    out[~np.isfinite(out)] = 0.0

    return out, {
        "mode": "whole_volume_nonzero_zscore",
        "mean": mean,
        "std": std,
        "num_nonzero": n_nonzero,
        "nonzero_fraction": float(n_nonzero / x.size),
    }


def phase_features(image, roi, hbp_ras, reference, encoder, config):
    image_iso, roi_iso = resample_registered_phase(image, roi, hbp_ras, reference)
    image_array = sitk.GetArrayViewFromImage(image_iso)
    roi_array = sitk.GetArrayViewFromImage(roi_iso)
    if not roi_array.any():
        raise ValueError("Reviewed ROI became empty on the HBP 1 mm grid")
    preprocess = config["preprocess"]
    normalized, norm_stats = normalize_nonzero_zscore(
        image_array, min_nonzero=preprocess["min_nonzero_for_normalization"],
    )
    spacing = tuple(reversed(reference.spacing))
    margin = tuple(preprocess["bbox_margin_mm_zyx"])
    tight = compute_3d_bbox(roi_array, spacing, (0., 0., 0.))
    bbox = compute_3d_bbox(roi_array, spacing, margin)
    image_crop = crop_3d(normalized, bbox)
    shape = image_crop.shape
    patch_size = tuple(preprocess["roi_size_zyx"])
    layout = build_patch_layout(shape, patch_size)
    if len(layout) > preprocess["max_patches_per_sequence"]:
        raise ValueError(f"ROI crop requires {len(layout)} patches (shape {shape})")
    patches = extract_patches_with_layout(image_crop, layout, patch_size)
    runtime = config["runtime"]
    encoded = encoder.extract_features(patches, amp_enabled=runtime["use_amp"],
                                       micro_batch_size=runtime["mars_patch_batch_size"])
    if tuple(encoded.shape) != (len(layout), FEATURE_DIM) or not torch.isfinite(encoded).all():
        raise ValueError(f"Invalid encoder features: {tuple(encoded.shape)}")
    stats = get_positive_slice_stats(roi_array)
    before = [float((a - b) * s) for a, b, s in zip(tight[:3], bbox[:3], spacing)]
    after = [float((a - b) * s) for a, b, s in zip(bbox[3:], tight[3:], spacing)]
    return dict(
        local_global_feat=encoded.mean(dim=0, keepdim=True).float(),
        patch_features=encoded.float(),
        num_patches=len(layout),
        patch_feature_pool="mean",
        patch_layout=layout_to_full_grid(layout, bbox),
        tight_bbox_zyxzyx=torch.tensor(tight, dtype=torch.long),
        bbox_zyxzyx=torch.tensor(bbox, dtype=torch.long),
        crop_shape_zyx=torch.tensor(shape, dtype=torch.long),
        bbox_margin_mm_zyx=list(margin),
        bbox_clipped_by_volume=any(v + 1e-6 < m for a in (before, after) for v, m in zip(a, margin)),
        actual_margin_before_mm_zyx=before,
        actual_margin_after_mm_zyx=after,
        patch_size_zyx=list(patch_size),
        spacing_zyx=spacing,
        normalization=norm_stats,
        native_geometry=geometry_summary(image),
        native_geometry_matches_hbp_grid=True,
        reference_resampled_geometry=reference.summary(),
        resampled_image_stats_before_normalization=summarize_array(image_array),
        resampled_roi_stats=summarize_array(roi_array),
        cropped_roi_stats=summarize_array(crop_3d(roi_array, bbox)),
        roi_positive_slice_indices=torch.tensor(stats["positive_slice_indices"], dtype=torch.long),
        num_positive_slices=stats["num_positive_slices"],
        max_area_slice_index=stats["max_area_slice_index"],
        roi_area=torch.tensor([stats["max_area"]], dtype=torch.float32),
        roi_volume_voxels_1mm=stats["roi_volume_voxels"],
        feature_semantics="MARS multiscale GAP, HBP 1 mm grid, per-phase ROI bbox + 5 mm",
    )


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def basename(text):
    if not isinstance(text, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", text) or text in {".", ".."}:
        raise ValueError(f"Invalid patient or feature key: {text!r}")
    return text


def discover_cases(registered_root, patient_ids):
    folders = [
        (cohort, path) for cohort, name in REGISTERED_FOLDERS.items()
        if (registered_root / name).is_dir()
        for path in sorted((registered_root / name).iterdir())
        if path.is_dir() and not path.name.startswith(".")
    ]
    if not patient_ids:
        return [(path.name, cohort, path) for cohort, path in folders]
    cases = []
    for patient_id in dict.fromkeys(basename(pid) for pid in patient_ids):
        matches = [
            (cohort, path) for cohort, path in folders
            if path.name.casefold() == patient_id.casefold()
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one registered case for {patient_id}, found {len(matches)}")
        cohort, path = matches[0]
        cases.append((patient_id, cohort, path))
    if len({case[2] for case in cases}) != len(cases):
        raise ValueError("The same registered case was selected more than once")
    return cases


def load_record(case, reviewed_root):
    patient_id, cohort, registered_dir = case
    feature_key = basename(registered_dir.name)
    roi_dir = registered_dir if reviewed_root is None else (
        reviewed_root / REGISTERED_FOLDERS[cohort] / feature_key
    )
    sources = {}
    for phase, suffix in ROI_NAMES.items():
        image = registered_dir / f"{suffix}.nii.gz"
        roi = roi_dir / f"ROI({suffix}).nii.gz"
        sources[phase] = dict(image=image, roi=roi, image_sha256=sha256(image), roi_sha256=sha256(roi))
    record = dict(patient_id=basename(patient_id), feature_key=feature_key, cohort=cohort)
    return record, sources


def write_atomically(destination, write, *, replace=False):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f".{destination.name}.", suffix=".tmp",
                                     dir=destination.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            if replace:
                os.replace(staged, destination)
            else:
                os.link(staged, destination)
        finally:
            staged.unlink(missing_ok=True)


def prepare_case(case, reviewed_root, output_root):
    record, sources = load_record(case, reviewed_root)
    feature_key = record["feature_key"]
    destination = output_root / COHORT_DIRECTORY[record["cohort"]] / f"{feature_key}.pt"
    return record, sources, destination


def runtime_provenance(config, device):
    device = torch.device(device)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    return dict(
        pipeline_sha256=sha256(Path(__file__)),
        checkpoint_sha256=sha256(Path(config["mars"]["ckpt_path"])),
        configuration=json.loads(json.dumps(config)),
        device=str(device),
        hardware=hardware,
        torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,
        monai_version=version("monai"),
        simpleitk_version=sitk.Version_VersionString(),
        numpy_version=np.__version__,
    )


def case_provenance(case, sources, config, runtime):
    return dict(registered_case_dir=str(case[2].resolve()),
                mars_checkpoint=config["mars"]["ckpt_path"], runtime=runtime,
                phases={k: {a: str(b) for a, b in v.items()} for k, v in sources.items()})


def reusable_feature(destination, record, provenance):
    """Validate a complete feature before allowing an existing path to be reused."""
    if destination.is_symlink():
        raise FileExistsError(f"Existing feature path is a symlink: {destination}")
    if not destination.exists():
        return False
    try:
        with zipfile.ZipFile(destination) as archive:
            broken = archive.testzip()
            if broken is not None:
                raise ValueError(f"archive CRC mismatch in {broken}")
        saved = torch.load(destination, map_location="cpu", weights_only=True)
        if any(saved.get(k) != record[k] for k in ("patient_id", "feature_key", "cohort")):
            raise ValueError("patient, feature key or cohort does not match")
        if saved.get("provenance") != provenance:
            raise ValueError("provenance does not match current inputs, checkpoint or configuration")
        sequences = saved["sequences"]
        if set(sequences) != set(ROI_NAMES):
            raise ValueError("expected exactly six sequences")
        for phase, sequence in sequences.items():
            features = sequence.get("local_global_feat")
            if (not torch.is_tensor(features) or tuple(features.shape) != (1, FEATURE_DIM)
                    or features.dtype != torch.float32 or not torch.isfinite(features).all()):
                raise ValueError(f"{phase} has invalid local_global_feat")
            patches = sequence.get("patch_features")
            count = sequence.get("num_patches")
            if (not isinstance(count, int) or count < 1 or not torch.is_tensor(patches)
                    or tuple(patches.shape) != (count, FEATURE_DIM)
                    or patches.dtype != torch.float32 or not torch.isfinite(patches).all()
                    or len(sequence.get("patch_layout", [])) != count):
                raise ValueError(f"{phase} has invalid patch_features or patch layout")
    except Exception as exc:
        raise FileExistsError(f"Cannot reuse existing feature {destination}: {exc}") from exc
    return True


def extract_case(encoder, config, record, sources, destination, provenance):
    hbp = read_sitk(sources["hbp"]["image"])
    hbp_ras = sitk.DICOMOrient(hbp, "RAS")
    reference = hbp_reference(hbp_ras)
    output = dict(
        patient_id=record["patient_id"], feature_key=record["feature_key"], cohort=record["cohort"],
        image_paths={k: str(v["image"]) for k, v in sources.items()},
        roi_paths={k: str(v["roi"]) for k, v in sources.items()},
        sequences={},
        preprocess=dict(
            spatial_reference_sequence="hbp", target_spacing_zyx=list(reversed(reference.spacing)),
            reference_native_geometry=geometry_summary(hbp),
            reference_resampled_geometry=reference.summary(),
            bbox_margin_mm_zyx=config["preprocess"]["bbox_margin_mm_zyx"],
            patch_size_zyx=config["preprocess"]["roi_size_zyx"],
            normalization="whole-volume nonzero z-score after 1 mm resampling, before cropping",
            spatial_strategy="Registered HBP grid to a shared in-memory RAS 1 mm grid, per-phase reviewed ROI bbox + 5 mm",
        ),
        feature_source="MARS-pretrained 3D Swin Transformer encoder (use_v2=True)",
        provenance=provenance,
    )
    for phase, path in sources.items():
        try:
            output["sequences"][phase] = phase_features(
                hbp if phase == "hbp" else read_sitk(path["image"]),
                read_sitk(path["roi"]), hbp_ras, reference, encoder, config,
            )
        except Exception as exc:
            raise ValueError(f"{record['patient_id']}/{phase}: {exc}") from exc
    write_atomically(destination, lambda stream: torch.save(output, stream))
    return destination


def extract_patient(case, reviewed_root, output_root, encoder, config):
    record, sources, destination = prepare_case(case, reviewed_root, output_root)
    runtime = runtime_provenance(config, getattr(encoder, "device", "cpu"))
    provenance = case_provenance(case, sources, config, runtime)
    if reusable_feature(destination, record, provenance):
        return destination
    return extract_case(encoder, config, record, sources, destination, provenance)


def run_cases(cases, reviewed_root, output_root, encoder_factory, config, device="cpu"):
    started = datetime.now(timezone.utc)
    results, failures = [], []
    runtime = None
    encoder, encoder_error = None, None
    for case in cases:
        patient_id, cohort, registered_dir = case
        outcome = dict(patient_id=patient_id, cohort=cohort, registered_case_dir=str(registered_dir.resolve()))
        try:
            record, sources, destination = prepare_case(case, reviewed_root, output_root)
            outcome.update(cohort=record["cohort"], feature_key=record["feature_key"])
            if runtime is None:
                runtime = runtime_provenance(config, device)
            provenance = case_provenance(case, sources, config, runtime)
            if reusable_feature(destination, record, provenance):
                path, status = destination, "reused"
            else:
                if encoder is None and encoder_error is None:
                    try:
                        encoder = encoder_factory()
                    except Exception as exc:
                        encoder_error = f"{type(exc).__name__}: {exc}"
                if encoder_error is not None:
                    raise RuntimeError(f"Could not initialize MARS: {encoder_error}")
                path = extract_case(encoder, config, record, sources, destination, provenance)
                status = "ok"
        except Exception as exc:
            outcome.update(status="failed", output_path=None, error_type=type(exc).__name__, error=str(exc))
            failures.append(outcome)
            print(f"[FAIL] {registered_dir}: {exc}", file=sys.stderr)
        else:
            outcome.update(status=status, output_path=str(path))
            results.append(outcome)
            print(f"[{status.upper()}] {path}")
    summary = dict(
        started_utc=started.isoformat(),
        finished_utc=datetime.now(timezone.utc).isoformat(),
        reviewed_roi_root=str(reviewed_root.resolve()) if reviewed_root is not None else None,
        output_root=str(output_root.resolve()),
        counts=dict(
            requested=len(cases),
            ok=sum(row["status"] == "ok" for row in results),
            reused=sum(row["status"] == "reused" for row in results),
            failed=len(failures),
        ),
        results=results,
        failures=failures,
    )
    write_atomically(
        output_root / "run_summary.json",
        lambda stream: stream.write(json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8")),
        replace=True,
    )
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registered-root", required=True, type=Path, metavar="DIR",
                        help="HBP-aligned NIfTI organised by cohort and patient")
    parser.add_argument("--reviewed-roi-root", type=Path, metavar="DIR",
                        help="Reviewed ROI organised like --registered-root (default: alongside images)")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--patient", action="append", help="Patient ID to extract (repeatable)")
    parser.add_argument("--mars-checkpoint", required=True, type=Path, help="Path to the MARS/PRISM checkpoint")
    parser.add_argument("--device", default=CONFIG["runtime"]["device"])
    args = parser.parse_args()
    registered_root = args.registered_root.resolve()
    output_root = args.output_root.resolve()
    reviewed_root = args.reviewed_roi_root.resolve() if args.reviewed_roi_root else None
    checkpoint = args.mars_checkpoint.resolve()
    if not checkpoint.is_file():
        parser.error(f"MARS checkpoint not found: {checkpoint}")
    config = {**CONFIG, "mars": {**CONFIG["mars"], "ckpt_path": str(checkpoint)}}
    if output_root.is_relative_to(registered_root) or (reviewed_root and output_root.is_relative_to(reviewed_root)):
        parser.error("Choose an output directory outside the registered images and reviewed ROI")
    try:
        cases = discover_cases(registered_root, args.patient)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not cases:
        parser.error("No registered cases found in the selected cohort directories")
    destinations = [(COHORT_DIRECTORY[cohort], path.name.casefold()) for _, cohort, path in cases]
    if len(set(destinations)) != len(cases):
        parser.error("Registered cases would share the same output filename")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable; using CPU", file=sys.stderr)
        device = torch.device("cpu")
    seed_everything(CONFIG["runtime"]["seed"])
    return run_cases(
        cases, reviewed_root, output_root,
        lambda: MARS3DEncoder(config, device), config, device=device,
    )


if __name__ == "__main__":
    raise SystemExit(main())
