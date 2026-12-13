"""Register six MRI phases to HBP and create candidate ROIs for manual review."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk


PHASE_STEMS = {"ap": "A", "pvp": "P", "tp": "T", "hbp": "HBP", "t1": "T1", "t2": "T2"}
COHORT_FOLDERS = {name: name for name in ("internal", "external", "prospective")}
REGISTERED_FOLDERS = COHORT_FOLDERS
COHORT_ALIASES = COHORT_FOLDERS
SCHEMA_VERSION = 2
SEED = 42


def text_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def parse_roster_rows(rows) -> list[tuple[str, str]]:
    id_names = {"id", "patient_id"}
    cohort_names = {"数据集", "cohort"}
    for header_line, row in enumerate(rows, 1):
        columns = [text_value(v).casefold().lstrip("\ufeff") for v in row]
        id_cols = [n for n, name in enumerate(columns) if name in id_names]
        cohort_cols = [n for n, name in enumerate(columns) if name in cohort_names]
        if id_cols and cohort_cols:
            if len(id_cols) != 1 or len(cohort_cols) != 1:
                raise ValueError("Roster must have one ID column and one cohort column")
            break
    else:
        raise ValueError("No roster header with ID/patient_id and 数据集/cohort")

    id_index, cohort_index = id_cols[0], cohort_cols[0]
    cases = []
    seen = set()
    for line, row in enumerate(rows, header_line + 1):
        pid = text_value(row[id_index]) if len(row) > id_index else ""
        label = text_value(row[cohort_index]) if len(row) > cohort_index else ""
        if not (pid or label):
            continue
        if not pid or pid in {".", ".."} or any(c in pid for c in "/\\\0"):
            raise ValueError(f"Invalid patient ID on roster row {line}: {pid!r}")
        if pid.casefold() in seen:
            raise ValueError(f"Duplicate patient ID on roster row {line}: {pid!r}")
        cohort = COHORT_ALIASES.get(label.casefold())
        if cohort is None:
            raise ValueError(f"Unknown cohort on roster row {line} for {pid}: {label!r}")
        seen.add(pid.casefold())
        cases.append((pid, cohort))
    if not cases:
        raise ValueError("Roster is empty")
    return cases


def read_roster(path: Path) -> list[tuple[str, str]]:
    if path.suffix.lower() == ".csv":
        data = path.read_bytes()
        try:
            content = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            content = data.decode("gb18030")
        return parse_roster_rows(csv.reader(io.StringIO(content, newline="")))
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        book = load_workbook(path, read_only=True, data_only=True)
        try:
            return parse_roster_rows(iter(book.active.values))
        finally:
            book.close()
    raise ValueError(f"Roster must be a CSV or XLSX: {path}")


def locate_sources(
    input_root: Path, pid: str, cohort: str
) -> tuple[str, dict[str, Path], Path]:
    base = input_root / COHORT_FOLDERS[cohort]
    matched = [folder for folder in base.iterdir() if folder.name.casefold() == pid.casefold() and folder.is_dir()]
    if len(matched) != 1:
        raise FileNotFoundError(f"Expected one native directory for {pid} under {base}, found {matched}")
    patient_dir = matched[0]
    images = {
        key: (patient_dir / f"{stem}.nii.gz").resolve()
        for key, stem in PHASE_STEMS.items()
    }
    roi = (patient_dir / "ROI(HBP).nii.gz").resolve()
    missing = [p.name for p in [*images.values(), roi] if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{pid} is missing native inputs: {', '.join(missing)}")
    return patient_dir.name, images, roi


def file_state(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_record(path: Path) -> dict:
    return {"path": str(path), "sha256": sha256_file(path)}


def geometry(img: sitk.Image) -> dict:
    return {
        "size_xyz": list(img.GetSize()),
        "spacing_xyz": list(img.GetSpacing()),
        "origin_xyz": list(img.GetOrigin()),
        "direction": list(img.GetDirection()),
    }


def read_scalar_3d(
    path: Path, *, source_hbp_roi: bool = False, selection: dict | None = None,
) -> sitk.Image:
    img = sitk.ReadImage(str(path), sitk.sitkFloat32)
    input_dimension = img.GetDimension()
    input_size = img.GetSize()
    selected_frame = None
    rule = "three_dimensional"
    if img.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f"Expected a scalar image: {path}")
    if input_dimension == 4:
        if input_size[3] == 1:
            selected_frame = 0
            rule = "singleton_final_axis"
        elif source_hbp_roi:
            frames = sitk.GetArrayViewFromImage(img)
            active_frames = []
            for index, frame in enumerate(frames):
                if not np.isfinite(frame).all() or frame.min() < 0:
                    raise ValueError(f"HBP ROI contains nonfinite or negative labels: {path}")
                if np.any(frame > 0):
                    active_frames.append(index)
            if len(active_frames) != 1:
                raise ValueError(
                    f"Expected exactly one nonempty frame in multi-frame HBP ROI: "
                    f"{path} (nonempty frames: {active_frames})"
                )
            selected_frame = active_frames[0]
            rule = "unique_nonempty_source_roi_frame"
        else:
            raise ValueError(f"Native MRI has a non-singleton fourth axis: {path} {input_size}")
        img = sitk.Extract(
            img, [*input_size[:3], 0], [0, 0, 0, selected_frame],
            sitk.ExtractImageFilter.DIRECTIONCOLLAPSETOSUBMATRIX,
        )
    elif input_dimension != 3:
        raise ValueError(f"Expected a scalar 3-D image: {path}")
    if not source_hbp_roi and min(img.GetSize()) < 2:
        raise ValueError(f"Singleton or empty image axis: {path} {img.GetSize()}")
    if not np.isfinite([*img.GetOrigin(), *img.GetSpacing(), *img.GetDirection()]).all():
        raise ValueError(f"Nonfinite physical grid: {path}")
    if min(img.GetSpacing()) <= 0 or abs(np.linalg.det(np.reshape(img.GetDirection(), (3, 3)))) < 1e-6:
        raise ValueError(f"Invalid physical grid: {path}")
    values = sitk.GetArrayViewFromImage(img)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite volume: {path}")
    if not source_hbp_roi and values.min() == values.max():
        raise ValueError(f"Constant volume: {path}")
    if selection is not None:
        selection.update(
            input_dimension=input_dimension, input_size=list(input_size),
            selected_frame_index=selected_frame, selection_rule=rule,
        )
    return img


def matching_grid(a: sitk.Image, b: sitk.Image, tolerance_mm: float = 0.05) -> bool:
    """Compare corresponding corners after any needed axis reorientation."""
    if a.GetSize() != b.GetSize():
        return False
    corners = itertools.product(*[(0, n - 1) for n in a.GetSize()])
    return all(
        math.dist(a.TransformIndexToPhysicalPoint(i), b.TransformIndexToPhysicalPoint(i))
        <= tolerance_mm
        for i in corners
    )


def hbp_mask_on_native_grid(
    raw_mask: sitk.Image, hbp: sitk.Image, *, qc: dict | None = None,
) -> sitk.Image:
    values = sitk.GetArrayViewFromImage(raw_mask)
    if not np.isfinite(values).all() or values.min() < 0:
        raise ValueError("HBP ROI contains nonfinite or negative labels")
    foreground = values > 0
    source_voxels = int(np.count_nonzero(foreground))
    if source_voxels == 0:
        raise ValueError("Source HBP ROI is empty")

    identity = sitk.Transform(3, sitk.sitkIdentity)
    projected = sitk.Resample(
        raw_mask > 0, hbp, identity, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8,
    )
    projected_voxels = int(np.count_nonzero(sitk.GetArrayViewFromImage(projected)))
    if projected_voxels == 0:
        raise ValueError("HBP ROI has no supported foreground on the native HBP grid")
    if qc is not None:
        hbp_support = sitk.Image(hbp.GetSize(), sitk.sitkUInt8)
        hbp_support.CopyInformation(hbp)
        hbp_support += 1
        source_support = sitk.Resample(
            hbp_support, raw_mask, identity, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8,
        )
        source_centers_inside = int(
            np.count_nonzero(sitk.GetArrayViewFromImage(source_support)[foreground])
        )
        orientation = sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines
        if orientation(raw_mask.GetDirection()) != orientation(hbp.GetDirection()):
            same_grid = matching_grid(sitk.DICOMOrient(raw_mask, "RAS"), sitk.DICOMOrient(hbp, "RAS"))
        else:
            same_grid = matching_grid(raw_mask, hbp)
        qc.update(
            method="physical_identity_nearest_neighbor",
            same_grid_within_0_05_mm=same_grid,
            source_geometry=geometry(raw_mask),
            projected_geometry=geometry(hbp),
            source_foreground_voxels=source_voxels,
            projected_foreground_voxels=projected_voxels,
            source_foreground_center_coverage=source_centers_inside / source_voxels,
        )
    return projected


def register_rigid(fixed: sitk.Image, moving: sitk.Image) -> tuple[sitk.Transform, dict]:
    """Use the existing preprocessing stage's geometry-initialized MI rigid fit."""
    initial = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.20, SEED)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0, minStep=1e-4, numberOfIterations=250, gradientMagnitudeTolerance=1e-8,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(initial, inPlace=False)
    tx = reg.Execute(fixed, moving)
    metric = float(reg.GetMetricValue())
    valid_points = int(reg.GetMetricNumberOfValidPoints())
    if not math.isfinite(metric) or valid_points == 0:
        raise ValueError("Registration returned no valid metric")
    return tx, {
        "method": "Euler3D_MattesMutualInformation",
        "metric_value": metric,
        "valid_points": valid_points,
        "optimizer_stop_condition": reg.GetOptimizerStopConditionDescription(),
        "iterations": int(reg.GetOptimizerIteration()),
    }


def candidate_coverage(
    mask: sitk.Image, registered: sitk.Image, moving: sitk.Image, tx: sitk.Transform,
) -> dict:
    locations = sitk.GetArrayViewFromImage(mask) > 0
    voxels = int(np.count_nonzero(locations))
    if not voxels or not matching_grid(mask, registered):
        raise ValueError("Empty candidate ROI or wrong HBP output geometry")

    # A sampled support mask distinguishes field-of-view loss from zero intensity.
    moving_support = sitk.Image(moving.GetSize(), sitk.sitkUInt8)
    moving_support.CopyInformation(moving)
    moving_support += 1
    support = sitk.Resample(
        moving_support, registered, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8,
    )
    covered = float(np.mean(sitk.GetArrayViewFromImage(support)[locations] > 0))
    values = sitk.GetArrayViewFromImage(registered)
    if not np.isfinite(values).all() or values.min() == values.max():
        raise ValueError("Registered image is nonfinite or constant on the HBP grid")
    roi_signal = values[locations]
    signal_fraction = float(np.mean(np.abs(roi_signal) > 1e-8))
    touches_border = any(
        bool(np.take(locations, edge, axis=axis).any())
        for axis in range(3) for edge in (0, -1)
    )
    flags = []
    if covered < 1.0:
        flags.append("incomplete_original_image_coverage")
    if signal_fraction == 0.0:
        flags.append("candidate_roi_has_no_nonzero_image_signal")
    if touches_border:
        flags.append("candidate_touches_hbp_grid_border")
    return {
        "candidate_voxels": voxels,
        "candidate_nonzero_signal_fraction": signal_fraction,
        "candidate_signal_std": float(np.std(roi_signal, dtype=np.float64)),
        "hbp_roi_covered_by_native_support_fraction": covered,
        "candidate_touches_hbp_grid_border": touches_border,
        "flags": flags,
    }


def write_json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def validate_existing(
    dest: Path, pid: str, cohort: str, feature_key: str,
    images: dict[str, Path], raw_roi: Path,
) -> None:
    existing = json.loads((dest / "registration.json").read_text(encoding="utf-8"))
    if (
        existing.get("schema_version") != SCHEMA_VERSION
        or existing.get("patient_id") != pid
        or existing.get("feature_key") != feature_key
        or existing.get("cohort") != cohort
        or existing.get("reference") != "hbp"
        or existing.get("output_space") != "hbp_native_grid"
        or set(existing.get("sequences", {})) != set(PHASE_STEMS)
        or existing.get("source_hbp_roi") != source_record(raw_roi)
        or not isinstance(existing.get("source_hbp_roi_selection"), dict)
        or not isinstance(existing.get("hbp_roi_projection"), dict)
    ):
        raise ValueError("Existing manifest disagrees with the requested registration inputs")
    for key, stem in PHASE_STEMS.items():
        sequence = existing["sequences"][key]
        expected_image = f"{stem}.nii.gz"
        expected_roi = f"roi_candidates/ROI({stem}).nii.gz"
        expected_transform = f"transforms/{key}.tfm"
        if (
            sequence.get("image_path") != str(images[key])
            or sequence.get("image_sha256") != sha256_file(images[key])
            or sequence.get("registered_image_path") != expected_image
            or sequence.get("registered_image_sha256") != sha256_file(dest / expected_image)
            or sequence.get("candidate_roi_path") != expected_roi
            or sequence.get("transform_path") != expected_transform
            or sequence.get("candidate_roi_sha256") != sha256_file(dest / expected_roi)
            or sequence.get("transform_sha256") != sha256_file(dest / expected_transform)
        ):
            raise ValueError(f"Existing registration source/artifacts have changed for {key}")


def build_case(
    stage: Path, pid: str, cohort: str, feature_key: str,
    images: dict[str, Path], raw_roi: Path,
) -> None:
    source_paths = [*images.values(), raw_roi]
    before = {path: file_state(path) for path in source_paths}
    fixed = read_scalar_3d(images["hbp"])
    fixed_ras = sitk.DICOMOrient(fixed, "RAS")
    roi_selection, roi_projection = {}, {}
    supplied_mask = read_scalar_3d(raw_roi, source_hbp_roi=True, selection=roi_selection)
    fixed_mask = hbp_mask_on_native_grid(supplied_mask, fixed, qc=roi_projection)

    (stage / "roi_candidates").mkdir()
    (stage / "transforms").mkdir()
    entries = {}
    for key, stem in PHASE_STEMS.items():
        try:
            if key == "hbp":
                moving = fixed
                aligned = fixed
                tx = sitk.Transform(3, sitk.sitkIdentity)
                fit = {"method": "identity"}
            else:
                moving = read_scalar_3d(images[key])
                moving_ras = sitk.DICOMOrient(moving, "RAS")
                tx, fit = register_rigid(fixed_ras, moving_ras)
                # SimpleITK samples the native moving image at tx(HBP point).
                aligned = sitk.Resample(moving_ras, fixed, tx, sitk.sitkLinear, 0., sitk.sitkFloat32)
            qc = candidate_coverage(fixed_mask, aligned, moving, tx)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"{stem}: {exc}") from exc

        aligned_path = f"{stem}.nii.gz"
        roi_path = f"roi_candidates/ROI({stem}).nii.gz"
        tx_path = f"transforms/{key}.tfm"
        sitk.WriteImage(aligned, str(stage / aligned_path), True)
        sitk.WriteImage(fixed_mask, str(stage / roi_path), True)
        sitk.WriteTransform(tx, str(stage / tx_path))
        entries[key] = {
            "image_path": str(images[key]),
            "image_sha256": sha256_file(images[key]),
            "registered_image_path": aligned_path,
            "registered_image_sha256": sha256_file(stage / aligned_path),
            "transform_path": tx_path,
            "transform_sha256": sha256_file(stage / tx_path),
            "candidate_roi_path": roi_path,
            "candidate_roi_sha256": sha256_file(stage / roi_path),
            "native_geometry": geometry(moving),
            "registration": fit,
            "coverage_qc": qc,
        }
    source_hbp_roi = source_record(raw_roi)
    if any(file_state(path) != old for path, old in before.items()):
        raise RuntimeError("A native source changed during registration; discarded staged results")
    write_json(stage / "registration.json", {
        "schema_version": SCHEMA_VERSION,
        "patient_id": pid,
        "feature_key": feature_key,
        "cohort": cohort,
        "reference": "hbp",
        "output_space": "hbp_native_grid",
        "reference_geometry": geometry(fixed),
        "source_hbp_roi": source_hbp_roi,
        "source_hbp_roi_selection": roi_selection,
        "hbp_roi_projection": roi_projection,
        "transform_direction": "hbp_fixed_physical_to_native_moving_physical",
        "candidate_roi_seed": "hbp_roi_on_reference_grid",
        "candidate_roi_review_required": True,
        "sequences": entries,
    })


def run_case(input_root: Path, output: Path, pid: str, cohort: str) -> tuple[str, Path]:
    feature_key, images, raw_roi = locate_sources(input_root, pid, cohort)
    cohort_dir = output / REGISTERED_FOLDERS[cohort]
    if cohort_dir.is_symlink():
        raise ValueError(f"Registration output cohort is a symbolic link: {cohort_dir}")
    cohort_dir.mkdir(exist_ok=True)
    dest = cohort_dir / feature_key
    if dest.is_symlink():
        raise ValueError(f"Registration output case is a symbolic link: {dest}")
    if os.path.lexists(dest):
        validate_existing(dest, pid, cohort, feature_key, images, raw_roi)
        return "skipped_verified", dest
    # A populated case becomes visible only after every required file is ready.
    with tempfile.TemporaryDirectory(prefix=f".registration-{feature_key}-", dir=cohort_dir) as tmp:
        stage = Path(tmp)
        build_case(stage, pid, cohort, feature_key, images, raw_roi)
        if os.path.lexists(dest):
            raise FileExistsError(f"Case destination appeared during registration: {dest}")
        stage.rename(dest)
    return "registered_candidates", dest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--patient", action="append", default=[], help="Select a roster ID (repeatable)")
    args = parser.parse_args()
    try:
        cases = read_roster(args.roster)
        selected = {v.strip().casefold() for v in args.patient}
        if selected:
            unknown = selected - {p.casefold() for p, _ in cases}
            if unknown:
                raise ValueError(f"Patient IDs not in roster: {', '.join(sorted(unknown))}")
            cases = [(pid, cohort) for pid, cohort in cases if pid.casefold() in selected]
        input_root = args.input_root.resolve()
        output = args.output_root.resolve()
        if output.is_relative_to(input_root):
            raise ValueError("Use a separate output directory outside the native image tree")
        output.mkdir(parents=True, exist_ok=True)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    results = []
    failed = 0
    for pid, cohort in cases:
        result = {"patient_id": pid, "cohort": cohort}
        try:
            result["status"], case_dir = run_case(input_root, output, pid, cohort)
            result["output_dir"] = str(case_dir)
            print(f"[{result['status']}] {cohort}/{pid}", flush=True)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            failed += 1
            result.update(status="failed", error=str(exc))
            print(f"[FAILED] {cohort}/{pid}: {exc}", flush=True)
        results.append(result)

    summary = output / "registration_summary.json"
    with tempfile.TemporaryDirectory(prefix=".registration-summary-", dir=output) as tmp:
        staged_summary = Path(tmp) / summary.name
        write_json(staged_summary, {"roster": str(args.roster.resolve()), "cases": results})
        staged_summary.replace(summary)
    print(f"Stage 1: {len(results) - failed} ready for ROI review, {failed} failed. Log: {summary}")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
