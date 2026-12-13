"""Validate classic MR DICOM and convert each selected phase to native NIfTI."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError
import SimpleITK as sitk


COHORT_DIRS = {name: name for name in ("internal", "external", "prospective")}
PHASE_NAMES = {
    "ap": "A", "pvp": "P", "tp": "T", "hbp": "HBP", "t1": "T1", "t2": "T2",
}
PHASE_ALIASES = {name.lower(): phase for phase, name in PHASE_NAMES.items()}
MR_IMAGE = "1.2.840.10008.5.1.4.1.1.4"
MR_IMAGE_CLASSES = {MR_IMAGE, f"{MR_IMAGE}.1", f"{MR_IMAGE}.4"}
HEADER_TAGS = [
    "SOPClassUID", "SOPInstanceUID", "SeriesInstanceUID", "StudyInstanceUID",
    "FrameOfReferenceUID", "Modality", "Rows", "Columns", "PixelSpacing",
    "ImageOrientationPatient", "ImagePositionPatient", "TemporalPositionIdentifier",
    "NumberOfFrames",
]
REQUIRED_COLUMNS = {"patient_id", "cohort", "phase", "dicom_dir"}


def manifest_rows(path, patients):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED_COLUMNS.issubset(reader.fieldnames or []):
            missing = ", ".join(sorted(REQUIRED_COLUMNS - set(reader.fieldnames or [])))
            raise ValueError(f"Missing manifest columns: {missing}")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Manifest has duplicate column names")
        rows = []
        for line_number, raw in enumerate(reader, 2):
            if None in raw:
                raise ValueError(f"Manifest line {line_number} has extra cells")
            row = {key: (value or "").strip() for key, value in raw.items()}
            if not patients or row["patient_id"] in patients:
                rows.append((line_number, row))
    missing_patients = patients - {row["patient_id"] for _, row in rows}
    if missing_patients:
        raise ValueError(f"Patients absent from manifest: {', '.join(sorted(missing_patients))}")
    if not rows:
        raise ValueError("No phase rows selected")
    return rows


def optional_integer(row, key, minimum):
    value = row.get(key, "")
    if not value:
        return None
    try:
        number = int(value)
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer >= {minimum}") from exc
    if number < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return number


def series_headers(directory):
    """Scan nested paths, including valid DICOMs without a DICOM filename suffix."""
    if not directory.is_dir():
        raise ValueError(f"DICOM directory does not exist: {directory}")
    series = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        try:
            try:
                header = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=HEADER_TAGS)
            except InvalidDicomError:
                header = pydicom.dcmread(
                    path, force=True, stop_before_pixels=True, specific_tags=HEADER_TAGS
                )
        except (OSError, ValueError, EOFError) as exc:
            if path.suffix.lower() in {".dcm", ".dicom", ".ima", ".mr"}:
                raise ValueError(f"Cannot read DICOM header: {path.name}") from exc
            continue
        sop_class = str(header.get("SOPClassUID", ""))
        if sop_class not in MR_IMAGE_CLASSES:
            if header.get("Modality") != "MR" or not header.get("Rows"):
                continue
        uid = str(header.get("SeriesInstanceUID", ""))
        if not uid or not header.get("SOPInstanceUID"):
            raise ValueError(f"Missing SeriesInstanceUID or SOPInstanceUID: {path.name}")
        series.setdefault(uid, []).append((path, header))
    return series


def checked_array(header, name, length, path):
    try:
        values = np.asarray(header.get(name), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name}: {path.name}") from exc
    if values.shape != (length,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid {name}: {path.name}")
    return values


def select_stack(row, series):
    uid = row.get("series_uid", "")
    if not series:
        raise ValueError("No readable DICOM MRI image series")
    if uid:
        if uid not in series:
            raise ValueError(f"series_uid {uid} not found in DICOM directory")
    elif len(series) == 1:
        uid = next(iter(series))
    else:
        raise ValueError(f"Multiple DICOM MRI series; set series_uid from {', '.join(series)}")
    images = series[uid]
    temporal = optional_integer(row, "temporal_position", 1)
    volume = optional_integer(row, "volume_index", 0)
    if temporal is not None and volume is not None:
        raise ValueError("temporal_position and volume_index are mutually exclusive")

    sops = set()
    timed = []
    for path, header in images:
        if str(header.get("SOPClassUID", "")) != MR_IMAGE or int(header.get("NumberOfFrames", 1)) != 1:
            raise ValueError(f"Unsupported enhanced or multiframe DICOM MRI: {path.name}")
        sop = str(header.SOPInstanceUID)
        if sop in sops:
            raise ValueError(f"Duplicate SOPInstanceUID: {path.name}")
        sops.add(sop)
        position = header.get("TemporalPositionIdentifier")
        if position not in (None, ""):
            position = int(position)
        else:
            position = None
        timed.append((path, header, position))

    available_temporal = sorted({position for _, _, position in timed if position is not None})
    if temporal is not None:
        images = [(path, header) for path, header, position in timed if position == temporal]
        if not images:
            raise ValueError(f"temporal_position {temporal} not found; available: {available_temporal}")
    elif volume is None and len(available_temporal) > 1:
        raise ValueError(f"ambiguous DICOM temporal stack; set temporal_position from {available_temporal}")
    return uid, images, temporal, volume


def stack_geometry(images, multiple_volumes, expected_slices):
    first_path, first_header = images[0]
    first_iop = checked_array(first_header, "ImageOrientationPatient", 6, first_path)
    first_spacing = checked_array(first_header, "PixelSpacing", 2, first_path)
    shape = (int(first_header.Columns), int(first_header.Rows))
    normal = np.cross(first_iop[:3], first_iop[3:])
    if (
        min(shape) < 1 or np.any(first_spacing <= 0)
        or not np.isclose(np.linalg.norm(first_iop[:3]), 1, atol=1e-4)
        or not np.isclose(np.linalg.norm(first_iop[3:]), 1, atol=1e-4)
        or not np.isclose(np.linalg.norm(normal), 1, atol=1e-4)
        or abs(np.dot(first_iop[:3], first_iop[3:])) > 1e-4
    ):
        raise ValueError(f"Invalid DICOM image geometry: {first_path.name}")
    normal /= np.linalg.norm(normal)

    positioned = []
    for path, header in images:
        iop = checked_array(header, "ImageOrientationPatient", 6, path)
        spacing = checked_array(header, "PixelSpacing", 2, path)
        ipp = checked_array(header, "ImagePositionPatient", 3, path)
        if (
            (int(header.Columns), int(header.Rows)) != shape
            or not np.allclose(iop, first_iop, atol=1e-4, rtol=0)
            or not np.allclose(spacing, first_spacing, atol=1e-4, rtol=0)
        ):
            raise ValueError(f"Inconsistent DICOM image geometry: {path.name}")
        if any(
            header.get(field) != first_header.get(field)
            for field in ("StudyInstanceUID", "FrameOfReferenceUID")
        ):
            raise ValueError(f"Inconsistent study or frame of reference: {path.name}")
        positioned.append((float(np.dot(ipp, normal)), path, ipp))
    positioned.sort(key=lambda item: item[0])
    coordinates, repetitions = [], []
    first_coord, _, first_ipp = positioned[0]
    for coord, path, ipp in positioned:
        if np.linalg.norm(ipp - first_ipp - (coord - first_coord) * normal) > 0.1:
            raise ValueError(f"Inconsistent in-plane slice position: {path.name}")
        if not coordinates or coord - coordinates[-1] > 1e-3:
            coordinates.append(coord)
            repetitions.append(0)
        repetitions[-1] += 1
    if len(coordinates) < 2:
        raise ValueError("At least two distinct slice positions are required")
    if len(set(repetitions)) != 1:
        raise ValueError("ambiguous or incomplete volumes: per-position slice counts vary")
    volumes = repetitions[0]
    if volumes > 1 and not multiple_volumes:
        raise ValueError("ambiguous repeated slice positions; set temporal_position or volume_index")
    if multiple_volumes and volumes < 2:
        raise ValueError("volume_index requires at least two complete volumes")
    if expected_slices is not None and len(coordinates) != expected_slices:
        raise ValueError(f"expected_slices={expected_slices}, found {len(coordinates)}")
    diffs = np.diff(coordinates)
    slice_spacing = float(np.median(diffs))
    if not np.allclose(diffs, slice_spacing, atol=max(0.05, slice_spacing * 0.05), rtol=0):
        raise ValueError(f"Inconsistent slice spacing (mm): {np.round(diffs, 4).tolist()}")
    size = (*shape, len(coordinates))
    spacing = (*first_spacing[::-1].tolist(), slice_spacing)
    return [path for _, path, _ in positioned], size, spacing, volumes


def validate_pixel_data(paths):
    for path in paths:
        try:
            data = pydicom.dcmread(path, force=True)
            content = data.PixelData
            if not content or int(data.SamplesPerPixel) != 1:
                raise ValueError("Empty or non-scalar pixel payload")
            transfer = data.file_meta.get("TransferSyntaxUID")
            if transfer is None or not transfer.is_compressed:
                size = (int(data.Rows) * int(data.Columns) * int(data.BitsAllocated) + 7) // 8
                if len(content) != size + size % 2:
                    raise ValueError(f"Expected {size + size % 2} bytes, found {len(content)}")
        except (AttributeError, OSError, TypeError, ValueError, EOFError) as exc:
            raise ValueError(f"Invalid PixelData in {path.name}: {exc}") from exc


def decode_stack(paths):
    reader = sitk.ImageSeriesReader()
    reader.SetImageIO("GDCMImageIO")
    reader.SetFileNames([str(path) for path in paths])
    return reader.Execute()


def decode_indexed_volume(paths, volume_index, num_volumes):
    if volume_index >= num_volumes:
        raise ValueError(f"volume_index {volume_index} exceeds last volume {num_volumes - 1}")
    executable = shutil.which("dcm2niix")
    if executable is None:
        executable = Path(os.sys.executable).with_name("dcm2niix")
        if not executable.is_file():
            raise ValueError("dcm2niix is required for volume_index")
    with tempfile.TemporaryDirectory(prefix="dicom-volume-") as workspace:
        root = Path(workspace)
        source, output = root / "source", root / "output"
        source.mkdir()
        output.mkdir()
        for index, path in enumerate(paths):
            shutil.copyfile(path, source / f"{index:06d}.dcm")
        result = subprocess.run(
            [str(executable), "-b", "n", "-z", "y", "-m", "y", "-f", "volume",
             "-o", str(output), str(source)],
            capture_output=True, text=True, check=False,
        )
        images = list(output.glob("*.nii.gz"))
        if result.returncode != 0 or len(images) != 1:
            raise ValueError(f"dcm2niix did not produce one 4D NIfTI (exit={result.returncode}, outputs={len(images)})")
        image = sitk.ReadImage(str(images[0]))
        if image.GetDimension() != 4 or image.GetSize()[3] != num_volumes:
            raise ValueError("dcm2niix output does not match the expected 4D volume count")
        return sitk.Extract(
            image, [*image.GetSize()[:3], 0], [0, 0, 0, volume_index],
            sitk.ExtractImageFilter.DIRECTIONCOLLAPSETOSUBMATRIX,
        )


def check_volume(image, size, spacing, indexed):
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Decoded image is not scalar 3D")
    actual_size = image.GetSize()
    if min(actual_size) < 2:
        raise ValueError("Decoded image has a singleton or empty axis")
    actual_spacing = image.GetSpacing()
    if indexed:
        actual_size, size = sorted(actual_size), sorted(size)
        actual_spacing, spacing = sorted(actual_spacing), sorted(spacing)
    if actual_size != size or not np.allclose(actual_spacing, spacing, atol=0.05, rtol=0.01):
        raise ValueError(
            f"Decoded geometry differs from DICOM (size={image.GetSize()}, spacing={image.GetSpacing()})"
        )
    voxels = sitk.GetArrayViewFromImage(image)
    if not np.isfinite(voxels).all():
        raise ValueError("Decoded image contains nonfinite voxels")
    if voxels.min() == voxels.max():
        raise ValueError("Decoded image has constant intensity")


def write_nifti(image, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".nii.gz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        sitk.WriteImage(image, str(temporary), useCompression=True)
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def run_phase(row, source, output, check_only):
    if not check_only and (output.exists() or output.is_symlink()):
        raise ValueError(f"Output already exists: {output}")
    expected = optional_integer(row, "expected_slices", 1)
    uid, images, temporal, volume_index = select_stack(row, series_headers(source))
    paths, size, spacing, num_volumes = stack_geometry(images, volume_index is not None, expected)
    validate_pixel_data(paths)
    if volume_index is None:
        image = decode_stack(paths)
    else:
        image = decode_indexed_volume(paths, volume_index, num_volumes)
    check_volume(image, size, spacing, volume_index is not None)
    if not check_only:
        write_nifti(image, output)
    return {
        "series_uid": uid,
        "temporal_position": temporal,
        "volume_index": volume_index,
        "dicom_instances": len(paths),
        "slices": size[2],
        "size_xyz": image.GetSize(),
        "spacing_xyz_mm": image.GetSpacing(),
    }


def write_summary(root, report):
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=root, suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, root / "dicom_conversion_summary.json")
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="CSV mapping each patient phase to DICOM")
    parser.add_argument("--output-root", type=Path, required=True, help="Root for NIfTI files and the JSON report")
    parser.add_argument("--check-only", action="store_true", help="Decode and check inputs without saving NIfTI")
    parser.add_argument("--patient", action="append", default=[], help="Patient ID filter; may be repeated")
    args = parser.parse_args(argv)
    manifest = args.manifest.resolve()
    root = args.output_root.resolve()
    try:
        rows = manifest_rows(manifest, set(args.patient))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    results, failures = [], []
    destinations = {}
    for line_number, row in rows:
        phase = row["phase"].lower()
        phase = PHASE_ALIASES.get(phase, phase)
        key = (row["patient_id"].casefold(), row["cohort"].lower(), phase)
        destinations.setdefault(key, []).append(line_number)
    for line_number, row in rows:
        patient, cohort, phase = row["patient_id"], row["cohort"].lower(), row["phase"].lower()
        phase = PHASE_ALIASES.get(phase, phase)
        entry = {"line": line_number, "patient_id": patient, "cohort": cohort, "phase": phase}
        try:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", patient):
                raise ValueError("Invalid patient_id")
            if cohort not in COHORT_DIRS:
                raise ValueError(f"Invalid cohort: {cohort}")
            if phase not in PHASE_NAMES:
                raise ValueError(f"Invalid phase: {row['phase']}")
            key = (patient.casefold(), cohort, phase)
            if len(destinations[key]) > 1:
                raise ValueError(f"Duplicate patient/cohort/phase on manifest lines {destinations[key]}")
            if not row["dicom_dir"]:
                raise ValueError("Empty dicom_dir")
            source = (manifest.parent / row["dicom_dir"]).resolve()
            output = root / COHORT_DIRS[cohort] / patient / f"{PHASE_NAMES[phase]}.nii.gz"
            entry["dicom_dir"] = str(source)
            entry["output_path"] = None if args.check_only else str(output)
            entry.update(run_phase(row, source, output, args.check_only))
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            entry["error"] = str(exc)
            failures.append(entry)
            print(f"FAIL {patient} {phase}: {exc}")
        else:
            results.append(entry)
            print(f"OK {patient} {phase}: {entry['slices']} slices")
    report = {
        "manifest": str(manifest),
        "check_only": args.check_only,
        "counts": {"requested": len(rows), "ok": len(results), "failed": len(failures)},
        "results": results,
        "failures": failures,
    }
    write_summary(root, report)
    print(f"Summary: {root / 'dicom_conversion_summary.json'}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
