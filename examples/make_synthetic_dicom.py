"""Create a deterministic six-phase synthetic MRI DICOM workflow fixture."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import SimpleITK as sitk
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage


CASE_ID = "case001"
COHORT = "internal"
PHASES = ("A", "P", "T", "HBP", "T1", "T2")
SIZE = 36


def uid(name: str) -> str:
    return f"2.25.{uuid5(NAMESPACE_URL, 'ssrm-mvi-synthetic-mri-fixture-v1/' + name).int}"


def write_slice(
    path: Path,
    pixels: np.ndarray,
    phase: str,
    series_number: int,
    index: int,
) -> None:
    sop_uid = uid(f"{phase}/{index}")
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = sop_uid

    image = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
    image.SOPClassUID = MRImageStorage
    image.SOPInstanceUID = sop_uid
    image.Modality = "MR"
    image.PatientID = CASE_ID
    image.StudyInstanceUID = uid("study")
    image.FrameOfReferenceUID = uid("frame")
    image.SeriesInstanceUID = uid(phase)
    image.SeriesNumber = series_number
    image.SeriesDescription = f"Synthetic {phase}"
    image.InstanceNumber = index + 1
    image.Rows, image.Columns = pixels.shape
    image.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    image.ImagePositionPatient = [0, 0, index]
    image.PixelSpacing = [1, 1]
    image.SliceThickness = 1
    image.SpacingBetweenSlices = 1
    image.SamplesPerPixel = 1
    image.PhotometricInterpretation = "MONOCHROME2"
    image.BitsAllocated = 16
    image.BitsStored = 16
    image.HighBit = 15
    image.PixelRepresentation = 0
    image.PixelData = pixels.astype("<u2", copy=False).tobytes()
    image.save_as(path, enforce_file_format=True)


def generate_fixture(directory: Path) -> None:
    z, y, x = np.indices((SIZE, SIZE, SIZE), dtype=np.float32)
    lesion_distance = (z - 15) ** 2 + (y - 17) ** 2 + (x - 20) ** 2
    second_landmark = (z - 22) ** 2 + (y - 11) ** 2 + (x - 12) ** 2
    anatomy = 20 + 1000 * np.exp(-lesion_distance / 135)
    anatomy += 490 * np.exp(-second_landmark / 40) + 3 * x + 2 * y
    local_contrast = np.exp(-lesion_distance / 48)

    series_rows = []
    for series_number, phase in enumerate(PHASES, start=1):
        relative = Path("dicom") / phase
        folder = directory / relative
        folder.mkdir(parents=True)
        # Preserve the shared geometry while varying contrast across phases.
        volume = (anatomy + 12 * series_number * local_contrast).astype(np.uint16)
        for index, pixels in enumerate(volume):
            write_slice(folder / f"{index:03d}.dcm", pixels, phase, series_number, index)
        series_rows.append((CASE_ID, COHORT, phase, relative.as_posix(), SIZE))

    with (directory / "dicom_series.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("patient_id", "cohort", "phase", "dicom_dir", "expected_slices"))
        writer.writerows(series_rows)

    with (directory / "roster.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("patient_id", "cohort"))
        writer.writerow((CASE_ID, COHORT))

    mask = sitk.GetImageFromArray((lesion_distance < 36).astype(np.uint8))
    mask.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(mask, str(directory / "native_hbp_roi.nii.gz"))
    (directory / "SYNTHETIC.txt").write_text(
        "Generated MRI phantom for software verification.\n"
        "Use native_hbp_roi.nii.gz as ROI(HBP).nii.gz after DICOM conversion.\n"
        "For this controlled phantom, use the six registered candidate masks as\n"
        "simulated reviewed masks. Real studies require phase-specific human review.\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the synthetic fixture")
    args = parser.parse_args()
    parent = args.output_dir.parent.resolve()
    destination = parent / args.output_dir.name
    if not parent.is_dir():
        parser.error(f"Output parent directory is missing: {parent}")
    if destination.exists() or destination.is_symlink():
        parser.error(f"Output directory already exists: {destination}")

    with TemporaryDirectory(prefix=".synthetic-dicom-", dir=parent) as temporary:
        staging = Path(temporary)
        generate_fixture(staging)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Output directory appeared while generating the fixture: {destination}")
        staging.rename(destination)
    print(f"Generated six synthetic MRI series in {destination}")


if __name__ == "__main__":
    main()
