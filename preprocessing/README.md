# MRI preprocessing and MARS features

The workflow accepts six MRI sequences per subject and a reviewed HBP lesion mask. The phase keys used by the classifier are `ap`, `pvp`, `tp`, `hbp`, `t1`, `t2`. The corresponding file names are `A.nii.gz`, `P.nii.gz`, `T.nii.gz`, `HBP.nii.gz`, `T1.nii.gz` and `T2.nii.gz`. The examples use the synthetic identifier `case001`. Use your own local workspace and keep images, ROIs, manifests and generated feature files there.

To run all three preprocessing stages and the released classifier together, see the [synthetic DICOM smoke test](#synthetic-dicom-smoke-test).

## Environment

Python 3.10 and the versions in [requirements.txt](requirements.txt) match the development environment for this pipeline. Install a PyTorch build suitable for your CPU or CUDA version. `dcm2niix` is additionally required when using `volume_index` to select a volume from a multiphase DICOM series. [dcm2niix installation and citation](https://github.com/rordenlab/dcm2niix#install).

```bash
python -m pip install -r preprocessing/requirements.txt
RUN=./local_run
mkdir -p "$RUN"
```

## 1. Inspect DICOM and convert to native NIfTI

Create `$RUN/dicom_series.csv` with one row per subject and phase. Point each row to the directory for that phase or specify the series explicitly when the directory contains several. The paths may be absolute or relative to the manifest.

```csv
patient_id,cohort,phase,dicom_dir,series_uid,temporal_position,volume_index,expected_slices
case001,internal,HBP,./dicom/case001/hbp,,,,
```

Add analogous rows for A, P, T, T1 and T2. The cohort names are `internal`, `external` and `prospective`. Use `series_uid` to resolve multiple series, `temporal_position` (one-based DICOM tag) or `volume_index` (zero-based) to select a multiphase volume, and `expected_slices` when known. Enhanced multiframe MR must first be converted to the supported classic single-frame representation or supplied as native NIfTI.

```bash
python preprocessing/dicom_to_nifti.py --manifest "$RUN/dicom_series.csv" \
  --output-root "$RUN/native" --check-only
python preprocessing/dicom_to_nifti.py --manifest "$RUN/dicom_series.csv" \
  --output-root "$RUN/native"
```

Read `$RUN/native/dicom_conversion_summary.json` for series selection, slice position, spacing and pixel decoding results. The native images are written under `native/<cohort>/<case_id>/`. Existing native NIfTI can start at step 2 with the same directory layout. Prepare a binary HBP lesion mask in the native HBP physical space and save it as `ROI(HBP).nii.gz` next to `HBP.nii.gz`.

## 2. Register to HBP and review each phase ROI

Create `$RUN/roster.csv`, listing each registered subject once.

```csv
patient_id,cohort
case001,internal
```

```bash
python preprocessing/register.py --roster "$RUN/roster.csv" \
  --input-root "$RUN/native" --output-root "$RUN/registered"
```

The script aligns A, P, T, T1 and T2 to the fixed HBP image with a geometry-initialized rigid transform, then writes all six images on the native HBP physical grid. The estimated transforms, source and output checksums, coverage and QC records are in `registered/<cohort>/<case_id>/registration.json` and the accompanying `transforms/` folder. Review the batch status in `registered/registration_summary.json`.

Open each registered phase with its candidate in `roi_candidates/`. Each candidate starts from the HBP lesion mask. Inspect alignment, coverage and lesion boundaries on the corresponding phase, then save the confirmed or corrected binary mask to `reviewed/<cohort>/<case_id>/ROI(<phase>).nii.gz`. Keep HBP physical coordinates and the matching case ID for all six reviewed masks.

## 3. Obtain MARS / PRISM and extract features

The frozen encoder uses the MARS/PRISM checkpoint referenced by Zelin Qiu et al. The release package records the exact locally verified checkpoint identity and provides the authors’ download instructions. Download the checkpoint from the upstream repository's **Download the pre-trained weights** section and set the local path below. [Qiu et al., arXiv:2508.07165v2](https://arxiv.org/abs/2508.07165v2) · [Official MARS repository](https://github.com/zqiuak/MARS#download-the-pre-trained-weights) · [Authors' checkpoint link](https://drive.google.com/file/d/1__lWJfBaCSQqkyPvxpQqK-MWH_d__bWz/view).

| Artifact | Value used |
|---|---|
| Local checkpoint name | `PRISM.pt` |
| Size | 82,121,520 bytes |
| SHA-256 | `88388a59d92935a15d30bd41c0e9dbece99ba78db73cb374d44290fd6566ccc3` |
| Encoder | MONAI 1.3.0 SwinTransformer, 3D, `use_v2=True`, one input channel, embedding width 48 |
| Blocks | Patch size 2³, window size 7³, depths 2/2/2/2, attention heads 3/6/12/24 |
| Stage output widths | 48, 96, 192, 384, 768, concatenated to 1,488 dimensions |

Use the checksum to pin the exact feature source. The upstream download URL is supplied by the authors. Its remote payload may depend on access and update status.

```bash
MARS_CHECKPOINT=/path/to/PRISM.pt
sha256sum "$MARS_CHECKPOINT"

python preprocessing/extract_mars.py --registered-root "$RUN/registered" \
  --reviewed-roi-root "$RUN/reviewed" --output-root "$RUN/features" \
  --mars-checkpoint "$MARS_CHECKPOINT" --device cuda:0
```

The extractor uses a shared RAS HBP-derived 1 mm grid, linear interpolation for images and nearest-neighbor interpolation for masks. It computes the z-score from the whole resampled phase's finite nonzero voxels. It crops the phase ROI bounding box with a 5 mm margin per side, then center-pads or tiles to 96³ voxels. For each patch it concatenates the global average pooled outputs of five Swin stages and takes the mean across patches. CUDA uses float16 autocast, and CPU uses float32. See `run_summary.json` for failed inputs and the saved provenance in each feature file.

One `.pt` per case is written to `features/main/` for internal and external cohorts, or `features/prospective/` for the prospective cohort. Each file contains the six `sequences.<phase>.local_global_feat` tensors with shape `[1, 1488]` for the downstream ensemble. Identifiers assigned in the roster and prepared directory names should agree. The feature archives and QC logs record local data paths.

## Synthetic DICOM smoke test

Run these commands from the repository root. They use generated DICOM and a known synthetic mask. Real images require the phase-specific ROI review described above.

Install the preprocessing dependencies in a fresh Python 3.10 environment.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install . -r preprocessing/requirements.txt "scikit-learn==1.7.2" "safetensors==0.8.0"
```

Download the [model bundle](https://huggingface.co/Gary-HJY/LiverMVI-StaticTemporal) and the MARS checkpoint. Set `SSRM_MVI_BUNDLE` or `MARS_CHECKPOINT` if they are stored outside the sibling paths below. Set `MARS_DEVICE=cpu` for CPU feature extraction. The commands write one prediction to `predictions.csv`.

```bash
set -euo pipefail
RUN="${RUN:-$(mktemp -d)}"
SSRM_MVI_BUNDLE="${SSRM_MVI_BUNDLE:-../huggingface}"
MARS_CHECKPOINT="${MARS_CHECKPOINT:-../upstream_assets/PRISM.pt}"
MARS_DEVICE="${MARS_DEVICE:-cuda:0}"

(cd "$SSRM_MVI_BUNDLE" && sha256sum -c SHA256SUMS.txt)
printf '%s  %s\n' \
  '88388a59d92935a15d30bd41c0e9dbece99ba78db73cb374d44290fd6566ccc3' \
  "$MARS_CHECKPOINT" | sha256sum -c -

python examples/make_synthetic_dicom.py --output-dir "$RUN/phantom"
python preprocessing/dicom_to_nifti.py \
  --manifest "$RUN/phantom/dicom_series.csv" --output-root "$RUN/native" --check-only
python preprocessing/dicom_to_nifti.py \
  --manifest "$RUN/phantom/dicom_series.csv" --output-root "$RUN/native"
cp "$RUN/phantom/native_hbp_roi.nii.gz" "$RUN/native/internal/case001/ROI(HBP).nii.gz"

python preprocessing/register.py --roster "$RUN/phantom/roster.csv" \
  --input-root "$RUN/native" --output-root "$RUN/registered"

# The phantom uses a known synthetic lesion. Copy these six QA candidates only
# for this synthetic demo. For real images, use the individually reviewed ROIs.
mkdir -p "$RUN/reviewed/internal/case001"
cp "$RUN/registered/internal/case001/roi_candidates/"*.nii.gz "$RUN/reviewed/internal/case001/"

python preprocessing/extract_mars.py --registered-root "$RUN/registered" \
  --reviewed-roi-root "$RUN/reviewed" --output-root "$RUN/features" \
  --mars-checkpoint "$MARS_CHECKPOINT" --device "$MARS_DEVICE"
python -m ssrm_mvi.predict --bundle "$SSRM_MVI_BUNDLE" \
  --features "$RUN/features/main/case001.pt" --output "$RUN/predictions.csv" --device cpu
cat "$RUN/predictions.csv"
```

## References

- Zelin Qiu et al. (2025). *Large-scale Multi-sequence Pretraining for Generalizable MRI Analysis in Versatile Clinical Applications*. [Paper](https://arxiv.org/abs/2508.07165v2) · [Code](https://github.com/zqiuak/MARS).
- M. Jorge Cardoso et al. (2022). *MONAI: An open-source framework for deep learning in healthcare*. [Paper](https://arxiv.org/abs/2211.02701) · [MONAI citations](https://project-monai.github.io/cite.html).
- Bradley C. Lowekamp et al. (2013). *The Design of SimpleITK*. [DOI](https://doi.org/10.3389/fninf.2013.00045).
- Xiangrui Li et al. (2016). *The first step for neuroimaging data analysis: DICOM to NIfTI conversion*. [DOI](https://doi.org/10.1016/j.jneumeth.2016.03.001).
- pydicom supports DICOM header inspection and pixel decoding. [pydicom documentation](https://pydicom.github.io/pydicom/stable/).
