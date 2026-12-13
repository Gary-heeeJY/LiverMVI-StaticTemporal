# LiverMVI-StaticTemporal

**Static and temporal liver MRI features for microvascular invasion prediction**


A research implementation for binary prediction of microvascular invasion (MVI) from six liver MRI sequences. The static branch summarizes the individual sequences. The temporal branch encodes seven directed enhancement relations with the projected feature difference and element-wise product. The prediction head fuses both branches. See [model.py](src/ssrm_mvi/model.py).

The [LiverMVI-StaticTemporal model bundle](https://huggingface.co/Gary-HJY/MVI_Prediction) contains the five checkpoints, fold-specific normalizers, and the out-of-fold threshold for the B restored-label release.

## Install

Use Python 3.10 or later with PyTorch. The validated downstream environment used Python 3.10, PyTorch 2.5.1, NumPy 2.2.6, scikit-learn 1.7.2, and safetensors 0.8.0.

```bash
python -m pip install -e .
```

## Train and predict with synthetic features

Run these commands from this directory. The demo creates 20 generated cases and uses one epoch per fold on CPU.

```bash
python examples/make_synthetic.py --output-dir demo
python scripts/make_folds.py \
  --manifest demo/manifest.csv --output-dir demo/folds --split-seed 16384
python -m ssrm_mvi.train \
  --manifest demo/manifest.csv --splits demo/folds --output-dir demo/bundle \
  --split-seed 16384 --train-seed 262144 --epochs 1 --batch-size 4 --device cpu
python -m ssrm_mvi.predict \
  --bundle demo/bundle --features demo/features/*.npz \
  --output demo/predictions.csv --device cpu
```

To use the released **05 Static + Temporal** ensemble trained on restored-label cohort B, set `--bundle` to the model directory containing `config.json` and all five fold folders. The examples below use `../huggingface`. Prediction takes features without labels and writes a probability and a binary class for each input.

## End-to-end synthetic DICOM smoke test

Run from this repository's root in a separate Python 3.10 environment. Install the verified dependency versions, including `einops` from the preprocessing requirements.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install . -r preprocessing/requirements.txt "scikit-learn==1.7.2" "safetensors==0.8.0"
```

Provide the restored-label B five-fold bundle (split seed `16384`) and the MARS `PRISM.pt` described in [preprocessing](preprocessing/README.md). The defaults expect these in the sibling paths `../huggingface` and `../upstream_assets/PRISM.pt`. Set `SSRM_MVI_BUNDLE` and `MARS_CHECKPOINT` to use other local paths. The command uses CUDA for MARS and CPU for the classifier. Set `MARS_DEVICE=cpu` for a CPU run.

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

This makes 216 synthetic DICOM slices, converts and registers six phases, and extracts six `[1, 1488]` feature arrays. The final `predictions.csv` contains one MVI score and one class. The sample exercises the workflow with a known synthetic lesion. Clinical data follow the phase-specific ROI review in the preprocessing instructions. The released B ensemble returned probability `0.1379235834` and class `0` on the validated synthetic input.

## Feature and manifest formats

- Each file contains six MARS features keyed by `ap`, `pvp`, `tp`, `hbp`, `t1` (pre-contrast) and `t2`. Each is a float array of shape `[1, 1488]` using all five MARS stages. Optional additional rows contribute to normalization during training; the model reads the first row. All six sequences must be present.
- Use `.npz` with the sequence names as array keys, or the `.pt` tensor dictionary produced by [the preprocessing workflow](preprocessing/README.md). The PyTorch reader uses `weights_only=True` and reads `local_global_feat` for each sequence.
- Training expects a CSV with `case_id,label,feature_path`. Labels are `0` (MVI negative) and `1` (MVI positive). Relative feature paths are resolved from the manifest directory. Pass a directory containing `fold_0.csv` through `fold_4.csv`, each with `train` and `val` case ID columns. The development manifest must contain exactly the development cases.
- Optionally pass a disjoint labelled `--holdout-manifest` with the same columns to score an internal holdout. For external and prospective inference, call `predict` with the exported model and the appropriate features.

## Reproduce the training procedure

Use the reviewed phase-specific ROIs and the MARS checkpoint recorded in [preprocessing](preprocessing/README.md) to prepare features. Reserve the prospective evaluation cohort before constructing five folds on the retrospective development pool. `scripts/make_folds.py` makes MVI-stratified folds in the input row order. The released bundle uses the frozen restored-label B cohort with split seed `16384` and train seed `262144`. Reproducing the fitted weights requires the same ordered folds, restored labels, and input features.

### Released ensemble and evaluation

The restored-label B cohort pools 272 internal and 180 external retrospective cases for development, totaling 452 cases (161 MVI-positive and 291 MVI-negative). This label version restores the 26 MVI values recorded in the study's label audit. The separate prospective test set contains 42 cases (14 MVI-positive and 28 MVI-negative). The five released fold models use the shared out-of-fold decision threshold `0.4217219948768616`.

| Prospective performance | AUROC | Accuracy |
|---|---:|---:|
| Released five-fold ensemble (split seed 16384) | 0.7092 | 66.67% |
| Across 20 prespecified splits (mean ± SD) | 0.7295 ± 0.0186 | 70.24% ± 2.50% |

The original configuration uses 50 epochs, batch size 16, AdamW with learning rate `1e-4` and weight decay `0.005`, and per-fold positive-class weighting. The training loader drops incomplete batches. Each fold fits its own feature standardizer and retains the earliest checkpoint with the highest validation AUC. The pooled out-of-fold scores define the threshold by balanced accuracy, then F1, sensitivity and proximity to 0.5. Inference applies each fold's standardizer and averages the five sigmoid probabilities before thresholding.

## MRI workflow and citations

The [preprocessing workflow](preprocessing/README.md) describes DICOM conversion, HBP-space rigid registration, review of phase-specific ROIs, and extraction with the frozen MARS encoder. It includes the checkpoint fingerprint and upstream weight source.

- Qiu et al. *Large-scale multi-sequence pretraining for generalizable MRI analysis in versatile clinical applications*. Nature Biomedical Engineering, 2026. [Article](https://www.nature.com/articles/s41551-026-01740-5) · [MARS source and weights](https://github.com/zqiuak/MARS#download-the-pre-trained-weights)
- The model card accompanies the five-fold inference bundle. The synthetic examples support execution checks, and the reported results use the study cohorts and feature extraction protocol.
