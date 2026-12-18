# LiverMVI-StaticTemporal

Research code for predicting microvascular invasion from liver MRI, routine clinical measurements or both. The MRI network combines static features with directed changes between contrast phases. The fusion model uses logistic regression on the two ensemble logits.

## Install

```bash
python -m pip install -e .
```

Download the [weights](https://huggingface.co/Gary-HJY/LiverMVI-StaticTemporal) into a local directory. Keep the fold folders together. With the Hugging Face CLI available, run

```bash
hf download Gary-HJY/LiverMVI-StaticTemporal --local-dir weights
```

## Predict

The following commands use synthetic cases. Each writes a new CSV with probabilities and binary predictions. Replace the example inputs with your own data for research use.

```bash
python examples/make_synthetic.py --output-dir demo

# MRI
python -m ssrm_mvi.predict --bundle weights \
  --features demo/features/synthetic_000.npz --output demo/mri.csv

# Clinical
python -m ssrm_mvi.multimodal --bundle weights \
  --clinical demo/clinical.csv --output demo/tabular.csv

# MRI, clinical and fusion
python -m ssrm_mvi.multimodal --bundle weights --with-mri \
  --clinical demo/clinical.csv --output demo/combined.csv
```

For MRI, provide one 1,488-dimensional MARS feature vector per sequence in a case-level `.pt` or `.npz` file. The keys are `ap`, `pvp`, `tp`, `hbp`, `t1` and `t2`. See the [preprocessing guide](preprocessing/README.md) for DICOM conversion, registration, manual ROI review, feature extraction and the MARS reference.

For clinical prediction, provide one row per unique `case_id` using the columns below. With `--with-mri`, include `feature_path` in each row. Relative paths are resolved from the CSV directory. A label is unnecessary for prediction.

| Columns | Values |
|---|---|
| `age`, `sex`, `hbv` | Age in years, male 1 or female 0, hepatitis B present 1 or absent 0 |
| `plt`, `albumin` | Platelet count in 10⁹/L and serum albumin in g/L |
| `ast`, `alt`, `ggt`, `alp` | Enzyme activities in U/L |
| `tbil`, `pt` | Total bilirubin in µmol/L and prothrombin time in seconds |
| `afp`, `ca199` | AFP in ng/mL and CA 19-9 in U/mL |

Use numeric values, a decimal point and empty cells for missing measurements. Confirm assay units before use. For censored measurements such as `<2`, the numeric bound is used. The clinical model derives the AST/ALT ratio and applies the saved fold-specific clipping, imputation, missingness indicators and scaling. The two base models each average five probabilities before fusion. Each output has its own saved threshold.

## Train on a development set

Use a manifest with `case_id,label,feature_path` and a clinical CSV with matching IDs, binary labels and the clinical fields. Keep evaluation patients separate. The example runs one MRI epoch per fold on synthetic data.

```bash
python scripts/make_folds.py --manifest demo/manifest.csv --output-dir demo/folds
python -m ssrm_mvi.train --manifest demo/manifest.csv --splits demo/folds \
  --output-dir demo/mri_bundle --epochs 1 --batch-size 4 --device cpu
python -m ssrm_mvi.train_clinical --clinical demo/clinical.csv --splits demo/folds \
  --mri-bundle demo/mri_bundle --output-dir demo/joint_bundle
```

Omit `--mri-bundle` for clinical training alone. Fusion training requires the MRI training run's local `oof_predictions.csv` with the same development patients, labels and validation folds. The clinical pipeline tunes elastic-net regularization within training folds. Fusion uses cross-fitted probabilities for threshold selection and fits the final logistic regression on all development out-of-fold scores.

Keep manifests and patient-level predictions private. Validate performance and thresholds independently before considering any clinical application.
