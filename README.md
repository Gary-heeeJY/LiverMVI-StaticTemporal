# LiverMVI-StaticTemporal

A PyTorch implementation of the 05 Static + Temporal model for predicting microvascular invasion from liver MRI features.

## Install

```bash
python -m pip install -e .
```

## Predict

Download the [five-fold model bundle](https://huggingface.co/Gary-HJY/LiverMVI-StaticTemporal) and point `--bundle` to the downloaded model directory.

```bash
python -m ssrm_mvi.predict --bundle ../huggingface \
  --features case001.pt --output predictions.csv
```

Each case requires MARS features for AP, PVP, TP, HBP, pre-contrast T1, and T2. The input is a `.pt` or `.npz` file with one 1,488-dimensional feature vector per sequence. See the [MRI preprocessing guide](preprocessing/README.md) for file formats, the MARS checkpoint, references, and a complete [synthetic DICOM example](preprocessing/README.md#synthetic-dicom-smoke-test).

## Train

Provide a development CSV with `case_id,label,feature_path` and five split files with `train` and `val` columns. The commands below run one epoch per fold on synthetic features.

```bash
python examples/make_synthetic.py --output-dir demo
python scripts/make_folds.py --manifest demo/manifest.csv --output-dir demo/folds
python -m ssrm_mvi.train --manifest demo/manifest.csv --splits demo/folds \
  --output-dir demo/bundle --epochs 1 --batch-size 4 --device cpu
```
