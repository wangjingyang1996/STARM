# Reproducible Production Guide

## 1. Install

```bash
pip install -e ".[test]"
```

Install a CUDA-enabled PyTorch build when running on a GPU.

## 2. Prepare inputs and checkpoint

Provision normalized dynamic ERA5 Zarr, normalized static Zarr, and a checkpoint outside this source repository. Set their paths in `configs/config.yaml`. The source release intentionally does not include complete 1951–2025 time-series data.

## 3. Verify

```bash
pytest -q
```

If the checkpoint is outside `model_params/`, set `STARM_CHECKPOINT` to its path before running the alignment test.

## 4. Run

```bash
python main.py --config configs/config.yaml
```

The date range is read from `date`, and the production batch size from `production.batch_size`. For a small smoke run only:

```bash
STARM_MAX_DEMO_CELLS=16 python main.py --config configs/config.yaml
```

## 5. Validate outputs

Confirm that expected NetCDF files exist under `runs/outputs/`, contain the expected time and spatial coordinates, and have finite values on valid land cells. Retain the configuration, checkpoint identifier, input-data fingerprint, and runtime log with generated products.

## 6. Reproducibility release

Keep the code revision, both config files, registry and normalization metadata, checkpoint, input-data version/fingerprint, date range, and output log together as one production release. The MIT license covers source code only; input data, checkpoints, and generated products may have separate terms.
