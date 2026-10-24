# STARM Production Inference

This repository contains the production-only inference code for the STARM global runoff reconstruction model. Training, validation, and normalization stages are outside this repository.

## Layout

```text
configs/          Runtime and variable configuration
models/           STARM model implementation
utils/             Production dataset, configuration, and checkpoint code
dataset/metadata/ Variable registry and normalization metadata
docs/             Architecture and reproducibility documentation
tests/            Production regression tests
main.py           Production entry point
```

Large normalized Zarr inputs and model checkpoints are intentionally excluded from this GitHub source release. Provision them separately and set their paths in `configs/config.yaml`. Generated state, logs, and NetCDF outputs belong under `runs/` and are ignored by Git.

## Installation

Python 3.10 or newer is required:

```bash
pip install -e ".[test]"
```

Install a CUDA-enabled PyTorch build appropriate for the target machine when GPU inference is required.

## Configuration

The production entry point uses:

```text
configs/config.yaml
configs/variables.yaml
```

The default configuration is a template with `/path/to/...` placeholders for normalized inputs and checkpoints. Set the date range and external input paths before running. A small demo input may be used for a smoke test; full 1951–2025 time-series data is not required in this repository.

The variable order, registry, and checkpoint must remain aligned. Changing an input channel order requires a compatible checkpoint and a new alignment test.

## Run production inference

```bash
python main.py --config configs/config.yaml
```

For a small smoke run only:

```bash
STARM_MAX_DEMO_CELLS=16 python main.py --config configs/config.yaml
```

Outputs are written under `runs/outputs/` in `quantiles_01`, `quantiles_05`, `quantiles_09`, `s_weights`, `t_weights`, and `d_weights` directories.

## Verification

```bash
pytest -q
```

The checkpoint alignment test verifies variable counts by default. When `STARM_CHECKPOINT` points to an external checkpoint, it also verifies state-dict keys and parameter shapes using strict loading.

## Documentation and licensing

- [Architecture](docs/architecture.md)
- [Reproducible production guide](docs/reproducible_guide.md)
- [License](LICENSE)

The source-code license does not automatically grant redistribution rights for input datasets, model checkpoints, or generated products. Consult their associated terms separately.
