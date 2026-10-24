# STARM Production Architecture

This repository runs the trained STARM model for production global-grid inference. The entry point is `main.py`; training and station-based evaluation are intentionally outside this repository.

## Runtime flow

1. `ConfigLoader` loads `configs/config.yaml` and merges `configs/variables.yaml`.
2. `VariableRegistry` fixes dynamic/static channel order and resolves groups.
3. `STARMDataset` reads normalized ERA5 and static Zarr stores, builds 7×7 spatial windows, and returns 12-month production sequences.
4. `build_model_config` derives architecture dimensions from the registry.
5. `STARM` loads the quantile checkpoint and returns runoff quantiles plus interpretability weights.
6. `main.py` writes quantile and weight products as NetCDF files.

## Model dataflow

With the default configuration:

```text
x_dynamic: (B, T, C_dynamic, H, W), T=12, H=W=7
x_static:  (B, C_static, H, W)

PhysicsInformedFeatureEncoder
  → StaticCovariateEncoder
  → Dynamic Variable Selection Network
  → LSTM SequenceEncoder
  → causal TemporalAttentionAggregator
  → quantile Head
```

The default output contains p10, p50, and p90. The forward pass also exposes static, dynamic, and temporal weights used by diagnostic files.

## Checkpoint compatibility

The following values affect compatibility:

- dynamic and static variable order;
- categorical indices and cardinalities;
- physical and static group definitions;
- `hidden_dim`, `num_heads`, `window_size`, `seq_length`, and `patch_stride`;
- quantile list and checkpoint architecture.

Changing input channel order without a compatible checkpoint produces semantically invalid predictions even when tensor shapes still match.

## Production outputs

`main.py` writes quantile NetCDF files under `runs/outputs/quantiles_*` and interpretability files under `s_weights`, `t_weights`, and `d_weights`. Runtime logs and generated products are excluded by `.gitignore`.
