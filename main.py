#!/usr/bin/env python
import argparse
import logging
import os
import pickle
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pandas as pd  # noqa: PANDAS_OK
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor


# Configure root logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class ArgsNamespace(argparse.Namespace):
    config: str = "configs/config.yaml"


def print_banner(config_path: str) -> None:
    banner = r"""
  ___ _____ _   ___ __  __ 
 / __|_   _/_\ | _ \  \/  |
 \__ \ | |/ _ \|   / |\/| |
 |___/ |_/_/ \_\_|_|_|  |_|
                           
 Spatiotemporal Attentive Runoff Model (STARM)
    """
    print(banner)
    print("  Stage:       production")
    print(f"  Config:      {config_path}")
    print(f"  Working Dir: {Path.cwd()}")
    print("=" * 60)


def setup_file_logging(log_dir: Path) -> None:
    """Setup file logging in addition to console."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "starm.log"

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logging.root.addHandler(file_handler)
    logger.info(f"File logging enabled: {log_file}")


def resolve_config_path(config_path: str) -> str:
    """Resolve config path relative to this script's directory."""
    path = Path(config_path)

    if path.is_absolute():
        return str(path)

    # Resolve relative to script directory
    script_dir = Path(__file__).parent
    return str((script_dir / path).resolve())


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="STARM Unified Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Note: Data preprocessing is assumed to be already done.
This CLI runs only the production pipeline.
""",
    )

    _ = parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file (default: configs/config.yaml)",
    )

    
    args = parser.parse_args(namespace=ArgsNamespace())

    # Resolve config path
    config_path = resolve_config_path(args.config)

    # Import core modules (delayed to avoid unnecessary imports)
    from utils.config import ConfigLoader

    try:
        # Load configuration
        config = cast(dict[str, object], ConfigLoader.load(config_path))
        logger.info(f"Configuration loaded from: {config_path}")

        from utils.config import absolutize_paths_in_config

        repo_root = Path(__file__).parent
        config = cast(
            dict[str, object],
            absolutize_paths_in_config(config, config_dir=repo_root),
        )

        # Setup file logging
        paths = cast(Mapping[str, object], config.get("paths", {}))
        state_dir = cast(str, paths.get("state_dir", "../dataset/state"))
        state_path = repo_root / state_dir
        setup_file_logging(state_path)

        cpu_count = os.cpu_count()
        thread_count = max(1, int(cpu_count * 0.8))
        for k in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            if not os.getenv(k):
                os.environ[k] = str(thread_count)

        # Print banner
        print_banner(config_path)

        from utils.vars_registry import VariableRegistry
        from models.starm import STARM, build_model_config
        from utils.dataset import STARMDataset
        from utils.checkpoint_helpers import load_model_weights

        import numpy as np
        from netCDF4 import Dataset
        import torch
        import xarray as xr
        import time

        def inverse_target_numpy(
            normalized: np.ndarray, *, target_mean: float, target_std: float
        ) -> np.ndarray:

            log_arr = normalized * target_std + target_mean
            raw_arr = np.expm1(log_arr)
            raw_arr = np.maximum(0.0, raw_arr)
            return raw_arr

        debug_inverse = os.getenv("STARM_DEBUG_INVERSE_TARGET", "0") == "1"
        debug_inverse_logged = False

        paths = cast(Mapping[str, object], config.get("paths", {}))
        registry_path = cast(str, paths["variable_registry"])
        output_dir = Path(cast(str, paths["output_dir"]))
        output_dir.mkdir(parents=True, exist_ok=True)

        norm_params_path = cast(str, paths["norm_params"])
        with open(norm_params_path, "rb") as f:
            norm_params = pickle.load(f)
        target_mean = float(norm_params["target"]["mean"])
        target_std = float(norm_params["target"]["std"])
        if target_std == 0.0:
            target_std = 1.0

        date_cfg = cast(dict[str, object], config.get("date", {}))
        start_raw = cast(str, date_cfg["start"])
        end_raw = cast(str, date_cfg["end"])
        start_p = pd.Period(pd.to_datetime(start_raw), freq="M")
        end_p = pd.Period(pd.to_datetime(end_raw), freq="M")
        target_periods = list(pd.period_range(start_p, end_p, freq="M"))

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        registry = VariableRegistry(
            cast(dict[str, object], config),
            registry_json_path=registry_path,
        )
        model_cfg = build_model_config(
            registry,
            cast(dict[str, object], config),
        )
        model = STARM(model_cfg).to(device)

        ckpt_path = str(Path(cast(str, paths["checkpoints"])) / "train_model_quantile.pth")
        load_model_weights(model, ckpt_path, device=str(device), strict=True)
        model.eval()

        model_cfg = cast(dict[str, object], config.get("model", {}))
        quantiles = model_cfg.get("quantiles", [0.1, 0.5, 0.9])

        quant_codes = [f"{int(round(float(q) * 10)):02d}" for q in quantiles]

        dynamic_weight_names = list(registry.get_physical_groups().keys())
        static_weight_names = list(registry.get_static_groups().keys())

        dataset_logger = logging.getLogger("utils.dataset")
        prev_level = dataset_logger.level
        dataset_logger.setLevel(logging.WARNING)
        try:
            ds_tmp = STARMDataset(
                cast(dict[str, object], config),
                mode="production",
                registry=registry,
                production_time_period=target_periods[0],
            )
        finally:
            dataset_logger.setLevel(prev_level)
        z_era5 = ds_tmp.z_era5
        lat_values = ds_tmp.z_era5["latitude"][:].astype(np.float32)
        lon_values = ds_tmp.z_era5["longitude"][:].astype(np.float32)
        T = ds_tmp.seq_len
        H_full = len(lat_values)
        W_full = len(lon_values)

        lat_start = ds_tmp.half_win
        lon_start = ds_tmp.half_win
        lat_stop = H_full - ds_tmp.half_win
        lon_stop = W_full - ds_tmp.half_win

        lat_indices = list(range(lat_start, lat_stop))
        lon_indices = list(range(lon_start, lon_stop))

        lat_out = lat_values[lat_start:lat_stop]
        lon_out = lon_values[lon_start:lon_stop]

        lat_out_origin = lat_start
        lon_out_origin = lon_start
        n_time = len(target_periods)

        Q = len(list(quantiles))

        max_cells_env = os.getenv("STARM_MAX_DEMO_CELLS")
        if max_cells_env is not None:
            max_cells = int(max_cells_env)
            n_cells_now = len(lat_indices) * len(lon_indices)
            if n_cells_now > max_cells:
                lat_count = max(1, int(np.sqrt(max_cells)))
                lon_count = max(1, int(np.ceil(max_cells / lat_count)))
                lon_count = min(lon_count, len(lon_indices))
                lat_count = min(lat_count, int(np.ceil(max_cells / lon_count)))

                lat_demo_start = lat_indices[0]
                lon_demo_start = lon_indices[0]
                lat_demo_stop = lat_demo_start + lat_count
                lon_demo_stop = lon_demo_start + lon_count

                lat_indices = list(range(lat_demo_start, lat_demo_stop))
                lon_indices = list(range(lon_demo_start, lon_demo_stop))
                lat_out = lat_values[lat_demo_start:lat_demo_stop]
                lon_out = lon_values[lon_demo_start:lon_demo_stop]

                lat_out_origin = lat_demo_start
                lon_out_origin = lon_demo_start

        time_coord = pd.to_datetime([p.start_time for p in target_periods])

        epoch_seconds = pd.Timestamp("1970-01-01 00:00:00")
        time_vals_seconds = np.array(
            [int((t - epoch_seconds).total_seconds()) for t in time_coord.to_pydatetime()],
            dtype=np.int64,
        )

        base_time_days = pd.Timestamp("1999-12-01 00:00:00")
        time_vals_days = np.array(
            [(t - base_time_days).days for t in time_coord.to_pydatetime()],
            dtype=np.int64,
        )

        batch_size = int(
            cast(dict[str, object], config.get("production", {})).get("batch_size", 3000)
        )
        n_cells = len(lat_indices) * len(lon_indices)

        n_lat_out = len(lat_out)
        n_lon_out = len(lon_out)
        n_static_comp = len(static_weight_names)
        n_dyn_comp = len(dynamic_weight_names)

        def _create_string_coord(
            ds: Dataset, var_name: str, dim_name: str, values: list[str]
        ) -> None:
            strlen = max(max((len(v) for v in values), default=1), 1)
            ds.createDimension(f"{var_name}_strlen", strlen)
            v = ds.createVariable(var_name, "S1", (dim_name, f"{var_name}_strlen"))
            arr = np.full((len(values), strlen), b" ", dtype="S1")
            for i, s in enumerate(values):
                b = s.encode("ascii", "ignore")
                arr[i, : min(len(b), strlen)] = np.array(list(b[:strlen]), dtype="S1")
            v[:, :] = arr

        runoff_vars_by_qidx = []
        quant_nc_datasets: list[Dataset] = []
        for qq_code in quant_codes:
            q_dir = output_dir / f"quantiles_{qq_code}"
            q_dir.mkdir(parents=True, exist_ok=True)
            out_file_q = (
                q_dir
                / f"STARM_Runoff_{qq_code}_{target_periods[0].year}_{target_periods[0].month:02d}.nc"
            )
            nc_q = Dataset(str(out_file_q), "w", format="NETCDF4")
            nc_q.createDimension("time", n_time)
            nc_q.createDimension("latitude", H_full)
            nc_q.createDimension("longitude", W_full)

            lat_v = nc_q.createVariable("latitude", "f4", ("latitude",))
            lon_v = nc_q.createVariable("longitude", "f4", ("longitude",))
            lat_v[:] = lat_values.astype(np.float32)
            lon_v[:] = lon_values.astype(np.float32)

            time_v = nc_q.createVariable("time", "i8", ("time",))
            time_v[:] = time_vals_days
            time_v.units = "days since 1999-12-01 00:00:00"
            time_v.calendar = "standard"

            runoff_v = nc_q.createVariable(
                "runoff",
                "f4",
                ("time", "latitude", "longitude"),
                zlib=True,
                complevel=4,
                fill_value=np.float32(np.nan),
            )
            runoff_vars_by_qidx.append(runoff_v)
            quant_nc_datasets.append(nc_q)

        s_dir = output_dir / "s_weights"
        s_dir.mkdir(parents=True, exist_ok=True)
        s_out = s_dir / f"s_weights_{target_periods[0].strftime('%Y_%m')}.nc"
        nc_s = Dataset(str(s_out), "w", format="NETCDF4")
        nc_s.createDimension("time", n_time)
        nc_s.createDimension("component", n_static_comp)
        nc_s.createDimension("latitude", n_lat_out)
        nc_s.createDimension("longitude", n_lon_out)
        lat_s = nc_s.createVariable("latitude", "f4", ("latitude",))
        lon_s = nc_s.createVariable("longitude", "f4", ("longitude",))
        lat_s[:] = lat_out.astype(np.float32)
        lon_s[:] = lon_out.astype(np.float32)
        time_s = nc_s.createVariable("time", "i8", ("time",))
        time_s[:] = time_vals_seconds
        time_s.units = "seconds since 1970-01-01 00:00:00"
        time_s.calendar = "standard"
        _create_string_coord(nc_s, "component", "component", static_weight_names)
        s_var = nc_s.createVariable(
            "s_weights",
            "f4",
            ("time", "component", "latitude", "longitude"),
            zlib=True,
            complevel=4,
            fill_value=np.float32(np.nan),
        )

        t_dir = output_dir / "t_weights"
        t_dir.mkdir(parents=True, exist_ok=True)
        t_out = t_dir / f"t_weights_{target_periods[0].strftime('%Y_%m')}.nc"
        nc_t = Dataset(str(t_out), "w", format="NETCDF4")
        nc_t.createDimension("time", n_time)
        nc_t.createDimension("component", T)
        nc_t.createDimension("latitude", n_lat_out)
        nc_t.createDimension("longitude", n_lon_out)
        lat_t = nc_t.createVariable("latitude", "f4", ("latitude",))
        lon_t = nc_t.createVariable("longitude", "f4", ("longitude",))
        lat_t[:] = lat_out.astype(np.float32)
        lon_t[:] = lon_out.astype(np.float32)
        time_t = nc_t.createVariable("time", "i8", ("time",))
        time_t[:] = time_vals_seconds
        time_t.units = "seconds since 1970-01-01 00:00:00"
        time_t.calendar = "standard"
        t_components = [f"lag_{T - 1 - i}" for i in range(T)]
        _create_string_coord(nc_t, "component", "component", t_components)
        t_var = nc_t.createVariable(
            "t_weights",
            "f4",
            ("time", "component", "latitude", "longitude"),
            zlib=True,
            complevel=4,
            fill_value=np.float32(np.nan),
        )

        d_root = output_dir / "d_weights"
        d_root.mkdir(parents=True, exist_ok=True)
        d_vars_by_t_step = []
        d_datasets: list[Dataset] = []
        d_month_suffix = target_periods[0].strftime("%Y_%m")
        for t_step in range(T):
            lag = T - 1 - t_step
            lag_dir = d_root / f"d_weights_lag{lag}"
            lag_dir.mkdir(parents=True, exist_ok=True)
            d_out = lag_dir / f"d_weights_{d_month_suffix}.nc"
            nc_d = Dataset(str(d_out), "w", format="NETCDF4")
            nc_d.createDimension("time", n_time)
            nc_d.createDimension("component", n_dyn_comp)
            nc_d.createDimension("latitude", n_lat_out)
            nc_d.createDimension("longitude", n_lon_out)
            lat_d = nc_d.createVariable("latitude", "f4", ("latitude",))
            lon_d = nc_d.createVariable("longitude", "f4", ("longitude",))
            lat_d[:] = lat_out.astype(np.float32)
            lon_d[:] = lon_out.astype(np.float32)
            time_d = nc_d.createVariable("time", "i8", ("time",))
            time_d[:] = time_vals_seconds
            time_d.units = "seconds since 1970-01-01 00:00:00"
            time_d.calendar = "standard"
            _create_string_coord(nc_d, "component", "component", dynamic_weight_names)
            d_var = nc_d.createVariable(
                "d_weights",
                "f4",
                ("time", "component", "latitude", "longitude"),
                zlib=True,
                complevel=4,
                fill_value=np.float32(np.nan),
            )
            d_vars_by_t_step.append(d_var)
            d_datasets.append(nc_d)

        for t_idx, period in tqdm(
            list(enumerate(target_periods)),
            total=len(target_periods),
            desc="Periods",
            unit="period",
        ):
            ds = STARMDataset(
                cast(dict[str, object], config),
                mode="production",
                registry=registry,
                production_time_period=period,
                production_lat_indices=lat_indices,
                production_lon_indices=lon_indices,
            )
            n_infer_cells = len(ds)
            if n_infer_cells == 0:
                logger.info(
                    "[period %s] No land grid cells to infer (after mask/Window filtering); skipping.",
                    str(period),
                )
                continue
            num_batches = (n_infer_cells + batch_size - 1) // batch_size

            starts = list(range(0, n_infer_cells, batch_size))

            with ThreadPoolExecutor(max_workers=2) as ex:
                future = ex.submit(
                    ds.get_batch,
                    list(range(starts[0], min(n_infer_cells, starts[0] + batch_size))),
                )

                logged_batches = 0

                for bi, start in enumerate(
                    tqdm(
                        starts,
                        total=num_batches,
                        desc=f"Batches (period {t_idx + 1}/{len(target_periods)})",
                        unit="batch",
                        leave=False,
                    )
                ):
                    end = min(n_infer_cells, start + batch_size)

                    if bi + 1 < num_batches:
                        next_start = starts[bi + 1]
                        next_end = min(n_infer_cells, next_start + batch_size)
                        next_future = ex.submit(
                            ds.get_batch, list(range(next_start, next_end))
                        )
                    else:
                        next_future = None

                    t_batch0 = time.perf_counter()
                    x_d_cpu, x_s_cpu, lat_idx_batch, lon_idx_batch = future.result()
                    t_batch1 = time.perf_counter()
                    x_d = x_d_cpu.to(device)
                    x_s = x_s_cpu.to(device)

                    if logged_batches < 3:
                        logger.info(
                            "Batch timing (period=%s batch_index=%s): get_batch=%.3fs + to(device)=%s",
                            str(period),
                            str(bi),
                            t_batch1 - t_batch0,
                            "done",
                        )

                    y_lat_full = lat_idx_batch
                    y_lon_full = lon_idx_batch

                    t_model0 = time.perf_counter()
                    amp_dtype = (
                        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                    )
                    infer_dtype_env = os.getenv("STARM_INFER_DTYPE", "amp").strip().lower()
                    disable_amp = os.getenv("STARM_DISABLE_AMP", "0") == "1"
                    use_fp32 = disable_amp or infer_dtype_env == "fp32"
                    infer_mode = "fp32" if use_fp32 else "amp"
                    with torch.inference_mode():
                        with torch.amp.autocast(
                            "cuda",
                            dtype=amp_dtype,
                            enabled=(device.type == "cuda" and not use_fp32),
                        ):
                            res = model(x_d, x_s, return_weights=True)
                    t_model1 = time.perf_counter()

                    quant = (
                        res["quantiles"]
                        .detach()
                        .float()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )

                    quant_real = inverse_target_numpy(
                        quant, target_mean=target_mean, target_std=target_std
                    ).astype(np.float32)

                    if debug_inverse and not debug_inverse_logged and quant_real.size > 0:
                        finite = np.isfinite(quant_real)
                        if np.any(finite):
                            logger.info(
                                "[DEBUG inverse_target dtype=%s] quant norm finite: min=%.6g max=%.6g mean=%.6g; quant_real finite: min=%.6g max=%.6g mean=%.6g",
                                infer_mode,
                                float(np.nanmin(quant)),
                                float(np.nanmax(quant)),
                                float(np.nanmean(quant)),
                                float(np.nanmin(quant_real[finite])),
                                float(np.nanmax(quant_real[finite])),
                                float(np.nanmean(quant_real[finite])),
                            )
                        else:
                            logger.info(
                                "[DEBUG inverse_target dtype=%s] quant_real has no finite values",
                                infer_mode,
                            )
                        debug_inverse_logged = True
                    dyn_w = (
                        res["dynamic_weights"]
                        .detach()
                        .float()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                    stat_w = (
                        res["static_weights"]
                        .detach()
                        .float()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                    temp_w = (
                        res["temporal_weights"]
                        .detach()
                        .float()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )

                    if logged_batches < 3:
                        logger.info(
                            "Batch timing (period=%s batch_index=%s): model_forward=%.3fs",
                            str(period),
                            str(bi),
                            t_model1 - t_model0,
                        )
                        logged_batches += 1

                    inner_lat = lat_idx_batch - ds.half_win - lat_out_origin
                    inner_lon = lon_idx_batch - ds.half_win - lon_out_origin
                    inner_lat = np.clip(inner_lat, 0, n_lat_out - 1)
                    inner_lon = np.clip(inner_lon, 0, n_lon_out - 1)

                    for i in range(end - start):
                        y_lat_full_i = y_lat_full[i]
                        y_lon_full_i = y_lon_full[i]
                        y_lat_inner_i = inner_lat[i]
                        y_lon_inner_i = inner_lon[i]

                        for q_idx in range(Q):
                            runoff_vars_by_qidx[q_idx][
                                t_idx, y_lat_full_i, y_lon_full_i
                            ] = quant_real[i, q_idx]

                        for s_comp_idx in range(n_static_comp):
                            s_var[t_idx, s_comp_idx, y_lat_inner_i, y_lon_inner_i] = stat_w[
                                i, s_comp_idx
                            ]

                        t_var[t_idx, :, y_lat_inner_i, y_lon_inner_i] = temp_w[i, :]

                        for t_step in range(T):
                            d_var = d_vars_by_t_step[t_step]
                            for d_comp_idx in range(n_dyn_comp):
                                d_var[
                                    t_idx, d_comp_idx, y_lat_inner_i, y_lon_inner_i
                                ] = dyn_w[i, t_step, d_comp_idx]

                    future = next_future

        for nc_q in quant_nc_datasets:
            nc_q.close()
        nc_s.close()
        nc_t.close()
        for nc_d in d_datasets:
            nc_d.close()

        for qq_code in quant_codes:
            q_dir = output_dir / f"quantiles_{qq_code}"
            out_file_q = q_dir / f"STARM_Runoff_{qq_code}_{target_periods[0].year}_{target_periods[0].month:02d}.nc"
            logger.info(f"Wrote {out_file_q}")
        s_out_file = s_dir / f"s_weights_{target_periods[0].strftime('%Y_%m')}.nc"
        logger.info(f"Wrote {s_out_file}")
        t_out_file = t_dir / f"t_weights_{target_periods[0].strftime('%Y_%m')}.nc"
        logger.info(f"Wrote {t_out_file}")
        for t_step in range(T):
            lag = T - 1 - t_step
            lag_dir = d_root / f"d_weights_lag{lag}"
            d_out_file = lag_dir / f"d_weights_{d_month_suffix}.nc"
            logger.info(f"Wrote {d_out_file}")

        logger.info("Production-only inference complete")
        return 0
    finally:
        pass


if __name__ == "__main__":
    sys.exit(main())
