from __future__ import annotations

# noqa: SIZE_OK

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd  # noqa: PANDAS_OK
import torch
import zarr
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


def _require_half_static_time_arrays(
    z_static: zarr.Group,
    io_half_vars: list[str],
) -> dict[str, np.ndarray]:
    half_times: dict[str, np.ndarray] = {}
    missing: list[str] = []
    for v in io_half_vars:
        time_key = f"{v}_valid_time"
        if time_key not in z_static:
            missing.append(time_key)
            continue
        half_times[v] = z_static[time_key][:].astype("int64")
    if missing:
        raise RuntimeError(
            "Missing half-static time arrays in static zarr: "
            + f"{missing}. Refusing to fall back to a fixed slice (e.g. lu[0])."
        )
    return half_times


class STARMDataset(Dataset):
    

    VALID_MODES = {"production"}

    # noqa: GENERIC_ERR_OK

    def __init__(
        self,
        config: dict,
        mode: str,
        registry: Any = None,
        transform: Any = None,
        station_meta: Optional[dict] = None,
        target_year: Optional[int] = None,
        skip_cache_preload: bool = False,
        production_time_period: Optional[pd.Period] = None,
        production_lat_indices: Optional[List[int]] = None,
        production_lon_indices: Optional[List[int]] = None,
    ):
        if registry is None:
            raise ValueError(  # noqa: GENERIC_ERR_OK
                "VariableRegistry is required. Pass registry=VariableRegistry(...)"  # noqa: GENERIC_ERR_OK
            )

        if mode not in self.VALID_MODES:
            raise ValueError(  # noqa: GENERIC_ERR_OK
                f"Invalid mode '{mode}'. This package is production-only; "
                f"supported modes: {self.VALID_MODES}"  # noqa: GENERIC_ERR_OK
            )

        self.config = config
        self.mode = mode
        self.registry = registry
        self.transform = transform
        self.station_meta = station_meta
        self.target_year = target_year
        self.skip_cache_preload = skip_cache_preload

        self.production_time_period = production_time_period
        self.production_lat_indices = production_lat_indices
        self.production_lon_indices = production_lon_indices

        model_cfg = config.get("model", {})
        self.window_size = model_cfg.get("window_size", 7)
        self.half_win = self.window_size // 2
        self.seq_len = model_cfg.get("seq_length", 12)

        self.dyn_vars = list(registry.get_dynamic_vars())
        self.all_stat_vars = list(registry.get_static_vars())
        self.static_var_sources = registry.get_static_var_sources()
        self.io_half_vars = list(registry.get_io_half_vars())
        self.pure_stat_vars = list(registry.get_pure_stat_vars())

        logger.info(
            "Initializing STARMDataset in [%s] mode...", self.mode
        )
        logger.info("  Dynamic vars (%d): %s", len(self.dyn_vars), self.dyn_vars)
        logger.info("  Static vars (%d): %s", len(self.all_stat_vars), self.all_stat_vars)

        self._open_zarr_stores()
        self._init_production_mode()

        logger.info("STARMDataset initialized: %d samples", len(self))

    @property
    def z_era5_lazy(self) -> zarr.Group:
        if not hasattr(self, "_z_era5_lazy"):
            self._z_era5_lazy = zarr.open_group(
                self.config["paths"]["era5_zarr"], mode="r"
            )
        return self._z_era5_lazy

    def _open_zarr_stores(self) -> None:
        paths = self.config["paths"]
        self.z_era5 = zarr.open_group(paths["era5_zarr"], mode="r")
        self.z_static = zarr.open_group(paths["static_zarr"], mode="r")

        # Half-static temporal lookup arrays (e.g. lu_valid_time) must exist.
        # We fail fast instead of falling back to a fixed slice.
        if self.io_half_vars:
            self.half_var_times = _require_half_static_time_arrays(
                z_static=self.z_static, io_half_vars=self.io_half_vars
            )
        else:
            self.half_var_times = {}

        era5_times_ns = self.z_era5["valid_time"][:].astype("int64")

        if np.max(np.abs(era5_times_ns)) < 1e14:
            era5_dates = pd.to_datetime(era5_times_ns, unit="s")
        else:
            era5_dates = pd.to_datetime(era5_times_ns, unit="ns")

        self.era5_periods = era5_dates.to_period("M")

        self._build_land_cells()

    def _build_land_cells(self) -> None:
        half_win = self.half_win
        if half_win <= 0:
            raise ValueError("window_size too small; half_win must be >= 1")  # noqa: GENERIC_ERR_OK

        candidate_vars = ["rf"] + [v for v in self.dyn_vars if v != "rf"]

        lat_slice: slice
        lon_slice: slice
        lat_idx: np.ndarray
        lon_idx: np.ndarray

        for vname in candidate_vars:
            v0 = self.z_era5[vname][0]
            if hasattr(v0, "shape") is False:
                raise RuntimeError(f"{vname}[0] is not a valid Zarr array")  # noqa: GENERIC_ERR_OK

            n_lat = v0.shape[0]
            n_lon = v0.shape[1]
            lat_slice = slice(half_win, n_lat - half_win)
            lon_slice = slice(half_win, n_lon - half_win)

            valid_mask = ~np.isnan(v0)
            mask_window = valid_mask[lat_slice, lon_slice]

            coords = np.argwhere(mask_window)
            if coords.size == 0:
                continue

            coords_full = coords

            lat_idx = coords[:, 0].astype(int) + half_win
            lon_idx = coords[:, 1].astype(int) + half_win

            if self.production_lat_indices is not None:
                lat_allowed = np.array(self.production_lat_indices, dtype=int)
                keep = np.isin(lat_idx, lat_allowed)
                lat_idx = lat_idx[keep]
                lon_idx = lon_idx[keep]


            if self.production_lon_indices is not None:
                lon_allowed = np.array(self.production_lon_indices, dtype=int)
                keep = np.isin(lon_idx, lon_allowed)
                lat_idx = lat_idx[keep]
                lon_idx = lon_idx[keep]

            if lat_idx.size == 0:
                if self.production_lat_indices is not None and self.production_lon_indices is not None:
                    lat_allowed = np.array(self.production_lat_indices, dtype=int)
                    coords_lat_only = coords_full[np.isin(coords_full[:, 0].astype(int) + half_win, lat_allowed)]

                    if coords_lat_only.size > 0:
                        lat_idx = coords_lat_only[:, 0].astype(int) + half_win
                        lon_idx = coords_lat_only[:, 1].astype(int) + half_win
                    else:
                        lon_allowed = np.array(self.production_lon_indices, dtype=int)
                        coords_lon_only = coords_full[np.isin(coords_full[:, 1].astype(int) + half_win, lon_allowed)]

                        if coords_lon_only.size > 0:
                            lat_idx = coords_lon_only[:, 0].astype(int) + half_win
                            lon_idx = coords_lon_only[:, 1].astype(int) + half_win
                        else:
                            lat_idx = coords[:, 0].astype(int) + half_win
                            lon_idx = coords[:, 1].astype(int) + half_win
                else:
                    continue

            self._land_lat_indices = lat_idx
            self._land_lon_indices = lon_idx
            return

        self._land_lat_indices = np.array([], dtype=int)
        self._land_lon_indices = np.array([], dtype=int)
        return

    @staticmethod
    def _fill_nan_with_channel_mean(arr: np.ndarray) -> np.ndarray:
        h = arr.shape[-2]
        w = arr.shape[-1]
        spatial = arr.reshape(-1, h, w)
        mask = np.isnan(spatial)
        safe_spatial = np.where(mask, 0.0, spatial)
        counts = (~mask).sum(axis=(1, 2))
        sums = safe_spatial.sum(axis=(1, 2))
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts != 0)
        filled = np.where(mask, means[:, None, None], spatial)
        return filled.reshape(arr.shape)

    def _safe_categorical(self, data: np.ndarray, var_name: str) -> np.ndarray:
        cardinality = self.registry._cat_cardinalities.get(var_name, 10)
        result = np.nan_to_num(data, nan=0.0).astype(np.int64)
        result = np.clip(result, 0, cardinality - 1)
        return result.astype(np.float32)

    def _init_production_mode(self) -> None:
        self.n_lat = len(self.z_era5["latitude"][:])
        self.n_lon = len(self.z_era5["longitude"][:])

        if self.production_time_period is None:
            self.production_time_period = self.era5_periods[-1]

        n_cells = int(len(self._land_lat_indices))
        self.valid_samples = range(n_cells)
        logger.info("  [production] Prepared %s land grid cells", f"{n_cells:,}")

    def __len__(self) -> int:
        return len(self.valid_samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self._getitem_production(idx)

    def get_batch(
        self, idxs: List[int]
    ) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
        prod_month = self.production_time_period
        if prod_month is None:
            prod_month = self.era5_periods[-1]

        e5_end = int(np.searchsorted(self.era5_periods, prod_month, side="right"))
        e5_end = max(0, min(e5_end, len(self.era5_periods)))
        e5_start = e5_end - self.seq_len
        if e5_start < 0:
            e5_start = 0
            e5_end = self.seq_len

        half_time_idx = 0
        if self.io_half_vars:
            v0 = self.io_half_vars[0]
            vt = self.half_var_times[v0]
            current_time_ns = prod_month.start_time.value
            half_time_idx = max(
                0,
                min(
                    np.searchsorted(vt, current_time_ns, side="right") - 1,
                    len(vt) - 1,
                ),
            )

        bsz = len(idxs)
        lat_idx_batch = self._land_lat_indices[np.array(idxs, dtype=int)].astype(
            np.int64
        )
        lon_idx_batch = self._land_lon_indices[np.array(idxs, dtype=int)].astype(
            np.int64
        )

        rs_mins = lat_idx_batch - self.half_win
        cs_mins = lon_idx_batch - self.half_win

        rs_min = int(rs_mins.min())
        cs_min = int(cs_mins.min())
        rs_max = int(rs_mins.max() + self.window_size)
        cs_max = int(cs_mins.max() + self.window_size)

        r0s = (rs_mins - rs_min).astype(int)
        c0s = (cs_mins - cs_min).astype(int)
        offsets = np.arange(self.window_size, dtype=int)

        x_dyn_batch = np.empty(
            (bsz, self.seq_len, len(self.dyn_vars), self.window_size, self.window_size),
            dtype=np.float32,
        )
        x_stat_batch = np.empty(
            (bsz, len(self.all_stat_vars), self.window_size, self.window_size),
            dtype=np.float32,
        )

        r_idx = r0s[:, None, None] + offsets[None, :, None]
        c_idx = c0s[:, None, None] + offsets[None, None, :]

        for v_idx, v in enumerate(self.dyn_vars):
            roi = self.z_era5_lazy[v][
                e5_start:e5_end, rs_min:rs_max, cs_min:cs_max
            ].astype(np.float32)
            patches = roi[:, r_idx, c_idx]
            x_dyn_batch[:, :, v_idx, :, :] = patches.transpose(1, 0, 2, 3)

        x_dyn_batch = self._fill_nan_with_channel_mean(x_dyn_batch)

        for s_idx, v in enumerate(self.all_stat_vars):
            if self.static_var_sources[v] == "target_month_dynamic":
                target_t_idx = e5_end - 1
                roi2d = self.z_era5[v][
                    target_t_idx, rs_min:rs_max, cs_min:cs_max
                ].astype(np.float32)
            elif v in self.io_half_vars:
                roi2d = self.z_static[v][
                    half_time_idx, rs_min:rs_max, cs_min:cs_max
                ].astype(np.float32)
            else:
                roi2d = self.z_static[v][rs_min:rs_max, cs_min:cs_max].astype(
                    np.float32
                )
            if v in self.registry._cat_cardinalities:
                roi2d = self._safe_categorical(roi2d, v)
            x_stat_batch[:, s_idx, :, :] = roi2d[r_idx, c_idx]

        x_stat_batch = self._fill_nan_with_channel_mean(x_stat_batch)

        return (
            torch.from_numpy(x_dyn_batch).float(),
            torch.from_numpy(x_stat_batch).float(),
            lat_idx_batch,
            lon_idx_batch,
        )

    def _getitem_production(self, idx: int) -> Dict[str, Any]:
        lat_idx = int(self._land_lat_indices[idx])
        lon_idx = int(self._land_lon_indices[idx])

        rs, re = lat_idx - self.half_win, lat_idx + self.half_win + 1
        cs, ce = lon_idx - self.half_win, lon_idx + self.half_win + 1

        prod_month = self.production_time_period
        if prod_month is None:
            prod_month = self.era5_periods[-1]

        e5_end = int(
            np.searchsorted(self.era5_periods, prod_month, side="right")
        )
        e5_end = max(0, min(e5_end, len(self.era5_periods)))
        e5_start = e5_end - self.seq_len
        if e5_start < 0:
            e5_start = 0
            e5_end = self.seq_len

        x_dyn = np.empty(
            (self.seq_len, len(self.dyn_vars), self.window_size, self.window_size),
            dtype=np.float32,
        )
        for v_idx, v in enumerate(self.dyn_vars):
            x_dyn[:, v_idx, :, :] = self.z_era5_lazy[v][
                e5_start:e5_end, rs:re, cs:ce
            ].astype(np.float32)
        x_dyn = self._fill_nan_with_channel_mean(x_dyn)

        s_chans: List[np.ndarray] = []
        half_time_idx = 0
        if self.io_half_vars:
            v0 = self.io_half_vars[0]
            vt = self.half_var_times[v0]
            current_time_ns = prod_month.start_time.value
            half_time_idx = max(
                0,
                min(
                    np.searchsorted(vt, current_time_ns, side="right") - 1,
                    len(vt) - 1,
                ),
            )

        for v in self.all_stat_vars:
            if self.static_var_sources[v] == "target_month_dynamic":
                target_t_idx = e5_end - 1
                channel_data = self.z_era5[v][
                    target_t_idx, rs:re, cs:ce
                ].astype(np.float32)
            elif v in self.io_half_vars:
                channel_data = self.z_static[v][half_time_idx, rs:re, cs:ce].astype(
                    np.float32
                )
            else:
                channel_data = self.z_static[v][rs:re, cs:ce].astype(np.float32)

            if v in self.registry._cat_cardinalities:
                channel_data = self._safe_categorical(channel_data, v)

            s_chans.append(channel_data)

        x_stat = self._fill_nan_with_channel_mean(np.stack(s_chans, axis=0))

        return {
            "x_d": torch.from_numpy(x_dyn).float(),
            "x_s": torch.from_numpy(x_stat).float(),
            "lat_idx": lat_idx,
            "lon_idx": lon_idx,
        }
