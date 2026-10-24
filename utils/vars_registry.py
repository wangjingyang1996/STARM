from __future__ import annotations

import json
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_UNITS: Dict[str, str] = {
    "total_precipitation": "m",
    "snow_depth": "m",
    "snowmelt": "m",
    "2m_temperature": "K",
    "2m_dewpoint_temperature": "K",
    "surface_pressure": "Pa",
    "surface_net_solar_radiation": "W/m^2",
    "surface_net_thermal_radiation": "W/m^2",
    "wind_speed": "m/s",
    "volumetric_soil_water_layer_1": "m^3/m^3",
    "volumetric_soil_water_layer_2": "m^3/m^3",
    "volumetric_soil_water_layer_3": "m^3/m^3",
    "volumetric_soil_water_layer_4": "m^3/m^3",
    "potential_evaporation": "m",
    "total_evaporation": "m",
    "sd": "m",
    "t2m": "K",
    "d2m": "K",
    "swvl1": "m^3/m^3",
    "swvl2": "m^3/m^3",
    "swvl3": "m^3/m^3",
    "swvl4": "m^3/m^3",
    "ssr": "W/m^2",
    "str": "W/m^2",
    "ws": "m/s",
    "pet": "mm/day",
    "sml": "mm/day",
    "sf": "mm/day",
    "rf": "mm/day",
    "lai_hv": "m^2/m^2",
    "lai_lv": "m^2/m^2",
    "elevation": "m",
    "aspect_x": "1",
    "aspect_y": "1",
    "slope": "rad",
    "slt": "class_id",
    "lsm": "1",
    "lon": "deg",
    "lat": "deg",
    "cvh": "1",
    "cvl": "1",
    "cicecap": "1",
    "lu": "class_id",
    "runoff": "m",
    "obs_runoff": "mm/day",
}

_IO_HALF_VARS: Tuple[str, ...] = ("lu",)

_FIXED_STATIC_ORDER: Tuple[str, ...] = (
    "elevation",
    "slope",
    "aspect_x",
    "aspect_y",
    "slt",
    "lu",
    "swvl1",
    "swvl2",
    "swvl3",
    "swvl4",
    "sd",
    "lai_hv",
    "lai_lv",
)


class VariableRegistry:
    def __init__(
        self,
        config: dict[str, Any],
        registry_json_path: Optional[str] = None,
    ) -> None:
        self._config = config
        self._registry_data: Optional[dict[str, Any]] = None

        if registry_json_path is not None:
            path = Path(registry_json_path)
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    self._registry_data = json.load(f)
                logger.info(f"Loaded variable registry from {registry_json_path}")
            else:
                logger.warning(
                    f"Registry JSON not found at {registry_json_path}, falling back to config mode"
                )

        variables_cfg = config.get("variables", {})
        preprocess_cfg = config.get("preprocess", {})

        dyn_vars = variables_cfg.get("dyn_vars", [])
        self._dynamic_vars = tuple(dyn_vars)

        stat_vars = list(variables_cfg.get("stat_vars", []))
        half_stat_vars = list(variables_cfg.get("half_stat_vars", []))
        static_groups = variables_cfg.get("static_groups", {})
        grouped_static_vars = {
            value
            for values in static_groups.values()
            for value in values
        }
        all_static_set = set(stat_vars) | set(half_stat_vars) | grouped_static_vars

        self._static_vars = tuple(v for v in _FIXED_STATIC_ORDER if v in all_static_set)
        missing = all_static_set - set(self._static_vars)
        if missing:
            logger.warning(
                f"Static variables not in fixed order will be appended: {sorted(missing)}"
            )
            self._static_vars = self._static_vars + tuple(sorted(missing))

        self._log_vars = frozenset(preprocess_cfg.get("log_vars", []))
        self._no_norm_vars = frozenset(preprocess_cfg.get("no_norm_keywords", []))
        self._cat_cardinalities = config.get("cat_cardinalities", {})

        self._pure_stat_vars = tuple(
            v
            for v in stat_vars
            if v not in half_stat_vars and v not in grouped_static_vars - set(stat_vars)
        )

        logger.info(
            "VariableRegistry initialized: "
            f"{len(self._dynamic_vars)} dynamic vars, {len(self._static_vars)} static vars"
        )

    def get_dynamic_vars(self) -> List[str]:
        return list(self._dynamic_vars)

    def get_static_vars(self) -> List[str]:
        return list(self._static_vars)

    def get_static_var_sources(self) -> dict[str, str]:
        variables_cfg = self._config.get("variables", {})
        pure_static = set(self._pure_stat_vars)
        half_static = set(variables_cfg.get("half_stat_vars", []))
        return {
            name: "pure_static"
            if name in pure_static
            else "half_static"
            if name in half_static
            else "target_month_dynamic"
            for name in self.get_static_vars()
        }

    def get_unit(self, var_name: str) -> str:
        if self._registry_data is not None:
            channels = self._registry_data.get("channels", {})
            for _channel_name, channel_data in channels.items():
                if "variables" not in channel_data:
                    continue
                if var_name not in channel_data["variables"]:
                    continue
                var_data = channel_data["variables"][var_name]
                if "unit" in var_data:
                    return var_data["unit"]

        if var_name in _UNITS:
            return _UNITS[var_name]

        raise KeyError(f"Unit not found for variable: {var_name}")

    def get_stats(self, var_name: str) -> dict[str, Any]:
        if self._registry_data is None:
            raise RuntimeError(
                "Registry JSON not loaded. Cannot retrieve statistics. Provide registry_json_path in constructor."
            )
        channels = self._registry_data.get("channels", {})
        for _channel_name, channel_data in channels.items():
            if "variables" not in channel_data:
                continue
            if var_name not in channel_data["variables"]:
                continue
            var_data = channel_data["variables"][var_name]
            if "stats" in var_data:
                return var_data["stats"]
        raise KeyError(f"Statistics not found for variable: {var_name}")

    def is_log_var(self, var_name: str) -> bool:
        return var_name in self._log_vars

    def is_no_norm_var(self, var_name: str) -> bool:
        return var_name in self._no_norm_vars

    def get_categorical_indices(self) -> List[int]:
        static_vars = self.get_static_vars()
        indices: List[int] = []
        for cat_var in ("lu", "slt"):
            if cat_var in static_vars:
                indices.append(static_vars.index(cat_var))
        return sorted(indices)

    def get_categorical_cardinalities(self) -> List[int]:
        cardinalities: List[int] = []
        for cat_var in ("lu", "slt"):
            if cat_var in self._cat_cardinalities:
                cardinalities.append(self._cat_cardinalities[cat_var])
            else:
                cardinalities.append(10)
        return cardinalities

    def get_physical_groups(self) -> dict[str, dict[str, List[int]]]:
        from collections import OrderedDict

        static_vars = self.get_static_vars()
        static_groups = self.get_static_groups()
        static_group_names = list(static_groups.keys())

        variables_cfg = self._config.get("variables", {})
        cfg_physical_groups = variables_cfg.get("physical_groups")
        if cfg_physical_groups is None:
            raise ValueError(
                "Missing variables.physical_groups. Provide it in configs/variables.yaml (or merge it into config['variables'])."
            )

        if not isinstance(cfg_physical_groups, dict):
            raise ValueError(
                "variables.physical_groups must be a mapping: {group_name: {main, aux, stat_mod}}"
            )

        dynamic_vars = self.get_dynamic_vars()
        dyn_index = {v: i for i, v in enumerate(dynamic_vars)}
        allowed_dyn_vars = set(dynamic_vars)
        allowed_static_groups = set(static_group_names)

        result: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        for name, defn in cfg_physical_groups.items():
            if not isinstance(defn, dict):
                raise ValueError(
                    f"physical_groups['{name}'] must be a mapping with keys main/aux/stat_mod"
                )

            main_vars = defn.get("main", [])
            aux_vars = defn.get("aux", [])
            stat_mod = defn.get("stat_mod", static_group_names)

            if not isinstance(main_vars, list) or not isinstance(aux_vars, list):
                raise ValueError(
                    f"physical_groups['{name}'].main and .aux must be lists"
                )
            if not isinstance(stat_mod, list):
                raise ValueError(
                    f"physical_groups['{name}'].stat_mod must be a list of static group keys"
                )
            if not main_vars:
                raise ValueError(
                    f"physical_groups['{name}'].main must be a non-empty list of dyn vars"
                )

            unknown_main = [v for v in main_vars if v not in allowed_dyn_vars]
            unknown_aux = [v for v in aux_vars if v not in allowed_dyn_vars]
            if unknown_main or unknown_aux:
                raise ValueError(
                    f"physical_groups['{name}'] has unknown dyn vars: main={unknown_main}, aux={unknown_aux}. "
                    f"Allowed dyn vars: {sorted(allowed_dyn_vars)}"
                )

            unknown_stat_mod = [g for g in stat_mod if g not in allowed_static_groups]
            if unknown_stat_mod:
                raise ValueError(
                    f"physical_groups['{name}'] has unknown stat_mod keys: {unknown_stat_mod}. "
                    f"Allowed static groups: {sorted(allowed_static_groups)}"
                )

            main_idx = [dyn_index[v] for v in main_vars]
            aux_idx = [dyn_index[v] for v in aux_vars]
            result[name] = {"main": main_idx, "aux": aux_idx, "stat_mod": stat_mod}

        return result

    def get_dynamic_group_indices(self) -> List[List[int]]:
        groups = self.get_physical_groups()
        return [g["main"] + g["aux"] for g in groups.values()]

    def get_static_groups(self) -> dict[str, List[int]]:
        static_vars = self.get_static_vars()
        variables_cfg = self._config.get("variables", {})
        cfg_static_groups = variables_cfg.get("static_groups")
        if cfg_static_groups is None:
            raise ValueError(
                "Missing variables.static_groups. Provide it in configs/variables.yaml (or merge it into config['variables'])."
            )

        group_definitions = cfg_static_groups
        if not isinstance(group_definitions, dict):
            raise ValueError(
                "variables.static_groups must be a mapping: {group_key: [static_var_1, ...]}"
            )

        allowed_static_vars = set(static_vars)
        static_index = {v: i for i, v in enumerate(static_vars)}

        result: dict[str, List[int]] = OrderedDict()
        for name, vars_in_group in group_definitions.items():
            if not isinstance(vars_in_group, list):
                raise ValueError(
                    f"static_groups['{name}'] must be a list of static variable names"
                )
            unknown_vars = [v for v in vars_in_group if v not in allowed_static_vars]
            if unknown_vars:
                raise ValueError(
                    f"static_groups['{name}'] has unknown variables: {unknown_vars}. "
                    f"Allowed static vars: {sorted(allowed_static_vars)}"
                )
            indices = [static_index[v] for v in vars_in_group]
            if indices:
                result[name] = indices
        return result

    def get_io_half_vars(self) -> List[str]:
        return list(_IO_HALF_VARS)

    def get_pure_stat_vars(self) -> List[str]:
        return list(self._pure_stat_vars)

    def get_registry_version(self) -> Optional[str]:
        if self._registry_data is not None:
            return self._registry_data.get("version")
        return None

    def has_registry_data(self) -> bool:
        return self._registry_data is not None

    def get_channel_total(self, channel_name: str) -> Optional[int]:
        if self._registry_data is None:
            return None
        channels = self._registry_data.get("channels", {})
        if channel_name in channels:
            return channels[channel_name].get("total")
        return None

    def __repr__(self) -> str:
        return (
            "VariableRegistry("
            f"dynamic_vars={len(self._dynamic_vars)}, "
            f"static_vars={len(self._static_vars)}, "
            f"has_registry={self.has_registry_data()})"
        )


__all__ = ["VariableRegistry"]
