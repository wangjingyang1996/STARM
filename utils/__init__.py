"""STARM utils package.

Keep this module lightweight: importing `utils.*` should not eagerly import
submodules that require heavyweight dependencies (e.g. torch).
"""

from __future__ import annotations

from typing import Any


_EXPORTS = {
    "STARMDataset": "dataset",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    mod = _EXPORTS.get(name)
    if mod is None:
        raise AttributeError(name)

    # Lazy import to avoid importing torch during simple helper imports.
    try:
        module = __import__(f"{__name__}.{mod}", fromlist=[name])
        return getattr(module, name)
    except Exception as e:  # pragma: no cover
        raise ImportError(
            f"Failed to import utils.{mod}.{name}. Original error: {e}"
        ) from e
