"""Detect a matrix-memory model without importing MemT.

A memory model is identified by its HF config carrying the MemT sections and
by the model exposing ``memt_state_shapes`` (layer id -> packed state shape).
The shapes are the only geometry SGLang needs; everything else stays in MemT.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

MEMORY_SECTION = "memt"
RUNTIME_SECTION = "memt_runtime"


def hf_value(hf_config: Any, key: str) -> Any:
    """Read one section from an HF config that may be a mapping or an object."""
    if hf_config is None:
        return None
    if isinstance(hf_config, Mapping):
        return hf_config.get(key)
    return getattr(hf_config, key, None)


def memory_section(hf_config: Any) -> Optional[Any]:
    return hf_value(hf_config, MEMORY_SECTION)


def declares_memory(model_config: Any) -> bool:
    """Whether the HF config claims matrix memory, before the model is built."""
    hf_config = getattr(model_config, "hf_config", None)
    return (
        memory_section(hf_config) is not None
        or hf_value(hf_config, RUNTIME_SECTION) is not None
    )


def state_shapes(model: Any) -> Optional[dict[int, tuple[int, ...]]]:
    """Packed state geometry declared by the model package, if any."""
    shapes = getattr(model, "memt_state_shapes", None)
    if shapes is None:
        return None
    if not isinstance(shapes, Mapping) or not shapes:
        raise ValueError("memt_state_shapes must be a non-empty layer mapping")
    return {int(layer): tuple(shape) for layer, shape in shapes.items()}


def runtime_config(model_config: Any) -> Any:
    """MemT's frozen runtime capacity record, parsed from the HF config."""
    from memt_sglang.runtime.config import RuntimeConfig

    return RuntimeConfig.from_hf_config(getattr(model_config, "hf_config", None))


def memory_server_enabled(model_config: Any) -> bool:
    """Whether this server must expose the memory session protocol."""
    if not declares_memory(model_config):
        return False
    try:
        import memt_sglang  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "The HF config declares matrix memory but memt_sglang is not installed; "
            "install the MemT inference package (read-only dependency)"
        ) from error
    return True
