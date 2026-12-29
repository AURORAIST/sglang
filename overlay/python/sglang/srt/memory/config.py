"""Detect a matrix-memory model before its weights are loaded.

A memory model is identified by its HF config carrying the memory sections and
by the model exposing ``memt_state_shapes`` (layer id -> packed state shape).
The shapes are the only geometry the allocator needs; the model package under
``sglang.srt.models.memt`` supplies everything else.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Any, Optional

logger = logging.getLogger(__name__)

MEMORY_SECTION = "memt"
RUNTIME_SECTION = "memt_runtime"



class Config:
    @staticmethod
    def hf_value(hf_config: Any, key: str) -> Any:
        """Read one section from an HF config that may be a mapping or an object."""
        if hf_config is None:
            return None
        if isinstance(hf_config, Mapping):
            return hf_config.get(key)
        return getattr(hf_config, key, None)

    @staticmethod
    def memory_section(hf_config: Any) -> Optional[Any]:
        return hf_value(hf_config, MEMORY_SECTION)

    @staticmethod
    def declares_memory(model_config: Any) -> bool:
        """Whether the HF config claims matrix memory, before the model is built."""
        hf_config = getattr(model_config, "hf_config", None)
        return (
            memory_section(hf_config) is not None
            or hf_value(hf_config, RUNTIME_SECTION) is not None
        )

    @staticmethod
    def state_shapes(model: Any) -> Optional[dict[int, tuple[int, ...]]]:
        """Packed state geometry declared by the model package, if any."""
        shapes = getattr(model, "memt_state_shapes", None)
        if shapes is None:
            return None
        if not isinstance(shapes, Mapping) or not shapes:
            raise ValueError("memt_state_shapes must be a non-empty layer mapping")
        return {int(layer): tuple(shape) for layer, shape in shapes.items()}

    @staticmethod
    def runtime_config(model_config: Any) -> Any:
        """MemT's frozen runtime capacity record, parsed from the HF config."""
        from sglang.srt.memory.runtime.config import RuntimeConfig

        return RuntimeConfig.from_hf_config(getattr(model_config, "hf_config", None))

    @staticmethod
    def memory_server_enabled(model_config: Any) -> bool:
        """Whether this server must expose the memory session protocol."""
        if not declares_memory(model_config):
            return False
        try:
            import sglang.srt.memory.runtime.state  # noqa: F401
            import sglang.srt.models.memt  # noqa: F401
        except ImportError as error:
            raise RuntimeError(
                "The HF config declares matrix memory but the in-tree memory runtime "
                "cannot be imported; this sglang build is incomplete"
            ) from error
        return True

    @staticmethod
    def apply_server_defaults(server_args: Any) -> bool:
        """Put a memory server into the only configuration it can be correct in.

        Runs in the parent process before any worker is spawned, so the decisions
        are the ones every worker starts from.
        """
        if not declares_memory(getattr(server_args, "model_config", None)):
            return False
        if not os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE"):
            # Model implementations live in this build under sglang.srt.models.memt;
            # the registry only scans top-level modules, so it is pointed at the
            # subpackage that holds the memory architectures.
            os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "sglang.srt.models.memt"
        if not getattr(server_args, "disable_radix_cache", False):
            raise ValueError(
                "A matrix memory server requires --disable-radix-cache: a shared "
                "prefix would outlive the memory state its KV rows were built from"
            )
        disaggregation = getattr(server_args, "disaggregation_mode", None)
        if disaggregation not in (None, "null", ""):
            # Decode-side state is published on the rank that owns the session, but
            # PD moves requests between ranks, so a publish could land on a rank
            # that never sees the session again. Reject the configuration instead
            # of serving it with a gate that cannot cover the transfer queues.
            raise ValueError(
                "A matrix memory server does not support PD disaggregation "
                f"(disaggregation_mode={disaggregation!r}): the publish gate cannot "
                "cover requests handed to another rank"
            )
        if getattr(server_args, "chunked_prefill_size", -1) not in (-1, None):
            from sglang.srt.memory.runtime.features import enabled

            if enabled("QUERY_CHUNKS"):
                logger.info(
                    "Query chunked prefill enabled with budget %s",
                    server_args.chunked_prefill_size,
                )
            else:
                logger.warning(
                    "Matrix memory commits are one complete prefill; chunked prefill is disabled"
                )
                server_args.chunked_prefill_size = -1
        if not getattr(server_args, "enable_streaming_session", False):
            logger.warning(
                "Matrix memory without --enable-streaming-session: no KV is retained, so "
                "every turn starts from an empty cache and a publish frees nothing"
            )
        return True

apply_server_defaults = Config.apply_server_defaults
declares_memory = Config.declares_memory
hf_value = Config.hf_value
memory_section = Config.memory_section
memory_server_enabled = Config.memory_server_enabled
runtime_config = Config.runtime_config
state_shapes = Config.state_shapes













