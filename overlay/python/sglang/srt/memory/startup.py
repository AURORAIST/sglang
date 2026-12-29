"""Reject unsupported memory launch configurations before any worker exists.

``memt_sglang`` enforced its launch policy in its own launcher, which also
pinned the native execution mode (eager, no overlap). The native SGLang entry
points have no such layer, so the same policy and the same defaults are applied
here, in the parent process, before subprocesses and CUDA contexts are created.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Mapping

from sglang.srt.memory.config import declares_memory

logger = logging.getLogger(__name__)

_GRAPH_FLAGS = ("--decode-backend", "--prefill-backend")



class Startup:
    @staticmethod
    def _config_file(argv) -> str | None:
        """Detect the ``--config`` meta-argument, which SGLang merges before parsing."""
        for value in argv:
            if value == "--config":
                return "<merged>"
            if value.startswith("--config="):
                return value.partition("=")[2]
        return None

    @staticmethod
    def _graph_requested(argv) -> bool:
        """Whether the command line asked for a CUDA graph layout explicitly."""
        return any(
            value in _GRAPH_FLAGS or "cuda-graph" in value
            for value in argv
            if value.startswith("--")
        )

    @staticmethod
    def _hf_mapping(model_config) -> Mapping:
        hf_config = getattr(model_config, "hf_config", None)
        if hf_config is None:
            raise ValueError("A matrix memory server requires an HF config")
        return hf_config if isinstance(hf_config, Mapping) else hf_config.to_dict()

    @staticmethod
    def _apply_launcher_defaults(server_args, argv) -> None:
        """Keep the launcher's eager defaults; explicit native flags still win."""
        from sglang.srt.memory.runtime.features import (
            enabled,
            overlap_phases,
            sync_graph_config,
        )
        from sglang.srt.model_executor.cuda_graph_config import Backend

        if not getattr(server_args, "disable_overlap_schedule", False) and not any(
            overlap_phases()
        ):
            logger.warning(
                "Matrix memory defaults to overlap scheduling disabled; "
                "pass --disable-overlap-schedule to silence this and keep it explicit"
            )
            server_args.disable_overlap_schedule = True

        graph = getattr(server_args, "cuda_graph_config", None)
        if graph is not None and not _graph_requested(argv):
            for phase in ("prefill", "decode"):
                config = (
                    graph[phase] if isinstance(graph, Mapping) else getattr(graph, phase)
                )
                backend = (
                    config.get("backend") if isinstance(config, Mapping) else config.backend
                )
                if backend != Backend.DISABLED and not enabled(phase.upper() + "_GRAPH"):
                    logger.warning(
                        "Matrix memory defaults to a disabled %s CUDA graph; "
                        "enable MEMT_EXPERIMENT_%s_GRAPH and a breakable backend to opt in",
                        phase,
                        phase.upper(),
                    )
                    if isinstance(config, Mapping):
                        config["backend"] = Backend.DISABLED
                    else:
                        config.backend = Backend.DISABLED

        if getattr(server_args, "chunked_prefill_size", -1) != -1:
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
        if graph is not None:
            sync_graph_config(server_args)

    @staticmethod
    def enforce_memory_startup(server_args, *, config_file=None, argv=None) -> bool:
        """Apply the MemT launch policy; return False for ordinary models."""
        model_config = getattr(server_args, "model_config", None)
        if not declares_memory(model_config):
            return False
        from sglang.srt.memory.validation import (
            validate_model_config,
            validate_runtime_config,
            validate_server_args,
        )

        argv = sys.argv[1:] if argv is None else argv
        hf_config = _hf_mapping(model_config)
        model, memory_config = validate_model_config(hf_config)
        override = json.loads(getattr(server_args, "json_model_override_args", "") or "{}")
        runtime = validate_runtime_config(hf_config, override, {})
        _apply_launcher_defaults(server_args, argv)
        validate_server_args(
            server_args,
            model,
            chunk_tokens=memory_config.chunk_tokens,
            runtime=runtime,
            config_file=config_file if config_file is not None else _config_file(argv),
        )
        # A malformed tenant key map is a launch error, not a runtime surprise:
        # validating here keeps the parent from starting workers it will only
        # refuse to serve requests from.
        from sglang.srt.memory.runtime.tenancy import TenantDirectory

        TenantDirectory.from_env()
        return True

_apply_launcher_defaults = Startup._apply_launcher_defaults
_config_file = Startup._config_file
_graph_requested = Startup._graph_requested
_hf_mapping = Startup._hf_mapping
enforce_memory_startup = Startup.enforce_memory_startup









