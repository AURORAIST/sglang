"""Install explicit session control and native /generate admission."""

import copy

from fastapi import Request

from sglang.srt.memory.runtime.admission import MemoryRequestMiddleware
from sglang.srt.memory.runtime.service import SessionService



class Http:
    @staticmethod
    def install_http(http_server, identity, *, dp_size):
        snapshot = copy.deepcopy(identity)
        service = SessionService(
            lambda: http_server.get_global_state().tokenizer_manager.memt_control,
            snapshot,
            dp_size=dp_size,
            native_stream_incremental=lambda: bool(
                http_server.get_global_state().tokenizer_manager.incremental_streaming_output
            ),
        )

        async def get_identity():
            return copy.deepcopy(snapshot)

        async def capabilities():
            service.adaptive_budget.start()
            service.adaptive_eviction.start()
            manager = http_server.get_global_state().tokenizer_manager
            return {
                **(await service.capabilities()),
                "query_stream": True,
                "stream_format": "cumulative",
                "native_stream_format": "incremental"
                if manager.incremental_streaming_output
                else "cumulative",
                "kv_retention": bool(manager.server_args.enable_streaming_session),
            }

        async def get_stats():
            # The account lives in the scheduler processes; the tokenizer only
            # aggregates their answers, so this is the same view the eviction
            # policy ranks sessions with.
            service.adaptive_budget.start()
            service.adaptive_eviction.start()
            return await service.rank_stats()

        async def get_vdq():
            # Decision-layer view for experiments: predictions, ledger and the
            # admission counters the scheduler actually used.
            return await service.vdq_stats()

        async def flush_retired():
            # /memt/stats is the view of what exists now; the counters a closed
            # lifecycle left behind are a separate account an experiment clears
            # before its own round.
            service.adaptive_budget.start()
            service.adaptive_eviction.start()
            return await service.flush_retired()

        async def get_config():
            """Live experiment knobs (tile, query-chunks), overriding env defaults."""
            manager = http_server.get_global_state().tokenizer_manager
            channel = getattr(manager, "memt_control", None)
            if channel is None:
                return {"error": "memt_control not initialised"}
            # Ask rank 0 for its view; all ranks share the same runtime config.
            result = await channel.call(0, "set_config")
            return result

        async def set_config(request: Request):
            """Hot-swap tile / query-chunks mid-run.

            Accepts: {"prefill_tile": 256, "query_chunks": true, "chunked_prefill_size": 512}
            Any subset is honoured; omitted fields keep their current value.
            Applied on every scheduler rank via ControlChannel.
            """
            body = await request.json()
            manager = http_server.get_global_state().tokenizer_manager
            channel = getattr(manager, "memt_control", None)
            if channel is None:
                raise RuntimeError("memt_control not initialised")
            dp_size = getattr(http_server.get_global_state().tokenizer_manager, "dp_size", 1)
            results = []
            for rank in range(dp_size):
                result = await channel.call(rank, "set_config", **body)
                results.append({"rank": rank, **result})
            return {"results": results}

        http_server.app.add_api_route("/memt/identity", get_identity, methods=["GET"])
        http_server.app.add_api_route("/memt/capabilities", capabilities, methods=["GET"])
        http_server.app.add_api_route("/memt/stats", get_stats, methods=["GET"])
        http_server.app.add_api_route("/memt/vdq", get_vdq, methods=["GET"])
        http_server.app.add_api_route(
            "/memt/retired/flush", flush_retired, methods=["POST"]
        )
        http_server.app.add_api_route("/memt/config", get_config, methods=["GET"])
        http_server.app.add_api_route("/memt/config", set_config, methods=["POST"])
        http_server.app.add_middleware(MemoryRequestMiddleware, service=service)

        async def _start_optimizer():
            # Bind the placement optimizer to the running server loop.
            service.optimizer.start()
            service.adaptive_budget.start()
            service.adaptive_eviction.start()

        async def _stop_optimizer():
            await service.adaptive_budget.stop()
            await service.adaptive_eviction.stop()
            await service.optimizer.stop()

        http_server.app.router.on_startup.append(_start_optimizer)
        http_server.app.router.on_shutdown.append(_stop_optimizer)
        return service

install_http = Http.install_http

