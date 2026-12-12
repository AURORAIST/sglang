"""Install explicit session control and native /generate admission."""

import copy

from sglang.srt.memory.runtime.admission import MemoryRequestMiddleware
from sglang.srt.memory.runtime.service import SessionService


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
        manager = http_server.get_global_state().tokenizer_manager
        return {
            **service.capabilities(),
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
        return await service.rank_stats()

    http_server.app.add_api_route("/memt/identity", get_identity, methods=["GET"])
    http_server.app.add_api_route("/memt/capabilities", capabilities, methods=["GET"])
    http_server.app.add_api_route("/memt/stats", get_stats, methods=["GET"])
    http_server.app.add_middleware(MemoryRequestMiddleware, service=service)

    async def _start_optimizer():
        # Bind the placement optimizer to the running server loop.
        service.optimizer.start()

    async def _stop_optimizer():
        await service.optimizer.stop()

    http_server.app.router.on_startup.append(_start_optimizer)
    http_server.app.router.on_shutdown.append(_stop_optimizer)
    return service
