"""Invalidation must reach every request that could still run on old state."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sglang.srt.memory import config
from sglang.srt.memory.control import Control
_fence_session_requests = Control._fence_session_requests


class Req:
    def __init__(self, rid: str, session: str = "s1", finished: bool = False):
        self.rid = rid
        self.session = SimpleNamespace(session_id=session)
        self._finished = finished

    def finished(self) -> bool:
        return self._finished


def _scheduler(**overrides):
    values = {
        "ps": SimpleNamespace(pp_size=1, dp_rank=0),
        "running_batch": SimpleNamespace(reqs=[Req("r-run")]),
        "last_batch": SimpleNamespace(reqs=[Req("r-last")]),
        "waiting_queue": [Req("r-wait")],
        "chunked_req": Req("r-chunk"),
        "abort_request": lambda request: overrides.setdefault("aborted", []).append(
            request.rid
        ),
    }
    values.update({k: v for k, v in overrides.items() if k != "aborted"})
    return SimpleNamespace(**values)


def test_fence_covers_batches_queue_and_chunked_request():
    aborted: list = []
    scheduler = _scheduler(aborted=aborted)

    fenced = _fence_session_requests(scheduler, "s1")

    # A chunked prefill lives outside every batch; missing it would leave a
    # forward running on the superseded state.
    assert fenced == ["r-run", "r-last", "r-wait", "r-chunk"]
    assert aborted == fenced


def test_fence_covers_the_grammar_queue():
    """Grammar compilation queues requests outside the scheduler entirely."""
    aborted: list = []
    scheduler = _scheduler(
        aborted=aborted,
        waiting_queue=[],
        chunked_req=None,
        grammar_manager=SimpleNamespace(
            grammar_queue=[
                Req("r-grammar"),
                Req("r-grammar-done", finished=True),
                Req("r-grammar-other", session="s2"),
            ]
        ),
    )

    assert _fence_session_requests(scheduler, "s1") == ["r-run", "r-last", "r-grammar"]
    assert aborted == ["r-run", "r-last", "r-grammar"]


def test_fence_skips_finished_and_other_sessions():
    scheduler = _scheduler(
        running_batch=SimpleNamespace(reqs=[Req("r-done", finished=True)]),
        last_batch=SimpleNamespace(reqs=[Req("r-other", session="s2")]),
        waiting_queue=[Req("r-wait")],
        chunked_req=None,
    )

    assert _fence_session_requests(scheduler, "s1") == ["r-wait"]


def test_pipeline_parallel_fences_every_microbatch(monkeypatch):
    scheduler = _scheduler(
        ps=SimpleNamespace(pp_size=2, dp_rank=0),
        running_mbs=[SimpleNamespace(reqs=[Req("r-mb1")])],
        mbs=[SimpleNamespace(reqs=[Req("r-mb2")])],
        waiting_queue=[],
        chunked_req=None,
    )

    assert _fence_session_requests(scheduler, "s1") == ["r-mb1", "r-mb2"]


def test_a_memory_server_refuses_pd_disaggregation(monkeypatch):
    monkeypatch.setattr(config, "declares_memory", lambda model_config: True)
    server_args = SimpleNamespace(
        model_config=object(),
        disable_radix_cache=True,
        chunked_prefill_size=-1,
        enable_streaming_session=True,
        disaggregation_mode="prefill",
    )

    with pytest.raises(ValueError) as error:
        config.apply_server_defaults(server_args)

    assert "PD disaggregation" in str(error.value)
