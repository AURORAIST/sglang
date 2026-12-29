"""A commit payload is laid down in scheduler slices, not one forward.

``MEMT_PREFILL_TILE`` is handed to the scheduler as the merged commit request's
own prefill chunk bound. The payload stays one native request with one receipt
and one publish; only its prefill is sliced, so other requests' decodes fit
between the slices. ``0`` leaves the split to the server's own policy.
"""

import json
import sys
import types
from types import SimpleNamespace

import pytest

from sglang.srt.memory import control as memt_control
from sglang.srt.memory.mount import SessionMemory
from sglang.srt.memory.protocol import MemoryRequest, ReceiptStatus
from sglang.srt.memory.runtime.executor import MemoryRuntime
from sglang.srt.memory.runtime.features import Features
freeze_gc_after_warmup = Features.freeze_gc_after_warmup
prefill_tile = Features.prefill_tile
from sglang.srt.memory.runtime.plan import StepPlan
from sglang.srt.memory.runtime.state import StatePool

PAYLOAD = tuple(range(96))
FIRST = "memt|s1|commit:64|n1"
SECOND = "memt|s1|commit:32|n2"


class _TokenizedGenerateReqInput:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _GetInternalStateReq:
    def __init__(self, rid):
        self.rid = rid


class _GetInternalStateReqOutput:
    def __init__(self, rid=None, internal_state=None):
        self.rid = rid
        self.internal_state = internal_state


class _SamplingParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def normalize(self, tokenizer):
        return None


class _Mode:
    def __init__(self, name: str):
        self.name = name

    def is_idle(self) -> bool:
        return self.name == "idle"

    def is_decode(self) -> bool:
        return self.name == "decode"

    def is_extend(self) -> bool:
        return self.name == "extend"


def extend_batch(rid: str, prefix: int, length: int) -> SimpleNamespace:
    return SimpleNamespace(
        forward_mode=_Mode("extend"),
        rids=[rid],
        extend_seq_lens_cpu=[length],
        extend_prefix_lens_cpu=[prefix],
        num_token_non_padded_cpu=None,
    )


sys.modules["sglang.srt.managers.io_struct"].TokenizedGenerateReqInput = (
    _TokenizedGenerateReqInput
)
sys.modules["sglang.srt.managers.io_struct"].GetInternalStateReq = _GetInternalStateReq
sys.modules["sglang.srt.managers.io_struct"].GetInternalStateReqOutput = (
    _GetInternalStateReqOutput
)
if "sglang.srt.sampling.sampling_params" not in sys.modules:
    _sampling = types.ModuleType("sglang.srt.sampling.sampling_params")
    _sampling.SamplingParams = _SamplingParams
    sys.modules["sglang.srt.sampling.sampling_params"] = _sampling


class FakeCache:
    def __init__(self):
        self.stamps = {}
        self.admission_versions = {}
        self.commit_slots = {}

    def set_memory_version(self, session_id, version):
        self.stamps[session_id] = version

    def commit_slot(self, session_id):
        return self.commit_slots.get(session_id)

    def discard_commit_slot(self, session_id):
        return self.commit_slots.pop(session_id, None) is not None


class FakeIpc:
    def __init__(self):
        self.sent = []

    def send_output(self, output, recv_req=None):
        self.sent.append((output, recv_req))


class FakeScheduler:
    """Stands in for the scheduler: a handed-over request either queues or not."""

    def __init__(self):
        self.server_args = SimpleNamespace(enable_streaming_session=True)
        self.tree_cache = FakeCache()
        self.session_controller = {}
        self.chunked_prefill_size = None
        self.max_prefill_tokens = 4096
        self.max_req_input_len = 8192
        self.tokenizer = None
        self.ps = SimpleNamespace(dp_rank=0, attn_tp_size=1)
        self.ipc_channels = SimpleNamespace(send_to_tokenizer=FakeIpc())
        self.memory = None
        self.enqueued = []
        self.waiting_queue = self.enqueued
        self.rejection = None

    def handle_generate_request(self, recv_req):
        if self.rejection is not None:
            return SimpleNamespace(abort_message=self.rejection)
        self.enqueued.append(recv_req)
        return None


@pytest.fixture()
def tiled(monkeypatch):
    monkeypatch.setenv("MEMT_PREFILL_TILE", "64")
    pool = StatePool(
        {0: (1, 1, 2, 2)},
        max_sessions_per_rank=2,
        max_inflight_commits_per_rank=2,
        device="cpu",
    )
    runtime = MemoryRuntime(pool)
    scheduler = FakeScheduler()
    memory = SessionMemory(scheduler, runtime)
    scheduler.memory = memory
    published = []
    controls = []

    def control(envelope):
        controls.append(dict(envelope))
        action, session = envelope["action"], envelope.get("session")
        if action == "prepare":
            runtime.worker_sessions.prepare(
                envelope["request_id"],
                envelope.get("transaction"),
                receipt=envelope.get("receipt"),
                payload=envelope.get("input_ids"),
            )
        elif action == "fence":
            ids = runtime.worker_sessions.fence(session, envelope.get("request_id"))
            runtime.worker_sessions.finalize_release(ids)
        elif action == "rewind":
            runtime.worker_sessions.rewind(envelope["request_id"])
        elif action == "publish":
            runtime.worker_sessions.publish(session, envelope["transaction"])
        elif action == "abort":
            runtime.worker_sessions.abort(session, envelope["transaction"])
        return {"status": "ok"}

    def execute(scheduler, envelope):
        published.append(dict(envelope))
        memory.before_control(envelope)
        try:
            runtime.worker_sessions.publish(
                envelope["session"], envelope["transaction"]
            )
        finally:
            memory.after_control(envelope, True)
        return {"published_version": memory.published.get(envelope["session"], 0)}

    monkeypatch.setattr(memory, "_control", control)
    monkeypatch.setattr(memt_control, "execute_control", execute)
    runtime.worker_sessions.create("s1")
    runtime.worker_sessions.begin("s1", "tx")
    memory._adopt("s1")
    return SimpleNamespace(
        memory=memory,
        runtime=runtime,
        scheduler=scheduler,
        published=published,
        controls=controls,
        sessions=runtime.worker_sessions,
    )


def segment(state, rid, ids, transaction="tx"):
    request = MemoryRequest.from_rid(rid)
    state.memory._control(
        {
            "action": "prepare",
            "session": request.session,
            "request_id": rid,
            "transaction": transaction,
            "receipt": request.nonce,
            "input_ids": list(ids),
        }
    )
    state.memory._control(
        {"action": "fence", "session": request.session, "request_id": rid}
    )


def publish_envelope(transaction="tx"):
    return {"rank": 0, "action": "publish", "session": "s1", "transaction": transaction}


def control_request():
    return SimpleNamespace(rid="memt-control-v1:" + json.dumps({"action": "publish"}))


def start_publish(state):
    segment(state, FIRST, PAYLOAD[:64])
    segment(state, SECOND, PAYLOAD[64:])
    assert state.memory.defer_publish(publish_envelope(), control_request()) is True
    return state.scheduler.enqueued[0].rid


# -- the switch --


def test_the_tile_defaults_to_64():
    # A sliced payload is bit-exact against an unsliced one only where every
    # kernel is slice-invariant; the extend attention now is, but a trailing
    # Both kernel causes of slice-dependent numerics are fixed, so the split is on.
    assert prefill_tile(environment={}) == 64
    assert prefill_tile(environment={"MEMT_PREFILL_TILE": "64"}) == 64


def test_the_tile_can_be_switched_off_and_rejects_garbage():
    assert prefill_tile(environment={"MEMT_PREFILL_TILE": "0"}) == 0
    assert prefill_tile(environment={"MEMT_PREFILL_TILE": "128"}) == 128
    with pytest.raises(ValueError):
        prefill_tile(environment={"MEMT_PREFILL_TILE": "half"})


# -- the payload is one request, sliced by the scheduler --


def test_publish_hands_over_one_sliced_request(tiled):
    rid = start_publish(tiled)

    [native] = tiled.scheduler.enqueued
    # One request, the whole payload, with the tile as its prefill bound.
    assert tuple(native.input_ids) == PAYLOAD
    assert MemoryRequest.from_rid(native.rid).length == len(PAYLOAD)
    assert native.chunk_tokens == 64
    assert MemoryRequest.from_rid(native.rid) == MemoryRequest.from_rid(rid)
    # The publish still owes its reply to the forward of that request.
    assert tiled.scheduler.ipc_channels.send_to_tokenizer.sent == []
    assert "s1" in tiled.memory.publishing


def test_each_slice_writes_but_only_the_last_one_finishes(tiled):
    rid = start_publish(tiled)

    tiled.sessions.advance(rid, 64)

    record = tiled.sessions.requests[rid]
    assert (record.written, record.complete) == (64, False)
    receipts = tiled.sessions.transactions["s1"].receipts
    assert receipts[MemoryRequest.from_rid(rid).nonce] == ReceiptStatus.PENDING
    assert tiled.published == []

    tiled.sessions.advance(rid, 32)

    assert (record.written, record.complete) == (len(PAYLOAD), True)
    assert receipts[MemoryRequest.from_rid(rid).nonce] == ReceiptStatus.APPLIED
    # The publish is still the retire's: the last slice only wrote the rows.
    assert tiled.published == []

    tiled.memory.retire(rid, succeeded=True)

    [published] = tiled.published
    assert published["action"] == "publish"
    assert tiled.memory.version("s1") == 1
    assert "s1" not in tiled.sessions.transactions
    [(output, _)] = tiled.scheduler.ipc_channels.send_to_tokenizer.sent
    assert output.internal_state["ok"] is True
    assert tiled.memory._deferred_publish == {}


def test_a_payload_that_never_reaches_its_last_token_fails_the_publish(tiled):
    rid = start_publish(tiled)
    tiled.sessions.advance(rid, 64)

    tiled.memory.retire(rid, succeeded=False)

    assert tiled.published == []
    [(output, _)] = tiled.scheduler.ipc_channels.send_to_tokenizer.sent
    assert output.internal_state["ok"] is False
    assert "did not finish" in output.internal_state["error"]
    assert tiled.memory.publishing == set()


def test_slices_cannot_overtake_the_payload(tiled):
    rid = start_publish(tiled)
    tiled.sessions.advance(rid, 64)

    with pytest.raises(RuntimeError, match="exceed"):
        tiled.sessions.advance(rid, 64)


def test_a_retracted_slice_rolls_back_instead_of_failing_the_publish(tiled):
    """Preemption retries the payload from its first token, writes undone."""
    rid = start_publish(tiled)
    tiled.sessions.advance(rid, 64)

    tiled.memory.on_retract(SimpleNamespace(rid=rid))

    # The candidate is back at the transaction's start and the request is kept:
    # the retried slice is the payload's first write again.
    assert [item["action"] for item in tiled.controls].count("rewind") == 1
    assert tiled.sessions.requests[rid].written == 0
    assert list(tiled.memory._deferred_publish) == [rid]
    assert tiled.published == []

    tiled.sessions.advance(rid, len(PAYLOAD))
    tiled.memory.retire(rid, succeeded=True)

    assert tiled.memory.version("s1") == 1
    assert tiled.memory._deferred_publish == {}


def test_a_slice_that_wrote_nothing_is_retried_without_a_rollback(tiled):
    rid = start_publish(tiled)

    tiled.memory.on_retract(SimpleNamespace(rid=rid))

    assert [item["action"] for item in tiled.controls].count("rewind") == 0
    assert tiled.sessions.requests[rid].written == 0
    assert list(tiled.memory._deferred_publish) == [rid]


def test_a_rewind_restores_the_candidates_starting_state(tiled):
    rid = start_publish(tiled)
    record = tiled.sessions.requests[rid]
    tiled.sessions.advance(rid, 64)

    storage = tiled.sessions.pool.storage[0]
    storage[record.slot].fill_(7)
    published = tiled.sessions.pool.published("s1").slot

    tiled.sessions.rewind(rid)

    assert bool((storage[record.slot] == storage[published]).all())
    assert record.written == 0


# -- switching the split off --


def test_tile_zero_keeps_the_server_policy(tiled, monkeypatch):
    monkeypatch.setenv("MEMT_PREFILL_TILE", "0")
    segment(tiled, FIRST, PAYLOAD[:64])
    segment(tiled, SECOND, PAYLOAD[64:])

    tiled.memory.defer_publish(publish_envelope(), control_request())

    [native] = tiled.scheduler.enqueued
    assert tuple(native.input_ids) == PAYLOAD
    assert native.chunk_tokens == 0


# -- a commit slice is a prefix extension of its own payload --


def test_a_slice_continues_the_prefix_it_already_wrote(tiled):
    rid = start_publish(tiled)

    plan = StepPlan.from_batch(extend_batch(rid, 64, 32))

    sample = plan.samples[0]
    assert (sample.start, sample.stop) == (0, 32)
    assert plan.token_count == 32


def test_a_slice_beyond_the_payload_is_rejected(tiled):
    rid = start_publish(tiled)

    with pytest.raises(ValueError):
        StepPlan.from_batch(extend_batch(rid, 80, 32))


def test_gc_is_frozen_after_warmup_by_default(monkeypatch):
    monkeypatch.delenv("MEMT_FREEZE_GC", raising=False)
    assert freeze_gc_after_warmup() is True
    monkeypatch.setenv("MEMT_FREEZE_GC", "0")
    assert freeze_gc_after_warmup() is False
    monkeypatch.setenv("MEMT_FREEZE_GC", "yes")
    with pytest.raises(ValueError, match="MEMT_FREEZE_GC"):
        freeze_gc_after_warmup()
