"""A commit transaction's payload runs as one forward, at publish.

A segmented commit equals one uninterrupted prefill only if its segments are
stitched back together. Buffering the payload and forwarding it once at publish
removes the stitching: 64+32 and a single 96 are the same forward, so the
equality no longer depends on state carried across segments.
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
commit_merge = Features.commit_merge
from sglang.srt.memory.runtime.state import StatePool

PAYLOAD = tuple(range(96))
FIRST = "memt|s1|commit:64|n1"
SECOND = "memt|s1|commit:32|n2"


# The scheduler types a merged commit is handed to. This suite runs without the
# scheduler, so the two boundaries are stubbed the way the conftest stubs
# ``io_struct``: the behaviour under test is MemT's, not the request struct's.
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
    """Stands in for the streaming cache: version stamps and commit slots."""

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
    def __init__(self):
        self.server_args = SimpleNamespace(enable_streaming_session=True)
        self.tree_cache = FakeCache()
        self.session_controller = {}
        # A commit is only admissible when the scheduler normalized chunking off.
        self.chunked_prefill_size = None
        self.max_prefill_tokens = 4096
        self.max_req_input_len = 8192
        self.tokenizer = None
        self.ps = SimpleNamespace(dp_rank=0, attn_tp_size=1)
        self.ipc_channels = SimpleNamespace(send_to_tokenizer=FakeIpc())
        self.memory = None
        self.enqueued = []
        # The scheduler's waiting queue is where a handed-over request lands.
        self.waiting_queue = self.enqueued
        self.rejection = None

    def handle_generate_request(self, recv_req):
        """The scheduler's own entry point: it either queues or refuses."""
        if self.rejection is not None:
            return SimpleNamespace(abort_message=self.rejection)
        self.enqueued.append(recv_req)
        return None


@pytest.fixture()
def merged(monkeypatch):
    # These cases pin the un-split forward: the tile split has its own suite.
    monkeypatch.setenv("MEMT_PREFILL_TILE", "0")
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

    def control(envelope):
        # The worker handlers the control plane reaches, over the real
        # transaction state machine.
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
        sessions=runtime.worker_sessions,
    )


def segment(state, rid, ids, transaction="tx"):
    """One commit segment, admitted the way the tokenizer's control does it."""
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


def generate(rid, ids):
    return SimpleNamespace(
        rid=rid, session_id=None, session_params=None, input_ids=list(ids)
    )


# -- the switch --


def test_merge_is_on_by_default():
    assert commit_merge(environment={}) is True
    assert commit_merge(environment={"MEMT_COMMIT_MERGE": "0"}) is False
    with pytest.raises(ValueError):
        commit_merge(environment={"MEMT_COMMIT_MERGE": "no"})


# -- a segment only buffers its tokens --


def test_a_segment_is_buffered_without_a_forward(merged):
    segment(merged, FIRST, PAYLOAD[:64])

    transaction = merged.sessions.transactions["s1"]
    assert transaction.payload == list(PAYLOAD[:64])
    # Nothing reached the model: the segment's forward is the publish's.
    assert merged.scheduler.enqueued == []
    # The segment is still on the transaction's books, as its own receipt.
    assert transaction.receipts == {
        MemoryRequest.from_rid(FIRST).nonce: ReceiptStatus.APPLIED
    }
    assert merged.sessions.requests == {}


def test_a_partial_payload_starts_no_forward_until_publish(merged):
    segment(merged, FIRST, PAYLOAD[:64])

    # A segment on its own never runs: its forward is the publish's.
    assert merged.scheduler.enqueued == []
    assert merged.sessions.buffered_length("s1", "tx") == 64

    assert merged.memory.defer_publish(publish_envelope(), control_request()) is True

    assert len(merged.scheduler.enqueued) == 1
    assert tuple(merged.scheduler.enqueued[0].input_ids) == PAYLOAD[:64]


# -- publish runs the whole payload once --


def test_publish_runs_one_forward_for_the_whole_payload(merged):
    segment(merged, FIRST, PAYLOAD[:64])
    segment(merged, SECOND, PAYLOAD[64:])

    assert merged.memory.defer_publish(publish_envelope(), control_request()) is True

    assert len(merged.scheduler.enqueued) == 1
    native = merged.scheduler.enqueued[0]
    # One request, the whole payload, with the token count a single-block commit
    # of the same content would declare.
    assert tuple(native.input_ids) == PAYLOAD
    assert MemoryRequest.from_rid(native.rid).length == len(PAYLOAD)
    assert merged.sessions.transactions["s1"].payload == []


def test_publish_replies_only_after_the_merged_forward(merged):
    segment(merged, FIRST, PAYLOAD[:64])
    segment(merged, SECOND, PAYLOAD[64:])
    merged.memory.defer_publish(publish_envelope(), control_request())
    rid = merged.scheduler.enqueued[0].rid

    # Nothing has answered the publish yet: the forward has not run.
    assert merged.scheduler.ipc_channels.send_to_tokenizer.sent == []
    assert "s1" in merged.memory.publishing

    merged.sessions.advance(rid, len(PAYLOAD))
    merged.memory.retire(rid, succeeded=True)

    [published] = merged.published
    assert published["action"] == "publish"
    assert "s1" not in merged.sessions.transactions
    assert merged.memory.version("s1") == 1
    [(output, recv_req)] = merged.scheduler.ipc_channels.send_to_tokenizer.sent
    assert output.internal_state["ok"] is True
    assert output.internal_state["result"]["published_version"] == 1
    assert recv_req is not None


def test_a_forward_that_never_finishes_fails_the_publish(merged):
    segment(merged, FIRST, PAYLOAD[:64])
    merged.memory.defer_publish(publish_envelope(), control_request())
    rid = merged.scheduler.enqueued[0].rid

    merged.memory.retire(rid, succeeded=False)

    assert merged.published == []
    [(output, _)] = merged.scheduler.ipc_channels.send_to_tokenizer.sent
    assert output.internal_state["ok"] is False
    assert "did not finish" in output.internal_state["error"]
    # The session is not left believing a promotion happened.
    assert merged.memory.version("s1") == 0
    assert "s1" not in merged.memory.publishing


def test_an_abort_discards_the_buffer(merged):
    segment(merged, FIRST, PAYLOAD[:64])

    merged.memory._control({"action": "abort", "session": "s1", "transaction": "tx"})
    merged.memory.after_control({"action": "abort", "session": "s1"}, True)

    assert merged.memory.defer_publish(publish_envelope(), control_request()) is False
    assert merged.scheduler.enqueued == []


def test_a_session_close_fails_a_pending_publish(merged):
    segment(merged, FIRST, PAYLOAD[:64])
    merged.memory.defer_publish(publish_envelope(), control_request())

    merged.memory.close("s1", native_released=False)

    [(output, _)] = merged.scheduler.ipc_channels.send_to_tokenizer.sent
    assert output.internal_state["ok"] is False
    assert "closed" in output.internal_state["error"]


# -- fail-closed surprises --


def test_a_payload_beyond_the_prefill_limit_is_refused(merged):
    segment(merged, FIRST, PAYLOAD[:64])
    segment(merged, SECOND, PAYLOAD[64:])
    merged.scheduler.max_prefill_tokens = 64

    with pytest.raises(ValueError, match="max_prefill_tokens"):
        merged.memory.defer_publish(publish_envelope(), control_request())

    # Refused before the buffer was handed over: the transaction is untouched,
    # so the client can still abort or publish a shorter payload.
    assert merged.scheduler.enqueued == []
    assert merged.sessions.buffered_length("s1", "tx") == len(PAYLOAD)
    assert merged.memory.publishing == set()


def test_a_rejected_merged_request_leaves_nothing_pending(merged):
    segment(merged, FIRST, PAYLOAD[:64])
    merged.scheduler.rejection = "A commit cannot be split by chunked prefill"

    with pytest.raises(RuntimeError, match="chunked prefill"):
        merged.memory.defer_publish(publish_envelope(), control_request())

    assert merged.memory.publishing == set()
    assert merged.memory._deferred_publish == {}
    # Its receipt is aborted, so this transaction can never publish a partial
    # candidate.
    assert ReceiptStatus.ABORTED in merged.sessions.transactions["s1"].receipts.values()


def test_segments_that_only_buffer_leave_the_session_readable(merged):
    """Buffering is not a commit: the published state stays the readable one."""
    segment(merged, FIRST, PAYLOAD[:64])
    segment(merged, SECOND, PAYLOAD[64:])

    # Nothing ran, so no candidate exists and no read has to wait for a publish.
    assert "s1" not in merged.memory.pending_commit
    assert merged.memory.version("s1") == 0

    merged.memory.defer_publish(publish_envelope(), control_request())
    rid = merged.scheduler.enqueued[0].rid
    merged.sessions.advance(rid, len(PAYLOAD))
    merged.memory.retire(rid, succeeded=True)

    # The merged forward is what makes the session unreadable until the publish
    # promotion lands, and the promotion bumps exactly one version.
    assert merged.memory.version("s1") == 1


def test_an_abort_during_the_merged_forward_fails_the_publish(merged):
    segment(merged, FIRST, PAYLOAD[:64])
    merged.memory.defer_publish(publish_envelope(), control_request())
    rid = merged.scheduler.enqueued[0].rid

    # The transaction goes away while its merged forward is still queued.
    merged.memory.before_control({"action": "publish", "session": "s1"})
    stopped = []
    merged.scheduler.abort_request = lambda req: stopped.append(req.rid)
    merged.memory.after_control({"action": "abort", "session": "s1"}, True)

    # The queued forward is dropped before it can commit rows of a dead
    # transaction, and the client that asked to publish is told it failed.
    assert stopped == [rid]
    [(output, _)] = merged.scheduler.ipc_channels.send_to_tokenizer.sent
    assert output.internal_state["ok"] is False
    assert "aborted" in output.internal_state["error"]
    assert merged.memory._deferred_publish == {}
    # The session is not left "publishing" forever.
    assert merged.memory.publishing == set()
    assert merged.memory.version("s1") == 0


def test_a_worker_failed_publish_settles_the_deferred_reply(merged):
    """A promotion the worker refused cannot leave the publish waiting."""
    segment(merged, FIRST, PAYLOAD[:64])
    merged.memory.defer_publish(publish_envelope(), control_request())

    merged.memory.after_control({"action": "publish", "session": "s1"}, False)

    [(output, _)] = merged.scheduler.ipc_channels.send_to_tokenizer.sent
    assert output.internal_state["ok"] is False
    assert merged.memory._deferred_publish == {}
    assert merged.memory.version("s1") == 0


def test_a_kv_reset_fails_the_pending_merged_publish(merged):
    """Invalidating native KV invalidates the forward a publish is waiting on."""
    segment(merged, FIRST, PAYLOAD[:64])
    merged.memory.defer_publish(publish_envelope(), control_request())
    merged.memory.before_control({"action": "publish", "session": "s1"})

    merged.memory.after_control({"action": "kv_reset", "session": "s1"}, True)

    [(output, _)] = merged.scheduler.ipc_channels.send_to_tokenizer.sent
    assert output.internal_state["ok"] is False
    assert "invalidated" in output.internal_state["error"]
    assert merged.memory._deferred_publish == {}
    assert merged.memory.publishing == set()


def test_two_sessions_publish_only_their_own_payload(merged):
    merged.sessions.create("s2")
    merged.sessions.begin("s2", "tx2")
    merged.memory._adopt("s2")
    segment(merged, FIRST, PAYLOAD[:64])
    segment(merged, "memt|s2|commit:32|n3", PAYLOAD[64:], transaction="tx2")

    assert merged.memory.defer_publish(publish_envelope(), control_request()) is True
    assert tuple(merged.scheduler.enqueued[0].input_ids) == PAYLOAD[:64]
    # Publishing one session does not touch the other's buffer.
    assert merged.sessions.buffered_length("s2", "tx2") == 32

    second = {"rank": 0, "action": "publish", "session": "s2", "transaction": "tx2"}
    assert merged.memory.defer_publish(second, control_request()) is True
    assert tuple(merged.scheduler.enqueued[1].input_ids) == PAYLOAD[64:]
    assert merged.sessions.buffered_length("s1", "tx") == 0


def test_the_merged_request_is_admitted_while_the_session_publishes(merged):
    segment(merged, FIRST, PAYLOAD[:64])
    merged.memory.defer_publish(publish_envelope(), control_request())
    rid = merged.scheduler.enqueued[0].rid

    assert merged.memory.check_admission(generate(rid, PAYLOAD[:64])) is None
    # Another request of the same session still waits for the publish.
    merged.sessions.requests[SECOND] = SimpleNamespace(
        complete=False, carried=0, request=MemoryRequest.from_rid(SECOND)
    )
    rejection = merged.memory.check_admission(generate(SECOND, PAYLOAD[64:]))
    assert rejection is not None
    assert "publishing" in rejection.abort_message


# -- the switch turns the per-segment path back on --


def test_merge_off_publishes_without_a_forward(merged, monkeypatch):
    monkeypatch.setenv("MEMT_COMMIT_MERGE", "0")

    assert merged.memory.defer_publish(publish_envelope(), control_request()) is False
    assert merged.scheduler.enqueued == []


def test_merge_off_keeps_carrying_the_previous_segment(merged, monkeypatch):
    """The continuation path is untouched: a segment still extends its prefix."""
    monkeypatch.setenv("MEMT_COMMIT_MERGE", "0")
    merged.scheduler.tree_cache.commit_slots["s1"] = SimpleNamespace(
        kv=object(), prefix_token_ids=PAYLOAD[:64]
    )
    merged.sessions.prepare(SECOND, "tx")
    recv_req = generate(SECOND, PAYLOAD[64:])

    assert merged.memory.check_admission(recv_req) is None

    assert tuple(recv_req.input_ids) == PAYLOAD
    assert merged.sessions.requests[SECOND].carried == 64


def test_merge_on_never_carries_a_prefix(merged):
    merged.scheduler.tree_cache.commit_slots["s1"] = SimpleNamespace(
        kv=object(), prefix_token_ids=PAYLOAD[:64]
    )
    merged.sessions.prepare(SECOND, "tx")
    recv_req = generate(SECOND, PAYLOAD[64:])

    assert merged.memory.check_admission(recv_req) is None

    # One forward per transaction means nothing is continued across segments.
    assert tuple(recv_req.input_ids) == PAYLOAD[64:]
    assert merged.sessions.requests[SECOND].carried == 0


# -- the control channel withholds the reply --


def test_the_control_channel_withholds_the_publish_reply(merged):
    segment(merged, FIRST, PAYLOAD[:64])
    segment(merged, SECOND, PAYLOAD[64:])
    rid = memt_control.control_prefix() + json.dumps(publish_envelope())

    output = memt_control.dispatch_control(
        merged.scheduler, _GetInternalStateReq(rid)
    )

    # The answer is marked as owed, not given: the forward this message started
    # is what answers it.
    assert output.internal_state["deferred"] is True
    assert len(merged.scheduler.enqueued) == 1


def test_a_deferred_reply_leaves_the_publish_waiting():
    from sglang.srt.memory.runtime.control import ControlChannel

    class _Future:
        resolved = None

        def done(self):
            return self.resolved is not None

        def set_result(self, value):
            self.resolved = value

    future = _Future()
    channel = ControlChannel(SimpleNamespace())
    channel.pending["memt-control-v1:{}"] = (0, future)

    channel.receive(
        SimpleNamespace(
            rid="memt-control-v1:{}",
            internal_state={"rank": 0, "ok": False, "deferred": True},
        )
    )

    # Nothing resolved it: the publish still waits for the promotion.
    assert future.resolved is None
