"""A commit delivered in several segments continues the state it already wrote.

Each segment is a native request of its own, so without continuation the second
segment prefills from zero and the layer-0 KV and recurrent state diverge from
one uninterrupted prefill of the same payload. Admission prepends the payload the
earlier segments wrote, which makes the segment an ordinary prefix extension; the
step plan must still bill only the new tokens.
"""

from types import SimpleNamespace

import pytest

from sglang.srt.memory.mount import SessionMemory
from sglang.srt.memory.runtime.executor import MemoryRuntime
from sglang.srt.memory.runtime.features import Features
commit_continuation = Features.commit_continuation
from sglang.srt.memory.runtime.plan import StepPlan
from sglang.srt.memory.runtime.state import StatePool

PAYLOAD = tuple(range(96))
FIRST = "memt|s1|commit:64|n1"
SECOND = "memt|s1|commit:32|n2"
CARRIED, SEGMENT = PAYLOAD[:64], PAYLOAD[64:]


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


# -- the switch --


def test_commit_continuation_is_on_by_default():
    assert commit_continuation(environment={}) is True
    assert commit_continuation(environment={"MEMT_COMMIT_CONTINUATION": "0"}) is False
    with pytest.raises(ValueError):
        commit_continuation(environment={"MEMT_COMMIT_CONTINUATION": "yes"})


# -- the step plan bills the new tokens, not the carried payload --


def test_a_continuing_segment_is_billed_by_its_new_tokens_only():
    plan = StepPlan.from_batch(
        extend_batch(SECOND, len(CARRIED), len(SEGMENT)), {SECOND: len(CARRIED)}
    )

    sample = plan.samples[0]
    assert (sample.start, sample.stop) == (0, len(SEGMENT))
    assert plan.token_count == len(SEGMENT)


def test_a_prefix_admission_did_not_carry_is_rejected():
    with pytest.raises(ValueError):
        StepPlan.from_batch(extend_batch(SECOND, len(CARRIED), len(SEGMENT)))

    with pytest.raises(ValueError):
        StepPlan.from_batch(
            extend_batch(SECOND, len(CARRIED) - 4, len(SEGMENT)),
            {SECOND: len(CARRIED)},
        )


def test_the_executor_plans_the_admission_decision():
    pool = StatePool(
        {0: (1, 1, 2, 2)},
        max_sessions_per_rank=2,
        max_inflight_commits_per_rank=1,
        device="cpu",
    )
    runtime = MemoryRuntime(pool)
    sessions = runtime.worker_sessions
    sessions.create("s1")
    sessions.begin("s1", "tx")
    sessions.prepare(SECOND, "tx")
    sessions.requests[SECOND].carried = len(CARRIED)

    plan = runtime.begin(extend_batch(SECOND, len(CARRIED), len(SEGMENT)))

    assert plan.token_count == len(SEGMENT)
    assert plan.samples[0].stop - plan.samples[0].start == len(SEGMENT)


# -- admission carries the previous segments' payload --


class FakeCache:
    """Stands in for the streaming cache: only the commit slot is observed."""

    def __init__(self):
        self.commit_slots = {}
        self.discarded = []
        self.stamps = {}

    def set_memory_version(self, session_id, version):
        self.stamps[session_id] = version

    def commit_slot(self, session_id):
        return self.commit_slots.get(session_id)

    def discard_commit_slot(self, session_id):
        if self.commit_slots.pop(session_id, None) is None:
            return False
        self.discarded.append(session_id)
        return True


class FakeScheduler:
    def __init__(self):
        self.server_args = SimpleNamespace(enable_streaming_session=True)
        self.tree_cache = FakeCache()
        self.session_controller = {}
        # The scheduler normalizes a non-positive budget to None; a commit is only
        # admissible in that state.
        self.chunked_prefill_size = None


class FakeRuntime:
    def __init__(self):
        self.kv_sessions = set()
        self.worker_sessions = SimpleNamespace(requests={}, residency=None)


@pytest.fixture()
def mount(monkeypatch):
    runtime, scheduler = FakeRuntime(), FakeScheduler()
    memory = SessionMemory(scheduler, runtime)
    scheduler.memory = memory
    envelopes = []

    def control(envelope):
        envelopes.append(dict(envelope))
        return {"status": "ok"}

    monkeypatch.setattr(memory, "_control", control)
    return memory, runtime, scheduler, envelopes


def commit_record(rid: str = SECOND, *, session: str = "s1", length: int = 32):
    record = SimpleNamespace(
        request=SimpleNamespace(session=session, operation="commit", length=length, rid=rid),
        complete=False,
        carried=0,
    )
    return record


def generate(rid: str, input_ids) -> SimpleNamespace:
    return SimpleNamespace(
        rid=rid, session_id=None, session_params=None, input_ids=list(input_ids)
    )


def keep_previous_segment(scheduler, tokens=CARRIED):
    scheduler.tree_cache.commit_slots["s1"] = SimpleNamespace(
        kv=object(), prefix_token_ids=tuple(tokens)
    )


def test_admission_prepends_the_payload_the_previous_segments_wrote(mount, monkeypatch):
    # Continuation is the per-segment path: a merged commit has one forward and
    # therefore nothing to continue.
    monkeypatch.setenv("MEMT_COMMIT_MERGE", "0")
    memory, runtime, scheduler, _ = mount
    keep_previous_segment(scheduler)
    record = commit_record()
    runtime.worker_sessions.requests[SECOND] = record
    recv_req = generate(SECOND, SEGMENT)

    assert memory.check_admission(recv_req) is None

    # The native request now carries the whole payload, so the scheduler matches
    # the carried prefix and the model only runs the new tokens.
    assert tuple(recv_req.input_ids) == PAYLOAD
    assert record.carried == len(CARRIED)


def test_admission_keeps_a_segment_alone_when_continuation_is_off(
    mount, monkeypatch
):
    monkeypatch.setenv("MEMT_COMMIT_CONTINUATION", "0")
    memory, runtime, scheduler, _ = mount
    keep_previous_segment(scheduler)
    record = commit_record()
    runtime.worker_sessions.requests[SECOND] = record
    recv_req = generate(SECOND, SEGMENT)

    assert memory.check_admission(recv_req) is None

    assert tuple(recv_req.input_ids) == SEGMENT
    assert record.carried == 0


def test_admission_rejects_a_payload_that_is_not_the_declared_segment(mount):
    memory, runtime, scheduler, _ = mount
    keep_previous_segment(scheduler)
    runtime.worker_sessions.requests[SECOND] = commit_record()

    rejection = memory.check_admission(generate(SECOND, PAYLOAD))

    assert rejection is not None
    assert "one complete prefill" in rejection.abort_message


# -- the kept segment is released with its transaction --


def test_a_publish_releases_the_kept_segment(mount):
    memory, _, scheduler, _ = mount
    memory._adopt("s1")
    keep_previous_segment(scheduler)

    memory.before_control({"action": "publish", "session": "s1"})
    memory.after_control({"action": "publish", "session": "s1"}, True)

    assert scheduler.tree_cache.discarded == ["s1"]
    assert scheduler.tree_cache.commit_slot("s1") is None


def test_an_abort_releases_the_kept_segment(mount):
    memory, _, scheduler, _ = mount
    memory._adopt("s1")
    keep_previous_segment(scheduler)

    memory.before_control({"action": "abort", "session": "s1"})
    memory.after_control({"action": "abort", "session": "s1"}, True)

    assert scheduler.tree_cache.discarded == ["s1"]


def test_a_session_close_releases_the_kept_segment(mount):
    memory, _, scheduler, _ = mount
    memory._adopt("s1")
    keep_previous_segment(scheduler)

    memory.close("s1", native_released=False)

    assert scheduler.tree_cache.commit_slot("s1") is None


def test_a_failed_fence_drops_the_kept_segment(mount, monkeypatch):
    memory, runtime, scheduler, _ = mount
    memory._adopt("s1")
    keep_previous_segment(scheduler)
    runtime.worker_sessions.requests[SECOND] = commit_record()

    def control(envelope):
        raise RuntimeError("scheduler is gone")

    monkeypatch.setattr(memory, "_control", control)
    memory.retire(SECOND, succeeded=True)

    assert scheduler.tree_cache.commit_slot("s1") is None
