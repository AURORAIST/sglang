"""A commit delivered in several segments reads the transaction-start state.

One uninterrupted commit reads every token against the pre-commit state and only
advances its write state. Without pinning, a second segment reads the state the
first segment already wrote, so the same payload produces different memory
content and different logprobs.
"""

import torch

from sglang.srt.memory.protocol import MemoryRequest
from sglang.srt.memory.runtime.executor import MemoryRuntime
from sglang.srt.memory.runtime.plan import Sample, StepPlan
from sglang.srt.memory.runtime.state import StatePool

RID = "memt|s1|commit:4|n1"
PUBLISHED = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
CANDIDATE = torch.tensor([[[[9.0, 9.0], [9.0, 9.0]]]])


class RecordingCompute:
    """Records the read source and the write destination of one commit step."""

    def __init__(self):
        self.calls = []

    def packed(self, rows, states, *, lengths, commit, write_states):
        self.calls.append(
            {
                "read": states.clone(),
                "write": write_states.clone(),
                "aliased": states.data_ptr() == write_states.data_ptr(),
            }
        )
        final = torch.zeros((len(lengths), 1, 2, 2))
        return torch.zeros((len(rows), 1)), final


def build(pinned):
    pool = StatePool(
        {0: (1, 1, 2, 2)},
        max_sessions_per_rank=2,
        max_inflight_commits_per_rank=1,
        device="cpu",
    )
    runtime = MemoryRuntime(pool)
    # The runtime owns the session table the executor prepares against.
    sessions = runtime.worker_sessions
    sessions.create("s1")
    sessions.begin("s1", "tx")
    published = pool.published("s1")
    pool.storage[0][published.slot] = PUBLISHED
    candidate = sessions.transaction("s1", "tx").handle
    # The first segment already wrote the candidate; the published slot stays.
    pool.storage[0][candidate.slot] = CANDIDATE
    sessions.prepare(RID, "tx")
    runtime.commit_read_pinned = pinned
    request = MemoryRequest.from_rid(RID)
    runtime.plan = StepPlan((Sample(request, 0, 4, 0, False),), 4)
    return runtime, pool, published.slot, candidate.slot


def test_commit_reads_the_transaction_start_state():
    runtime, pool, published, candidate = build(pinned=True)
    compute = RecordingCompute()
    hidden = torch.zeros(4, 1)
    runtime._run_prepared(0, hidden, torch.zeros(4, 1), compute)

    assert len(compute.calls) == 1
    call = compute.calls[0]
    assert not call["aliased"]
    assert torch.equal(call["read"], PUBLISHED)
    assert torch.equal(call["write"], CANDIDATE)
    # The step's final state lands in the candidate, never in the published slot.
    assert torch.equal(pool.storage[0][published], PUBLISHED)
    assert torch.equal(pool.storage[0][candidate], torch.zeros(1, 1, 2, 2))


def test_unpinned_commit_keeps_the_advancing_read_source():
    runtime, _, _, _ = build(pinned=False)
    compute = RecordingCompute()
    hidden = torch.zeros(4, 1)
    runtime._run_prepared(0, hidden, torch.zeros(4, 1), compute)

    call = compute.calls[0]
    assert call["aliased"]
    assert torch.equal(call["read"], CANDIDATE)
