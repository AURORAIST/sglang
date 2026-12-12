# MemT residency acceptance

Run this checklist before merging the residency branch. The CPU/thread tests
are useful regressions. They do not validate real CUDA transfers or Gloo.

| Check | Command and environment |
| --- | --- |
| Real two-process Gloo and fault injection | `MEMT_TEST_GLOO=1 GLOO_SOCKET_IFNAME=lo pytest -q test/registered/unit/memory/test_residency_coordination.py -k two_rank_gloo_acceptance` on Linux with CPU Gloo and local TCP sockets |
| Linux CUDA, one GPU and TP=2 | `MEMT_ACCEPTANCE_RESIDENCY=1 MEMT_AUTO_EVICT=0 pytest -q test/memt/test_memt_residency.py -k preserves_forward` with the model and budget settings below |
| Mixed hot/cold trace | Add `MEMT_ACCEPTANCE_MIXED_TRACE=1` and run `pytest -q test/memt/test_memt_residency.py -k mixed_hot_cold`. Configure at least five logical and five Published GPU slots per rank. |

Set `MEMT_ACCEPTANCE_MODEL` to a local deployable MemT model, and set
`MEMT_ACCEPTANCE_SNAPSHOT_IDENTITY` and `MEMT_ACCEPTANCE_MEMORY_ENCODING` to
its snapshot identity and codec. Set `MEMT_MAX_HOST_STATE_BYTES` to a budget
that fits at least one complete Published state per worker. Use a model that
supports TP=2 for that check and inspect the pytest skip summary.

The real-server tests exercise synchronous D2H/H2D, compare Published snapshots
and greedy output token IDs, and check Published Version, allocator occupancy,
slot reuse generations, and outstanding leases. The audit shows the responding
TP rank's snapshot and counters. The two-process fault-injection test checks both
ranks independently after Prepare failure, Copy failure, partial Commit, and
Source Release failure.

## Cold-state API contract

| Operation | Behavior |
| --- | --- |
| Close a cold session | Releases the Host slot directly |
| Reset a cold session | Explicitly Restore, then Reset |
| Clone from a cold session | Explicitly Restore the source, then Clone |
| Evict a Candidate | Rejected while a transaction is open |
| Evict Published state | Supported for an idle session |


## PR4 pressure acceptance

With PR4 enabled, a single Worker Prepare or Begin handles capacity pressure,
TP victim agreement, eviction, and the final GPU Lease or Candidate allocation.
No scheduler request can claim the freed slot between those steps. The
coordinator uses the existing PR3 migration protocol. Its retry journal stops
inconsistent TP replays before a second eviction.

LRU orders eligible Sessions in creation order until their first access.
A request updates recency once after a successful Memory Forward; a successful
Publish also updates it. Prepare, Begin, Restore, Evict, and Status preserve
the prior order. A Query with memory reads disabled does not update recency.
The audit reports selections, completed evictions, terminal failures, missing
common candidates, and replay disagreements under `memt_slots.auto_eviction`.

On the same CUDA setup, run:

```sh
MEMT_ACCEPTANCE_PR4=1 pytest -q test/memt/test_memt_residency.py -k pr4_capacity_pressure
```

Use a model with at least three logical sessions per rank and a Host budget
large enough for two complete Published states per worker. The fixture
enables automatic eviction and limits GPU residency to two Published slots.
It verifies the selected LRU victim, automatic recovery on Query, Published
version and tensor equality, greedy output equality, and final resource counts.

### PR4 mixed trace on CUDA

Configure at least five logical Sessions, a Host budget that fits at least four
complete Published states per worker, and a model that supports TP=2. The
fixture sets the Published GPU limit to two. Run the single-GPU case first and
advance to TP=2 after it passes:

```sh
MEMT_ACCEPTANCE_PR4=1 pytest -q 'test/memt/test_memt_residency.py::test_pr4_mixed_hot_cold_trace[gpu1]'
MEMT_ACCEPTANCE_PR4=1 pytest -q 'test/memt/test_memt_residency.py::test_pr4_mixed_hot_cold_trace[tp2]'
```

The trace checks its expected LRU resident set and eviction counters after
every operation. It compares greedy token IDs and Published versions with
each Session's baseline, and checks the exact snapshot tensor bytes after
cold restores. The snapshot exporter returns TP rank 0's state. The audit
checks GPU and Host occupancy and active and retiring leases independently on
every TP rank, during the trace and after closing all Sessions. A skipped case
does not satisfy the CUDA acceptance gate.
