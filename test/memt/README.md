# MemT residency acceptance

Run this checklist before merging the residency branch. The CPU/thread tests
are useful regressions. They do not validate real CUDA transfers or Gloo.

| Check | Command and environment |
| --- | --- |
| Real two-process Gloo and fault injection | `MEMT_TEST_GLOO=1 GLOO_SOCKET_IFNAME=lo pytest -q test/registered/unit/memory/test_residency_coordination.py -k transfer_failure_and_commit_replay` on Linux with CPU Gloo and local TCP sockets |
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
