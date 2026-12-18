import pytest
from memledger_lab.calibration.cost_model import CostModel
from memledger_lab.policies import make
from memledger_lab.simulator.engine import SimConfig, simulate
from memledger_lab.workloads.replay import Arrival

MIB = 1024 * 1024
COSTS = CostModel(
    query_base_ms=0.0,
    kv_read_ms_per_token=0.0,
    commit_base_ms=0.0,
    commit_ms_per_token=0.0,
    h2d_ms_per_mib=1.0,
    d2h_ms_per_mib=1.0,
    prefill_base_ms=0.0,
    prefill_ms_per_token=0.01,
)

def arrival(at, session, op="query", tokens=100, tenant=None, turn=0):
    return Arrival(
        at_ms=at,
        tenant=tenant or session.split("#")[0],
        group="quiet",
        session=session,
        wave=0,
        op=op,
        tokens=tokens,
        turn=turn,
    )

def config(**overrides):
    values = dict(
        gpu_slots=1,
        cpu_slots=1,
        kv_tokens=10_000,
        session_bytes=MIB,
        costs=COSTS,
    )
    values.update(overrides)
    return SimConfig(**values)

def test_replica_reuse_skips_second_eviction_copy():
    # Sequence:
    # 0.0: a#0 (prefill, resident in GPU)
    # 10.0: b#0 (a evicted to CPU, b prefill, resident in GPU)
    # 20.0: a#0 (a restored from CPU to GPU, b evicted to CPU, a resident in GPU)
    #      *NEW*: a should KEEP its replica in CPU.
    # 30.0: b#0 (a evicted again to CPU, b restored from CPU, b resident in GPU)
    #      *NEW*: a's eviction should be zero-copy because it has a valid replica.
    
    arrivals = [
        arrival(0.0, "a#0"),  # a in GPU
        arrival(10.0, "b#0"), # a -> CPU, b in GPU. d2h_ms += 1.0
        arrival(20.0, "a#0"), # b -> CPU (replaces a), a in GPU. d2h_ms += 1.0 (for b)
        arrival(30.0, "b#0"), # a -> CPU, b in GPU. 
                              # *EXPECTED*: a is already in CPU from the first eviction!
                              # and a's version hasn't changed. So zero-copy!
    ]
    
    result = simulate(arrivals, config(gpu_slots=1, cpu_slots=1), make("lru"))
    
    # OLD behavior:
    # 10.0: a evicted (d2h=1.0)
    # 20.0: b evicted (d2h=2.0)
    # 30.0: a evicted (d2h=3.0)
    
    # NEW behavior:
    # 10.0: a evicted (d2h=1.0, a.location=cpu, a.host_version=0)
    # 20.0: a restored (a.location=gpu, a in cpu set, a.host_version=0). b evicted (d2h=2.0, b replaces a in cpu set? No, cpu_slots=1)
    #      Wait, if cpu_slots=1, b replaces a in CPU. So a's replica is lost!
    
    # Let's use cpu_slots=2 to see the reuse.
    result = simulate(arrivals, config(gpu_slots=1, cpu_slots=2), make("lru"))
    
    # With cpu_slots=2:
    # 10.0: a evicted (d2h=1.0, a.location=cpu, a.host_version=0)
    # 20.0: a restored (a.location=gpu, a remains in cpu set, a.host_version=0). b evicted (d2h=2.0, b in cpu set)
    # 30.0: a evicted (a already in cpu set and version matches -> zero-copy). b restored.
    
    assert result.evictions == 3
    assert result.migrations == 2 # a restored at 20.0, b restored at 30.0
    assert result.d2h_ms == pytest.approx(2.0), "Only first evictions of a and b cost d2h"

def test_publish_invalidates_replica():
    # Sequence:
    # 0.0: a#0 (prefill, resident in GPU)
    # 10.0: a#0 commit (publish_pending = True)
    # 20.0: b#0 (a evicted to CPU, b prefill)
    # 30.0: a#0 (a restored, b evicted. a's version advances during _query)
    # 40.0: b#0 (a evicted again)
    #      *EXPECTED*: a's version has changed, so second eviction must copy!
    
    arrivals = [
        arrival(0.0, "a#0"),
        arrival(10.0, "a#0", op="commit"),
        arrival(20.0, "b#0"), # a -> CPU (v0). d2h_ms += 1.0
        arrival(30.0, "a#0"), # a restored. During _query, a.gpu_version becomes 1. 
                              # a.host_version (0) != a.gpu_version (1) -> replica invalidated.
        arrival(40.0, "b#0"), # a evicted. No valid replica -> d2h_ms += 1.0
    ]
    
    result = simulate(arrivals, config(gpu_slots=1, cpu_slots=2), make("lru"))
    assert result.d2h_ms == pytest.approx(3.0), "a's second eviction cost d2h because version changed"

def test_reclaim_replica_when_cpu_full():
    # Sequence:
    # s1 in GPU, then s1 -> CPU (d2h=1)
    # s1 restored to GPU (remains in CPU as replica)
    # s2 in GPU, then s2 -> CPU (d2h=2)
    # CPU now full (s1 replica, s2 cold)
    # s3 in GPU, then s3 -> CPU
    # *EXPECTED*: s1's replica is reclaimed to make room for s3.
    
    arrivals = [
        arrival(0.0, "s1#0"),
        arrival(10.0, "s2#0"), # s1 -> CPU
        arrival(20.0, "s1#0"), # s1 restored (replica in CPU), s2 -> CPU. CPU full.
        arrival(30.0, "s3#0"), # s3 in GPU, s1 evicted again? No, s1 is already in GPU. 
                               # Wait, s3 arrival evicts s1 from GPU.
                               # But CPU is full. s1 has a replica in CPU, so it's zero-copy!
                               # Let's try another sequence.
    ]
    
    # Case: CPU full with cold copies, then someone needs to move to CPU.
    # Sequence:
    # s1 in GPU, s1 -> CPU (d2h=1)
    # s2 in GPU, s2 -> CPU (d2h=2)
    # CPU full (s1, s2).
    # s3 in GPU.
    # s1 restored to GPU (s1 is now in BOTH GPU and CPU).
    # s4 in GPU. This evicts s3 from GPU. 
    # s3 needs a CPU slot. CPU is full.
    # s1's replica should be reclaimed.
    
    arrivals = [
        arrival(0.0, "s1#0"),
        arrival(10.0, "s2#0"), # s1 -> CPU (cold)
        arrival(20.0, "s3#0"), # s2 -> CPU (cold). CPU full.
        arrival(30.0, "s1#0"), # s1 restored to GPU. s3 -> absent (CPU full, no replicas yet).
                               # Wait, s1 is restored from CPU, so it BECOMES a replica in CPU!
                               # So now CPU has s1 (replica) and s2 (cold).
        arrival(40.0, "s4#0"), # s4 in GPU. s1 evicted.
                               # s1 has a replica -> zero-copy.
                               # Wait, I want to test RECLAIM.
                               # Let's make s4 evict someone who is NOT in CPU.
                               # arrival(40.0, "s4#0") will evict s1 (which is at the top of LRU).
                               # Let's use 3 GPU slots.
    ]
    
    arrivals = [
        arrival(0.0, "s1#0"),
        arrival(10.0, "s2#0"), # s1 -> CPU
        arrival(20.0, "s3#0"), # s2 -> CPU. CPU full (s1, s2).
        arrival(30.0, "s1#0"), # s1 restored. CPU now has s1 (replica) and s2 (cold).
        arrival(40.0, "s4#0"), # s4 arrival. evicts s3 from GPU.
                               # s3 needs to go to CPU. CPU is full (s1 replica, s2 cold).
                               # s1's replica should be reclaimed!
                               # s3 then gets the slot.
    ]
    
    result = simulate(arrivals, config(gpu_slots=2, cpu_slots=2), make("lru"))
    # 10.0: s1 -> CPU (d2h=1.0)
    # 20.0: s2 -> CPU (d2h=2.0)
    # 30.0: s1 restored. CPU has s1 (replica), s2 (cold).
    # 40.0: s3 evicted (actually s2 was evicted at 20.0, s3 is in GPU).
    #      At 40.0, s4 arrives. GPU has s1 and s3. s1 is more recent. s3 is evicted.
    #      s3 needs CPU. s1 replica reclaimed. s3 -> CPU (d2h=3.0).
    
    assert result.d2h_ms == pytest.approx(3.0)
    
    # At 50.0, s5 arrives. GPU has s4 and s1. s1 is evicted.
    # CPU is full (s2, s3). s1 is dropped (location=absent).
    arrivals.append(arrival(50.0, "s5#0")) 
    
    # At 60.0, s1 returns. It should be a prefill because it was dropped from CPU.
    arrivals.append(arrival(60.0, "s1#0"))
    
    result = simulate(arrivals, config(gpu_slots=2, cpu_slots=2), make("lru"))
    assert result.events[-1].source == "prefill"
    assert result.migrations == 1, "s1 second return is a prefill, not a migration"
