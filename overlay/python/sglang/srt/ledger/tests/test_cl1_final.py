import json
import os
import sys
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

# Importing the ledger components below drags in torch, numpy and the whole
# server, so this file mocks the heavy dependencies. The mocks are installed only
# around that import and removed immediately afterwards: leaving them in
# sys.modules makes every later test in the same pytest session run against a
# MagicMock numpy, and pytest's own ``approx`` then dies on ``isinstance(val,
# np.bool_)``.
modules_to_mock = [
    'numpy', 'torch', 'tqdm', 'fastapi', 'requests', 'triton', 'transformers',
    'aiohttp', 'uvicorn', 'pydantic', 'psutil', 'msgspec', 'pybase64', 'rich',
    'sglang.srt.utils.hf_transformers_patches', 'sglang.srt.utils', 'sglang.srt.utils.common',
    'sglang.srt.constants', 'sglang.srt.memory.control', 'sglang.srt.memory.ledger.stats',
    'sglang.lang.api', 'sglang.lang.backend.base_backend', 'sglang.lang.interpreter',
    'sglang.srt.managers.io_struct', 'sglang.srt.sampling.sampling_params',
    'sglang.srt.session.streaming_session', 'sglang.lang.backend.runtime_endpoint',
    'sglang.srt.managers.schedule_batch', 'sglang.utils'
]

_saved = {}
for mod in modules_to_mock:
    _saved[mod] = sys.modules.get(mod)
    sys.modules[mod] = MagicMock()

# Specifically for torch
mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = True
mock_torch.cuda.memory_allocated.return_value = 5000
mock_torch.cuda.memory_reserved.return_value = 10000
_saved.setdefault('torch.cuda', sys.modules.get('torch.cuda'))
sys.modules['torch'] = mock_torch
sys.modules['torch.cuda'] = mock_torch.cuda

# Do NOT mock sglang parents, as it blocks subpackage loading.
# Instead, only mock the leaf modules that fail to import.
try:
    from sglang.srt.ledger.events.schema import ResourceType, CostCategory, CostEvent
    from sglang.srt.ledger.events.recorder import recorder, EventRecorder
    from sglang.srt.ledger.cost.space import SpaceCostTracker
    from sglang.srt.ledger.state.collector import StateCollector
finally:
    for mod, previous in _saved.items():
        if previous is None:
            sys.modules.pop(mod, None)
        else:
            sys.modules[mod] = previous

class TestCL1Final(unittest.TestCase):
    def setUp(self):
        self.tracker = SpaceCostTracker(rank=0)
        recorder.clear()

    def test_p0_1_auxiliary_tracking(self):
        """P0-1: Verify that auxiliary resource types now track their own stats without double counting totals."""
        self.tracker.update(ResourceType.SHADOW_KV_ALLOCATED, 1024)
        
        summary = self.tracker.get_summary()
        # Should now have its own byte_s
        self.assertGreater(summary[ResourceType.SHADOW_KV_ALLOCATED.value]["peak_bytes"], 0)
        # But should NOT contribute to total primary sum
        self.assertEqual(summary["_total_primary_byte_s"], 0.0)
        print("P0-1 Fix Verified: Auxiliary types track stats but don't double count totals.")

    def test_p0_2_hbm_reserved_no_fallback(self):
        """P0-2: Verify HBM_RESERVED does not fallback to capacity."""
        scheduler = MagicMock()
        state = {
            "memt_resources": {
                "gpu": {
                    "allocated_bytes": 100,
                    "capacity_bytes": 1000,
                }
            },
            "kv_resources": {"entry_bytes": 16, "allocated_tokens": 0, "capacity_tokens": 100},
            "mamba_resources": {"allocated_slots": 0, "slot_bytes": 100},
            "shadow_kv": {"details": {"ready": {}}}
        }
        
        with patch('sglang.srt.ledger.state.collector.audit_state', return_value=state):
            res, _ = StateCollector.collect_resident_bytes(scheduler)
            self.assertIsNone(res[ResourceType.HBM_RESERVED])
            self.assertEqual(res[ResourceType.HBM_CAPACITY], 1000)
            print("P0-2 Fix Verified: HBM_RESERVED no longer fallbacks to Capacity.")

    def test_p0_4_shadow_kv_ready_only(self):
        """P0-4: Verify Shadow KV only counts 'ready' tokens."""
        scheduler = MagicMock()
        state = {
            "kv_resources": {"entry_bytes": 1024},
            "memt_resources": {"gpu": {"allocated_bytes": 0, "capacity_bytes": 0}},
            "mamba_resources": {"allocated_slots": 0, "slot_bytes": 0},
            "shadow_kv": {
                "details": {
                    "ready": {"s1": {"cached_tokens": 10}},
                    "pending": {"s2": {"cached_tokens": 20}},
                    "inflight": {"s3": {"cached_tokens": 30}}
                }
            }
        }
        
        with patch('sglang.srt.ledger.state.collector.audit_state', return_value=state):
            res, _ = StateCollector.collect_resident_bytes(scheduler)
            self.assertEqual(res[ResourceType.SHADOW_KV_ALLOCATED], 10 * 1024)
            print("P0-4 Fix Verified: Shadow KV only counts Ready tokens.")

    def test_p1_recorder_concurrency(self):
        """P1: Verify EventRecorder concurrency safety with RLock."""
        def record_worker():
            for i in range(100):
                event = CostEvent(
                    category=CostCategory.SPACE,
                    resource_type=ResourceType.HBM_ALLOCATED,
                    timestamp_ns=time.time_ns(),
                    rank=0,
                    value=float(i),
                    unit="bytes"
                )
                recorder.record(event)

        threads = [threading.Thread(target=record_worker) for _ in range(10)]
        for t in threads: t.start()
        for t in threads: t.join()
        
        self.assertEqual(len(recorder.get_events()), 1000)
        print("P1 Fix Verified: EventRecorder is thread-safe.")

if __name__ == "__main__":
    unittest.main()
