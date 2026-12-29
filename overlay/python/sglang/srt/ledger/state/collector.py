"""State collector to bridge Resource State Ledger and Cost Ledger."""

from typing import Any, Dict, Optional, Tuple
from sglang.srt.memory.control import Control
audit_state = Control.audit_state
from sglang.srt.ledger.events.schema import ResourceLifecycle, ResourceType

class StateCollector:
    @staticmethod
    def collect_resident_bytes(scheduler: Any) -> Tuple[Dict[ResourceType, Optional[int]], Dict[str, Any]]:
        """Collect current resident bytes for all resources via audit_state.

        Returns:
            A tuple of (numeric_resources, metadata)
        """
        # Sampling path: the audit endpoint's per-session views and priced
        # snapshot are not needed here and would run once per batch.
        state = audit_state(scheduler, sampling=True)
        res: Dict[ResourceType, Optional[int]] = {}
        meta: Dict[str, Any] = {
            "timestamp_ns": state.get("timestamp_ns"),
            "snapshot_id": state.get("snapshot_id")
        }
        
        # 1. HBM (MemT GPU)
        memt_res = state.get("memt_resources", {})
        gpu_res = memt_res.get("gpu", {})
        hbm_alloc = gpu_res.get("allocated_bytes", 0)
        hbm_cap = gpu_res.get("capacity_bytes", 0)
        
        # Primary for cost tracking
        res[ResourceType.HBM_ALLOCATED] = hbm_alloc
        # Auxiliary
        res[ResourceType.HBM_CAPACITY] = hbm_cap
        
        # CL1-P0: No fallback to capacity for reserved bytes
        hbm_reserved = gpu_res.get("reserved_bytes")
        res[ResourceType.HBM_RESERVED] = hbm_reserved
        
        # 2. DRAM (MemT Host)
        host_res = memt_res.get("host", {})
        res[ResourceType.DRAM_ALLOCATED] = host_res.get("allocated_bytes", 0)
        
        # 3. KV
        kv_res = state.get("kv_resources", {})
        kv_bytes_per_token = 0
        kv_pool_allocated = 0
        kv_pool_capacity = 0
        
        if "full" in kv_res:
            kv_full = kv_res["full"]
            kv_bytes_per_token = kv_full.get("entry_bytes", 0)
            kv_pool_allocated = kv_full.get("allocated_bytes", 0)
            kv_pool_capacity = kv_full.get("capacity_bytes", 0)
        else:
            kv_bytes_per_token = kv_res.get("entry_bytes", 0)
            kv_pool_allocated = kv_res.get("allocated_bytes", 0)
            kv_pool_capacity = kv_res.get("capacity_bytes", 0)
            
        res[ResourceType.KV_ALLOCATED] = kv_pool_allocated
        res[ResourceType.KV_CAPACITY] = kv_pool_capacity
        
        # 4. Mamba
        mamba_res = state.get("mamba_resources", {})
        mamba_alloc = mamba_res.get("allocated_bytes", 0)
        mamba_cap = mamba_res.get("capacity_bytes", 0)
        res[ResourceType.MAMBA_ALLOCATED] = mamba_alloc
        res[ResourceType.MAMBA_CAPACITY] = mamba_cap
        
        # 5. Shadow KV (CL1-P0: Comprehensive coverage)
        shadow_kv = state.get("shadow_kv", {})
        details = shadow_kv.get("details", {})
        
        # CL1-P0: Only count 'ready' tokens as they are the ones residing in the pool.
        ready_group = details.get("ready", {})
        total_shadow_tokens = sum(s.get("cached_tokens", 0) for s in ready_group.values())
        
        res[ResourceType.SHADOW_KV_ALLOCATED] = total_shadow_tokens * kv_bytes_per_token

        # 5b. Lifecycle breakdown (CL1). Only states we can actually measure are
        # reported; the rest stay None so the integrator skips them instead of
        # booking a fake zero. Active and idle come from the KV allocator's
        # request/session token split, ready from the shadow slots.
        #
        # Ready shadow rows live in the same session-slot pool, and
        # ``session_held_tokens`` counts them: the shadow slots are part of
        # ``_held_slots()``. IDLE_VALID therefore has the shadow bytes removed so
        # the two states partition the pool instead of overlapping.
        lifecycle: Dict[ResourceLifecycle, Optional[int]] = {
            lc: None for lc in ResourceLifecycle
        }
        shadow_ready_bytes = total_shadow_tokens * kv_bytes_per_token
        kv_state = state.get("kv") or {}
        if kv_bytes_per_token > 0:
            req_tokens = kv_state.get("req_tokens")
            session_tokens = kv_state.get("session_tokens")
            if isinstance(req_tokens, int):
                lifecycle[ResourceLifecycle.ACTIVE] = req_tokens * kv_bytes_per_token
            if isinstance(session_tokens, int):
                lifecycle[ResourceLifecycle.IDLE_VALID] = max(
                    session_tokens * kv_bytes_per_token - shadow_ready_bytes, 0
                )
            lifecycle[ResourceLifecycle.SHADOW_READY] = shadow_ready_bytes
        meta["lifecycle_bytes"] = lifecycle
        
        # 6. Workspace (CL1-P0: Residual calculation)
        import torch
        if torch.cuda.is_available():
            total_allocated = torch.cuda.memory_allocated()
            total_reserved = torch.cuda.memory_reserved()
            
            # Explicitly identify the Unattributed part (Weights, Activations, etc.)
            explicit_cap = hbm_cap + kv_pool_capacity + mamba_cap
            unattributed = max(0, total_allocated - explicit_cap)
            
            res[ResourceType.PYTORCH_UNATTRIBUTED_ALLOCATED] = unattributed
            
            # Metadata to flag verification status (CL1-L2 Requirement)
            meta["workspace_status"] = "verified" if total_allocated > explicit_cap else "under_allocated"
            meta["unattributed_contains"] = ["model_weights", "activations", "other_pytorch_tensors"]
            
            # Workspace Reserved is total reserved minus pool capacities.
            res[ResourceType.WORKSPACE_RESERVED] = max(0, total_reserved - explicit_cap)
        else:
            res[ResourceType.PYTORCH_UNATTRIBUTED_ALLOCATED] = 0
            res[ResourceType.WORKSPACE_RESERVED] = 0
            meta["workspace_status"] = "no_cuda"
            
        return res, meta
