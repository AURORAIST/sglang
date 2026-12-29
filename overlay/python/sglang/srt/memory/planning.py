"""Bounded forecasts only. The worker remains the sole publisher."""
from collections import defaultdict
from dataclasses import dataclass

from sglang.srt.memory.ledger.cost import (
    COMMIT,
    PUBLISH,
    QUERY,
    ActionKey,
)



class Planning:
    @staticmethod
    def validate_plan(rows):
        # [read version, prefill tokens, output tokens, commit tokens, TTFT budget ms]
        if not isinstance(rows, list) or not 1 <= len(rows) <= 8:
            raise ValueError("memt_plan needs 1..8 version rows")
        for i, row in enumerate(rows):
            if (not isinstance(row, list) or len(row) != 5
                    or any(type(v) is not int for v in row)):
                raise ValueError("expected five integer fields per memt_plan row")
            v, p, n, c, d = row
            if (v < 0 or v > 2**53 or (i and v != rows[i-1][0]+1)
                    or not (1 <= p <= 1048576 and 1 <= n <= 65536
                            and 0 <= c <= 1048576 and 1 <= d <= 600000)
                    or (i+1 < len(rows) and not c)):
                raise ValueError("invalid estimate or non-contiguous memt_plan versions")
        return rows

    @staticmethod
    def collect_pages(scheduler, requests, policy):
        # Non-overlap, full-attention physical page map. Active row wins over
        # a streaming slot temporarily retaining an alias during continuation.
        table = scheduler.req_to_token_pool.req_to_token
        size = scheduler.token_to_kv_pool_allocator.page_size
        if size < 1:
            raise ValueError("invalid KV page size")
        rows = {}
        def add(obj, tenant):
            idx = getattr(obj, "req_pool_idx", None)
            kv = getattr(obj, "kv", None)
            length = getattr(kv, "kv_allocated_len", 0)
            if idx is None or kv is None or idx in rows:
                return
            if not (0 <= idx < table.shape[0] and 0 <= length <= table.shape[1]):
                raise ValueError("out-of-range physical KV row")
            if getattr(kv, "swa_evicted_seqlen", 0):
                raise ValueError("VDQ physical KV requires a full-attention page table")
            rows[idx] = (tenant, length)
        for req in requests:
            if req is not None:
                add(req, policy.tenant(req))
        cache = scheduler.memory._streaming_cache()
        for name in ("slots", "commit_slots", "shadow_slots"):
            for session, slot in getattr(cache, name, {}).items():
                add(slot, policy._tenant_of(session))
        owners = defaultdict(set)
        if rows:
            import torch
            chunks = [table[idx, :length:size] for idx, (_, length) in rows.items()]
            # One device-to-host copy, regardless of the number of rows.
            physical = iter((torch.cat(chunks) // size).tolist())
            for tenant, length in rows.values():
                for _ in range((length + size - 1) // size):
                    page = next(physical)
                    if page <= 0:
                        raise ValueError("unassigned page in active KV mapping")
                    owners[page].add(tenant)
        return owners, size

collect_pages = Planning.collect_pages
validate_plan = Planning.validate_plan



@dataclass
class Forecast:
    rows: list
    start: float
    commit: bool

    def latest(self, policy, req, current_cost):
        # Backward pass. First token includes prefill. Later tokens are Decode.
        a = policy.actions.predict
        limit = float("inf")
        for i in reversed(range(len(self.rows))):
            _, p, n, c, ms = self.rows[i]
            if i == 0 and self.commit:
                return limit - current_cost
            if i + 1 < len(self.rows):
                limit -= (
                    a(ActionKey.batch(COMMIT, tokens=c))
                    + a(ActionKey(PUBLISH))
                )
                produced = len(getattr(req, "output_ids", ()) or ()) if i == 0 else 0
                limit -= max(0, n - max(1, produced)) * a(ActionKey.decode())
            if i == 0 and getattr(req, "output_ids", None):
                return limit  # already decoded: no second TTFT or prefill
            limit = min(limit, self.start + ms / 1000)
            limit -= (
                current_cost
                if i == 0
                else a(ActionKey.batch(QUERY, tokens=p))
            )
        return limit


class PhysicalPages:
    """One unit per physical page per second. One share per distinct tenant."""
    def __init__(self):
        self.seconds = defaultdict(float)
        self.current = {}
        self.size = None
        self.stamp = None
        self.samples = self.peak = self.shared = 0
        self.total = 0.

    def update(self, owners, size, now, policy):
        if self.size is not None and self.size != size:
            raise ValueError("KV page size changed under live ledger")
        if self.stamp is not None:
            dt = max(0., now - self.stamp)
            self.total += sum(self.current.values()) * dt
            for tenant, fraction in self.current.items():
                area = fraction * dt
                self.seconds[tenant] += area
                if area:
                    fee = policy.params.kv_weight * area * size / max(1, policy.params.kv_base)
                    policy.ledger.charge(tenant, fee, now)
                    if getattr(policy, "planner", None) is not None:
                        policy.planner.record(tenant, "kv", fee)
        self.size = size
        self.stamp = max(now, self.stamp or now)
        self.samples += 1
        self.peak = max(self.peak, len(owners))
        self.shared = sum(len(users) > 1 for users in owners.values())
        usage = defaultdict(float)
        for users in owners.values():
            for tenant in sorted(users):
                usage[tenant] += 1. / len(users)
        self.current = dict(usage)

    def snapshot(self):
        return dict(page_size=self.size, current_pages=self.current.copy(),
                    page_seconds=dict(self.seconds), total_page_seconds=self.total,
                    peak_pages=self.peak, shared_pages=self.shared, samples=self.samples)


