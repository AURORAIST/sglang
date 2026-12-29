"""Fixed FP32 slots for published memory and transaction candidates."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod

import torch

from sglang.srt.memory.protocol import (
    CapacityError,
    PublishedCapacityError,
    SessionError,
)



class State:
    @staticmethod
    def state_bytes_per_session(layer_shapes: Mapping[int, tuple[int, ...]]) -> int:
        """Validate model-provided state geometry and count its FP32 storage."""
        if not layer_shapes or any(
            type(layer) is not int
            or layer < 0
            or not isinstance(shape, (tuple, list))
            or not shape
            or any(type(size) is not int or size < 1 for size in shape)
            for layer, shape in layer_shapes.items()
        ):
            raise ValueError(
                "Each memory layer requires a nonnegative ID and positive state shape"
            )
        return sum(prod(shape) * torch.float32.itemsize for shape in layer_shapes.values())

state_bytes_per_session = State.state_bytes_per_session



@dataclass(frozen=True)
class SlotHandle:
    pool: object
    slot: int
    generation: int
    owner: str
    role: str
    transaction: str | None = None


class StatePool:
    """Worker-local storage managed by the session controller."""

    def __init__(
        self,
        layer_shapes: Mapping[int, tuple[int, ...]],
        *,
        max_sessions_per_rank: int,
        max_inflight_commits_per_rank: int,
        device: torch.device | str,
        max_gpu_published_slots: int | None = None,
        published_budget: int | None = None,
    ):
        if any(
            type(size) is not int or size < 1
            for size in (max_sessions_per_rank, max_inflight_commits_per_rank)
        ):
            raise ValueError("Session and commit capacities must be positive integers")
        state_bytes_per_session(layer_shapes)
        self.max_sessions = max_sessions_per_rank
        self.max_commits = max_inflight_commits_per_rank
        self.max_published = (
            max_sessions_per_rank
            if max_gpu_published_slots is None
            else max_gpu_published_slots
        )
        if (
            type(self.max_published) is not int
            or not 1 <= self.max_published <= self.max_sessions
        ):
            raise ValueError("Invalid MemT GPU Published slot limit")
        self.published_budget = (
            self.max_published if published_budget is None else published_budget
        )
        if (
            type(self.published_budget) is not int
            or not 1 <= self.published_budget <= self.max_published
        ):
            raise ValueError("Invalid MemT published working-set budget")
        # One published slot per session and one candidate slot per transaction.
        count = self.max_published + self.max_commits
        self.storage = self._make_storage(count, layer_shapes, device)
        self.sessions: dict[str, int] = {}
        self.layer_shapes = {
            layer: tuple(shape) for layer, shape in layer_shapes.items()
        }
        self._identity = object()
        self._generations = [0] * count
        self._allocated: dict[int, SlotHandle] = {}
        self._leases: dict[SlotHandle, int] = {}
        self._free = list(reversed(range(count)))
        self._peak_allocated_slots = 0
        self._peak_published_slots = 0
        self._peak_candidate_slots = 0
        self._peak_active_lease_refs = 0
        self._published_refusals = 0
        self._state_refusals = 0
        self._current_allocated_slots = 0
        self._current_published_slots = 0
        self._current_candidate_slots = 0
        self._current_active_lease_refs = 0
        self._observe()

    def _observe(self):
        allocated = list(self._allocated.values())
        self._current_allocated_slots = len(allocated)
        self._current_published_slots = sum(
            1 for handle in allocated if handle.role == "published"
        )
        self._current_candidate_slots = sum(
            1 for handle in allocated if handle.role == "candidate"
        )
        self._current_active_lease_refs = sum(self._leases.values())
        self._peak_allocated_slots = max(
            self._peak_allocated_slots, self._current_allocated_slots
        )
        self._peak_published_slots = max(
            self._peak_published_slots, self._current_published_slots
        )
        self._peak_candidate_slots = max(
            self._peak_candidate_slots, self._current_candidate_slots
        )
        self._peak_active_lease_refs = max(
            self._peak_active_lease_refs, self._current_active_lease_refs
        )

    def set_published_budget(self, slots):
        """Adjust the operating published working-set budget, not the pool size."""
        if type(slots) is not int or not 1 <= slots <= self.max_published:
            raise ValueError(
                f"published budget must be in [1, {self.max_published}]"
            )
        old = self.published_budget
        self.published_budget = slots
        self._observe()
        return {
            "old_budget_slots": old,
            "budget_slots": slots,
            "provisioned_slots": self.max_published,
        }

    def observation_snapshot(self) -> dict:
        candidate_capacity = self.max_commits
        published_capacity = self.max_published
        budget_capacity = self.published_budget
        return {
            "peak_allocated_slots": self._peak_allocated_slots,
            "peak_published_slots": self._peak_published_slots,
            "peak_candidate_slots": self._peak_candidate_slots,
            "peak_active_lease_refs": self._peak_active_lease_refs,
            "allocated_slots": self._current_allocated_slots,
            "published_slots": self._current_published_slots,
            "candidate_slots": self._current_candidate_slots,
            "active_lease_refs": self._current_active_lease_refs,
            "active_sessions": len(self.sessions),
            "free_slots": len(self._free),
            "published_capacity_slots": published_capacity,
            "published_budget_slots": budget_capacity,
            "candidate_capacity_slots": candidate_capacity,
            "published_peak_occupancy": (
                round(self._peak_published_slots / published_capacity, 4)
                if published_capacity
                else 0.0
            ),
            "published_budget_occupancy": (
                round(self._current_published_slots / budget_capacity, 4)
                if budget_capacity
                else 0.0
            ),
            "candidate_peak_occupancy": (
                round(self._peak_candidate_slots / candidate_capacity, 4)
                if candidate_capacity
                else 0.0
            ),
            "candidate_occupancy": (
                round(self._current_candidate_slots / candidate_capacity, 4)
                if candidate_capacity
                else 0.0
            ),
            "published_refusals": self._published_refusals,
            "state_refusals": self._state_refusals,
        }

    def _make_storage(self, count, shapes, device):
        return {
            layer: torch.zeros((count, *shape), dtype=torch.float32, device=device)
            for layer, shape in shapes.items()
        }

    def copy_slot(self, source, destination):
        for tensor in self.storage.values():
            tensor[destination].copy_(tensor[source])

    @property
    def nbytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size() for tensor in self.storage.values()
        )

    @property
    def free_slots(self) -> int:
        return len(self._free)

    def snapshot(self) -> dict:
        total = self.max_published + self.max_commits
        allocated = self._allocated.values()
        published_allocated = sum(1 for h in allocated if h.role == "published")
        published_bound = len(self.sessions)
        return {
            "total_slots": total,
            "free_slots": len(self._free),
            "published_allocated": published_allocated,
            "published_bound": published_bound,
            "published_budget": self.published_budget,
            "candidate_allocated": sum(1 for h in allocated if h.role == "candidate"),
            "deferred_slots": published_allocated - published_bound,
            "active_lease_refs": sum(self._leases.values()),
            "preallocated_bytes": self.nbytes,
        }

    def has_published_capacity(self):
        return (
            bool(self._free)
            and self._current_published_slots < self.published_budget
        )

    def allocate(self, owner, role, transaction=None):
        if role not in {"published", "candidate"} or (role == "candidate") != (
            transaction is not None
        ):
            raise ValueError("Invalid MemT slot role or transaction")
        if role == "published" and not self.has_published_capacity():
            self._published_refusals += 1
            raise PublishedCapacityError("No free MemT Published GPU slot")
        if not self._free:
            self._state_refusals += 1
            raise CapacityError("No free MemT state slot")
        slot = self._free.pop()
        self._generations[slot] += 1
        handle = SlotHandle(
            self._identity, slot, self._generations[slot], owner, role, transaction
        )
        self._allocated[slot] = handle
        self._observe()
        return handle

    def validate(self, handle, *, owner=None, role=None, transaction=None):
        if (
            self._allocated.get(handle.slot) != handle
            or (owner is not None and handle.owner != owner)
            or (role is not None and handle.role != role)
            or (transaction is not None and handle.transaction != transaction)
        ):
            raise SessionError("Stale or mismatched MemT state slot")
        return handle.slot

    def published(self, session):
        slot = self.sessions.get(session)
        if slot is None:
            return None
        handle = self._allocated[slot]
        self.validate(handle, owner=session, role="published")
        return handle

    def pin(self, handle):
        self.validate(handle)
        self._leases[handle] = self._leases.get(handle, 0) + 1
        self._observe()

    def unpin(self, handle):
        count = self._leases[handle]
        if count == 1:
            del self._leases[handle]
        else:
            self._leases[handle] = count - 1
        self._observe()

    def require_idle(self, handle):
        self.validate(handle)
        if self._leases.get(handle):
            raise SessionError("MemT state slot still has a request lease")

    def return_slot(self, handle):
        self.require_idle(handle)
        for tensor in self.storage.values():
            tensor[handle.slot].zero_()
        device = next(iter(self.storage.values())).device
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        del self._allocated[handle.slot]
        self._free.append(handle.slot)
        self._observe()

    def bind_published(self, session, handle, *, previous=None):
        self.validate(handle, owner=session, role="published")
        if self.published(session) != previous:
            raise SessionError("Published MemT state changed before binding")
        self.sessions[session] = handle.slot

    def unbind_published(self, session, handle):
        if self.published(session) != handle:
            raise SessionError("Published MemT state changed before detaching")
        self.require_idle(handle)
        del self.sessions[session]

    def promote(self, session, old, candidate, transaction):
        if self.published(session) != old:
            raise SessionError("Published MemT state changed before publish")
        self.validate(
            candidate, owner=session, role="candidate", transaction=transaction
        )
        self.require_idle(old)
        self.require_idle(candidate)
        promoted = SlotHandle(
            self._identity, candidate.slot, candidate.generation, session, "published"
        )
        self._allocated[candidate.slot] = promoted
        self.sessions[session] = candidate.slot
        self._observe()
        return promoted

    def ensure(self, session: str, *, source: str | None = None) -> None:
        if session in self.sessions:
            raise SessionError("Session already exists")
        if len(self.sessions) >= self.max_sessions:
            raise CapacityError("MemT session capacity exhausted")
        source_handle = self.published(source) if source is not None else None
        if source is not None and source_handle is None:
            raise SessionError("Source GPU state does not exist")
        handle = self.allocate(session, "published")
        try:
            if source_handle is not None:
                self.copy_slot(source_handle.slot, handle.slot)
        except BaseException:
            self.return_slot(handle)
            raise
        self.bind_published(session, handle)

    def release(self, session: str) -> None:
        handle = self.published(session)
        if handle is not None:
            self.return_slot(handle)
            del self.sessions[session]
