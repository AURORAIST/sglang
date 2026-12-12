"""Worker-local DRAM storage for complete Published memory states."""

import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import RLock

import torch

from sglang.srt.memory.protocol import CapacityError, SessionError
from sglang.srt.memory.runtime.state import state_bytes_per_session


@dataclass(frozen=True)
class HostSlotHandle:
    pool: object
    chunk: int
    slot: int
    generation: int
    owner: str


@dataclass
class HostChunk:
    layers: dict
    free: list
    generations: list
    allocated: dict = field(default_factory=dict)
    borrows: dict = field(default_factory=dict)


class HostStatePool:
    def __init__(self, layer_shapes, max_bytes, *, chunk_bytes, pin_memory=False):
        self.slot_bytes = state_bytes_per_session(layer_shapes)
        self.layer_shapes = {
            layer: tuple(shape) for layer, shape in layer_shapes.items()
        }
        if max_bytes < 0 or chunk_bytes <= 0:
            raise ValueError("Invalid MemT host pool byte budget")
        self.max_bytes = max_bytes
        self.chunk_bytes = chunk_bytes
        self.max_slots = max_bytes // self.slot_bytes
        self.chunk_slots = max(1, chunk_bytes // self.slot_bytes)
        self.pin_memory = pin_memory
        self._identity = object()
        self._chunks = {}
        self._next_chunk = 0
        self._capacity = 0
        self._lock = RLock()

    @classmethod
    def from_environment(cls, shapes, max_bytes):
        pin = os.environ.get("MEMT_HOST_PIN_MEMORY", "0")
        if pin not in {"0", "1"}:
            raise ValueError("MEMT_HOST_PIN_MEMORY must be 0 or 1")
        return cls(
            shapes,
            max_bytes,
            chunk_bytes=int(
                os.environ.get("MEMT_HOST_CHUNK_TARGET_BYTES", str(64 << 20))
            ),
            pin_memory=pin == "1",
        )

    def _grow(self):
        count = min(self.chunk_slots, self.max_slots - self._capacity)
        if count <= 0:
            raise CapacityError("No free MemT host state slot")
        try:
            layers = {
                layer: torch.empty(
                    (count, *shape),
                    dtype=torch.float32,
                    device="cpu",
                    pin_memory=self.pin_memory,
                )
                for layer, shape in self.layer_shapes.items()
            }
        except (MemoryError, RuntimeError) as error:
            raise CapacityError("Could not allocate a MemT host state chunk") from error
        index = self._next_chunk
        chunk = HostChunk(layers, list(reversed(range(count))), [0] * count)
        self._chunks[index] = chunk
        self._next_chunk += 1
        self._capacity += count
        return index, chunk

    def allocate(self, owner):
        with self._lock:
            available = next(
                ((index, chunk) for index, chunk in self._chunks.items() if chunk.free),
                None,
            )
            index, chunk = available if available is not None else self._grow()
            slot = chunk.free.pop()
            chunk.generations[slot] += 1
            handle = HostSlotHandle(
                self._identity, index, slot, chunk.generations[slot], owner
            )
            chunk.allocated[slot] = handle
            return handle

    def _resolve(self, handle, owner):
        chunk = self._chunks.get(handle.chunk)
        if (
            chunk is None
            or chunk.allocated.get(handle.slot) != handle
            or handle.owner != owner
        ):
            raise SessionError("Stale or mismatched MemT host state slot")
        return chunk

    def validate(self, handle, owner):
        with self._lock:
            self._resolve(handle, owner)

    @contextmanager
    def borrow(self, handle, owner):
        with self._lock:
            chunk = self._resolve(handle, owner)
            chunk.borrows[handle.slot] = chunk.borrows.get(handle.slot, 0) + 1
        try:
            yield {layer: tensor[handle.slot] for layer, tensor in chunk.layers.items()}
        finally:
            with self._lock:
                chunk.borrows[handle.slot] -= 1
                if not chunk.borrows[handle.slot]:
                    del chunk.borrows[handle.slot]

    @contextmanager
    def get_layer(self, layer, handle):
        with self.borrow(handle, handle.owner) as layers:
            yield layers[layer]

    def release(self, handle):
        with self._lock:
            chunk = self._resolve(handle, handle.owner)
            if chunk.borrows.get(handle.slot):
                raise SessionError("MemT host state slot is borrowed")
            del chunk.allocated[handle.slot]
            chunk.free.append(handle.slot)

    def allocated_bytes(self):
        with self._lock:
            return self._capacity * self.slot_bytes

    def used_slots(self):
        with self._lock:
            return sum(len(chunk.allocated) for chunk in self._chunks.values())

    def snapshot(self) -> dict:
        """Return a consistent snapshot of allocated DRAM pool metadata."""
        with self._lock:
            chunks = tuple(self._chunks.values())
            allocated_capacity_slots = self._capacity
            allocated_slots = sum(len(chunk.allocated) for chunk in chunks)
            free_allocated_slots = sum(len(chunk.free) for chunk in chunks)
            borrowed_slots = sum(len(chunk.borrows) for chunk in chunks)
            borrow_references = sum(
                sum(chunk.borrows.values()) for chunk in chunks
            )
            allocated_tensor_bytes = allocated_capacity_slots * self.slot_bytes
            effective_budget_bytes = self.max_slots * self.slot_bytes
            return {
                "budget_bytes": self.max_bytes,
                "effective_budget_bytes": effective_budget_bytes,
                "budget_slack_bytes": self.max_bytes - effective_budget_bytes,
                "slot_bytes": self.slot_bytes,
                "max_slots": self.max_slots,
                "chunk_target_bytes": self.chunk_bytes,
                "chunk_slots": self.chunk_slots,
                "chunk_count": len(chunks),
                "allocated_capacity_slots": allocated_capacity_slots,
                "allocated_slots": allocated_slots,
                "free_allocated_slots": free_allocated_slots,
                "unallocated_budget_slots": self.max_slots
                - allocated_capacity_slots,
                "allocated_tensor_bytes": allocated_tensor_bytes,
                "pinned_tensor_bytes": (
                    allocated_tensor_bytes if self.pin_memory else 0
                ),
                "borrowed_slots": borrowed_slots,
                "borrow_references": borrow_references,
                "pin_memory": self.pin_memory,
            }

    def shrink_empty_chunks(self):
        with self._lock:
            empty = [
                index for index, chunk in self._chunks.items() if not chunk.allocated
            ]
            released = 0
            for index in empty:
                released += len(self._chunks.pop(index).free)
            self._capacity -= released
            return released * self.slot_bytes
