"""Slot counting rules shared by the audit endpoint and the session cache.

A lazy Mamba ping-pong buffer keeps ``-1`` in the entries it never allocated,
so counting elements would report capacity instead of occupancy. Everyone who
counts a buffer must use the same rule, which is why it lives here.
"""

from __future__ import annotations

from typing import Any

SENTINEL = -1



class Counts:
    @staticmethod
    def count_buffer_slots(buffer: Any, lazy: bool) -> int:
        """Number of pool slots a ping-pong buffer actually occupies."""
        if buffer is None:
            return 0
        if lazy:
            return int((buffer != SENTINEL).sum().item())
        return int(buffer.numel())

    @staticmethod
    def count_index_slots(index: Any) -> int:
        """Number of pool slots held by a ``mamba_pool_idx`` tensor."""
        if index is None:
            return 0
        return int(index.numel())

count_buffer_slots = Counts.count_buffer_slots
count_index_slots = Counts.count_index_slots



