"""The audit numbers must match what the free paths actually release."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sglang.srt.memory.control import _req_mamba_slots, routes_memory_control
from sglang.srt.memory.counts import count_buffer_slots, count_index_slots


class _Sum:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class Buffer:
    """Tensor-shaped stand-in for a ping-pong buffer."""

    def __init__(self, values):
        self.values = list(values)

    def __ne__(self, other):
        return Buffer([value != other for value in self.values])

    def sum(self):
        return _Sum(sum(self.values))

    def numel(self):
        return len(self.values)


def test_a_lazy_buffer_counts_only_the_slots_it_allocated():
    assert count_buffer_slots(Buffer([3, -1]), lazy=True) == 1
    assert count_buffer_slots(Buffer([3, 4]), lazy=True) == 2
    assert count_buffer_slots(Buffer([-1, -1]), lazy=True) == 0
    assert count_buffer_slots(None, lazy=True) == 0


def test_a_non_lazy_buffer_counts_every_entry():
    # Without the lazy mode the free path releases every entry, including -1,
    # so the audit must count them too or the two sides disagree.
    assert count_buffer_slots(Buffer([3, -1]), lazy=False) == 2


def test_index_slots_count_allocated_entries():
    assert count_index_slots(Buffer([9])) == 1
    assert count_index_slots(None) == 0


@pytest.mark.parametrize("lazy,expected", [(True, 2), (False, 3)])
def test_request_slots_follow_the_lazy_mode(lazy, expected):
    scheduler = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(enable_mamba_extra_buffer_lazy=lazy),
        running_batch=SimpleNamespace(
            reqs=[
                SimpleNamespace(
                    req_pool_idx=0,
                    mamba_pool_idx=Buffer([7]),
                    mamba_ping_pong_track_buffer=Buffer([5, -1]),
                )
            ]
        ),
    )

    assert _req_mamba_slots(scheduler) == expected


def test_both_prefixes_route_to_the_memory_dispatcher():
    from sglang.srt.memory.control import AUDIT_PREFIX, control_prefix

    assert routes_memory_control(control_prefix() + "{}")
    assert routes_memory_control(AUDIT_PREFIX + "{}")
    assert not routes_memory_control("ordinary-request")
    assert not routes_memory_control(None)



def test_audit_state_preserves_legacy_fields_and_adds_resource_snapshot():
    from sglang.srt.memory.control import audit_state

    worker = SimpleNamespace(
        audit_slots=lambda: {"gpu_used": 1, "host_used": 0},
        resource_snapshot=lambda: {
            "logical_sessions": 1,
            "gpu": {"allocated_slots": 1},
            "host": None,
            "residency": None,
        },
    )
    scheduler = SimpleNamespace(
        ps=SimpleNamespace(dp_rank=0),
        memory=SimpleNamespace(
            audit=lambda: {"attached": ["opaque"]},
            runtime=SimpleNamespace(worker_sessions=worker),
        ),
    )

    state = audit_state(scheduler)

    assert state["memt_slots"] == {"gpu_used": 1, "host_used": 0}
    assert state["memt_resources"]["logical_sessions"] == 1
    assert state["memt_resources"]["gpu"]["allocated_slots"] == 1
