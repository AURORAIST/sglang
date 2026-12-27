"""Tiered MemT state: GPU residency, DRAM copies and the transfers between them.

* ``residency`` -- which session's published state lives where, and the
  migration transaction that moves it;
* ``host``      -- the DRAM tier (pinned host slots);
* ``transfer``  -- the one place that issues D2H/H2D copies and verifies them;
* ``eviction``  -- the coordinator that picks a victim and runs the eviction.

The ranking of victims is not here: it is the ``RecencyOrder`` contract,
implemented by ``memory.scheduler``.
"""
