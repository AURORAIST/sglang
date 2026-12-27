"""What a decision costs: action prices, transfer prices and the account.

The lowest layer of ``memory``: the scheduler decides, ``mem`` and ``kv``
execute, and this package prices both without deciding anything. It imports
only ``params`` and the standalone ``sglang.srt.ledger`` package, so the
decision layer and the runtime can both read it without a cycle.

* ``cost``    -- atomic work units and their online-calibrated duration;
* ``pricing`` -- the price of moving one session between tiers;
* ``stats``   -- per-session, per-tenant and per-request accounting.
"""
