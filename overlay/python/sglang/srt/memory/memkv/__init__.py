"""Joint MemT/KV resource scheduling, between the raw tiers and the policies.

* ``ledger``    -- per-tenant recent service, the fairness signal;
* ``ordering``  -- the recency contract every ranking algorithm extends;
* ``victims``   -- the joint mem+KV victim ranking (VDQ's resource side).

Nothing here imports a scheduler algorithm or the SGLang server. Action
vocabulary and prices live one layer down, in ``memory.ledger``.
"""
