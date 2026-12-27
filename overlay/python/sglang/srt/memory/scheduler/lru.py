"""Least recently used victim ranking: the default policy.

It is also the tie-break of every richer algorithm, which is why the recency
bookkeeping itself lives in ``memkv.ordering``: the economic and VDQ policies
extend the same contract instead of reimplementing it.
"""

from __future__ import annotations

from sglang.srt.memory.memkv.ordering import RecencyOrder


class LRUPolicy(RecencyOrder):
    """Never-used sessions first, then least recently used."""
