"""Stable identity of a token prefix, shared by the client and both KV sides.

A client reproduces the fingerprint from its own ids, and the scheduler compares
it with the head of the next request. A streaming slot never compares token ids
itself, so this hash is the only honest reuse signal. It lives here, apart from
the native streaming cache, because the memory layer must be able to price and
audit a warm-up without importing torch.
"""

from __future__ import annotations

import hashlib



class Identity:
    @staticmethod
    def prefix_fingerprint(token_ids) -> dict:
        """``sha256`` over the decimal ids, truncated to 16 hex characters."""
        ids = tuple(token_ids or ())
        if not ids:
            return {"prefix_tokens": 0, "prefix_hash": None}
        digest = hashlib.sha256(",".join(str(i) for i in ids).encode()).hexdigest()
        return {"prefix_tokens": len(ids), "prefix_hash": digest[:16]}

prefix_fingerprint = Identity.prefix_fingerprint

