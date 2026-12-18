"""What a policy may look at when choosing a victim.

Nothing here is engine state: the engine snapshots the facts a policy is allowed
to use, calls ``select`` once, and applies the answer. That keeps policies
swappable and makes each decision reproducible from the event log.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    session: str
    tenant: str
    group: str
    last_access: float
    write_tokens: float
    read_tokens: float

    @property
    def rho(self):
        """Write cost per unit of read benefit; the economic policy's only input.

        A session that has written more than it has been read for is a net payer
        and leaves first; the ``1.0`` floor keeps a brand-new session from
        scoring infinite.
        """
        return self.write_tokens / max(self.read_tokens, 1.0)


@dataclass(frozen=True)
class PolicyContext:
    now: float
    gpu_slots: int
    weights: dict
    usage: dict

    @property
    def total_weight(self):
        return sum(self.weights.values()) or 1.0

    def share(self, tenant):
        """Slots a tenant would get if the pool were split by weight."""
        return self.gpu_slots * self.weights.get(tenant, 1.0) / self.total_weight


class Policy:
    name = "policy"

    def select(self, candidates, context):
        raise NotImplementedError

    def describe(self):
        return {"policy": self.name}


def oldest(candidates):
    """Deterministic LRU pick, used as the tie-break of every policy."""
    return min(candidates, key=lambda item: (item.last_access, item.session))


def newest_per_tenant(candidates):
    """Group candidates by tenant, preserving order."""
    grouped = {}
    for candidate in candidates:
        grouped.setdefault(candidate.tenant, []).append(candidate)
    return grouped
