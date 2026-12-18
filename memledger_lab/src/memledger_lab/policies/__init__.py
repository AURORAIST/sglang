"""Eviction policies compared under one interface."""

from memledger_lab.policies.base import Candidate, Policy, PolicyContext
from memledger_lab.policies.drf import DRFPolicy
from memledger_lab.policies.economic import EconomicPolicy
from memledger_lab.policies.lru import LRUPolicy
from memledger_lab.policies.space_fair import SpaceFairPolicy

POLICIES = {
    "lru": LRUPolicy,
    "economic": EconomicPolicy,
    "drf": DRFPolicy,
    "space-fair": SpaceFairPolicy,
}

__all__ = [
    "Candidate",
    "Policy",
    "PolicyContext",
    "POLICIES",
    "LRUPolicy",
    "EconomicPolicy",
    "DRFPolicy",
    "SpaceFairPolicy",
    "make",
]


def make(name):
    try:
        return POLICIES[name]()
    except KeyError:
        raise ValueError(
            f"Unknown policy {name!r}; known: {sorted(POLICIES)}"
        ) from None
