import pytest

from sglang.srt.ledger.accounting.events import Action, LedgerEvent, Tier, action_name, tier_name


def test_tier_name_accepts_enum_and_string():
    assert tier_name(Tier.LORA) == "lora"
    assert tier_name("kv") == "kv"


def test_tier_name_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown tier"):
        tier_name("ssd")


def test_action_name_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown action"):
        action_name("train")


def test_event_normalises_enums():
    event = LedgerEvent(
        ts=1.0,
        tenant_id="t1",
        partition_id="p1",
        action=Action.READ,
        tier=Tier.LORA,
        cost=0.5,
    )
    assert event.action == "read"
    assert event.tier == "lora"


def test_event_roundtrip():
    event = LedgerEvent(
        ts=3.0,
        tenant_id="t1",
        partition_id="p1",
        action="migrate",
        tier="lora",
        from_tier="retrieval",
        cost=100.0,
        saving=0.0,
        units=2.0,
        memory_id="m1",
        policy_id="threshold",
        policy_params={"theta": 0.1},
        risk_level=0.25,
    )
    restored = LedgerEvent.from_dict(event.to_dict())
    assert restored == event


def test_event_touched_tiers():
    migrated = LedgerEvent(
        ts=1.0, tenant_id="t", partition_id="p", action="migrate",
        tier="lora", from_tier="retrieval", cost=1.0,
    )
    assert migrated.touched_tiers() == ("retrieval", "lora")
    read = LedgerEvent(
        ts=1.0, tenant_id="t", partition_id="p", action="read", tier="kv", cost=0.0
    )
    assert read.touched_tiers() == ("kv",)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tenant_id": ""},
        {"partition_id": ""},
        {"cost": -1.0},
        {"units": 0},
        {"units": -2},
        {"ts": "now"},
        {"policy_params": []},
    ],
)
def test_event_validation(kwargs):
    base = dict(
        ts=1.0, tenant_id="t", partition_id="p", action="read", tier="kv", cost=0.0
    )
    base.update(kwargs)
    with pytest.raises(ValueError):
        LedgerEvent(**base)


def test_event_rejects_unknown_field():
    with pytest.raises(ValueError, match="Unknown LedgerEvent fields"):
        LedgerEvent.from_dict(
            {"ts": 1.0, "tenant_id": "t", "partition_id": "p",
             "action": "read", "tier": "kv", "cost": 0.0, "extra": 1}
        )
