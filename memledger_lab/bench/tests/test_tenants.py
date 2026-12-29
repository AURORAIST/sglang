"""Guards for the tenant layer: the config, its derivation and its consumers.

Run with `pytest bench/tests` from the lab root.  The first three tests are the
contract phase 1 promised: switching a caller from ``params`` to
``configs/tenants.yaml`` cannot change a generated plan.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

import pipeline as params
from pipeline import Params
from report import Report as report
from pipeline import Tenants
from workload import Workload as workload

tenants = Tenants


def document():
    import yaml

    return yaml.safe_load(tenants.CONFIG.read_text(encoding="utf8"))


def lanes_from_params(profile):
    """The pre-config implementation, kept as the reference to compare against."""
    quiet, medium, heavy, deferred = params.LANES[profile]
    for group, count in (
        ("quiet", quiet),
        ("medium", medium),
        ("heavy", heavy),
        ("deferred", deferred),
    ):
        for tenant in range(count):
            for slot in range(Params.sessions_for(profile, group)):
                yield {
                    "group": group,
                    "tenant": f"{group}-{tenant:02}",
                    "slot": slot,
                    "weight": params.WEIGHTS.get(group, 1.0),
                }


def test_config_agrees_with_the_parameter_table():
    assert tenants.check_consistency() == []


def test_the_agreed_numbers_are_frozen():
    """The numbers the experiments were designed on, pinned on purpose.

    ``check_consistency`` only catches a constant re-hardcoded in ``pipeline.py``:
    after phase 2 both sides read the config, so it cannot notice a config edit.
    Freezing the values here makes every lane, weight and arrival rate change a
    deliberate, reviewed decision instead of a silent one.
    """
    assert tenants.profiles() == ("small", "main", "multi40", "contend", "tiers", "mixed_freq")
    assert {
        name: tuple(layout.lanes[group] for group in tenants.GROUPS)
        for name, layout in tenants.table().profiles.items()
    } == {
        "small": (2, 1, 1, 1),
        "main": (12, 0, 8, 4),
        "multi40": (12, 12, 16, 0),
        "contend": (4, 0, 4, 0),
        "tiers": (8, 8, 8, 0),
        "mixed_freq": (24, 0, 8, 0),
    }
    assert {
        name: layout.samples_per_wave
        for name, layout in tenants.table().profiles.items()
    } == {"main": 40, "multi40": 40, "contend": 8, "tiers": 40, "small": 6, "mixed_freq": 32}
    table_groups = tenants.groups()
    assert {name: group.sessions for name, group in table_groups.items()} == {
        "quiet": 1,
        "medium": 1,
        "heavy": 3,
        "deferred": 1,
    }
    assert {name: group.sessions_per_day for name, group in table_groups.items()} == {
        "quiet": 16,
        "medium": 24,
        "heavy": 32,
        "deferred": 8,
    }
    assert {name: group.interval_ms for name, group in table_groups.items()} == {
        "quiet": 3000,
        "medium": 900,
        "heavy": 350,
        "deferred": 900,
    }
    assert {
        name: group.weight for name, group in table_groups.items() if group.weight != 1.0
    } == {"heavy": 3.0}


def test_lanes_match_the_reference_implementation():
    for profile in params.PROFILES:
        reference = list(lanes_from_params(profile))
        # workload.lanes is a generator so the plan keeps streaming.
        assert list(workload.lanes(profile)) == reference, profile
        assert tenants.lanes(profile) == reference, profile


def test_accessors_match_the_parameter_table():
    for profile in params.PROFILES:
        assert tenants.samples_per_wave(profile) == params.SAMPLES_PER_WAVE[profile]
        for group in tenants.GROUPS:
            expected = params.PROFILE_SESSIONS.get(profile, {}).get(
                group, params.SESSIONS[group]
            )
            assert tenants.sessions_for(profile, group) == expected, (profile, group)
    assert {name: group.sessions for name, group in tenants.groups().items()} == params.SESSIONS


def test_interference_comes_from_config():
    explicit = tenants.parse(document())
    assert explicit.interference == {"low": "quiet", "high": "heavy"}


def test_interference_is_derived_when_omitted():
    """Without the section the least and most frequent groups are compared."""
    sparse = {key: value for key, value in document().items() if key != "interference"}
    # deferred runs 8 sessions per virtual day, heavy 32: derived, not guessed.
    assert tenants.parse(sparse).interference == {"low": "deferred", "high": "heavy"}


def test_interference_rejects_an_impossible_comparison():
    for bad in (
        {"low": "quiet", "high": "quiet"},
        {"low": "quiet", "high": "nope"},
        {"low": "quiet"},
        {"low": "quiet", "high": "heavy", "mid": "medium"},
    ):
        broken = dict(document(), interference=bad)
        with pytest.raises(ValueError):
            tenants.parse(broken)


def test_parse_rejects_a_broken_document():
    base = document()
    groups = dict(base["groups"])
    for broken in (
        dict(base, version=2),
        dict(base, groups={**groups, "hot": groups["quiet"]}),
        dict(base, groups={key: value for key, value in groups.items() if key != "heavy"}),
        dict(base, profiles={}),
        dict(base, profiles={**base["profiles"], "small": dict(base["profiles"]["small"], lanes={"quiet": 0})}),
    ):
        with pytest.raises(ValueError):
            tenants.parse(broken)


def test_report_reads_the_configured_groups(monkeypatch):
    """The interference metrics must follow the config, not a literal group."""
    rows = [
        {
            "op": "query",
            "ok": True,
            "tenant": "medium-00",
            "group": "medium",
            "at_ms": 0,
            "start_ms": 0,
            "end_ms": 10,
            "duration_ms": 10,
            "ttft_ms": 5,
        },
        {
            "op": "query",
            "ok": True,
            "tenant": "heavy-00",
            "group": "heavy",
            "at_ms": 0,
            "start_ms": 0,
            "end_ms": 40,
            "duration_ms": 40,
            "ttft_ms": 35,
        },
    ]
    groups = {"all": rows, "medium": [rows[0]], "heavy": [rows[1]]}
    monkeypatch.setattr(tenants, "interference", lambda: {"low": "medium", "high": "heavy"})
    metrics = report.interference_metrics(groups)
    assert metrics["interference_low_p50_ms"] == 5
    assert metrics["interference_high_p50_ms"] == 35
