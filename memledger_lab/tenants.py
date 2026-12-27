"""Tenant layer: the one place that turns a profile into lanes.

Phase 1 keeps ``params.py`` authoritative -- nothing imports this module yet.
It only *reads* ``configs/tenants.yaml`` and answers the same questions the
constants answer today, so callers can move over one at a time and a plan
generated on either side can be compared byte for byte.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

CONFIG = Path(__file__).with_name("configs") / "tenants.yaml"
SCHEMA = 1
# Lane order is part of the plan identity: quiet lanes are planned first.
GROUPS = ("quiet", "medium", "heavy", "deferred")


@dataclass(frozen=True)
class Group:
    """Traffic class of a tenant, independent of which profile it appears in."""

    name: str
    weight: float
    sessions: int
    sessions_per_day: int
    interval_ms: int


@dataclass(frozen=True)
class Profile:
    """One experiment layout: how many tenants per group and how many waves."""

    name: str
    lanes: dict[str, int]
    sessions: dict[str, int]
    samples_per_wave: int

    def sessions_for(self, group: str) -> int:
        """Sessions one tenant of ``group`` runs in this profile."""
        return self.sessions[group]


@dataclass(frozen=True)
class Table:
    version: int
    groups: dict[str, Group]
    profiles: dict[str, Profile]
    slo: dict
    interference: dict[str, str]


def _require(mapping, key, where):
    if key not in mapping:
        raise ValueError(f"{CONFIG}: {where} is missing {key!r}")
    return mapping[key]


def _positive(value, where):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{CONFIG}: {where} must be a positive number, got {value!r}")
    return value


def _count(value, where):
    if type(value) is not int or value < 0:
        raise ValueError(f"{CONFIG}: {where} must be a non-negative integer, got {value!r}")
    return value


def parse(document, path=None) -> Table:
    """Validate a decoded ``tenants.yaml`` document."""
    where = str(path or CONFIG)
    version = _require(document, "version", "document")
    if version != SCHEMA:
        raise ValueError(f"{where}: unsupported version {version!r}, expected {SCHEMA}")
    raw_groups = _require(document, "groups", "document")
    missing = [name for name in GROUPS if name not in raw_groups]
    extra = [name for name in raw_groups if name not in GROUPS]
    if missing or extra:
        raise ValueError(f"{where}: groups must be exactly {GROUPS}, missing={missing} extra={extra}")
    groups = {}
    for name in GROUPS:
        entry = raw_groups[name]
        groups[name] = Group(
            name=name,
            weight=float(_positive(_require(entry, "weight", f"groups.{name}"), f"groups.{name}.weight")),
            sessions=_count(_require(entry, "sessions", f"groups.{name}"), f"groups.{name}.sessions"),
            sessions_per_day=_count(
                _require(entry, "sessions_per_day", f"groups.{name}"),
                f"groups.{name}.sessions_per_day",
            ),
            interval_ms=_count(_require(entry, "interval_ms", f"groups.{name}"), f"groups.{name}.interval_ms"),
        )
        if groups[name].sessions < 1:
            raise ValueError(f"{where}: groups.{name}.sessions must be at least 1")
        if groups[name].sessions_per_day < 1:
            raise ValueError(f"{where}: groups.{name}.sessions_per_day must be at least 1")
        if groups[name].interval_ms < 1:
            raise ValueError(f"{where}: groups.{name}.interval_ms must be at least 1")
    raw_profiles = _require(document, "profiles", "document")
    if not raw_profiles:
        raise ValueError(f"{where}: profiles must not be empty")
    profiles = {}
    for name, entry in raw_profiles.items():
        lanes = _require(entry, "lanes", f"profiles.{name}")
        unknown = [lane for lane in lanes if lane not in GROUPS]
        if unknown:
            raise ValueError(f"{where}: profiles.{name}.lanes has unknown groups {unknown}")
        lanes = {
            group: _count(lanes.get(group, 0), f"profiles.{name}.lanes.{group}")
            for group in GROUPS
        }
        overrides = entry.get("sessions") or {}
        unknown = [group for group in overrides if group not in GROUPS]
        if unknown:
            raise ValueError(f"{where}: profiles.{name}.sessions has unknown groups {unknown}")
        profiles[name] = Profile(
            name=name,
            lanes=lanes,
            # Resolve group defaults here so a profile answers every group, and
            # a caller never has to know which keys the config overrode.
            sessions={
                group: _count(
                    overrides.get(group, groups[group].sessions),
                    f"profiles.{name}.sessions.{group}",
                )
                for group in GROUPS
            },
            samples_per_wave=_count(
                _require(entry, "samples_per_wave", f"profiles.{name}"),
                f"profiles.{name}.samples_per_wave",
            ),
        )
        if sum(lanes.values()) < 1:
            raise ValueError(f"{where}: profiles.{name} has no tenants")
    return Table(
        version=version,
        groups=groups,
        profiles=profiles,
        slo=document.get("slo") or {},
        interference=_interference(document.get("interference") or {}, groups, where),
    )


def _interference(section, groups, where):
    """Low/high frequency groups for the report's interference metrics.

    Config wins; without it the least and most frequent group is used, ties
    broken by lane order, so a new profile cannot silently compare a group
    against itself.
    """
    if section:
        unknown = [key for key in section if key not in ("low", "high")]
        if unknown:
            raise ValueError(f"{where}: interference has unknown keys {unknown}")
        low = _require(section, "low", "interference")
        high = _require(section, "high", "interference")
        for name in (low, high):
            if name not in GROUPS:
                raise ValueError(f"{where}: interference names unknown group {name!r}")
        if low == high:
            raise ValueError(f"{where}: interference low and high must differ, both {low!r}")
        return {"low": low, "high": high}
    ordered = sorted(GROUPS, key=lambda name: (groups[name].sessions_per_day, GROUPS.index(name)))
    return {"low": ordered[0], "high": ordered[-1]}


@lru_cache(maxsize=4)
def table(path=None) -> Table:
    """Decode and validate the tenant table once per path."""
    import yaml

    target = Path(path) if path else CONFIG
    with target.open(encoding="utf8") as config:
        return parse(yaml.safe_load(config), target)


def groups() -> dict[str, Group]:
    return table().groups


def profiles() -> tuple[str, ...]:
    return tuple(table().profiles)


def profile(name: str) -> Profile:
    known = table().profiles
    if name not in known:
        raise ValueError(f"unknown profile {name!r}, expected one of {tuple(known)}")
    return known[name]


def lanes(name: str) -> list[dict]:
    """Tenant lanes in plan order: quiet, medium, heavy, deferred."""
    layout = profile(name)
    return [
        {
            "group": group,
            "tenant": f"{group}-{tenant:02}",
            "slot": slot,
            "weight": groups()[group].weight,
        }
        for group in GROUPS
        for tenant in range(layout.lanes[group])
        for slot in range(layout.sessions_for(group))
    ]


def sessions_for(name: str, group: str) -> int:
    return profile(name).sessions_for(group)


def samples_per_wave(name: str) -> int:
    return profile(name).samples_per_wave


def slo() -> dict:
    return table().slo


def interference() -> dict[str, str]:
    """Groups the report compares: ``{"low": ..., "high": ...}``."""
    return table().interference


def check_consistency() -> list[str]:
    """Differences against ``params.py``, which stays authoritative in phase 1.

    An empty list means the config and the constants agree, i.e. switching a
    caller over cannot change a generated plan.
    """
    import params

    found = []
    layout_groups = groups()
    for name, counts in params.LANES.items():
        if name not in table().profiles:
            found.append(f"profile {name} missing from {CONFIG.name}")
            continue
        lanes_named = profile(name).lanes
        for group, count in zip(GROUPS, counts):
            if lanes_named[group] != count:
                found.append(f"{name}.{group}: yaml={lanes_named[group]} params={count}")
        if samples_per_wave(name) != params.SAMPLES_PER_WAVE[name]:
            found.append(f"{name}.samples_per_wave differs")
        overrides = params.PROFILE_SESSIONS.get(name, {})
        for group in GROUPS:
            expected = overrides.get(group, params.SESSIONS[group])
            if sessions_for(name, group) != expected:
                found.append(f"{name}.{group}.sessions: yaml={sessions_for(name, group)} params={expected}")
    for name in table().profiles:
        if name not in params.LANES:
            found.append(f"profile {name} missing from params.LANES")
    for group, model in layout_groups.items():
        if model.sessions != params.SESSIONS[group]:
            found.append(f"groups.{group}.sessions differs")
        if model.sessions_per_day != params.GROUP_SESSIONS_PER_DAY[group]:
            found.append(f"groups.{group}.sessions_per_day differs")
        if model.weight != params.WEIGHTS.get(group, 1.0):
            found.append(f"groups.{group}.weight differs")
    return found
