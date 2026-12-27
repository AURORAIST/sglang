"""Unified experiment hyperparameters: profiles, capacities and replay defaults.

Everything that decides "how much traffic a profile carries" or "what a replay
knob defaults to" is read from here, so a generated plan and the run that
replays it cannot drift apart.  Algorithm-level knobs (the server's scheduling
parameters) are read by the server itself, not by this offline layer.

Tenant properties are not literals: they come from ``configs/tenants.yaml``
through ``tenants.py``, and the names below are the shape the replay layer
consumes.  Re-hardcoding a lane count here re-introduces the drift the config
file exists to remove.
"""

from __future__ import annotations

import tenants

# Profile layouts, in config order.
PROFILES = tenants.profiles()

# profile -> (quiet, medium, heavy, deferred) tenant counts.
LANES = {
    name: tuple(layout.lanes[group] for group in tenants.GROUPS)
    for name, layout in tenants.table().profiles.items()
}

# Sessions per tenant, by traffic group; a heavy lane runs three in parallel.
SESSIONS = {name: group.sessions for name, group in tenants.groups().items()}

# Per-profile session overrides, only for the groups a profile changes.
PROFILE_SESSIONS = {
    name: {
        group: count
        for group, count in layout.sessions.items()
        if count != SESSIONS[group]
    }
    for name, layout in tenants.table().profiles.items()
}
PROFILE_SESSIONS = {name: overrides for name, overrides in PROFILE_SESSIONS.items() if overrides}


def sessions_for(profile, group):
    """Sessions one tenant of ``group`` runs in ``profile``."""
    return tenants.sessions_for(profile, group)


# The weight a heavy lane carries inside a wave; default groups carry 1.0.
WEIGHTS = {name: group.weight for name, group in tenants.groups().items() if group.weight != 1.0}


# One wave reads at most this many corpus rows in a profile.
SAMPLES_PER_WAVE = {
    name: layout.samples_per_wave for name, layout in tenants.table().profiles.items()
}

# Timeline workloads replace waves with per-tenant session arrivals.  A tenant's
# sessions per *virtual* day is the frequency variable: more sessions means the
# same tenant shows up more often, while the turn interval stays fixed for
# everyone, so frequency is a property of the tenant and not of its lane speed.
GROUP_SESSIONS_PER_DAY = {
    name: group.sessions_per_day for name, group in tenants.groups().items()
}

# Per-group query interval in milliseconds, in lane order, as CLI defaults.
_GROUP_INTERVALS = tuple(
    (f"{name}_ms", tenants.groups()[name].interval_ms) for name in tenants.GROUPS
)

# Replay/plan defaults, in the order they appear on the CLI.
REPLAY_DEFAULTS = (
    ("waves", 1),
    ("output_tokens", 64),
    *_GROUP_INTERVALS,
    ("delay_ms", 3000),
    ("commit_every", 3),
    ("tail_tokens", 0),
    ("bursts", 0),
    ("burst_tokens", 8192),
    # Timeline mode: a virtual day of arrivals replayed ``speedup`` times faster.
    # The turn interval is shared by every tenant so arrival frequency, not
    # in-session pacing, is the only difference between high and low tenants.
    ("turn_interval_ms", 3000),
    ("window_hours", 24),
    ("speedup", 50),
    ("arrival_seed", 1211),
    ("max_lanes", 0),
)

# A zero in any of these would make the run meaningless, not merely empty.
MUST_BE_POSITIVE = frozenset(
    {
        "waves",
        "timeout",
        "output_tokens",
        "commit_every",
        "burst_tokens",
        "turn_interval_ms",
        "window_hours",
        "speedup",
    }
)
