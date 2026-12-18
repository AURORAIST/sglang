"""Tenant groups of a replay profile, with the quota shape of each group.

A profile fixes how many tenants each group holds and how many concurrent
sessions every tenant replays: `{"small": (2, 1, 1), "main": (12, 8, 4)}` are
the quiet, heavy and deferred tenant counts. Quiet and deferred tenants run 1
session each, heavy tenants run 3, so `small` holds 4 tenants and 6 sessions,
`main` holds 24 tenants and 40 sessions.
"""

LANES = {"small": (2, 1, 1), "main": (12, 8, 4)}


def lanes(profile):
    quiet, heavy, deferred = LANES[profile]
    for group, count, sessions in (
        ("quiet", quiet, 1),
        ("heavy", heavy, 3),
        ("deferred", deferred, 1),
    ):
        for tenant in range(count):
            for slot in range(sessions):
                yield {
                    "group": group,
                    "tenant": f"{group}-{tenant:02}",
                    "slot": slot,
                    "weight": 3.0 if group == "heavy" else 1.0,
                }
