"""Tenant groups that make the fairness question measurable.

A mix of quiet, heavy and deferred traffic is what turns "someone got evicted"
into "the quiet tenant paid for the heavy tenant's cache". The layout mirrors the
profiles used by the live bench, so a simulated curve can be compared with a
measured one instead of living in its own world.

Tenants are long-lived and hold several sessions; a session is one conversation
replayed turn by turn. Arrival times are targets: each session serializes its
own queue, and the engine adds GPU contention on top.
"""

from __future__ import annotations

from dataclasses import dataclass

from memledger_lab.simulator.trace import load_trace

LAYOUT = {
    "small": {"quiet": 2, "heavy": 1, "deferred": 1},
    "main": {"quiet": 12, "heavy": 8, "deferred": 4},
}
SESSIONS = {"quiet": 1, "heavy": 3, "deferred": 1}
WEIGHTS = {"quiet": 1.0, "heavy": 3.0, "deferred": 1.0}
INTERVALS = {"quiet": 3000.0, "heavy": 350.0, "deferred": 900.0}


@dataclass(frozen=True)
class Arrival:
    at_ms: float
    tenant: str
    group: str
    session: str
    wave: int
    op: str
    tokens: int
    turn: int
    decode_tokens: int = 0


def stacks(profile):
    if profile not in LAYOUT:
        raise ValueError(f"Unknown profile {profile!r}; use {sorted(LAYOUT)}")
    for group, count in LAYOUT[profile].items():
        for tenant in range(count):
            for slot in range(SESSIONS[group]):
                yield {
                    "group": group,
                    "tenant": f"{group}-{tenant:02}",
                    "slot": slot,
                    "weight": WEIGHTS[group],
                }


def _events(turns, *, group, commit_every, deferred_delay_ms, interval, start):
    """One conversation's query/commit timeline, in milliseconds."""
    if commit_every < 1:
        raise ValueError("commit_every must be positive")
    stride = len(turns) if group == "deferred" else commit_every
    pending_first = 0
    pending_tokens = 0
    for index, turn in enumerate(turns):
        due = start + index * interval
        yield Arrival(
            at_ms=due,
            tenant="",
            group=group,
            session="",
            wave=0,
            op="query",
            tokens=turn.context_tokens,
            turn=index,
        )
        pending_tokens += turn.history_tokens
        last = index == len(turns) - 1
        if last or index + 1 - pending_first >= stride:
            delay = deferred_delay_ms if group == "deferred" else 0.0
            yield Arrival(
                at_ms=due + delay,
                tenant="",
                group=group,
                session="",
                wave=0,
                op="commit",
                tokens=pending_tokens,
                turn=index,
            )
            pending_first = index + 1
            pending_tokens = 0


def plan(
    trace_root,
    *,
    profile="small",
    waves=4,
    commit_every=3,
    deferred_delay_ms=3000.0,
    intervals=None,
    wave_gap_ms=0.0,
    verify=True,
):
    """Replay ``waves`` rounds of the profile over the corpus.

    One wave assigns one conversation per session. A wave starts after the
    previous one's last target arrival plus ``wave_gap_ms``, which keeps the
    tenant mix stationary without inventing idle periods.
    """
    intervals = dict(INTERVALS if intervals is None else intervals)
    if waves < 1:
        raise ValueError("waves must be positive")
    trace = load_trace(trace_root, verify=verify)
    lanes = list(stacks(profile))
    needed = waves * len(lanes)
    if needed > len(trace.conversations):
        raise ValueError(
            f"profile {profile!r} needs {needed} conversations for {waves} waves, "
            f"trace has {len(trace.conversations)}"
        )
    arrivals = []
    cursor = 0
    wave_start = 0.0
    for wave in range(waves):
        wave_end = wave_start
        for lane in lanes:
            conversation = trace.conversations[cursor]
            cursor += 1
            session = f"{lane['tenant']}#{lane['slot']}#{wave}"
            span = (len(conversation.turns) - 1) * intervals[lane["group"]]
            if lane["group"] == "deferred":
                span += deferred_delay_ms
            wave_end = max(wave_end, wave_start + span)
            for event in _events(
                conversation.turns,
                group=lane["group"],
                commit_every=commit_every,
                deferred_delay_ms=deferred_delay_ms,
                interval=intervals[lane["group"]],
                start=wave_start,
            ):
                arrivals.append(
                    Arrival(
                        at_ms=event.at_ms,
                        tenant=lane["tenant"],
                        group=lane["group"],
                        session=session,
                        wave=wave,
                        op=event.op,
                        tokens=event.tokens,
                        turn=event.turn,
                    )
                )
        wave_start = wave_end + wave_gap_ms
    arrivals.sort(key=lambda item: item.at_ms)
    return arrivals


def weights(profile):
    return {lane["tenant"]: lane["weight"] for lane in stacks(profile)}


def sessions(profile):
    return {f"{lane['tenant']}#{lane['slot']}" for lane in stacks(profile)}
