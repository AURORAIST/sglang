"""Scoped runtime ledger: request -> commit/turn -> conversation -> tenant.

Records carry identity and physical quantities; money is applied when a view is
read (see ``pricing``). That split is what makes the ledger replayable: the same
journal can be re-priced, re-sliced by conversation, and reconciled against the
system summary without a re-run.

Three rules decide what a record means:

* an event belongs to a session *instance*. A reused identifier starts a new
  lifecycle, so its counters and cost never inherit the previous owner's;
* a query is one read of a prompt, a commit is one write of its tokens, and a
  turn groups the commits that one transaction publishes. A request that was
  aborted exists in the journal and in the request list, but it is not priced;
* residency is integrated between observations, not sampled per batch: the
  bytes a conversation holds only change on placement events, so closing the
  interval there is exact where sampling would be late by a batch.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field

from .pricing import MIB, UNIT_PRICES, price, price_quantities

KINDS = (
    "create",
    "begin",
    "commit",
    "query",
    "publish",
    "abort",
    "reset",
    "cache",
    "recompute",
    "migrate",
    "evict",
    "restore",
    "residency",
    "close",
)
OUTCOMES = ("ok", "aborted", "failed")
TIERS = ("kv", "matrix", "host", "retrieval")

# Where a tier's bytes are priced. A matrix slot is HBM, a parked session is
# DRAM, and retained KV is priced as KV.
TIER_PRICE = {
    "matrix": "hbm_byte_s",
    "kv": "kv_byte_s",
    "host": "dram_byte_s",
    "retrieval": "dram_byte_s",
}

RECENT_REQUESTS = 64
MAX_TURNS = 4096


@dataclass
class Residency:
    """Byte-seconds a conversation held, per tier, integrated on transitions."""

    samples: dict = field(default_factory=dict)

    def observe(self, tier, nbytes, ts_ns):
        previous = self.samples.get(tier)
        nbytes = max(int(nbytes or 0), 0)
        if previous is not None:
            last_ts, last_bytes, byte_s, peak, seconds = previous
            delta = max(ts_ns - last_ts, 0)
            if delta:
                byte_s += last_bytes * delta / 1e9
                seconds += delta / 1e9
            peak = max(peak, nbytes)
            self.samples[tier] = (ts_ns, nbytes, byte_s, peak, seconds)
        else:
            self.samples[tier] = (ts_ns, nbytes, 0.0, nbytes, 0.0)

    def to_dict(self):
        return {
            tier: {
                "byte_s": values[2],
                "peak_bytes": values[3],
                "seconds": values[4],
            }
            for tier, values in self.samples.items()
        }


@dataclass
class RequestEntry:
    nonce: str | None
    kind: str
    turn_id: int | None
    transaction_id: str | None
    outcome: str
    tokens: int
    reused: int
    recomputed: int
    queue_ms: float
    duration_ms: float
    ts_ns: int

    def to_dict(self):
        return {
            "nonce": self.nonce,
            "kind": self.kind,
            "turn_id": self.turn_id,
            "transaction_id": self.transaction_id,
            "outcome": self.outcome,
            "tokens": self.tokens,
            "reused_tokens": self.reused,
            "recomputed_tokens": self.recomputed,
            "queue_ms": self.queue_ms,
            "duration_ms": self.duration_ms,
            "ts_ns": self.ts_ns,
        }


@dataclass
class CommitEntry:
    nonce: str | None
    tokens_written: int
    reused_tokens: int
    new_tokens: int
    duration_ms: float
    outcome: str
    kv_reset: bool
    ts_ns: int

    def to_dict(self):
        return {
            "nonce": self.nonce,
            "tokens_written": self.tokens_written,
            "reused_tokens": self.reused_tokens,
            "new_tokens": self.new_tokens,
            "duration_ms": self.duration_ms,
            "outcome": self.outcome,
            "kv_reset": self.kv_reset,
            "ts_ns": self.ts_ns,
        }


@dataclass
class TurnEntry:
    turn_id: int
    transaction_id: str | None
    opened_ns: int
    closed_ns: int = 0
    status: str = "open"
    commits: list = field(default_factory=list)
    stages: dict = field(default_factory=dict)
    requests: int = 0
    resets: int = 0

    def add_commit(self, entry):
        self.commits.append(entry)

    def close(self, status, ts_ns, stages=None):
        self.status = status
        self.closed_ns = ts_ns
        if stages:
            self.stages = {name: float(value) for name, value in stages.items()}

    def to_dict(self):
        return {
            "turn_id": self.turn_id,
            "transaction_id": self.transaction_id,
            "status": self.status,
            "opened_ns": self.opened_ns,
            "closed_ns": self.closed_ns,
            "commits": [entry.to_dict() for entry in self.commits],
            "tokens_written": sum(entry.tokens_written for entry in self.commits),
            "tokens_reused": sum(entry.reused_tokens for entry in self.commits),
            "requests": self.requests,
            "resets": self.resets,
            "stages_ms": dict(self.stages),
            "stage_total_ms": sum(self.stages.values()),
        }


@dataclass
class Conversation:
    session_id: str
    instance: str | None
    tenant_id: str
    created_ns: int
    updated_ns: int
    closed: bool = False
    turns: OrderedDict = field(default_factory=OrderedDict)
    open_turn: int | None = None
    recent: deque = field(default_factory=lambda: deque(maxlen=RECENT_REQUESTS))
    residency: Residency = field(default_factory=Residency)
    queries: int = 0
    queries_aborted: int = 0
    commits: int = 0
    commits_aborted: int = 0
    transactions_begun: int = 0
    transactions_published: int = 0
    transactions_aborted: int = 0
    kv_hits: int = 0
    kv_misses: int = 0
    kv_resets: int = 0
    tokens_read: int = 0
    tokens_written: int = 0
    tokens_reused: int = 0
    tokens_recomputed: int = 0
    migrations: int = 0
    migration_bytes: int = 0
    migration_seconds: float = 0.0
    evict_bytes: int = 0
    evict_seconds: float = 0.0
    restore_bytes: int = 0
    restore_seconds: float = 0.0
    migration_failures: int = 0

    # ---- turns ------------------------------------------------------------

    def new_turn(self, transaction_id, ts_ns):
        turn_id = len(self.turns) + 1
        turn = TurnEntry(turn_id, transaction_id, ts_ns)
        self.turns[turn_id] = turn
        self.open_turn = turn_id
        if len(self.turns) > MAX_TURNS:
            self.turns.popitem(last=False)
        return turn

    def turn_for(self, transaction_id):
        if transaction_id is None:
            return None
        turn = self.turns.get(self.open_turn) if self.open_turn else None
        if turn is not None and turn.transaction_id == transaction_id:
            return turn
        for candidate in reversed(self.turns.values()):
            if candidate.transaction_id == transaction_id:
                return candidate
        return None

    def current_turn(self):
        return self.turns.get(self.open_turn) if self.open_turn else None

    # ---- views ------------------------------------------------------------

    def quantities(self):
        """Physical quantities this conversation is priced on."""
        return {
            "recompute_tokens": float(self.tokens_recomputed),
            "migration_ms": float(self.migration_seconds) * 1000.0,
            **{
                TIER_PRICE[tier]: values["byte_s"]
                for tier, values in self.residency.to_dict().items()
                if tier in TIER_PRICE
            },
        }

    def cost(self, prices=None):
        quantities = self.quantities()
        actual = {
            name: value
            for name, value in quantities.items()
            for value in (price(name, value, prices),)
            if value
        }
        # A reused token is the recompute it avoided. It is a counterfactual,
        # so it is reported next to the actual cost, never subtracted from it.
        saving = {"reused_tokens": float(self.tokens_reused)}
        priced_saving = {
            name: value
            for name, value in saving.items()
            for value in (price(name, value, prices),)
            if value
        }
        total = sum(actual.values())
        bottleneck = max(actual, key=actual.get) if actual else "none"
        return {
            "actual": actual,
            "total_actual": total,
            "saving": priced_saving,
            "total_saving": sum(priced_saving.values()),
            "saving_status": "estimated" if self.tokens_reused else "unknown",
            "bottleneck": bottleneck,
        }

    def to_dict(self, prices=None):
        token_hit_rate = (
            self.tokens_reused / self.tokens_read if self.tokens_read else None
        )
        reset_per_commit = (
            self.kv_resets / self.commits if self.commits else None
        )
        return {
            "session_id": self.session_id,
            "instance": self.instance,
            "tenant_id": self.tenant_id,
            "created_ns": self.created_ns,
            "updated_ns": self.updated_ns,
            "closed": self.closed,
            "queries": self.queries,
            "queries_aborted": self.queries_aborted,
            "commits": self.commits,
            "commits_aborted": self.commits_aborted,
            "transactions_begun": self.transactions_begun,
            "transactions_published": self.transactions_published,
            "transactions_aborted": self.transactions_aborted,
            "kv_hits": self.kv_hits,
            "kv_misses": self.kv_misses,
            "kv_resets": self.kv_resets,
            "tokens_read": self.tokens_read,
            "tokens_written": self.tokens_written,
            "tokens_reused": self.tokens_reused,
            "tokens_recomputed": self.tokens_recomputed,
            "turns": len(self.turns),
            # Token-weighted, not call-weighted: a 4K hit and a 64-token hit
            # are not one reuse each.
            "token_hit_rate": token_hit_rate,
            "reset_per_commit": reset_per_commit,
            "migrations": self.migrations,
            "migration_bytes": self.migration_bytes,
            "migration_seconds": self.migration_seconds,
            "evict_bytes": self.evict_bytes,
            "evict_seconds": self.evict_seconds,
            "restore_bytes": self.restore_bytes,
            "restore_seconds": self.restore_seconds,
            "migration_failures": self.migration_failures,
            "residency": self.residency.to_dict(),
            "cost": self.cost(prices),
        }


class JsonlJournal:
    """Append-only journal with size-based rotation.

    One file per rank, written line by line. Rotation keeps a long experiment
    from producing a single unwieldy file; ``backups`` bounds how many old
    segments are kept.
    """

    def __init__(self, path, max_bytes=64 * 1024 * 1024, backups=4):
        self.path = str(path)
        self.max_bytes = int(max_bytes)
        self.backups = int(backups)
        parent = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(parent, exist_ok=True)
        self._handle = None
        self._size = 0
        self._open()

    def _open(self):
        self._handle = open(self.path, "a", encoding="utf-8")
        self._size = os.path.getsize(self.path)

    def _rotate(self):
        self._handle.close()
        for index in range(self.backups - 1, 0, -1):
            source = f"{self.path}.{index}"
            if os.path.exists(source):
                os.replace(source, f"{self.path}.{index + 1}")
        os.replace(self.path, f"{self.path}.1")
        self._open()

    def append(self, payload):
        line = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        encoded = len(line.encode("utf-8")) + 1
        if self._size + encoded > self.max_bytes:
            self._rotate()
        self._handle.write(line + "\n")
        self._handle.flush()
        self._size += encoded

    def close(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def read_journal(path):
    """Yield records from a journal and its rotated segments, oldest first."""
    path = str(path)
    segments = [
        f"{path}.{index}"
        for index in range(16, 0, -1)
        if os.path.exists(f"{path}.{index}")
    ] + [path]
    for segment in segments:
        if not os.path.exists(segment):
            continue
        with open(segment, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                yield json.loads(line)


class ScopedLedger:
    """Identity-aware ledger with request/commit/conversation/tenant views."""

    def __init__(
        self,
        journal=None,
        *,
        run_id=None,
        rank=0,
        prices=None,
        env=None,
        clock=None,
        observer=None,
    ):
        if isinstance(journal, str):
            journal = JsonlJournal(journal)
        self.journal = journal
        self.run_id = run_id or uuid.uuid4().hex
        self.rank = rank
        self.prices = dict(UNIT_PRICES if prices is None else prices)
        self.clock = clock or time.monotonic_ns
        self.observer = observer
        self.seq = 0
        self.events = 0
        self.failures = 0
        self.conversations: dict[tuple, Conversation] = {}
        self.current: dict[str, tuple] = {}
        self._env = env

    # ---- recording --------------------------------------------------------

    def record(
        self,
        kind,
        tenant_id,
        session_id,
        *,
        instance=None,
        turn_id=None,
        transaction_id=None,
        nonce=None,
        tier=None,
        reason=None,
        outcome="ok",
        quantities=None,
        detail=None,
        ts_ns=None,
    ):
        """Append one fact, then fold it into the views.

        The journal write is attempted first, but a failed write never hides
        the fact from the in-memory view: the failure is counted, and the view
        the operator is looking at stays truthful.
        """
        if kind not in KINDS:
            raise ValueError(f"Unknown ledger kind: {kind!r}")
        if outcome not in OUTCOMES:
            raise ValueError(f"Unknown ledger outcome: {outcome!r}")
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("session_id must be a non-empty string")
        tenant = tenant_id or "default"
        stamp = int(ts_ns if ts_ns is not None else self.clock())
        record = {
            "schema": 1,
            "run_id": self.run_id,
            "seq": self.seq,
            "rank": self.rank,
            "ts_ns": stamp,
            "wall_ns": time.time_ns(),
            "tenant_id": tenant,
            "session_id": session_id,
            "instance": instance,
            "turn_id": turn_id,
            "transaction_id": transaction_id,
            "nonce": nonce,
            "kind": kind,
            "tier": tier,
            "reason": reason,
            "outcome": outcome,
            "quantities": _quantities(quantities),
            "detail": dict(detail or {}),
        }
        self.seq += 1
        failed = False
        if self.journal is not None:
            try:
                self.journal.append(record)
            except OSError:
                self.failures += 1
                failed = True
        self.events += 1
        self.apply(record)
        if self.observer is not None:
            try:
                self.observer(record, failed)
            except Exception:  # noqa: BLE001 - an observer is never a gate
                pass
        return record

    def apply(self, record):
        """Fold one record into the conversation and tenant views."""
        session_id = record["session_id"]
        instance = record.get("instance")
        key = (session_id, instance)
        if instance is None:
            # A record that names no instance belongs to the session's current
            # lifecycle. Without this, a migration or a recompute reported with
            # only its session id would open a second, shadow conversation.
            key = self.current.get(session_id, key)
        conversation = self.conversations.get(key)
        if conversation is None:
            conversation = Conversation(
                session_id=session_id,
                instance=instance,
                tenant_id=record.get("tenant_id") or "default",
                created_ns=record["ts_ns"],
                updated_ns=record["ts_ns"],
            )
            self.conversations[key] = conversation
        # A new instance is a new lifecycle: it becomes the visible one, and the
        # old one stops contributing to the tenant rollup.
        self.current[session_id] = key
        conversation.updated_ns = max(conversation.updated_ns, record["ts_ns"])
        _apply(conversation, record)
        return conversation

    # ---- views ------------------------------------------------------------

    def conversation(self, session_id):
        key = self.current.get(session_id)
        return self.conversations.get(key) if key else None

    def snapshot(self):
        conversations = {}
        turns = {}
        requests = {}
        tenants = {}
        for session_id, key in self.current.items():
            conversation = self.conversations[key]
            detail = conversation.to_dict(self.prices)
            conversations[session_id] = detail
            turns[session_id] = [
                turn.to_dict() for turn in conversation.turns.values()
            ]
            requests[session_id] = [entry.to_dict() for entry in conversation.recent]
            bucket = tenants.setdefault(
                conversation.tenant_id,
                {
                    "tenant_id": conversation.tenant_id,
                    "conversations": 0,
                    "queries": 0,
                    "commits": 0,
                    "tokens_read": 0,
                    "tokens_written": 0,
                    "tokens_reused": 0,
                    "tokens_recomputed": 0,
                    "migrations": 0,
                    "migration_bytes": 0,
                    "migration_seconds": 0.0,
                    "evict_bytes": 0,
                    "evict_seconds": 0.0,
                    "restore_bytes": 0,
                    "restore_seconds": 0.0,
                    "residency": {},
                    "cost": {},
                    "total_cost": 0.0,
                    "total_saving": 0.0,
                },
            )
            bucket["conversations"] += 1
            for name in (
                "queries",
                "commits",
                "tokens_read",
                "tokens_written",
                "tokens_reused",
                "tokens_recomputed",
                "migrations",
                "migration_bytes",
                "migration_seconds",
                "evict_bytes",
                "evict_seconds",
                "restore_bytes",
                "restore_seconds",
            ):
                bucket[name] += detail.get(name, 0) or 0
            for tier, values in (detail.get("residency") or {}).items():
                target = bucket["residency"].setdefault(
                    tier, {"byte_s": 0.0, "seconds": 0.0}
                )
                target["byte_s"] += values.get("byte_s", 0.0) or 0.0
                target["seconds"] += values.get("seconds", 0.0) or 0.0
            for name, value in detail["cost"]["actual"].items():
                bucket["cost"][name] = bucket["cost"].get(name, 0.0) + value
            bucket["total_cost"] += detail["cost"]["total_actual"]
            bucket["total_saving"] += detail["cost"]["total_saving"]
            reads = bucket["tokens_read"]
            bucket["token_hit_rate"] = (
                bucket["tokens_reused"] / reads if reads else None
            )

        return {
            "enabled": self.journal is not None,
            "run_id": self.run_id,
            "events": self.events,
            "failures": self.failures,
            "conversations": conversations,
            "turns": turns,
            "requests": requests,
            "tenants": tenants,
        }


def _quantities(values):
    clean = {}
    for name, value in (values or {}).items():
        number = float(value or 0)
        if number < 0:
            raise ValueError(f"quantity {name!r} must be non-negative")
        if number:
            clean[name] = number
    return clean


def _apply(conversation, record):
    kind = record["kind"]
    ts_ns = record["ts_ns"]
    quantities = record.get("quantities") or {}
    detail = record.get("detail") or {}

    if kind == "create":
        conversation.closed = False
        return

    if kind == "begin":
        transaction = record.get("transaction_id")
        # A replayed begin returns the already-open transaction; counting it
        # again would report two turns where the client asked for one.
        if transaction is not None and conversation.turn_for(transaction) is not None:
            return
        conversation.transactions_begun += 1
        if transaction is not None:
            conversation.new_turn(transaction, ts_ns)
        return

    if kind == "commit":
        if record["outcome"] == "aborted":
            conversation.commits_aborted += 1
            return
        transaction = record.get("transaction_id")
        turn = conversation.turn_for(transaction) or conversation.new_turn(
            transaction, ts_ns
        )
        written = int(quantities.get("tokens", 0))
        reused = int(quantities.get("reused_tokens", 0))
        entry = CommitEntry(
            nonce=record.get("nonce"),
            tokens_written=written,
            reused_tokens=reused,
            new_tokens=max(written - reused, 0),
            duration_ms=float(quantities.get("duration_ms", 0.0)),
            outcome=record["outcome"],
            kv_reset=bool(detail.get("kv_reset", False)),
            ts_ns=ts_ns,
        )
        turn.add_commit(entry)
        conversation.commits += 1
        conversation.tokens_written += written
        # A commit's reused prefix is recorded on the turn, not folded into the
        # query-side reuse: the hit-rate denominator is query prompt tokens, and
        # mixing the two would report a rate that no request experienced.
        conversation.recent.append(
            RequestEntry(
                nonce=record.get("nonce"),
                kind="commit",
                turn_id=turn.turn_id,
                transaction_id=transaction,
                outcome=record["outcome"],
                tokens=written,
                reused=reused,
                recomputed=0,
                queue_ms=0.0,
                duration_ms=entry.duration_ms,
                ts_ns=ts_ns,
            )
        )
        return

    if kind == "query":
        prompt = int(quantities.get("tokens", 0))
        reused = int(quantities.get("reused_tokens", 0))
        recomputed = int(quantities.get("recomputed_tokens", 0))
        conversation.recent.append(
            RequestEntry(
                record.get("nonce"),
                "query",
                record.get("turn_id"),
                record.get("transaction_id"),
                record["outcome"],
                prompt,
                reused,
                recomputed,
                float(quantities.get("queue_ms", 0.0)),
                float(quantities.get("duration_ms", 0.0)),
                ts_ns,
            )
        )
        if record["outcome"] == "aborted":
            conversation.queries_aborted += 1
            return
        conversation.queries += 1
        conversation.tokens_read += prompt
        conversation.tokens_reused += reused
        conversation.tokens_recomputed += recomputed
        turn = conversation.current_turn()
        if turn is not None:
            turn.requests += 1
        return

    if kind == "publish":
        turn = conversation.turn_for(record.get("transaction_id"))
        if turn is None:
            turn = conversation.current_turn()
        if turn is not None and turn.status == "published":
            # A retried publish replays its acknowledgement; the turn is already
            # closed and must not be counted twice.
            return
        conversation.transactions_published += 1
        if turn is not None:
            turn.close("published", ts_ns, detail.get("stages"))
            if detail.get("kv_reset"):
                turn.resets += 1
                conversation.kv_resets += 1
            if conversation.open_turn == turn.turn_id:
                conversation.open_turn = None
        return

    if kind == "abort":
        turn = conversation.turn_for(record.get("transaction_id"))
        if turn is None:
            turn = conversation.current_turn()
        if turn is not None and turn.status != "open":
            return
        conversation.transactions_aborted += 1
        if turn is not None:
            turn.close("aborted", ts_ns)
            if conversation.open_turn == turn.turn_id:
                conversation.open_turn = None
        return

    if kind == "reset":
        # A reset is a publish that threw the session's retained KV away.
        conversation.kv_resets += 1
        turn = conversation.current_turn()
        if turn is not None:
            turn.resets += 1
        return

    if kind == "cache":
        if detail.get("hit"):
            conversation.kv_hits += 1
        else:
            conversation.kv_misses += 1
        return

    if kind == "recompute":
        conversation.tokens_recomputed += int(quantities.get("tokens", 0))
        return

    if kind in ("migrate", "evict", "restore"):
        if record["outcome"] == "failed":
            conversation.migration_failures += 1
            return
        moved_bytes = int(quantities.get("bytes", 0))
        moved_seconds = float(quantities.get("seconds", 0.0))
        conversation.migrations += 1
        conversation.migration_bytes += moved_bytes
        conversation.migration_seconds += moved_seconds
        direction = (record.get("detail") or {}).get("direction")
        if kind == "restore" or direction == "h2d":
            conversation.restore_bytes += moved_bytes
            conversation.restore_seconds += moved_seconds
        elif kind == "evict" or direction == "d2h":
            conversation.evict_bytes += moved_bytes
            conversation.evict_seconds += moved_seconds
        return

    if kind == "residency":
        tier = record.get("tier") or "matrix"
        conversation.residency.observe(tier, quantities.get("bytes", 0), ts_ns)
        return

    if kind == "close":
        conversation.closed = True
        # Close every open interval so the final residency is integrated.
        for tier, values in list(conversation.residency.samples.items()):
            conversation.residency.observe(tier, 0, ts_ns)
        return


def replay(path, *, run_id=None, prices=None, rank=0):
    """Rebuild every view from a journal, using the same fold as the live path."""
    ledger = ScopedLedger(prices=prices, run_id=run_id, rank=rank)
    for record in read_journal(path):
        ledger.events += 1
        ledger.seq = max(ledger.seq, int(record.get("seq", 0)) + 1)
        ledger.apply(record)
    return ledger
