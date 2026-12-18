"""Replay a trace against a slot model and price every miss.

One replica is modelled: requests are serialized on a single GPU, so the time a
query waits includes both its own work and everyone ahead of it. That is
deliberate -- a policy that protects latency has to be visible in latency, and a
model with infinite parallelism would only show recovery costs, not queueing.

Two pools, because they answer different questions:

* **slots** hold published session state (the memory matrix and recurrent state);
* **KV** holds the tokens a resident session has already prefilled.

Publishing invalidates the KV in the current engine (``reset_kv``), so a query
that follows a commit re-prefills. ``invalidate_kv_on_publish=False`` prices the
same trace under the Shadow KV assumption without pretending the policy exists.

Every event records ``recovery_ms``: the part of its latency caused by a miss
(migration or evicted-state recompute) rather than by the request itself. That
split is what lets a cold first turn cost time without being blamed on a
neighbouring tenant.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from memledger_lab.calibration.cost_model import CostModel
from memledger_lab.policies.base import Candidate, PolicyContext

MIB = 1024 * 1024


@dataclass(frozen=True)
class SimConfig:
    gpu_slots: int = 8
    cpu_slots: int = 32
    kv_tokens: int = 131072
    session_bytes: int = 40 * MIB
    decode_tokens: int = 0
    costs: CostModel = field(default_factory=CostModel)
    invalidate_kv_on_publish: bool = True
    kv_survives_eviction: bool = False
    weights: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.gpu_slots < 1:
            raise ValueError("gpu_slots must be positive")
        if self.cpu_slots < 0:
            raise ValueError("cpu_slots must be non-negative")
        if self.kv_tokens < 0:
            raise ValueError("kv_tokens must be non-negative")
        if self.session_bytes <= 0:
            raise ValueError("session_bytes must be positive")
        if self.decode_tokens < 0:
            raise ValueError("decode_tokens must be non-negative")
        if any(weight <= 0 for weight in self.weights.values()):
            raise ValueError("weights must be positive")


@dataclass
class Record:
    session: str
    tenant: str
    group: str
    location: str = "absent"
    host_version: int | None = None
    gpu_version: int = 0
    kv_tokens: int = 0
    kv_valid: bool = False
    last_access: float = 0.0
    write_tokens: float = 0.0
    read_tokens: float = 0.0
    seen: bool = False
    publish_pending: bool = False


@dataclass(frozen=True)
class Event:
    at_ms: float
    start_ms: float
    tenant: str
    session: str
    group: str
    wave: int
    op: str
    tokens: int
    cached_tokens: int
    source: str
    ttft_ms: float
    service_ms: float
    recovery_ms: float
    publish_ms: float


@dataclass
class Result:
    config: SimConfig
    policy: str
    events: list
    evictions: int
    migrations: int
    prefills: int
    kv_evictions: int
    d2h_ms: float
    makespan_ms: float

    def queries(self):
        return [event for event in self.events if event.op == "query"]

    def summary(self):
        from memledger_lab.metrics.report import summarize

        return summarize(self)


class Simulation:
    def __init__(self, config, policy):
        self.config = config
        self.policy = policy
        self.records = {}
        self.gpu = set()
        self.cpu = set()
        self.clock = 0.0
        self.clocks = {}
        self.events = []
        self.evictions = 0
        self.migrations = 0
        self.prefills = 0
        self.kv_evictions = 0
        self.d2h_ms = 0.0
        self.started_at = None
        self.finished_at = 0.0

    # ---- driver ----------------------------------------------------------

    def run(self, arrivals):
        for arrival in arrivals:
            self._step(arrival)
        return Result(
            config=self.config,
            policy=self.policy.name,
            events=self.events,
            evictions=self.evictions,
            migrations=self.migrations,
            prefills=self.prefills,
            kv_evictions=self.kv_evictions,
            d2h_ms=self.d2h_ms,
            makespan_ms=self.finished_at - (self.started_at or 0.0),
        )

    def _step(self, arrival):
        record = self._record(arrival)
        # A native session serves its own queue serially; other sessions run
        # alongside it, so the wait is charged per session instead of globally.
        start = max(arrival.at_ms, self.clocks.get(arrival.session, 0.0))
        self.clock = start
        if self.started_at is None:
            self.started_at = arrival.at_ms
        if arrival.op == "query":
            service, recovery, publish, source, cached = self._query(
                record, arrival, start
            )
        elif arrival.op == "commit":
            service, recovery, publish, source, cached = self._commit(
                record, arrival, start
            )
        else:
            raise ValueError(f"Unknown operation {arrival.op!r}")
        finish = start + service
        self.clocks[arrival.session] = finish
        self.finished_at = max(self.finished_at, finish)
        self.events.append(
            Event(
                at_ms=arrival.at_ms,
                start_ms=start,
                tenant=arrival.tenant,
                session=arrival.session,
                group=arrival.group,
                wave=arrival.wave,
                op=arrival.op,
                tokens=arrival.tokens,
                cached_tokens=cached,
                source=source,
                ttft_ms=finish - arrival.at_ms,
                service_ms=service,
                recovery_ms=recovery,
                publish_ms=publish,
            )
        )

    def _record(self, arrival):
        record = self.records.get(arrival.session)
        if record is None:
            record = Record(
                session=arrival.session,
                tenant=arrival.tenant,
                group=arrival.group,
            )
            self.records[arrival.session] = record
        elif record.tenant != arrival.tenant:
            raise ValueError(
                f"Session {arrival.session} moved between tenants; "
                "session identifiers must be unique per tenant"
            )
        return record

    # ---- operations ------------------------------------------------------

    def _query(self, record, arrival, start):
        costs = self.config.costs
        migration = self._mount(record)
        cold = not record.seen
        published = record.publish_pending
        if published:
            record.gpu_version += 1
            record.publish_pending = False
            # The host replica is now stale
            if record.host_version is not None and record.host_version != record.gpu_version:
                if record.session in self.cpu and record.location != "cpu":
                    self.cpu.discard(record.session)
                    record.host_version = None

        # Decoding is the dominant term a live query pays, and it is charged
        # whether or not the prompt was resident. A measured arrival may carry
        # its own length; otherwise the session-wide estimate applies.
        decode = costs.decode_ms_per_token * (
            arrival.decode_tokens or self.config.decode_tokens
        )
        # A query reuses whatever prefix is still resident and only prefills the
        # suffix, which is what prefix caching does in the live engine.
        cached = min(record.kv_tokens, arrival.tokens) if record.kv_valid else 0
        miss = arrival.tokens - cached
        if miss == 0:
            service = costs.query_hit_ms(arrival.tokens) + migration + decode
            recovery = migration
            publish = 0.0
            source = "kv"
        else:
            prefill = costs.prefill_ms(miss)
            service = prefill + migration + decode
            # Three reasons a prefill is charged, and only one of them is a
            # neighbour's fault: a first turn (nobody's), this session's own
            # publish (its cost of writing), or a lost slot (interference).
            recovery = migration if (cold or published) else migration + prefill
            publish = prefill if published else 0.0
            source = "prefill"
            self.prefills += 1
            self._admit_kv(record, arrival.tokens + self.config.decode_tokens)
        record.seen = True
        record.last_access = start
        record.read_tokens += arrival.tokens
        return service, recovery, publish, source, cached

    def _commit(self, record, arrival, start):
        migration = self._mount(record)
        service = self.config.costs.commit_ms(arrival.tokens) + migration
        record.write_tokens += arrival.tokens
        record.last_access = start
        record.seen = True
        if self.config.invalidate_kv_on_publish:
            record.kv_valid = False
            record.kv_tokens = 0
            record.publish_pending = True
        else:
            self._admit_kv(record, arrival.tokens)
        return service, migration, 0.0, "commit", 0

    # ---- residency -------------------------------------------------------

    def _mount(self, record):
        """Make the session resident; return the transfer milliseconds it cost."""
        if record.location == "gpu":
            return 0.0
        from_cpu = record.location == "cpu"
        # If it's already in CPU (even as a replica), we can potentially restore from it
        is_in_cpu = record.session in self.cpu
        
        self._make_room(record)
        self.gpu.add(record.session)
        
        if is_in_cpu:
            # We are restoring from CPU. In the new logic, we KEEP the CPU copy
            # as a replica instead of discarding it.
            self.migrations += 1
            record.host_version = record.gpu_version
            
        record.location = "gpu"
        # Costs are charged only if it was NOT already on GPU
        return self.config.costs.migration_ms(self.config.session_bytes, has_replica=False) if is_in_cpu else 0.0

    def _make_room(self, incoming):
        while len(self.gpu) >= self.config.gpu_slots:
            candidates = [
                self._candidate(self.records[session])
                for session in sorted(self.gpu)
                if session != incoming.session
            ]
            if not candidates:
                raise RuntimeError(
                    "a session needs a slot but every resident session is busy"
                )
            victim = self.policy.select(candidates, self._context())
            self._demote(self.records[victim])

    def _demote(self, record):
        self.gpu.discard(record.session)
        if not self.config.kv_survives_eviction:
            record.kv_valid = False
            record.kv_tokens = 0

        has_valid_replica = (record.session in self.cpu and 
                             record.host_version == record.gpu_version)

        if has_valid_replica:
            # Zero-copy eviction: the data is already on CPU
            record.location = "cpu"
            self.d2h_ms += self.config.costs.eviction_ms(self.config.session_bytes, has_replica=True)
        else:
            # We need to move it to CPU. If CPU is full, reclaim a replica first.
            if len(self.cpu) >= self.config.cpu_slots:
                # Reclaim a replica: a session that is in both pools
                replicas = [s for s in self.cpu if s in self.gpu]
                if replicas:
                    # Pick any replica to reclaim (could be more sophisticated)
                    victim_session = replicas[0]
                    self.cpu.discard(victim_session)
                    victim_record = self.records[victim_session]
                    victim_record.host_version = None
                    # location stays "gpu" for the victim
            
            if len(self.cpu) < self.config.cpu_slots:
                self.cpu.add(record.session)
                record.location = "cpu"
                record.host_version = record.gpu_version
                self.d2h_ms += self.config.costs.eviction_ms(self.config.session_bytes, has_replica=False)
            else:
                # No pool holds the session any more, so its KV cannot be kept
                # either: leaving it valid would bill capacity that no engine
                # could actually free.
                record.location = "absent"
                record.kv_valid = False
                record.kv_tokens = 0
        self.evictions += 1

    def _admit_kv(self, record, tokens):
        """Give a session its KV pages, evicting other sessions' pages if needed."""
        capacity = self.config.kv_tokens
        if capacity == 0:
            record.kv_tokens = 0
            record.kv_valid = False
            return
        want = min(tokens, capacity)
        used = self._kv_used(exclude=record.session)
        while used + want > capacity:
            # A session parked in DRAM can still own KV, so candidates come
            # from every holder rather than from the GPU set. Filtering by
            # residency here is what made the retained-KV run look free.
            victims = [
                item
                for item in self.records.values()
                if item.session != record.session and item.kv_valid and item.kv_tokens
            ]
            if not victims:
                break
            victim = max(victims, key=lambda item: (item.last_access, item.session))
            used -= victim.kv_tokens
            victim.kv_valid = False
            victim.kv_tokens = 0
            self.kv_evictions += 1
        record.kv_tokens = want
        record.kv_valid = want > 0

    def _kv_used(self, exclude=None):
        # KV belongs to the KV budget, not to the GPU slot set: a session that
        # was demoted with ``kv_survives_eviction`` still holds its pages.
        return sum(
            record.kv_tokens
            for session, record in self.records.items()
            if record.kv_valid and session != exclude
        )

    # ---- policy plumbing -------------------------------------------------

    def _candidate(self, record):
        return Candidate(
            session=record.session,
            tenant=record.tenant,
            group=record.group,
            last_access=record.last_access,
            write_tokens=record.write_tokens,
            read_tokens=record.read_tokens,
        )

    def _context(self):
        usage = {}
        for session in self.gpu:
            tenant = self.records[session].tenant
            usage[tenant] = usage.get(tenant, 0) + 1
        return PolicyContext(
            now=self.clock,
            gpu_slots=self.config.gpu_slots,
            weights=self.config.weights,
            usage=usage,
        )


def simulate(arrivals, config, policy):
    return Simulation(config, policy).run(arrivals)
