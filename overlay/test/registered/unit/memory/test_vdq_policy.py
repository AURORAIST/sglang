"""VDQ decision layer, layer by layer.

The package is deliberately layered: ``memkv`` prices work, ``scheduler``
chooses it, ``system`` wires it, and ``adapters`` is the only module that reads
SGLang request shapes.  The tests below pin those boundaries: importing a
lower layer must not pull a higher one in, and adding a victim-ranking policy
must not edit the eviction loop.
"""

from __future__ import annotations

import sys
import time

import pytest

from sglang.srt.memory.ledger.cost import COMMIT, DECODE, PREFILL, Action, ActionCost, Cost
key_of = Cost.key_of
from sglang.srt.memory.ledger.pricing import MigrationCost, Pricing
default_migration_cost = Pricing.default_migration_cost
from sglang.srt.memory.memkv.ledger import TenantLedger
from sglang.srt.memory.memkv.victims import (
    DRFVictimPolicy,
    SpaceFairVictimPolicy,
    VdqVictimPolicy,
)
from sglang.srt.memory.params import Params, ParamsOps
tenant_weights_from_env = ParamsOps.tenant_weights_from_env
from sglang.srt.memory.scheduler import (
    EconomicPolicy,
    LRUPolicy,
    build_eviction_policy,
)
from sglang.srt.memory.scheduler.vdq import VdqScheduler
from sglang.srt.memory.system import System
build_system = System.build_system


class Req:
    def __init__(
        self,
        rid,
        session,
        tokens=24,
        priority=None,
        finished=False,
        commit=False,
        state=None,
    ):
        self.rid = rid
        self.session_id = session
        self.origin_input_ids = [0] * tokens
        self.output_ids = []
        self.priority = priority
        self._finished = finished
        # What the memory runtime would say about this request's action.
        self.commit = commit
        self.state = state

    def finished(self):
        return self._finished


class Batch:
    class _Mode:
        def __init__(self, extend):
            self._extend = extend

        def is_extend(self):
            return self._extend

    def __init__(self, reqs, extend, commit=False):
        self.reqs = reqs
        self.commit = commit
        self.forward_mode = self._Mode(extend)
        self.memt_compute_start_ns = time.monotonic_ns()


class Memory:
    class Runtime:
        class Workers:
            requests = {}

        worker_sessions = Workers()

    runtime = Runtime()


class Scheduler:
    """The smallest stand-in: a memory runtime and nothing else."""

    def __init__(self, memory=True):
        self.memory = Memory() if memory else None


def session_of(req):
    return req.session_id


def tenant_of(session):
    if session and "#" in session:
        return session.split("#", 1)[0]
    return "default"


def classify(batch):
    """Test stand-in for the adapter: the batch says what it was."""
    if not batch.forward_mode.is_extend():
        return Action(DECODE, 0, len(batch.reqs))
    longest = max((len(r.origin_input_ids) for r in batch.reqs), default=0)
    return Action(COMMIT if batch.commit else PREFILL, longest, len(batch.reqs))


def make(**overrides):
    for key, value in overrides.items():
        import os

        os.environ[f"MEMT_VDQ_{key}"] = str(value)
    return VdqScheduler(Params.from_env(), session_of, tenant_of, classify)


def make_cost_aware(states=None, tiers=None, **overrides):
    """A policy that prices every action class, with the runtime's own view."""
    import os

    os.environ["MEMT_VDQ_COST_AWARE"] = "1"
    for key, value in overrides.items():
        os.environ[f"MEMT_VDQ_{key}"] = str(value)
    return VdqScheduler(
        Params.from_env(),
        session_of,
        tenant_of,
        classify,
        tiers=tiers,
        commit_of=lambda req: req.commit,
        state_of=lambda session: (states or {}).get(session),
    )


@pytest.fixture(autouse=True)
def clean_env():
    import os

    saved = dict(os.environ)
    for name in [n for n in os.environ if n.startswith("MEMT_VDQ")]:
        del os.environ[name]
    yield
    for name in [n for n in os.environ if n.startswith("MEMT_VDQ")]:
        del os.environ[name]
    os.environ.update(saved)


# -- module boundaries ------------------------------------------------------


def test_pure_modules_do_not_import_the_scheduler():
    assert "sglang.srt.managers.scheduler" not in sys.modules
    # The price table works on its own, which is what makes it reusable by the
    # resource manager and the transfer funnel.
    cost = ActionCost({"p0": 0.03, "p1": 0.09}, alpha=0.2, clip=0.25)
    assert cost.predict(key_of("prefill", 128, 64)) == 0.09
    assert cost.predict(key_of("prefill", 8, 64)) == 0.03


def test_lower_layers_do_not_reach_up_into_the_policies():
    # A price or victim rule must not need a scheduler algorithm, so the lower
    # layers' sources may not name an upper one.
    from pathlib import Path

    import sglang.srt.memory.ledger.cost as cost
    import sglang.srt.memory.memkv as memkv

    for package in (cost, memkv):
        for path in Path(package.__file__).parent.glob("*.py"):
            source = path.read_text(encoding="utf8")
            assert "memory.scheduler" not in source, path
            assert "sglang.srt.managers" not in source, path


def test_the_policy_registry_names_each_algorithm():
    assert isinstance(build_eviction_policy("lru"), LRUPolicy)
    assert isinstance(build_eviction_policy("economic"), EconomicPolicy)
    assert isinstance(build_eviction_policy("vdq"), VdqVictimPolicy)
    assert isinstance(build_eviction_policy("drf"), DRFVictimPolicy)
    assert isinstance(build_eviction_policy("space-fair"), SpaceFairVictimPolicy)
    with pytest.raises(ValueError):
        build_eviction_policy("magic")


def test_snapshot_reports_the_tier_manager_it_was_given():
    policy = VdqScheduler(
        Params.from_env(),
        session_of,
        tenant_of,
        classify,
        tiers=lambda: {"gpu_resident": 2, "dram_resident": 1},
    )
    assert policy.snapshot()["tiers"] == {"gpu_resident": 2, "dram_resident": 1}


def test_disabled_by_default():
    assert Params.from_env().enabled is False
    assert build_system(Scheduler()) is None


# -- admission --------------------------------------------------------------


def test_per_tenant_cap_blocks_a_third_request():
    policy = make(MAX_PER_TENANT=2)
    inflight = [Req("a", "t0#0#0"), Req("b", "t0#0#0")]
    assert policy.admit(Req("c", "t0#0#0"), inflight) is False
    assert policy.admit(Req("d", "t1#0#0"), inflight) is True


def test_fairness_window_admits_the_cheapest_tenant_only():
    policy = make(WINDOW_MS=50)
    running = [Req("a", "rich#0#0")]
    poor = Req("b", "poor#0#0")
    policy.ledger.value["rich"] = 0.200
    policy.ledger.value["poor"] = 0.000
    competing = [*running, poor]
    assert policy.admit(poor, running, competing) is True
    assert policy.admit(Req("c", "rich#0#0"), running, competing) is False


def test_returning_tenant_escapes_by_deadline():
    policy = make(WINDOW_MS=50)
    policy.ledger.value["a"] = 10.0
    policy.ledger.value["b"] = 0.0
    running = [Req("r", "b#0#0")]
    late = Req("x", "a#0#0")
    policy.arrival["x"] = time.monotonic() - 0.200
    assert policy.admit(late, running, [*running, late]) is True
    fresh = Req("y", "a#0#0")
    policy.arrival["y"] = time.monotonic()
    assert policy.admit(fresh, running, [*running, fresh]) is False


def test_order_prefers_earlier_deadline_and_chained_session():
    policy = make()
    now = time.monotonic()
    early = Req("e", "t0#0#0")
    late = Req("l", "t1#0#0")
    policy.arrival.update(
        {"e": now - 0.050, "l": now, "c1": now - 0.040, "c2": now - 0.040}
    )
    queue = [late, Req("c1", "t2#0#0"), early, Req("c2", "t2#0#1")]
    policy.order(queue)
    assert queue[0].rid == "e"
    assert {queue[1].rid, queue[2].rid} == {"c1", "c2"}


def test_priority_field_wins_over_the_heuristic():
    policy = make()
    now = time.monotonic()
    high = Req("h", "t1#0#0", priority=0)
    low = Req("l", "t0#0#0", priority=9)
    policy.arrival.update({"h": now, "l": now - 1.0})
    queue = [low, high]
    policy.order(queue)
    assert queue[0].rid == "h"


def test_urgent_decode_defers_the_next_prefill():
    policy = make(GAP_MS=55, DECODE_MS=12)
    req = Req("a", "t0#0#0")
    policy.last_token["a"] = time.monotonic() - 0.050
    assert policy.decode_is_urgent([req]) is True
    policy.last_token["a"] = time.monotonic()
    assert policy.decode_is_urgent([req]) is False
    assert policy.decode_is_urgent([]) is False


def test_deferral_is_bounded_and_yields_to_a_late_prefill():
    policy = make(GAP_MS=55, DECODE_MS=12, MAX_DEFERRALS=2)
    req = Req("a", "t0#0#0")
    policy.last_token["a"] = time.monotonic() - 0.050
    assert policy.decode_is_urgent([req]) is True
    assert policy.decode_is_urgent([req]) is True
    assert policy.decode_is_urgent([req]) is False
    waiting = Req("b", "t1#0#0")
    policy.arrival["b"] = time.monotonic() - 0.200
    assert policy.decode_is_urgent([req], [waiting]) is False


# -- cost and ledger --------------------------------------------------------


def test_action_calibration_is_clipped_and_converges():
    cost = ActionCost({"d": 0.012}, alpha=0.2, clip=0.25)
    start = cost.predict("d")
    cost.observe("d", 10 * start)
    assert cost.predict("d") == pytest.approx(start * 1.05)
    for _ in range(400):
        cost.observe("d", 10 * start)
    assert cost.predict("d") <= 10 * start
    assert cost.observed["d"] == 401


def test_ledger_charge_uses_compute_and_kv_hold():
    policy = make(KV_WEIGHT=0.5, KV_BASE=191)
    req = Req("a", "t0#0#0", tokens=100)
    policy.on_batch(Batch([req], extend=False), 0.010)
    hold = 0.5 * 100 * 0.010 / 191
    assert policy.ledger.value["t0"] == pytest.approx(0.010 + hold)


def test_ledger_is_normalised_by_tenant_concurrency():
    policy = make()
    policy.ledger.value.update({"busy": 0.900, "quiet": 0.300})
    now = time.monotonic()
    assert policy.ledger.normalized(
        "busy", {"busy": 3, "quiet": 1}, now
    ) == pytest.approx(0.300)
    assert policy.ledger.normalized(
        "quiet", {"busy": 3, "quiet": 1}, now
    ) == pytest.approx(0.300)


def test_ledger_decays_towards_zero():
    ledger = TenantLedger(halflife_s=1.0)
    ledger.value["t0"] = 1.0
    ledger.stamp["t0"] = time.monotonic() - 1.0
    value = ledger.decay("t0", time.monotonic())
    assert 0.45 < value < 0.55


def test_commit_and_publish_are_priced_separately():
    policy = make()
    req = Req("a", "t0#0#0", tokens=100)
    before = policy.actions.predict("c1")
    policy.on_batch(Batch([req], extend=True, commit=True), before * 2)
    assert policy.actions.predict("c1") > before
    assert key_of("commit", 100, 64) == "c1"
    # Publish is the commit's control half and has its own class.
    published = policy.actions.predict("cp")
    policy.observe_publish(published * 4)
    assert policy.actions.predict("cp") > published
    assert policy.actions.predict("c1") < before * 2


def test_decode_width_is_enforced_by_admission_not_by_server_args():
    policy = make(DECODE_WIDTH=2)
    running = [Req("a", "t0#0#0"), Req("b", "t1#0#0")]
    assert policy.admit(Req("c", "t2#0#0"), running) is False
    assert policy.params.decode_width == 2


def test_finished_request_is_forgotten():
    policy = make()
    req = Req("a", "t0#0#0", finished=True)
    policy.on_queued(req)
    policy.on_batch(Batch([req], extend=False), 0.001)
    assert "a" not in policy.arrival
    assert "a" not in policy.last_token


# -- resources and migration ------------------------------------------------


class _Residency:
    def __init__(self, cold=(), replicas=(), active=()):
        self.cold = {name: None for name in cold}
        self.replicas = {name: (None, 1) for name in replicas}
        self._active = set(active)

    class _Sessions:
        def __init__(self, active):
            self.active = active

        def has_active_request(self, session):
            return session in self.active

    @property
    def sessions(self):
        return self._Sessions(self._active)


def _used_in_order(policy):
    for session in ("quiet#old", "heavy#old", "heavy#new"):
        policy.on_create(session)
        policy.on_access(session)
    return policy


@pytest.mark.parametrize("policy_type", [DRFVictimPolicy, SpaceFairVictimPolicy])
def test_fair_victim_policies_override_global_lru_for_an_over_share_tenant(
    policy_type,
):
    policy = _used_in_order(policy_type())
    candidates = ("quiet#old", "heavy#old", "heavy#new")
    assert policy.order_candidates(candidates)[0] == "heavy#old"


def test_space_fair_uses_lru_when_no_candidate_tenant_exceeds_its_share():
    policy = SpaceFairVictimPolicy()
    for session in ("quiet#old", "heavy#new"):
        policy.on_create(session)
        policy.on_access(session)
    assert policy.order_candidates(("heavy#new", "quiet#old")) == [
        "quiet#old",
        "heavy#new",
    ]


def test_drf_normalises_usage_by_tenant_weight():
    policy = _used_in_order(DRFVictimPolicy(weights={"heavy": 2.0, "quiet": 1.0}))
    assert policy.order_candidates(("quiet#old", "heavy#old", "heavy#new"))[0] == (
        "quiet#old"
    )


def test_tenant_weights_are_validated_json(monkeypatch):
    monkeypatch.setenv("MEMT_TENANT_WEIGHTS", '{"heavy": 3, "quiet": 0.5}')
    assert tenant_weights_from_env() == {"heavy": 3.0, "quiet": 0.5}
    assert Params.from_env().tenant_weights["heavy"] == 3.0
    monkeypatch.setenv("MEMT_TENANT_WEIGHTS", '{"heavy": 0}')
    with pytest.raises(ValueError, match="positive"):
        tenant_weights_from_env()
    monkeypatch.setenv("MEMT_TENANT_WEIGHTS", "[]")
    with pytest.raises(ValueError, match="JSON object"):
        tenant_weights_from_env()


def test_victim_policy_prefers_the_cheap_unused_session():
    residency = _Residency(cold=("cold",), replicas=("replicated",), active=("busy",))
    policy = VdqVictimPolicy(residency)
    for name in ("cold", "replicated", "busy"):
        policy.on_create(name)
        policy.on_access(name)
    policy.seen = {name: time.monotonic() for name in ("cold", "replicated", "busy")}
    ordered = policy.order_candidates(("replicated", "cold", "busy"))
    assert ordered[-1] == "busy"
    assert set(ordered[:2]) == {"cold", "replicated"}


def test_migration_cost_learns_from_the_transfer_funnel():
    migrations = MigrationCost(20.0, 20.0)
    before = migrations.predict("restore")
    migrations.observe("restore", 10 * before)
    assert migrations.predict("restore") > before
    # A write-back observation must not move the restore price.
    writeback = migrations.predict("writeback")
    migrations.observe("evict", 0.5)
    assert migrations.predict("writeback") > writeback
    assert migrations.predict("restore") == pytest.approx(before * 1.05)


def test_default_migration_cost_is_one_table_per_process():
    assert default_migration_cost() is default_migration_cost()


# -- cost-aware admission ---------------------------------------------------


def test_cost_aware_pricing_is_off_by_default():
    assert Params.from_env().cost_aware is False
    policy = make()
    req = Req("a", "t0#0#0", tokens=100, commit=True)
    # Prefill priors only, exactly as before the switch existed: a commit pays
    # its publish only when the operator asked for cost-aware admission.
    assert policy.predict_cost_s(req) == pytest.approx(
        policy.actions.predict("p1")
    )
    assert "cost_aware" in policy.snapshot()
    assert policy.snapshot()["cost_deferrals"] == 0


def test_cost_aware_prices_the_whole_action_chain():
    states = {"cold#0#0": "dram_resident", "new#0#0": "unallocated"}
    full = {
        "resources": {"gpu": {"capacity_slots": 2, "used_slots": {"t0": 2}}}
    }
    policy = make_cost_aware(states=states, tiers=lambda: full)
    restore = policy.transfers.predict("restore")
    writeback = policy.transfers.predict("writeback")
    query = policy.predict_cost_s(Req("q", "t0#0#0", tokens=100))
    commit = policy.predict_cost_s(Req("c", "t0#0#0", tokens=100, commit=True))
    cold = policy.predict_cost_s(Req("r", "cold#0#0", tokens=100))
    new = policy.predict_cost_s(Req("n", "new#0#0", tokens=100))
    # prefill, commit + publish, restore before a read, write-back to make room.
    assert query == pytest.approx(policy.actions.predict("p1"))
    assert commit == pytest.approx(
        policy.actions.predict("c1") + policy.actions.predict("cp")
    )
    assert cold == pytest.approx(query + restore + writeback)
    assert new == pytest.approx(query + writeback)


def test_vdq214_raw(monkeypatch):
    monkeypatch.setenv("MEMT_VDQ_RAW", "1")
    p = VdqVictimPolicy(tenant_of=lambda s: s[0])
    p.displaced("aa", 1, "ab")
    assert not p.claims
    p.displaced("aa", 1, "bb")
    p.restored("aa", 2, .04)
    assert not p.balance
    p.displaced("aa", 2, "bb")
    p.restored("aa", 2, .04)
    p.restored("aa", 2, .04)
    assert p.balance == {"a": .04, "b": -.04}
    assert p.order_candidates(["aa","bb"])[0] == "bb"
    p.displaced("aa", 3, "bb")
    p.on_close("aa")
    assert not p.claims


def test_vdq214_actions(monkeypatch):
    monkeypatch.setenv("MEMT_VDQ", "1")
    p = build_system(Scheduler())
    c = Req("memt|s|commit:512|a", "s", tokens=512)
    q = Req("memt|u|query|b", "u")
    batch = Batch([c], True)
    batch.extend_lens = [12]
    p.on_batch(batch, .01)
    p.on_batch(Batch([q,c], True), .02)
    p.on_batch(Batch([q,c], False), .01)
    obs = p.actions.observed
    assert (obs["c0"], obs["c1"], obs["p1"], obs["mixed"], obs["d2"]) == (1,0,0,1,1)


def test_vdq214_guard():
    p = make_cost_aware()
    p.set_clock(1.)
    r, h = Req("r","a"), Req("h","b",tokens=512)
    p.last_token["r"] = .99
    assert p.decode_is_urgent([r], [h])
    assert not p.decode_is_urgent([r], [])


def test_vdq214_chain():
    p = make_cost_aware()
    p.set_clock(1.)
    c,q,z = Req("c","s",commit=True), Req("q","s"), Req("z","t")
    p.arrival.update(c=1.,q=.96,z=.95)
    queue = [q,z,c]
    p.order(queue)
    assert queue[0] is c
    p.arrival["c"] = .90
    assert p.admit(c, [], [q, z])


def test_cost_aware_orders_the_longer_action_earlier():
    policy = make_cost_aware()
    now = time.monotonic()
    query = Req("q", "t0#0#0", tokens=100)
    commit = Req("c", "t1#0#0", tokens=100, commit=True)
    policy.arrival.update({"q": now, "c": now})
    queue = [query, commit]
    policy.order(queue)
    # Deadline minus processing time: the action that takes longer starts first.
    assert [req.rid for req in queue] == ["c", "q"]


def test_cost_aware_holds_back_an_action_that_already_misses_its_objective():
    policy = make_cost_aware()
    now = time.monotonic()
    commit = Req("c", "t0#0#0", tokens=100, commit=True)
    cheap = Req("q", "t1#0#0", tokens=8)
    policy.arrival["c"] = now - 0.050
    policy.arrival["q"] = now
    # 50 ms waited + 80 ms of commit/publish cannot meet a 120 ms objective, and
    # a cheap query is waiting for the same step.
    assert policy.admit(commit, [], [commit, cheap]) is False
    assert policy.cost_deferrals == 1
    # Late: the deadline rule still admits it, so the cost can never starve it.
    policy.arrival["c"] = now - 0.200
    assert policy.admit(commit, [], [commit, cheap]) is True


def test_clip_bounds_a_single_calibration_step_not_only_alpha():
    cost = ActionCost({"p1": 0.100}, alpha=0.5, clip=0.1)
    cost.observe("p1", 10.0)  # a 100x outlier
    # The delta is clipped to +-10% of the current prediction before alpha.
    assert cost.predict("p1") == pytest.approx(0.105)
    assert Params.from_env().clip == 0.25


# -- one clock per step -----------------------------------------------------


def test_the_step_clock_pins_every_time_based_decision():
    """All attention-TP ranks must reach the same admission from one clock.

    Each rank evaluates the policy on its own, but they run a single batch: if
    they read their own clocks one rank can hold a request back that another
    admits, and the two ranks then run different batches.
    """
    policy = make(ttft_ms=1000)

    policy.set_clock(500.0)
    req = Req("r1", "tenant#1")
    policy.on_queued(req)
    assert policy.arrival["r1"] == 500.0
    assert policy.now() == 500.0
    # The ordering key is priced at the pinned arrival, not at this process's
    # own reading of the clock.
    assert policy.score(req) == policy.score(req, now=500.0)

    # Releasing the clock hands the decision back to this process's own time.
    policy.set_clock(None)
    assert policy.now() == pytest.approx(time.monotonic(), abs=1.0)


def test_a_pinned_clock_makes_a_late_request_late_on_every_rank():
    policy = make(ttft_ms=100.0)
    policy.set_clock(0.0)
    req = Req("r1", "tenant#1")
    policy.on_queued(req)

    policy.set_clock(0.200)
    # Past its first-token objective: admitted regardless of the ledger.
    assert policy.admit(req, []) is True

    policy.set_clock(0.010)
    assert policy.admit(req, []) is True
