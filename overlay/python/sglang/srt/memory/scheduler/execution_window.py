"""Tail execution-window limits and pure path scoring. No scheduler state."""
from dataclasses import dataclass
from math import isfinite

try:
    from .execution_cost import ExecutionCost
except ImportError:
    # Lab audits load this module directly by path, outside its package.
    import importlib.util
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location(
        "execution_cost", Path(__file__).with_name("execution_cost.py")
    )
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    ExecutionCost = _module.ExecutionCost


class WindowCostError(ValueError):
    """A missing or invalid quote cannot enter a window comparison."""

QUERY_FIRST = "query_first"
CO_BATCH = "co_batch"
COMMIT_CHUNK = "commit_chunk"


@dataclass(frozen=True)
class ChunkDecision:
    """One physical action at a commit continuation chunk boundary."""

    action: str
    commit_tokens: int
    query_tokens: int
    urgent: bool
    query_first_ms: float | None
    co_batch_ms: float | None
    commit_chunk_ms: float
    query_delay_ms: float
    total_ms: float
    reason: str

    def __post_init__(self):
        if self.action not in (QUERY_FIRST, CO_BATCH, COMMIT_CHUNK):
            raise ValueError(f"unknown chunk action {self.action!r}")
        if self.commit_tokens < 0 or self.query_tokens < 0:
            raise ValueError("chunk token counts must be non-negative")
        if self.query_delay_ms < 0 or self.total_ms < 0:
            raise ValueError("chunk costs must be non-negative")



class ExecutionWindowOps:
    @staticmethod
    def window_cost(value):
        if not isinstance(value, (float, int)) or isinstance(value, bool):
            raise WindowCostError("missing window cost")
        try:
            if value < 0 or not isfinite(value):
                raise WindowCostError("window cost must be finite and non-negative")
        except OverflowError as exc:
            raise WindowCostError("window cost overflow") from exc
        return value

    @staticmethod
    def tail_score(waits):
        """One objective for physical orders and legal residency choices."""
        return (window_cost(max(waits)), window_cost(sum(v * v for v in waits)))

    @staticmethod
    def tail_window(head, active, extended, decode, *, selected=0., deferred=None,
                    compare=True):
        """Score waits up to the same completion event, in the caller's time unit.

        Extended includes the selected batch and the head. If the head is deferred
        after a nonempty batch its next forward needs a separate quote. No batching
        discount, marginal cost or zero-cost retry is inferred.
        """
        active = tuple(active)
        for value in (head, extended, decode, selected, *active):
            window_cost(value)
        if extended < selected:
            raise WindowCostError("extended cost below accepted work")

        def score(waits):
            return tail_score(waits), waits

        pref = score((head + extended, *(v + extended + decode for v in active)))
        if not compare:
            return pref, None
        if selected == 0:
            if deferred is not None and window_cost(deferred) != extended:
                raise WindowCostError("empty adder requires the same forward in both orders")
            deferred = extended
        elif deferred is None:
            raise WindowCostError("missing standalone quote for deferred head")
        window_cost(deferred)
        dec = score((head + selected + decode + deferred,
                     *(v + selected + decode for v in active)))
        return pref, dec

tail_score = ExecutionWindowOps.tail_score
tail_window = ExecutionWindowOps.tail_window
window_cost = ExecutionWindowOps.window_cost







@dataclass(frozen=True)
class ExecutionWindow:
    """Per-request prefill policy, with one owner for a native continuation.

    A bound is a physical token quantum, not a time budget. 'commit' is the
    explicitly enabled larger quantum for merged writes. Short writes retain
    the original 128-token graph path. Never weaken external request limits.
    """
    commit: int = 512
    query: int = 2048
    shared_only: bool = False
    pressure_only: bool = False
    prepare_guard: bool = False

    def __post_init__(self):
        if any(type(v) is not bool for v in (self.shared_only,self.pressure_only,self.prepare_guard)):
            raise ValueError("invalid window mode")
        if any(type(x) is not int or x < 128 or x % 128 for x in (self.commit,self.query)):
            raise ValueError("unaligned native execution quantum")

    # The same short preparation lease governs receiving and step sizing.
    prepare_ns = 4_000_000

    def preparing(self, prepared, records, queued, now):
        """Use an existing successful preparation only until native queue entry.

        A short lease on the hint, never on capacity. The normal continuation
        remains mandatory and runs on this same turn.
        """
        if not self.prepare_guard or not prepared:
            return None
        for rid, record in records.items():
            t = prepared.get(rid)
            if (t is not None and 0 <= round(now*1e9) - round(t*1e9) < self.prepare_ns
                    and record.request.operation == "query" and not getattr(record, "complete", False)
                    and all(r.rid != rid for r in queued)):
                return rid, t
        return None

    def allow_reclaim(self, denial):
        """A voluntary Decode turn and an empty candidate set prove no shortage."""
        return not self.pressure_only or denial in ("no_token", "request_rows")

    def continuation_limit(self, remaining, *, bound=None, align=128, mixed=False,
                           graph_allowed=True, graph_max=None, cost=None):
        """Choose a shorter first span only when measured graph/eager cost is no worse.

        Measured on GPU 6 / MemT-1.0-Nano: commit <=128 tokens uses the graph
        (~50.2 ms), while 129..512 tokens is eager (~93.8 ms, nearly flat with
        length).  An intermediate eager length such as 256/384 therefore does
        not make the batch faster, so only a graph-eligible first chunk is
        considered.  ``None`` means keep the original native bound: mixed
        batches cannot use the graph, no graph boundary exists, or the earlier
        graph boundary would increase total commit execution cost.
        """
        bound = self.commit if bound is None else bound
        if (mixed or not graph_allowed or type(remaining) is not int
                or remaining <= 128 or type(bound) is not int or bound <= 128
                or bound % 128 or type(align) is not int or align <= 0
                or align > 128 or 128 % align):
            return None
        model = ExecutionCost() if cost is None else cost
        limit = model.graph_max if graph_max is None else graph_max
        if type(limit) is not int or limit <= 0:
            return None
        first = (min(limit, bound, remaining - 1) // align) * align
        if first <= 0 or first >= remaining:
            return None
        if not model.commit(first, graph_allowed=graph_allowed, graph_max=limit).graph:
            return None
        default = model.commit_plan(
            remaining, bound=bound, graph_allowed=graph_allowed, graph_max=limit)
        # The bound already begins in the graph regime; nothing to shorten.
        if model.commit(default.chunks[0], graph_allowed=graph_allowed,
                        graph_max=limit).graph:
            return None
        candidate = model.commit_plan(
            remaining, bound=bound, graph_allowed=graph_allowed,
            graph_max=limit, first=first)
        return first if candidate.cost_ms <= default.cost_ms + 1e-9 else None

    @staticmethod
    def _pending_query_items(queries):
        items = []
        for index, item in enumerate(queries or ()):
            if isinstance(item, dict):
                tokens = item.get("tokens", 0)
                wait = item.get("wait_ms", item.get("waited_ms", 0.0))
            elif hasattr(item, "tokens"):
                tokens = getattr(item, "tokens", 0)
                wait = getattr(item, "wait_ms", getattr(item, "waited_ms", 0.0))
            else:
                try:
                    tokens = item[0]
                    wait = item[1] if len(item) > 1 else 0.0
                except (TypeError, IndexError, KeyError):
                    continue
            if type(tokens) is not int or isinstance(tokens, bool) or tokens <= 0:
                continue
            if (
                type(wait) not in (int, float)
                or isinstance(wait, bool)
                or not isfinite(wait)
            ):
                wait = 0.0
            items.append((index, tokens, max(0.0, float(wait))))
        return sorted(items, key=lambda item: (-item[2], -item[1], item[0]))

    @staticmethod
    def _select_fitting(items, cap, query_limit):
        selected = []
        used = 0
        for item in items:
            _, tokens, _ = item
            if tokens <= query_limit and used + tokens <= cap:
                selected.append(item)
                used += tokens
        return selected, used

    def chunk_action(self, remaining, queries=(), *, bound=None,
                     step_capacity=None, graph_allowed=True, graph_max=None,
                     cost=None, urgent_ms=80.0, deadline_ms=None,
                     commit_wait_ms=0.0, max_premium_ms=32.0,
                     mixed_allowed=True, query_limit=None):
        """Compare query_first, co_batch and commit_chunk at a chunk boundary.

        Costs come from the measured graph/eager model.  A query that already
        waited to its urgency deadline may preempt one commit chunk only within
        the configured sequential-cost premium; otherwise the choice minimizes
        total device time while retaining query/commit wait fairness on ties.
        """
        bound = self.commit if bound is None else bound
        if type(remaining) is not int or isinstance(remaining, bool):
            raise ValueError("remaining must be an integer")
        if type(bound) is not int or bound <= 0:
            raise ValueError("bound must be a positive integer")
        for name, value in (
            ("urgent_ms", urgent_ms),
            ("commit_wait_ms", commit_wait_ms),
            ("max_premium_ms", max_premium_ms),
        ):
            if (
                type(value) not in (int, float)
                or isinstance(value, bool)
                or not isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        if deadline_ms is not None and (
            type(deadline_ms) not in (int, float)
            or isinstance(deadline_ms, bool)
            or not isfinite(deadline_ms)
        ):
            raise ValueError("deadline_ms must be finite")
        model = ExecutionCost() if cost is None else cost
        limit = model.graph_max if graph_max is None else graph_max
        if type(limit) is not int or limit <= 0:
            raise ValueError("graph_max must be a positive integer")
        chunk = min(remaining, bound) if remaining > 0 else 0
        if chunk <= 0:
            return ChunkDecision(
                COMMIT_CHUNK, 0, 0, False, None, None, 0.0, 0.0, 0.0,
                "no_commit_work",
            )
        items = self._pending_query_items(queries)
        chunk_quote = model.commit(
            chunk, graph_allowed=graph_allowed, graph_max=limit
        )
        rest_ms = (
            model.commit_plan(
                remaining - chunk, bound=bound, graph_allowed=graph_allowed,
                graph_max=limit,
            ).cost_ms
            if remaining > chunk else 0.0
        )
        commit_total = chunk_quote.ms + rest_ms
        if not items:
            return ChunkDecision(
                COMMIT_CHUNK, chunk, 0, False, None, None, chunk_quote.ms,
                0.0, commit_total, "no_queries",
            )
        capacity = (
            step_capacity
            if type(step_capacity) is int and not isinstance(step_capacity, bool)
            and step_capacity > 0 else None
        )
        q_limit = self.query if query_limit is None else query_limit
        if type(q_limit) is not int or isinstance(q_limit, bool) or q_limit <= 0:
            q_limit = self.query
        first_cap = q_limit if capacity is None else min(q_limit, capacity)
        qf_items, qf_tokens = self._select_fitting(items, first_cap, q_limit)
        co_cap = (capacity - chunk) if capacity is not None else q_limit
        co_items, co_tokens = (
            self._select_fitting(items, max(0, co_cap), q_limit)
            if mixed_allowed else ([], 0)
        )
        qf_quote = (
            model.query(qf_tokens, graph_allowed=graph_allowed, graph_max=limit)
            if qf_items else None
        )
        co_quote = (
            model.mixed(chunk + co_tokens) if co_items else None
        )
        max_wait = max(item[2] for item in items)
        fallback_tokens = qf_tokens or max(item[1] for item in items)
        q_cost_ms = (
            qf_quote.ms if qf_quote is not None else
            model.query(
                fallback_tokens, graph_allowed=graph_allowed, graph_max=limit
            ).ms
        )
        separate_total = q_cost_ms + commit_total
        urgent = max_wait >= urgent_ms
        if deadline_ms is not None:
            quickest = q_cost_ms
            if co_quote is not None:
                quickest = min(quickest, co_quote.ms)
            urgent = urgent or max_wait + quickest > deadline_ms
        actions = []
        if qf_items:
            actions.append(dict(
                action=QUERY_FIRST, query_tokens=qf_tokens,
                query_delay=q_cost_ms, total=separate_total,
            ))
        if co_quote is not None:
            actions.append(dict(
                action=CO_BATCH, query_tokens=co_tokens,
                query_delay=co_quote.ms, total=co_quote.ms + rest_ms,
            ))
        actions.append(dict(
            action=COMMIT_CHUNK, query_tokens=0,
            query_delay=chunk_quote.ms + q_cost_ms, total=separate_total,
        ))
        min_total = min(item["total"] for item in actions)
        if urgent:
            allowed = [
                item for item in actions
                if item["total"] <= min_total + max_premium_ms + 1e-9
            ]
            winner = min(
                allowed, key=lambda item: (item["query_delay"], item["total"])
            )
            reason = "urgent_query"
        else:
            cheapest = [
                item for item in actions
                if item["total"] <= min_total + 1e-9
            ]
            co = next(
                (item for item in cheapest if item["action"] == CO_BATCH), None
            )
            separate_best = min(
                (item["total"] for item in actions
                 if item["action"] != CO_BATCH),
                default=min_total,
            )
            if co is not None and co["total"] < separate_best - 1e-9:
                winner = co
                reason = "lower_total_cost"
            else:
                qf = next(
                    (item for item in cheapest
                     if item["action"] == QUERY_FIRST), None
                )
                cc = next(
                    (item for item in cheapest
                     if item["action"] == COMMIT_CHUNK), None
                )
                if qf is not None and (cc is None or max_wait >= commit_wait_ms):
                    winner = qf
                    reason = "equal_cost_query_wait"
                elif cc is not None:
                    winner = cc
                    reason = "equal_cost_commit_wait"
                else:
                    winner = qf
                    reason = "only_feasible_action"
        return ChunkDecision(
            winner["action"], chunk, winner["query_tokens"], urgent,
            qf_quote.ms if qf_quote is not None else None,
            co_quote.ms if co_quote is not None else None,
            chunk_quote.ms, winner["query_delay"], winner["total"], reason,
        )

    def request_limit(self, req, *, write, merged, remaining, page, step_capacity, decoding):
        """Pure first-admission policy, shared by prefix preview and native matching."""
        existing = getattr(req, "chunk_tokens_limit", None)
        rid = getattr(req, "rid", None)
        if (not isinstance(rid, str) or not rid.startswith("memt|")
                or getattr(req, "output_ids", None) or not (merged or "|query|" in rid)):
            return existing
        host_load = getattr(req, "needs_host_load_back", None)
        if host_load is None or host_load():
            return existing
        return self.bound(write=write, merged=merged, existing=existing, remaining=remaining,
                          page=page, step_capacity=step_capacity, decoding=decoding)

    def first_merged_span(self, *, remaining, existing, page, step_capacity):
        """Read the admission quantum for a NEW merged payload. No slot mutation."""
        if type(remaining) is not int or remaining <= 0:
            return None
        if (type(existing) is not int or existing <= 0 or type(page) is not int
                or page <= 0 or 128 % page or type(step_capacity) is not int
                or step_capacity <= 0):
            return None
        limit = self.bound(write=True, merged=True, existing=existing,
                           remaining=remaining, page=page, step_capacity=step_capacity)
        return min(remaining, limit)

    def bound(self, *, write, merged, existing, remaining, page, step_capacity, decoding=False):
        if (type(remaining) is not int or remaining <= 0 or type(page) is not int
                or page <= 0 or 128 % page or not isinstance(step_capacity,int)):
            return existing
        if write:
            if not merged or existing != 128 or remaining <= 2 * existing:
                return existing
            return self.commit if self.commit <= step_capacity else existing
        if self.shared_only and not decoding:
            return existing
        if existing is not None or remaining <= self.query or self.query > step_capacity:
            return existing
        # Balance the last two pieces instead of leaving a tiny remainder.
        pieces = (remaining + self.query - 1) // self.query
        quantum = 128 * pieces
        return 128 * ((remaining + quantum - 1) // quantum)


@dataclass(frozen=True)
class ExecutionOptions:
    """Physical controls, independent of the tenant scoring algorithm."""
    window: bool = False
    prepared_ingress: bool = False
    retry_slot: bool = False
    pressure_only: bool = False
    inline_retirement: bool = False
    commit_tokens: int = 512
    query_tokens: int = 2048

    def __post_init__(self):
        for name in ("window", "prepared_ingress", "retry_slot", "pressure_only", "inline_retirement"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(name)
        if self.prepared_ingress and not self.window:
            raise ValueError("prepared ingress requires execution window timing")
        for n in (self.commit_tokens, self.query_tokens):
            if type(n) is not int or n < 128 or n % 128:
                raise ValueError("window token limits must be positive multiples of 128")

    @classmethod
    def from_env(cls, env):
        def flag(name, default, alias=None):
            value = env.get(name, env.get(alias) if alias else None)
            if value is None:
                return default
            if value not in ("0", "1"):
                raise ValueError(f"{name} must be 0 or 1")
            return value == "1"
        window = flag("MEMT_EXECUTION_WINDOW", False, "MEMT_TAIL_EXECUTION_WINDOW")
        return cls(window=window,
                   prepared_ingress=flag("MEMT_PREPARED_INGRESS", False, "MEMT_TAIL_PREPARED_INGRESS"),
                   retry_slot=flag("MEMT_RETRY_SLOT_CONFLICT", False, "MEMT_EXPERIMENT_RETRY_SLOT"),
                   pressure_only=flag("MEMT_KV_PRESSURE_ONLY", False),
                   inline_retirement=flag("MEMT_INLINE_RETIREMENT", False),
                   commit_tokens=int(env.get("MEMT_COMMIT_WINDOW_TOKENS", 512)),
                   query_tokens=int(env.get("MEMT_QUERY_WINDOW_TOKENS", 2048)))
