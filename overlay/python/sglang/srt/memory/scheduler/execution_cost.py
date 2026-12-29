"""Measured physical batch costs, distinguishing CUDA graph from eager execution.

Medians from GPU 6 / MemT-1.0-Nano M7 runs (quote-change-on and
bound-change-on physical.jsonl + boundary.jsonl):

    commit graph, <=128 tokens     50.2 ms  (34 samples)
    commit eager, 129..512 tokens  93.8 ms  (109 samples, nearly flat with length)
    query graph, <=128 tokens      28.8 ms  (119 samples)
    query eager, >128 tokens       72.6 ms  (15 samples)
    mixed commit+query eager       95.0 ms  (14 samples, graph is not eligible)

The eager cost is not linear in token count: shortening a 512-token commit to
256 does not reduce its ~94 ms eager forward.  A shorter first chunk is useful
only when it crosses into the ~50 ms graph regime.
"""
from dataclasses import dataclass, field
from math import isfinite

from sglang.srt.memory.ledger.cost import (
    ActionCost,
    ActionKey,
    COMMIT,
    EAGER,
    GRAPH,
    MIXED,
    QUERY,
)


@dataclass(frozen=True)
class ExecutionCost:
    graph_max: int = 128
    commit_graph_ms: float = 50.2
    commit_eager_ms: float = 93.8
    query_graph_ms: float = 28.8
    query_eager_ms: float = 72.6
    mixed_eager_ms: float = 95.0
    actions: ActionCost = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        if type(self.graph_max) is not int or self.graph_max <= 0:
            raise ValueError("graph_max must be a positive integer")
        for name in (
            "commit_graph_ms",
            "commit_eager_ms",
            "query_graph_ms",
            "query_eager_ms",
            "mixed_eager_ms",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or isinstance(value, bool):
                raise ValueError(f"{name} must be a positive number")
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive number")
        actions = ActionCost(
            {
                ActionKey.batch(COMMIT, path=GRAPH): self.commit_graph_ms / 1000.0,
                ActionKey.batch(COMMIT, path=EAGER): self.commit_eager_ms / 1000.0,
                ActionKey.batch(QUERY, path=GRAPH): self.query_graph_ms / 1000.0,
                ActionKey.batch(QUERY, path=EAGER): self.query_eager_ms / 1000.0,
                ActionKey.batch(MIXED, path=EAGER): self.mixed_eager_ms / 1000.0,
            },
            alpha=0.2,
            clip=0.25,
            short_tokens=self.graph_max,
            graph_max=self.graph_max,
        )
        object.__setattr__(self, "actions", actions)

    @dataclass(frozen=True)
    class Quote:
        role: str
        tokens: int
        path: str
        graph: bool
        ms: float

    @dataclass(frozen=True)
    class Plan:
        chunks: tuple[int, ...]
        cost_ms: float

    @staticmethod
    def _tokens(tokens):
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("tokens must be a positive integer")
        return tokens

    def quote(self, role, tokens, *, graph_allowed=True, graph_max=None, mixed=False):
        tokens = self._tokens(tokens)
        if role not in ("commit", "query"):
            raise ValueError("role must be commit or query")
        limit = self.graph_max if graph_max is None else graph_max
        if type(limit) is not int or limit <= 0:
            raise ValueError("graph_max must be a positive integer")
        if mixed:
            path = EAGER
            key = ActionKey.batch(MIXED, tokens=tokens, path=path)
            return self.Quote(
                "mixed", tokens, path, False, self.actions.predict(key) * 1000.0
            )
        path = GRAPH if graph_allowed and tokens <= limit else EAGER
        key = ActionKey.batch(role, tokens=tokens, path=path)
        return self.Quote(
            role,
            tokens,
            path,
            path == GRAPH,
            self.actions.predict(key) * 1000.0,
        )

    def observe(self, role, tokens, seconds, *, graph_allowed=True, graph_max=None,
                mixed=False):
        quote = self.quote(
            role,
            tokens,
            graph_allowed=graph_allowed,
            graph_max=graph_max,
            mixed=mixed,
        )
        key = ActionKey.batch(quote.role, tokens=tokens, path=quote.path)
        self.actions.observe(key, seconds)

    def commit(self, tokens, **kwargs):
        return self.quote("commit", tokens, **kwargs)

    def query(self, tokens, **kwargs):
        return self.quote("query", tokens, **kwargs)

    def mixed(self, tokens, **kwargs):
        kwargs["mixed"] = True
        return self.quote("commit", tokens, **kwargs)

    def commit_plan(self, remaining, *, bound=512, graph_allowed=True,
                    graph_max=None, first=None):
        """Cost a commit continuation split for the measured graph/eager paths."""
        remaining = self._tokens(remaining)
        if type(bound) is not int or bound <= 0:
            raise ValueError("bound must be a positive integer")
        chunks = []
        left = remaining
        if first is not None:
            if type(first) is not int or first <= 0 or first >= remaining:
                raise ValueError("first must be a positive integer below remaining")
            chunks.append(first)
            left -= first
        while left > 0:
            size = min(bound, left)
            chunks.append(size)
            left -= size
        graph_max = self.graph_max if graph_max is None else graph_max
        cost = sum(
            self.commit(size, graph_allowed=graph_allowed, graph_max=graph_max).ms
            for size in chunks
        )
        return self.Plan(tuple(chunks), cost)