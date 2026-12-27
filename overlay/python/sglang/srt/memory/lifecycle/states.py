"""L2：调度与生命周期层的原子操作顺序。

会话的生命周期有两条相互独立的机器，混成一条会让“请求已 fence 但事务未
publish”这种真实中间态无法表达：

- 请求机：``admitted → prefill → decode* → fenced → settled``，任一步可 ``aborted``；
- 事务机：``open → candidate → published``，``open/candidate`` 可 ``aborted``。

顺序错误的检查放在这里，而不是散落在服务端各处，这样“先 fence 再记账、先
publish 再让位”这类不变量可以被单测直接钉住。
"""

from __future__ import annotations

from enum import Enum
from typing import Iterable

__all__ = [
    "COMMIT_EDGES",
    "REQUEST_EDGES",
    "CommitPhase",
    "IllegalTransition",
    "LifecycleGuard",
    "RequestPhase",
]


class RequestPhase(str, Enum):
    ADMITTED = "admitted"
    PREFILL = "prefill"
    DECODE = "decode"
    FENCED = "fenced"
    SETTLED = "settled"
    ABORTED = "aborted"


class CommitPhase(str, Enum):
    OPEN = "open"
    CANDIDATE = "candidate"
    PUBLISHED = "published"
    ABORTED = "aborted"


#: 允许的迁移。``decode`` 自环表示继续解码；终态不再有出边。
REQUEST_EDGES: dict[RequestPhase, frozenset[RequestPhase]] = {
    RequestPhase.ADMITTED: frozenset(
        {RequestPhase.PREFILL, RequestPhase.ABORTED}
    ),
    RequestPhase.PREFILL: frozenset(
        {RequestPhase.DECODE, RequestPhase.ABORTED}
    ),
    RequestPhase.DECODE: frozenset(
        {RequestPhase.DECODE, RequestPhase.FENCED, RequestPhase.ABORTED}
    ),
    RequestPhase.FENCED: frozenset({RequestPhase.SETTLED}),
    RequestPhase.SETTLED: frozenset(),
    RequestPhase.ABORTED: frozenset(),
}

COMMIT_EDGES: dict[CommitPhase, frozenset[CommitPhase]] = {
    CommitPhase.OPEN: frozenset({CommitPhase.CANDIDATE, CommitPhase.ABORTED}),
    CommitPhase.CANDIDATE: frozenset(
        {CommitPhase.PUBLISHED, CommitPhase.ABORTED}
    ),
    CommitPhase.PUBLISHED: frozenset(),
    CommitPhase.ABORTED: frozenset(),
}

TERMINAL_REQUESTS = frozenset({RequestPhase.SETTLED, RequestPhase.ABORTED})
TERMINAL_COMMITS = frozenset({CommitPhase.PUBLISHED, CommitPhase.ABORTED})


class IllegalTransition(RuntimeError):
    """顺序被破坏。启动与回放都要立刻失败，而不是带着错误状态继续跑。"""


class LifecycleGuard:
    """按请求/事务记录阶段，并校验每一次推进。"""

    def __init__(self) -> None:
        self._requests: dict[str, RequestPhase] = {}
        self._commits: dict[str, CommitPhase] = {}

    # ---- 请求侧 -------------------------------------------------------
    def admit(self, request_id: str) -> None:
        if request_id in self._requests:
            raise IllegalTransition(f"request {request_id!r} already admitted")
        self._requests[request_id] = RequestPhase.ADMITTED

    def advance_request(self, request_id: str, phase: RequestPhase) -> RequestPhase:
        current = self._requests.get(request_id)
        if current is None:
            raise IllegalTransition(f"request {request_id!r} was never admitted")
        if phase not in REQUEST_EDGES[current]:
            raise IllegalTransition(
                f"request {request_id!r}: {current.value} -> {phase.value} is illegal"
            )
        self._requests[request_id] = phase
        return current

    def request_phase(self, request_id: str) -> RequestPhase | None:
        return self._requests.get(request_id)

    def settle(self, request_id: str) -> None:
        self.advance_request(request_id, RequestPhase.FENCED)
        self.advance_request(request_id, RequestPhase.SETTLED)

    # ---- 事务侧 -------------------------------------------------------
    def open_commit(self, transaction_id: str) -> None:
        if transaction_id in self._commits:
            raise IllegalTransition(f"transaction {transaction_id!r} already open")
        self._commits[transaction_id] = CommitPhase.OPEN

    def advance_commit(self, transaction_id: str, phase: CommitPhase) -> CommitPhase:
        current = self._commits.get(transaction_id)
        if current is None:
            raise IllegalTransition(f"transaction {transaction_id!r} was never opened")
        if phase not in COMMIT_EDGES[current]:
            raise IllegalTransition(
                f"transaction {transaction_id!r}: "
                f"{current.value} -> {phase.value} is illegal"
            )
        self._commits[transaction_id] = phase
        return current

    def commit_phase(self, transaction_id: str) -> CommitPhase | None:
        return self._commits.get(transaction_id)

    # ---- 维护 ---------------------------------------------------------
    def forget(self, *, requests: Iterable[str] = (), commits: Iterable[str] = ()) -> None:
        for request_id in requests:
            self._requests.pop(request_id, None)
        for transaction_id in commits:
            self._commits.pop(transaction_id, None)

    def snapshot(self) -> dict:
        return {
            "requests": {key: phase.value for key, phase in self._requests.items()},
            "commits": {key: phase.value for key, phase in self._commits.items()},
        }
