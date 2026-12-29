"""统一空间治理决策入口。

把 L1 的资源统计与准入、victim 排序、L2 的压力换出计划串成一次只读决策：

1. ``PoolInventory`` 提供三池余量与 session footprint；
2. ``Admission`` 把请求需求换算成 ``Free / Need -> Decision``；
3. ``VdqVictimPolicy`` 在可淘汰 session 中给出 victim 顺序；
4. ``Swap`` 根据物理换出层级生成可执行动作序列与缺口。

本模块只负责“决策/计划”，不直接修改运行时槽位或执行迁移。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .lifecycle.swap import Candidate, Conversion, Swap, SwapPlan
from .memkv.victims import VdqVictimPolicy
from .resource.admission import Admission, Decision as AdmissionDecision, Free, Need
from .resource.pools import Footprint, MoveEstimator, PoolInventory, PoolKind

__all__ = ["SpaceGovernor"]


class SpaceGovernor:
    """Space Governor 风格的一次性决策入口。"""

    @dataclass(frozen=True)
    class Request:
        """请求侧的需求描述。

        ``footprint`` 是请求希望占用的池字节数；``kv_tokens`` 等字段直接映射到
        ``Admission.Need``。若只提供 footprint 的 KV 字节而未提供 kv_tokens，
        会按对应 PoolSpec 的 ``unit_bytes`` 换算。
        """

        session: str
        tenant: str = ""
        footprint: Footprint = Footprint()
        published: bool = False
        mamba: bool = False
        kv_tokens: int = 0
        page: int = 1
        candidate: bool = False
        shared_gap: int = 0
        write: bool = False
        unavailable: bool = False
        victim: str | None = None
        eligible: tuple[str, ...] | None = None
        pressure: PoolKind | None = None
        need_bytes: int | None = None
        idle_ns: Mapping[str, int] = field(default_factory=dict)
        move_cost_ns: Mapping[str, int] = field(default_factory=dict)

    @dataclass(frozen=True)
    class Decision:
        """一次空间治理决策的结果。"""

        status: str  # fits | reclaim | blocked | unknown
        admission: AdmissionDecision
        victim: str | None
        ranked: tuple[str, ...]
        plan: SwapPlan
        pressure: PoolKind | None = None
        need_bytes: int = 0
        details: Mapping[str, object] = field(default_factory=dict)

        @property
        def resolved(self) -> bool:
            """已经有合法准入，或压力计划恰好能补齐缺口。"""
            if self.status == "fits":
                return True
            return (
                self.status == "reclaim"
                and bool(self.plan.actions)
                and self.plan.shortfall_bytes == 0
            )

    def __init__(
        self,
        inventory: PoolInventory,
        *,
        admission=Admission,
        victim_policy: VdqVictimPolicy | None = None,
        move_estimator: MoveEstimator | None = None,
        unified_memory: bool = False,
        conversions: Sequence[Conversion] | None = None,
        candidate_slots: int | None = None,
        host_slots: int | None = None,
        reclaimable: int = 0,
    ):
        if not isinstance(inventory, PoolInventory):
            raise TypeError("inventory must be a PoolInventory")
        self.inventory = inventory
        self.admission = admission
        self.victim_policy = victim_policy or VdqVictimPolicy()
        self.move_estimator = move_estimator
        self.unified_memory = bool(unified_memory)
        self.conversions = (
            tuple(conversions)
            if conversions is not None
            else Swap.conversion_policy(unified_memory=self.unified_memory)
        )
        self.candidate_slots = candidate_slots
        self.host_slots = host_slots
        self.reclaimable = reclaimable

    # ---- inventory / policy 生命周期 ---------------------------------------
    def place(self, session: str, footprint: Footprint, *, tenant: str = "") -> Footprint:
        return self.inventory.place(session, footprint, tenant=tenant)

    def release(self, session: str) -> Footprint:
        return self.inventory.release(session)

    def on_create(self, session: str) -> None:
        hook = getattr(self.victim_policy, "on_create", None)
        if hook is not None:
            hook(session)

    def on_access(self, session: str) -> None:
        hook = getattr(self.victim_policy, "on_access", None)
        if hook is not None:
            hook(session)

    def on_close(self, session: str) -> None:
        hook = getattr(self.victim_policy, "on_close", None)
        if hook is not None:
            hook(session)

    # ---- 内部换算 ---------------------------------------------------------
    def _unit_bytes(self, kind: PoolKind) -> int | None:
        spec = self.inventory.specs.get(kind)
        return None if spec is None else spec.unit_bytes

    def _free_units(self, kind: PoolKind) -> int | None:
        if kind not in self.inventory.specs:
            return None
        unit = self.inventory.specs[kind].unit_bytes
        # Admission 只接受非负容量；超额占用按 0 容量处理，后续会给出 blocked。
        return max(0, self.inventory.free(kind) // unit)

    def _free(self) -> Free:
        return Free(
            mem=self._free_units(PoolKind.MEM),
            mamba=self._free_units(PoolKind.MAMBA),
            kv=self._free_units(PoolKind.KV),
            candidate=self.candidate_slots,
            host=self.host_slots,
            reclaimable=self.reclaimable,
        )

    def _need(self, request: "SpaceGovernor.Request") -> Need:
        kv_tokens = request.kv_tokens
        if kv_tokens == 0 and request.footprint.kv_bytes > 0:
            unit = self._unit_bytes(PoolKind.KV)
            if unit:
                kv_tokens = -(-request.footprint.kv_bytes // unit)
        return Need(
            published=request.published,
            mamba=request.mamba,
            kv_tokens=kv_tokens,
            page=request.page,
            candidate=request.candidate,
            shared_gap=request.shared_gap,
        )

    def _ordered(self, request: "SpaceGovernor.Request") -> tuple[str, ...]:
        if request.eligible is not None:
            sessions = tuple(dict.fromkeys(request.eligible))
        else:
            sessions = tuple(
                session
                for session in self.inventory.sessions()
                if session != request.session
            )
        if not sessions:
            return ()
        ordered = list(self.victim_policy.order_candidates(sessions))
        seen = set(ordered)
        # Policy 必须覆盖全部候选；若缺失则按原顺序补齐，绝不静默丢 victim。
        ordered.extend(session for session in sessions if session not in seen)
        return tuple(ordered)

    def _candidates(
        self,
        request: "SpaceGovernor.Request",
        ranked: tuple[str, ...],
    ) -> tuple[Candidate, ...]:
        result: list[Candidate] = []
        for rank, session in enumerate(ranked):
            footprint = self.inventory.footprint(session)
            tenant = self.inventory.tenant_of(session) or (
                request.tenant if session == request.session else ""
            )
            idle_ns = max(0, int(request.idle_ns.get(session, 0)))
            for kind in self.inventory.specs:
                bytes_ = footprint.bytes_of(kind)
                if bytes_ <= 0:
                    continue
                mode = self.inventory.move_mode(kind)
                cost_ns = 0
                if self.move_estimator is not None:
                    estimate = self.move_estimator.estimate_ns(kind, mode, bytes_)
                    if estimate is not None:
                        cost_ns = estimate
                else:
                    cost_ns = max(0, int(request.move_cost_ns.get(session, 0)))
                result.append(
                    Candidate(
                        session=session,
                        tenant=tenant,
                        pool=kind,
                        bytes=bytes_,
                        mode=mode,
                        cost_ns=cost_ns,
                        idle_ns=idle_ns,
                        rank=rank,
                    )
                )
        return tuple(result)

    def _shortfall_bytes(
        self,
        kind: PoolKind,
        request: "SpaceGovernor.Request",
        admission: AdmissionDecision,
        free: Free,
    ) -> int:
        if request.need_bytes is not None:
            return max(0, request.need_bytes)
        unit = self._unit_bytes(kind)
        if unit is None:
            return 0
        if kind is PoolKind.KV:
            available = free.kv or 0
            return max(1, admission.tokens - available) * unit
        if kind is PoolKind.MAMBA:
            return unit
        if kind is PoolKind.MEM:
            if request.footprint.mem_bytes > 0:
                return request.footprint.mem_bytes
            return unit
        return unit

    def _pressure(
        self,
        request: "SpaceGovernor.Request",
        admission: AdmissionDecision,
        free: Free,
    ) -> tuple[PoolKind | None, int]:
        if request.pressure is not None:
            return request.pressure, self._shortfall_bytes(
                request.pressure, request, admission, free
            )
        for reason in admission.blocked:
            if reason in ("mem", "candidate"):
                kind = PoolKind.MEM if PoolKind.MEM in self.inventory.specs else None
            elif reason == "kv":
                kind = PoolKind.KV if PoolKind.KV in self.inventory.specs else None
            elif reason == "mamba":
                kind = PoolKind.MAMBA if PoolKind.MAMBA in self.inventory.specs else None
            else:
                continue
            if kind is not None:
                return kind, self._shortfall_bytes(kind, request, admission, free)
        return None, 0

    def decide(
        self,
        request: "SpaceGovernor.Request | None" = None,
        **kwargs,
    ) -> "SpaceGovernor.Decision":
        """Admission + victim 排序 + 压力换出计划的一次性决策。"""
        if request is None:
            request = self.Request(**kwargs)
        elif kwargs:
            raise TypeError("pass either a Request or keyword fields")
        if not isinstance(request, self.Request):
            raise TypeError("request must be SpaceGovernor.Request")

        free = self._free()
        need = self._need(request)
        ranked = self._ordered(request)

        if request.victim is not None and request.victim not in self.inventory.sessions():
            raise ValueError(f"unknown victim session {request.victim!r}")

        victim = request.victim
        if not request.write:
            raw = self.admission.assess(
                free,
                need,
                victim=None,
                write=False,
                unavailable=request.unavailable,
            )
            if raw.status == "fits":
                admission = raw
            else:
                if victim is None and ranked:
                    if request.published:
                        # 只有实际持有 MEM 的 session 才能为 MEM 预留提供合法让位。
                        victim = next(
                            (
                                session
                                for session in ranked
                                if self.inventory.footprint(session).mem_bytes > 0
                            ),
                            None,
                        )
                    else:
                        victim = ranked[0]
                credit_victim = (
                    victim
                    if victim is not None
                    and request.published
                    and self.inventory.footprint(victim).mem_bytes > 0
                    else None
                )
                checked = self.admission.assess(
                    free,
                    need,
                    victim=credit_victim,
                    write=False,
                    unavailable=request.unavailable,
                )
                # raw 被 MEM 卡住、指定 victim 后通过：仍需报告 reclaim 计划，
                # 不能把“靠让位才通过”伪装成直接 fits。
                admission = (
                    raw
                    if raw.status == "blocked" and checked.status == "fits"
                    else checked
                )
        else:
            if victim is None and ranked:
                victim = next(
                    (
                        session
                        for session in ranked
                        if self.inventory.footprint(session).mem_bytes > 0
                    ),
                    ranked[0],
                )
            if victim is None:
                admission = AdmissionDecision(("victim",), (), 0, False)
            else:
                admission = self.admission.assess(
                    free,
                    need,
                    victim=victim,
                    write=True,
                    unavailable=request.unavailable,
                )

        candidates = self._candidates(request, ranked)
        if admission.status == "fits":
            status = "fits"
            pressure = None
            need_bytes = 0
            plan = SwapPlan(actions=(), freed_bytes=0, shortfall_bytes=0)
        elif admission.status == "unknown":
            status = "unknown"
            pressure = None
            need_bytes = 0
            plan = SwapPlan(actions=(), freed_bytes=0, shortfall_bytes=0)
        else:
            pressure, need_bytes = self._pressure(request, admission, free)
            plan = (
                Swap.plan_pressure(
                    pressure=pressure,
                    need_bytes=need_bytes,
                    candidates=candidates,
                    conversions=self.conversions,
                )
                if pressure is not None and need_bytes > 0
                else SwapPlan(actions=(), freed_bytes=0, shortfall_bytes=need_bytes)
            )
            status = (
                "reclaim"
                if plan.actions and plan.shortfall_bytes == 0
                else "blocked"
            )

        details = {
            "free": {
                "mem": free.mem,
                "mamba": free.mamba,
                "kv": free.kv,
                "candidate": free.candidate,
                "host": free.host,
                "reclaimable": free.reclaimable,
            },
            "need": {
                "published": need.published,
                "mamba": need.mamba,
                "kv_tokens": need.kv_tokens,
                "page": need.page,
                "candidate": need.candidate,
                "shared_gap": need.shared_gap,
            },
            "blocked": tuple(admission.blocked),
            "unknown": tuple(admission.unknown),
            "plan": plan.as_dict(),
            "unified_memory": self.unified_memory,
        }
        return self.Decision(
            status=status,
            admission=admission,
            victim=victim,
            ranked=ranked,
            plan=plan,
            pressure=pressure,
            need_bytes=need_bytes,
            details=details,
        )