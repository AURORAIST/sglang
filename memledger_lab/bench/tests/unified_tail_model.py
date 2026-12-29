"""Executable contract for the MemT three-layer tail model.

The module validates ownership and state transitions. It does not dispatch
requests or replace SGLang allocators.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable


class UnifiedTailModel:
    @staticmethod
    def _build_nested():
        class ModelViolation(ValueError):
            pass
        class SessionPhase(str, Enum):
            CREATED="created"; READY="ready"; BUSY="busy"; PUBLISHING="publishing"
            UNCERTAIN="uncertain"; ISOLATED="isolated"; CLOSED="closed"
        class RequestPhase(str, Enum):
            ARRIVED="arrived"; WAITING_DEP="waiting_dep"; ELIGIBLE="eligible"
            ADMITTED="admitted"; RUNNING="running"; STREAMING="streaming"
            TERMINAL_PENDING="terminal_pending"; CONFIRMED="confirmed"
            RELEASED="released"; ABORTING="aborting"; FAILED="failed"
        @dataclass
        class PoolLedger:
            gpu_published_capacity:int=21
            gpu_candidate_capacity:int=2
            host_capacity:int=21
            gpu_published_used:int=0
            gpu_candidate_used:int=0
            host_used:int=0
            gpu_published_uncertain:int=0
            gpu_candidate_uncertain:int=0
            host_uncertain:int=0

            def _check(self,used,uncertain,capacity,name):
                if min(used,uncertain)<0 or used+uncertain>capacity:
                    raise UnifiedTailModel.ModelViolation(f"{name} pool conservation")
            def check(self):
                self._check(self.gpu_published_used,self.gpu_published_uncertain,self.gpu_published_capacity,"published")
                self._check(self.gpu_candidate_used,self.gpu_candidate_uncertain,self.gpu_candidate_capacity,"candidate")
                self._check(self.host_used,self.host_uncertain,self.host_capacity,"host")
            def reserve(self,pool:str):
                self.check()
                used=getattr(self,pool+"_used"); cap=getattr(self,pool+"_capacity")
                uncertain=getattr(self,pool+"_uncertain")
                if used+uncertain>=cap: raise UnifiedTailModel.ModelViolation(f"{pool} capacity")
                setattr(self,pool+"_used",used+1); self.check()
            def release(self,pool:str):
                used=getattr(self,pool+"_used")
                if used<=0: raise UnifiedTailModel.ModelViolation(f"{pool} release without ownership")
                setattr(self,pool+"_used",used-1); self.check()
            def mark_uncertain(self,pool:str):
                used=getattr(self,pool+"_used")
                if used<=0: raise UnifiedTailModel.ModelViolation(f"{pool} uncertainty without ownership")
                setattr(self,pool+"_used",used-1)
                setattr(self,pool+"_uncertain",getattr(self,pool+"_uncertain")+1)
                self.check()
            def recover(self,pool:str):
                uncertain=getattr(self,pool+"_uncertain")
                if uncertain<=0: raise UnifiedTailModel.ModelViolation(f"{pool} recovery without uncertain receipt")
                setattr(self,pool+"_uncertain",uncertain-1); self.check()
            def free(self,pool:str):
                self.check()
                return getattr(self,pool+"_capacity")-getattr(self,pool+"_used")-getattr(self,pool+"_uncertain")
        @dataclass
        class SessionRecord:
            session_id:str
            instance_id:str
            tenant_id:str
            version:int=0
            phase:SessionPhase=SessionPhase.CREATED
            mem_owner:str=""

            def transition(self,next_phase:SessionPhase):
                allowed={
                    UnifiedTailModel.SessionPhase.CREATED:{UnifiedTailModel.SessionPhase.READY,UnifiedTailModel.SessionPhase.UNCERTAIN},
                    UnifiedTailModel.SessionPhase.READY:{UnifiedTailModel.SessionPhase.BUSY,UnifiedTailModel.SessionPhase.PUBLISHING,UnifiedTailModel.SessionPhase.CLOSED,UnifiedTailModel.SessionPhase.UNCERTAIN},
                    UnifiedTailModel.SessionPhase.BUSY:{UnifiedTailModel.SessionPhase.READY,UnifiedTailModel.SessionPhase.PUBLISHING,UnifiedTailModel.SessionPhase.UNCERTAIN},
                    UnifiedTailModel.SessionPhase.PUBLISHING:{UnifiedTailModel.SessionPhase.READY,UnifiedTailModel.SessionPhase.UNCERTAIN},
                    UnifiedTailModel.SessionPhase.UNCERTAIN:{UnifiedTailModel.SessionPhase.READY,UnifiedTailModel.SessionPhase.ISOLATED},
                    UnifiedTailModel.SessionPhase.ISOLATED:set(), UnifiedTailModel.SessionPhase.CLOSED:set(),
                }
                if next_phase not in allowed[self.phase]: raise UnifiedTailModel.ModelViolation("invalid session transition")
                self.phase=next_phase
        @dataclass
        class RequestRecord:
            request_id:str
            session_id:str
            version:int
            continuation_slot:bool=False
            _phase: RequestPhase = field(default=RequestPhase.ARRIVED, init=False)
            _receipt: tuple[int, int] | None = field(default=None, init=False)

            @property
            def phase(self):
                return self._phase

            @property
            def fence_ns(self):
                return None if self._receipt is None else self._receipt[0]

            @property
            def status_ns(self):
                return None if self._receipt is None else self._receipt[1]

            def transition(self,next_phase:RequestPhase):
                if not isinstance(next_phase, UnifiedTailModel.RequestPhase) or next_phase not in _ALLOWED_REQUEST[self.phase]:
                    raise UnifiedTailModel.ModelViolation("invalid request transition")
                if next_phase is UnifiedTailModel.RequestPhase.RELEASED and self._receipt is None:
                    raise UnifiedTailModel.ModelViolation("release without confirmation")
                self._phase = next_phase

            def confirm(self, fence_ns: int, status_ns: int, *, inflight: bool | None = None):
                if self.phase is not UnifiedTailModel.RequestPhase.TERMINAL_PENDING:
                    raise UnifiedTailModel.ModelViolation("confirmation before terminal")
                if (type(fence_ns) is not int or type(status_ns) is not int
                        or fence_ns < 0 or status_ns < fence_ns or inflight is not False):
                    raise UnifiedTailModel.ModelViolation("invalid terminal receipt or operation still in flight")
                self._receipt = (fence_ns, status_ns)
                self._phase = UnifiedTailModel.RequestPhase.CONFIRMED
        @dataclass(frozen=True)
        class WindowScore:
            order:str
            peak_ms:float
            squared_ms2:float
            marginal_ms:float
            head_wait_ms: float
            active_wait_ms: tuple[float, ...]
            head_completion_ms: float
        return ModelViolation, SessionPhase, RequestPhase, PoolLedger, SessionRecord, RequestRecord, WindowScore
    ModelViolation, SessionPhase, RequestPhase, PoolLedger, SessionRecord, RequestRecord, WindowScore = _build_nested()

    Enum = Enum
    Iterable = Iterable
    Path = Path
    dataclass = dataclass
    field = field

    @staticmethod
    def _planner_code():
        """Use the isolated source even when the venv points to the old checkout."""
        from importlib.util import module_from_spec, spec_from_file_location
        import sys

        here = UnifiedTailModel.Path(__file__).resolve()
        path = here.parents[3] / "overlay/python/sglang/srt/memory/scheduler/service_plan.py"
        if not path.is_file():
            # Standalone CPU report exports the same planner next to this module.
            path = here.with_name("service_plan.py")
        installed = sys.modules.get("sglang.srt.memory.scheduler.service_plan")
        if installed is not None:
            if UnifiedTailModel.Path(installed.__file__).read_bytes() != path.read_bytes():
                raise ImportError("loaded planner differs from the isolated scheduler")
            return installed
        spec = spec_from_file_location("_memt_tail_planner", path)
        planner = module_from_spec(spec)
        spec.loader.exec_module(planner)
        return planner




























    @staticmethod
    def compare_window(head_wait_ms: float, active_ages_ms: Iterable[float],
                       selected_ms: float, candidate_ms: float, decode_ms: float,
                       *, deferred_ms: float | None = None):
        """Compare the head through its own forward in both orders."""
        try:
            pref, dec = planner.tail_window(head_wait_ms, active_ages_ms, candidate_ms, decode_ms,
                                            selected=selected_ms, deferred=deferred_ms)
        except planner.WindowCostError as exc:
            raise UnifiedTailModel.ModelViolation(str(exc)) from exc
        marginal = candidate_ms - selected_ms

        def score(order, result):
            (peak, squared), waits = result
            return UnifiedTailModel.WindowScore(order, peak, squared, marginal, head_wait_ms, waits[1:], waits[0])

        return score("continue_extend", pref), score("close_extend", dec)



    @staticmethod
    def choose_window(scores):
        scores = tuple(scores)
        if len(scores) != 2 or {s.order for s in scores} != {"continue_extend", "close_extend"}:
            raise UnifiedTailModel.ModelViolation("window choice requires both orders")
        try:
            for s in scores:
                for value in (s.peak_ms, s.squared_ms2, s.marginal_ms, s.head_wait_ms,
                              s.head_completion_ms, *s.active_wait_ms):
                    planner.window_cost(value)
        except planner.WindowCostError as exc:
            raise UnifiedTailModel.ModelViolation(str(exc)) from exc
        return min(scores, key=lambda s: (s.peak_ms, s.squared_ms2, s.order == "close_extend")).order



    @staticmethod
    def can_admit(session:SessionRecord,request:RequestRecord,ledger:PoolLedger,*,dependency_ready:bool):
        ledger.check()
        if session.phase is not UnifiedTailModel.SessionPhase.READY:
            return False
        if request.session_id!=session.session_id or request.version!=session.version:
            return False
        if dependency_ready is not True or request.phase is not UnifiedTailModel.RequestPhase.ELIGIBLE:
            return False
        return ledger.free("gpu_candidate")>0

planner = UnifiedTailModel._planner_code()
_ALLOWED_REQUEST={
    UnifiedTailModel.RequestPhase.ARRIVED:{UnifiedTailModel.RequestPhase.WAITING_DEP,UnifiedTailModel.RequestPhase.ELIGIBLE,UnifiedTailModel.RequestPhase.ABORTING},
    UnifiedTailModel.RequestPhase.WAITING_DEP:{UnifiedTailModel.RequestPhase.ELIGIBLE,UnifiedTailModel.RequestPhase.ABORTING},
    UnifiedTailModel.RequestPhase.ELIGIBLE:{UnifiedTailModel.RequestPhase.ADMITTED,UnifiedTailModel.RequestPhase.ABORTING},
    UnifiedTailModel.RequestPhase.ADMITTED:{UnifiedTailModel.RequestPhase.RUNNING,UnifiedTailModel.RequestPhase.ABORTING},
    UnifiedTailModel.RequestPhase.RUNNING:{UnifiedTailModel.RequestPhase.STREAMING,UnifiedTailModel.RequestPhase.TERMINAL_PENDING,UnifiedTailModel.RequestPhase.ABORTING},
    UnifiedTailModel.RequestPhase.STREAMING:{UnifiedTailModel.RequestPhase.STREAMING,UnifiedTailModel.RequestPhase.TERMINAL_PENDING,UnifiedTailModel.RequestPhase.ABORTING},
    # Only confirm() may cross this boundary after validating both receipts.
    UnifiedTailModel.RequestPhase.TERMINAL_PENDING:{UnifiedTailModel.RequestPhase.ABORTING},
    UnifiedTailModel.RequestPhase.CONFIRMED:{UnifiedTailModel.RequestPhase.RELEASED},
    UnifiedTailModel.RequestPhase.ABORTING:{UnifiedTailModel.RequestPhase.FAILED},
    UnifiedTailModel.RequestPhase.RELEASED:set(), UnifiedTailModel.RequestPhase.FAILED:set(),
}

UnifiedTailModel.planner = planner
UnifiedTailModel._ALLOWED_REQUEST = _ALLOWED_REQUEST
