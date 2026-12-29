"""Data-derived fairness SLO calibration.

The calibration is an evaluation contract, not a scheduler speedup. It is
fit once from an agreed baseline day and must be frozen for comparisons.
"""
from dataclasses import dataclass
from math import ceil, isfinite
from statistics import mean, pstdev

class FairSlo254:
    ceil = ceil
    dataclass = dataclass
    isfinite = isfinite
    mean = mean
    pstdev = pstdev

    @dataclass(frozen=True)
    class FairSLO:
        ttft_ms: float
        stream_gap_ms: float
        basis: str
        min_tenant_rate: float


    @staticmethod
    def round_up(x, step=50.):
        if not FairSlo254.isfinite(x) or x <= 0 or step <= 0:
            raise ValueError('invalid calibration value')
        return float(FairSlo254.ceil(x / step) * step)


    @staticmethod
    def derive(ttft, max_gap, *, sigma=2., step=50., min_floor=.85):
        if len(ttft) < 10 or len(max_gap) < 10 or sigma < 0:
            raise ValueError('insufficient calibration data')
        t=FairSlo254.mean(ttft)+sigma*FairSlo254.pstdev(ttft)
        g=FairSlo254.mean(max_gap)+sigma*FairSlo254.pstdev(max_gap)
        return FairSlo254.FairSLO(FairSlo254.round_up(t,step),FairSlo254.round_up(g,step),
                       f'mean+{sigma:g}sigma,round={step:g}ms',float(min_floor))


    @staticmethod
    def dual(ttft, max_gap, slo):
        if len(ttft)!=len(max_gap):
            raise ValueError('length mismatch')
        return [a<=slo.ttft_ms and b<=slo.stream_gap_ms for a,b in zip(ttft,max_gap)]


    @staticmethod
    def tenant_rates(tenants, ok):
        if len(tenants)!=len(ok): raise ValueError('length mismatch')
        by={}
        for t,x in zip(tenants,ok): by.setdefault(t,[]).append(bool(x))
        return {t:sum(v)/len(v) for t,v in by.items()}


    @staticmethod
    def fairness(rates):
        if not rates: raise ValueError('empty rates')
        x=list(rates.values())
        return {'min':min(x),'max':max(x),'spread':max(x)-min(x),'mean':sum(x)/len(x),
                'floor_ok':min(x)>=.85}

