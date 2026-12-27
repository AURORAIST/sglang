"""Data-derived fairness SLO calibration.

The calibration is an evaluation contract, not a scheduler speedup. It is
fit once from an agreed baseline day and must be frozen for comparisons.
"""
from dataclasses import dataclass
from math import ceil, isfinite
from statistics import mean, pstdev

@dataclass(frozen=True)
class FairSLO:
    ttft_ms: float
    stream_gap_ms: float
    basis: str
    min_tenant_rate: float

def round_up(x, step=50.):
    if not isfinite(x) or x <= 0 or step <= 0:
        raise ValueError('invalid calibration value')
    return float(ceil(x / step) * step)

def derive(ttft, max_gap, *, sigma=2., step=50., min_floor=.85):
    if len(ttft) < 10 or len(max_gap) < 10 or sigma < 0:
        raise ValueError('insufficient calibration data')
    t=mean(ttft)+sigma*pstdev(ttft)
    g=mean(max_gap)+sigma*pstdev(max_gap)
    return FairSLO(round_up(t,step),round_up(g,step),
                   f'mean+{sigma:g}sigma,round={step:g}ms',float(min_floor))

def dual(ttft, max_gap, slo):
    if len(ttft)!=len(max_gap):
        raise ValueError('length mismatch')
    return [a<=slo.ttft_ms and b<=slo.stream_gap_ms for a,b in zip(ttft,max_gap)]

def tenant_rates(tenants, ok):
    if len(tenants)!=len(ok): raise ValueError('length mismatch')
    by={}
    for t,x in zip(tenants,ok): by.setdefault(t,[]).append(bool(x))
    return {t:sum(v)/len(v) for t,v in by.items()}

def fairness(rates):
    if not rates: raise ValueError('empty rates')
    x=list(rates.values())
    return {'min':min(x),'max':max(x),'spread':max(x)-min(x),'mean':sum(x)/len(x),
            'floor_ok':min(x)>=.85}
