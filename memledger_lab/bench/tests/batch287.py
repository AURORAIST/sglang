"""Batch-level empirical costs. Contains no SGLang runtime hooks or trace identities.
A missing entry is unknown. A sample percentile is never a completion certificate.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from math import ceil
from statistics import median
from typing import NamedTuple

NS=1_000_000


class Batch287:
    NS = NS
    NamedTuple = NamedTuple
    ceil = ceil
    dataclass = dataclass
    defaultdict = defaultdict
    median = median

    class Step(NamedTuple):
        role:str
        phase:str
        size:int

        @classmethod
        def query(cls,size):
            if type(size) is not int or size<=0:raise ValueError('invalid Query extension')
            return cls('Q','first',size)

        @classmethod
        def commit(cls,size,*,first,more):
            if type(size) is not int or not 0<size<=128:raise ValueError('invalid Commit extension')
            if more and size!=128:raise ValueError('unrecognized nonfinal Commit tile')
            return cls('C','first' if first else ('middle' if more else 'last'),size)



    @staticmethod
    def keys(steps,gears):
        if not steps:return (('decode',),)
        phases=tuple(sorted((m.role,m.phase) for m in steps))
        eligible=(len(steps)==1 and steps[0].size in gears and (steps[0].role=='Q' or steps[0].size==128))
        direct=tuple((s.role,s.phase,s.size.bit_length()) for s in steps)
        return (('vector',eligible,direct),
                ('pooled',eligible,phases,sum(s.size for s in steps).bit_length(),max(s.size for s in steps).bit_length()),
                ('phase',eligible,phases))



    class Estimate(NamedTuple):
        source:str
        count:int
        median_ns:int
        p95_ns:int



    class Model:
        """At most one training contribution per physical batch, target and resolution."""
        def __init__(self,gears,minimum=3):
            self.gears=frozenset(gears)
            self.minimum=minimum
            self._training=Batch287.defaultdict(list)
            self._seen=set()
            self._table=None

        def _index(self,steps,width,kind):
            if kind=='run':
                for k in Batch287.keys(steps,self.gears):yield kind,k
            elif kind in ('first','next'):
                for k in Batch287.keys(steps,self.gears):
                    yield kind,k,'width',width
                    if steps:yield kind,k,'pooled'  # Coarse fallback, no claim for width-specific risks.
            else:raise ValueError('bad training target')

        def add(self,batch,steps,width,kind,ns):
            if self._table is not None:raise RuntimeError('frozen samples')
            if type(ns) is not int or ns<=0 or (batch,kind) in self._seen:raise ValueError('duplicate or invalid interval')
            if kind=='next' and not width:raise ValueError('no live flow for decode')
            if kind=='first' and not any(s.role=='Q' for s in steps):raise ValueError('no first output')
            self._seen.add((batch,kind))
            for index in self._index(steps,width,kind):
                self._training[index].append(ns)

        def freeze(self):
            if self._table is not None:raise RuntimeError('already frozen')
            self._table={}
            for index,vals in self._training.items():
                if len(vals)<self.minimum:continue
                values=sorted(vals);k=index[1]
                suffix='' if len(index)==2 else ('_width' if len(index)==4 else '_pooled')
                self._table[index]=Batch287.Estimate(k[0]+suffix,len(vals),round(Batch287.median(values)),values[Batch287.ceil(.95*len(values))-1])
            self._training=None
            self._seen=None
            return self

        def quote(self,steps,width,kind):
            if self._table is None:raise RuntimeError('freeze before checking')
            for index in self._index(steps,width,kind):
                if index in self._table:return self._table[index]
            return None



    @dataclass(frozen=True,slots=True)
    class Proposal:
        """One presently visible choice. Known slot conflict can veto a new unfinished prefix."""
        steps:tuple
        width:int
        busy:bool=False
        needs_slot:bool=False
        missing:bool=False



    @staticmethod
    def assess(model,p):
        if p.needs_slot and p.busy:return 'slot_conflict',None,None,None
        if p.missing:return 'unknown_length',None,None,None
        latency=model.quote(p.steps,p.width,'run')
        first=model.quote(p.steps,p.width,'first') if any(u.role=='Q' for u in p.steps) else None
        next_=model.quote(p.steps,p.width,'next') if p.width else None
        if not p.steps and not p.width:return 'terminal_only',None,None,None
        missing=[]
        if latency is None:missing.append('run')
        if any(u.role=='Q' for u in p.steps) and first is None:missing.append('first')
        if p.width and next_ is None:missing.append('next')
        return ('unknown_'+'_'.join(missing) if missing else 'estimate'),latency,first,next_

