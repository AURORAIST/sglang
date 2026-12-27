"""Experiment-only observer. No changes to the resident service."""
import time, os, json, hashlib
from collections import Counter

def routing(reqs,memory,enabled):
    if not enabled or not memory:return reqs
    pending=getattr(memory,'_deferred_publish',{})
    active=getattr(memory,'_merged_commit',set())
    if not pending or not active:return reqs
    return [r for r in reqs if not (r.rid in active and r.rid in pending)]

def key(rid):
    return hashlib.sha256(rid.encode()).hexdigest()[:24]

def install(s,root):
    stream=s.output_streamer
    cls=type(stream)
    old=cls._stream_output_generation
    recent={}
    records={}
    counts=Counter()
    label='warm'
    enabled=False
    trigger=root/'mode'
    mode_time=0
    def dispatch(self,reqs,*args,**kwargs):
        nonlocal label,enabled,mode_time
        if self is not stream:return old(self,reqs,*args,**kwargs)
        begin=time.monotonic_ns()
        if begin-mode_time>100000000:
            mode_time=begin
            if trigger.exists():
                m=trigger.read_text().strip()
                if m in ('base','fix') and m!=label:
                    recent.clear();records.clear();counts.clear()
                    label=m;enabled=(m=='fix')
        memory=getattr(s,'memory',None)
        selected=routing(reqs,memory,enabled)
        counts['filtered']+=len(reqs)-len(selected)
        arriving=[]
        for r in selected:
            if '|query|' not in r.rid or getattr(r,'finished_output',False):continue
            n=len(r.output_ids)
            if n and recent.get(r.rid,(-1,0))[0]!=n:
                arriving.append((r.rid,n,r.finished(),recent.get(r.rid)))
        value=old(self,selected,*args,**kwargs)
        end=time.monotonic_ns()
        for rid,n,terminal,prior in arriving:
            if terminal:
                if prior and len(records)<300:records[key(rid)]=[prior[1],begin,end,n]
                recent.pop(rid,None)
                counts['finished']+=1
            elif len(recent)<300 or rid in recent:
                recent[rid]=(n,end)
        if label in ('base','fix') and counts['finished']==164 and not counts['dumped']:
            counts['dumped']=1
            with (root/(label+'.server.json')).open('x') as f:json.dump(dict(records=records,counts=counts),f)
        return value
    cls._stream_output_generation=dispatch
    (root/'rank.ready').write_text(str(os.getpid()))
