"""Isolated timing of the existing finalization path. Never bypass a fence."""
from contextvars import ContextVar
from functools import wraps
import json,time,os
from route257 import key

def attach(module,root):
    cls=module.MemoryRequestMiddleware
    old=cls._finish
    active=ContextVar('timing',default=None)
    records={}
    installed=set()
    def register(service):
        t=type(service)
        if t in installed:return
        original=t._call
        @wraps(original)
        async def call(self,state,action,*args,**kw):
            rec=active.get()
            if rec is None:return await original(self,state,action,*args,**kw)
            a=time.monotonic_ns()
            try:return await original(self,state,action,*args,**kw)
            finally:
                b=time.monotonic_ns()
                if len(rec)<12:rec.append([str(action),a,b])
        t._call=call
        installed.add(t)
    @wraps(old)
    async def timed(self,request,internal,state,*,success,result):
        if request.operation!='query' or not (root/'mode').exists():
            return await old(self,request,internal,state,success=success,result=result)
        register(self.service)
        row=[]; token=active.set(row)
        try:
            a=time.monotonic_ns()
            value=await old(self,request,internal,state,success=success,result=result)
            b=time.monotonic_ns()
        finally:active.reset(token)
        if len(records)<164:
            records[key(request.rid)]=[key(internal.rid),a,b,row]
        if len(records)==164 and not (root/'finish.json').exists():
            with (root/'finish.json').open('x') as f:json.dump(records,f)
        return value
    cls._finish=timed
