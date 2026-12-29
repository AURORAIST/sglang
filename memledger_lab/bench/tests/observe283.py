"""Isolated client observation only. No policy, RNG, timer or request rewriting.
The original loop still consumes the body and calls its own asyncio.sleep once.
"""
from contextvars import ContextVar
from functools import wraps
from time import monotonic_ns as now
from collections import defaultdict
from route257 import Route257
key = Route257.key


class Observe283:
    Route257 = Route257
    ContextVar = ContextVar
    defaultdict = defaultdict
    key = key
    now = now
    wraps = wraps

    class Recorder:
        def __init__(self,client):
            self.client=client
            self.scope=Observe283.ContextVar('admission_observer',default=None)
            self.attempts=[];self.waits=[];self.errors=0
            self.installed=False

        def append(self,buf,row):
            if len(buf)>=4096:self.errors+=1
            else:buf.append(row)

        def start(self,action,fields):
            if action not in ('begin','publish'):return self.scope.set(None)
            return self.scope.set(dict(tx=Observe283.key(fields['transaction']),action=action,index=0,reason=None,response=None))

        def stop(self,token):
            self.scope.reset(token)

        def install(self):
            if self.installed:raise RuntimeError('observer already attached')
            import aiohttp
            orig=aiohttp.ClientSession._request;body=aiohttp.ClientResponse.text;module=self.client.asyncio
            backoff=self.client.admission_backoff
            rec=self
            @wraps(orig)
            async def request(http,method,url,*args,**kw):
                st=rec.scope.get()
                if st is None:return await orig(http,method,url,*args,**kw)
                payload=kw.get('json')
                if not isinstance(payload,dict) or payload.get('action')!=st['action'] or not payload.get('transaction') or (
                        Observe283.key(payload['transaction'])!=st['tx'] or not str(url).endswith('/memt/control')):
                    rec.errors+=1
                    return await orig(http,method,url,*args,**kw)
                a=Observe283.now()
                try:r=await orig(http,method,url,*args,**kw)
                except BaseException:
                    rec.errors+=1
                    raise
                b=Observe283.now();st['index']+=1
                rec.append(rec.attempts,[st['tx'],st['action'],a,b,r.status])
                st['reason']=None;st['response']=id(r) if r.status==429 else None
                return r
            @wraps(body)
            async def text(response,*args,**kwargs):
                value=await body(response,*args,**kwargs)
                st=rec.scope.get()
                if st is not None and st['response']==id(response):
                    st['reason']='transaction_capacity' if 'Transaction capacity exhausted' in value else 'other'
                    st['response']=None
                return value
            class AsyncProxy:
                def __getattr__(self,k):return getattr(module,k)
                async def sleep(self,delay,*args,**kwargs):
                    st=rec.scope.get()
                    if st is None:return await module.sleep(delay,*args,**kwargs)
                    a=Observe283.now()
                    try:return await module.sleep(delay,*args,**kwargs)
                    except BaseException:
                        rec.errors+=1
                        raise
                    finally:
                        b=Observe283.now()
                        rec.append(rec.waits,dict(tx=st['tx'],index=st['index'],start=a,end=b,delay=delay,
                            deadline=a+round(delay*1e9),eligible=st['reason']=='transaction_capacity'))
            proxy=AsyncProxy()
            self.original=(orig,body,module,backoff,request,text,proxy)
            aiohttp.ClientSession._request=request;aiohttp.ClientResponse.text=text;self.client.asyncio=proxy
            self.installed=True

        def finish(self):
            if not self.installed:raise RuntimeError('observer not attached')
            import aiohttp
            orig,body,module,backoff,request,text,proxy=self.original
            if (self.client.admission_backoff is not backoff or self.client.asyncio is not proxy or
                aiohttp.ClientSession._request is not request or aiohttp.ClientResponse.text is not text):
                self.errors+=1
            aiohttp.ClientSession._request=orig;aiohttp.ClientResponse.text=body;self.client.asyncio=module
            self.installed=False
            return dict(attempts=self.attempts,waits=self.waits,errors=self.errors)



    @staticmethod
    def validate(client,worker,attempts,waits):
        from real273 import Real273
        require = Real273.require
        grouped=Observe283.defaultdict(list);timers={}
        require(len(client)==64 and client.keys()==worker.keys(),'transaction coverage')
        for tx,action,a,b,status in attempts:
            require(tx in client and action in ('begin','publish') and 0<a<b,'bad client attempt')
            grouped[tx].append((action,a,b,status))
        for w in waits:
            k=(w['tx'],w['index'])
            require(k not in timers and k[0] in client and w['eligible'] is True and w['delay']>=0 and
                    w['deadline']==w['start']+round(w['delay']*1e9),'bad retry timer or unknown refusal')
            timers[k]=w
        require(set(grouped)==set(client),'missing attempt')
        used=set()
        for tx,steps in grouped.items():
            v=client[tx];host=worker[tx]
            require([(s[0],s[-1]) for s in steps]==[('begin',429)]*(len(steps)-2)+[('begin',200),('publish',200)],
                    'unexpected transaction result')
            require(v['lane']==host['lane'] and host['retired'] and v['begin'][0]<=steps[0][1] and
                    steps[-2][1]<=host['begin'][0]<=host['begin'][1]<=steps[-2][2]<=v['begin'][1] and
                    v['begin'][1]<=v['publish'][0]<=steps[-1][1]<=host['publish'][0]<=host['publish'][1]<=
                    steps[-1][2]<=v['publish'][1],'clock or identity mismatch')
            for n,item in enumerate(steps[:-2],1):
                k=(tx,n);w=timers[k]
                require(item[2]<=w['start']<=w['end']<=steps[n][1],'timer outside 429 to retry')
                used.add(k)
        require(used==timers.keys(),'unmatched timer')
        return dict(commits=len(grouped),refusals=len(used),attempts=len(attempts),actual_sleep_ms=round(
            sum(w['end']-w['start'] for w in waits)/1e6,6))



    @staticmethod
    def check_live(t,m):
        from real273 import Real273
        rd = Real273.rd
        require = Real273.require
        c=rd(t/(m+'.client.json'));z=rd(t/(m+'.batch.json'));data=c['attempt283']
        require(data['errors']==0,'observer incomplete')
        info=Observe283.validate(c['tx'],z['tx'],data['attempts'],data['waits'])
        before,after=[rd(t/m/(k+'.json'))['/memt/stats']['capacity_observation'] for k in ('before','after')]
        delta={k:v-before['capacity_refusals'].get(k,0) for k,v in after['capacity_refusals'].items()}
        require(info['refusals']==delta.get('transaction_capacity',0)==sum(delta.values()) and
                after['capacity_retries']==before['capacity_retries'] and
                after['admission_wait']['begin']['count']-before['admission_wait'].get('begin',{}).get('count',0)
                ==info['commits']+info['refusals'],'HTTP and server counters disagree')
        return info



    @staticmethod
    def dry_attach():
        """No traffic and no mock transport. Verify install and teardown on the real client."""
        from real273 import Real273
        require = Real273.require
        from client import Client as client
        import aiohttp
        original=(client.Session.control,client.admission_backoff,client.asyncio,
                  aiohttp.ClientSession._request,aiohttp.ClientResponse.text)
        meter=Observe283.Recorder(client)
        meter.install()
        try:
            require(client.Session.control is original[0] and client.admission_backoff is original[1],
                    'client policy changed')
        finally:
            result=meter.finish()
        require(original==(client.Session.control,client.admission_backoff,client.asyncio,
                  aiohttp.ClientSession._request,aiohttp.ClientResponse.text) and not any(result.values()),
                'observer teardown')
        return True

