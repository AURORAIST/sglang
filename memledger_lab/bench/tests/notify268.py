"""Experiment only. No slot reservations. Waiters exist solely during native begin backoff."""
import asyncio,contextvars,hashlib,os,random,socket,time,types
from collections import Counter
from functools import wraps
clock=time.monotonic_ns
class Notify268:
    Counter = Counter
    asyncio = asyncio
    clock = clock
    contextvars = contextvars
    hashlib = hashlib
    os = os
    random = random
    socket = socket
    time = time
    types = types
    wraps = wraps

    @staticmethod
    def is_capacity(status,action,message):
        return status==429 and action=='begin' and 'Transaction capacity exhausted' in message


    class Queue:
        def __init__(self,enabled):
            self.enabled=enabled;self.live={};self.seen=set();self.waits=[];self.notes=[];self.bad=0
        def release(self,owner,ts,busy,now=None):
            now=Notify268.clock() if now is None else now
            if owner in self.seen:return
            if type(ts)!=int or not 0<ts<=now or type(busy)!=int or not 0<=busy<2:
                self.bad+=1;return
            self.seen.add(owner)
            targets=[(v[0]['start'],k) for k,v in self.live.items()
                     if k!=owner and v[0]['eligible'] and v[0]['start']<ts and now<v[0]['deadline'] and not v[1].done()]
            who=min(targets)[1] if targets else ''
            self.notes.append([owner,ts,now,busy,len(targets),who])
            if self.enabled and who:
                row,fu=self.live[who];row.update(source=owner,signal=ts,received=now);fu.set_result(True)
        async def wait(self,k,index,delay,eligible):
            assert k not in self.live and delay>=0
            t=Notify268.clock();loop=Notify268.asyncio.get_running_loop()
            r=dict(tx=k,index=index,delay=delay,start=t,deadline=t+round(delay*1e9),eligible=eligible,source='',signal=0,received=0)
            self.waits.append(r)
            f=loop.create_future();self.live[k]=(r,f)
            def expired():
                if not f.done():f.set_result(False)
            timer=loop.call_later(delay,expired)
            try:r['woke']=await f
            finally:
                r['end']=Notify268.clock();timer.cancel();self.live.pop(k,None)
        def listen(self,root):
            self.path=root/'notice.sock'
            s=self.sock=Notify268.socket.socket(Notify268.socket.AF_UNIX,Notify268.socket.SOCK_DGRAM)
            s.setblocking(False);s.bind(str(self.path));Notify268.os.chmod(self.path,0o600)
            def incoming():
                while True:
                    try:data=s.recv(128)
                    except BlockingIOError:return
                    try:
                        owner,ts,n=data.decode('ascii').split()
                        if len(owner)!=24 or not all(c in '0123456789abcdef' for c in owner):raise ValueError
                        self.release(owner,int(ts),int(n))
                    except (ValueError,UnicodeError):self.bad+=1
            Notify268.asyncio.get_running_loop().add_reader(s.fileno(),incoming)
        def close(self):
            if hasattr(self,'sock'):
                self.sock.close();self.path.unlink(missing_ok=True)

    @staticmethod
    def paired_delay(original,seed,n):
        # Identical native jitter law and same variate for a matched attempt in both arms.
        globals2=dict(original.__globals__,random=Notify268.random.Random(seed+'#'+str(n)))
        return Notify268.types.FunctionType(original.__code__,globals2)(n)

    @staticmethod
    def mount(client,q,root,key,pair):
        original=client.Session.control;policy=client.admission_backoff
        slot=Notify268.contextvars.ContextVar('commit_retry',default=None)
        counts=Notify268.Counter()
        @wraps(original)
        async def control(self,action,**kw):
            if action!='begin':return await original(self,action,**kw)
            if not hasattr(q,'sock'):q.listen(root)
            counts[self.id]+=1
            seed='receipt268/'+pair+'/'+str(self.tenant)+'/'+str(counts[self.id])
            state=dict(k=key(kw['transaction']),seed=seed,n=0,eligible=False)
            token=slot.set(state)
            try:return await original(self,action,**kw)
            finally:slot.reset(token)
        def on_reply(k,status,text):
            st=slot.get()
            assert st and st['k']==k
            st['eligible']=Notify268.is_capacity(status,'begin',text)
        def backoff(n):
            st=slot.get()
            if not st:return policy(n)
            assert n==st['n']
            return Notify268.paired_delay(policy,st['seed'],n)
        class Async:
            def __getattr__(self,k):return getattr(Notify268.asyncio,k)
            async def sleep(self,delay,*args,**kwargs):
                st=slot.get()
                if not st:return await Notify268.asyncio.sleep(delay,*args,**kwargs)
                st['n']+=1
                await q.wait(st['k'],st['n'],delay,st['eligible'])
                st['eligible']=False
        client.Session.control=control;client.admission_backoff=backoff;client.asyncio=Async()
        return on_reply

