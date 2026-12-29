"""Experiment only. Preserve the service's own pre-recovery timestamp across the prepare RPC.
No SLO, token, weight or request changes. The official client start never enters the server.
"""
from functools import wraps
from time import monotonic_ns,get_clock_info
from route257 import Route257
key = Route257.key
from terminal280 import Terminal280
ARMS = Terminal280.ARMS


class Arrival281:
    Route257 = Route257
    Terminal280 = Terminal280
    ARMS = ARMS
    get_clock_info = get_clock_info
    key = key
    monotonic_ns = monotonic_ns
    wraps = wraps

    @staticmethod
    def capture_client():
        """Recover the exact origin used for start_ms in the original benchmark."""
        from runner import Runner as runner
        timer=Arrival281.get_clock_info('perf_counter')
        base=Arrival281.get_clock_info('monotonic')
        if not (timer.monotonic and not timer.adjustable and timer.implementation==base.implementation):
            raise ValueError('client and service clocks differ')
        replay=runner.replay_lane
        ref=dict(clock=timer.implementation,origins=set(),lanes=set())
        @wraps(replay)
        async def observe(session,plan,row,args,start,end,file,opened=None):
            ref['origins'].add(round(start*1e6))
            ref['lanes'].add(Arrival281.key(session.id))
            return await replay(session,plan,row,args,start,end,file,opened)
        runner.replay_lane=observe
        def done():
            runner.replay_lane=replay
            if len(ref['origins'])!=1 or len(ref['lanes'])!=40:raise ValueError('missing real timeline')
            return dict(origin=next(iter(ref['origins'])),lanes=sorted(ref['lanes']),clock=ref['clock'])
        return done



    @staticmethod
    def attach(module):
        cls=module.MemoryRequestMiddleware
        ctor=cls.__init__
        @wraps(ctor)
        def init(self,app,*,service):
            ctor(self,app,service=service)
            svc=type(service)
            if getattr(svc._call,'_arrival281',False):return
            call=svc._call
            @wraps(call)
            async def timed(owner,state,action,session,**payload):
                if action=='prepare':
                    r=payload.get('request_id','')
                    if '|query|' in r and r==getattr(state,'active_internal',None):
                        # This is an authenticated, owned session in SessionService.prepare.
                        # No body/header value supplied by a client can affect the stamp.
                        arrival=state.arrival_ns
                        if not (type(arrival) is int and 0<arrival<=state.started_ns<=Arrival281.monotonic_ns()):
                            raise RuntimeError('service timestamp unavailable')
                        payload['_service_clock281']=[arrival,state.started_ns]
                return await call(owner,state,action,session,**payload)
            timed._arrival281=True
            svc._call=timed
        cls.__init__=init



    @staticmethod
    def install(s,root,current):
        from sglang.srt.memory.runtime.control import WorkerControl
        from sglang.srt.memory.protocol import MemoryRequest
        p=s.vdq;planner=p.planner
        old=WorkerControl.dispatch
        state=None;data=None
        def active():
            nonlocal data,state
            x=current()
            if x is not state:
                state=x;data=None
                if x is not None:
                    name=(root/'mode').read_text().strip()
                    if name not in Arrival281.ARMS:raise ValueError('unknown trial arm')
                    data=x['arrival281']=dict(mode=name,earlier=name in Arrival281.ARMS[1:3],clock=Arrival281.get_clock_info('monotonic').implementation,
                                               receipts={},settled={},queued={})
            return data

        @wraps(old)
        def dispatch(self,envelope):
            entry=Arrival281.monotonic_ns()
            v=old(self,envelope)
            if self.scheduler is not s or envelope.get('action')!='prepare':return v
            rid=envelope['request_id']
            if '|query|' not in rid:return v
            obs=active()
            if obs is None:return v
            mem=MemoryRequest.from_rid(rid);sid=envelope['session']
            arrived,started=envelope['_service_clock281']
            sent=envelope['enqueued_ns']
            prepared=round(planner.prepared[rid]*1e9)
            instance=self.sessions.instances.get(sid)
            if not (instance is not None and instance==envelope.get('instance') and mem.session==sid and
                    mem.operation=='query' and 0<arrived<=started<=sent<=entry<=prepared<=Arrival281.monotonic_ns()):
                raise ValueError('prepare evidence invalid')
            h=Arrival281.key(rid)
            if h in obs['receipts']:raise ValueError('duplicate successful prepare')
            obs['receipts'][h]=dict(lane=Arrival281.key(sid),instance=Arrival281.key(str(instance)),arrived=arrived,started=started,
                sent=sent,entry=entry,prepared=prepared,version=s.memory.published.get(sid,0),returned=Arrival281.monotonic_ns())
            if obs['earlier']:
                # The same settle_control path updates VDQ and shared FairGuard.
                planner.prepared_at(rid,arrived/1e9)
            return v
        WorkerControl.dispatch=dispatch

        queue=p.on_queued
        @wraps(queue)
        def queued(req):
            v=queue(req)
            if '|query|' in req.rid:
                obs=active()
                if obs is not None:
                    obs['queued'].setdefault(Arrival281.key(req.rid),[]).append(round(p.arrival[req.rid]*1e9))
            return v
        p.on_queued=queued

        settle=planner.settle_control
        @wraps(settle)
        def settled(sample,stamp):
            v=settle(sample,stamp)
            if sample[0]:
                obs=active()
                if obs is not None:
                    for rid in sample[0]:
                        if '|query|' in rid and rid in p.arrival:
                            obs['settled'][Arrival281.key(rid)]=[round(p.arrival[rid]*1e9),round(p.guard.arrival[rid]*1e9),round(stamp*1e9)]
            return v
        planner.settle_control=settled

