"""Use the real pipeline, unmodified client retry loop and original canonical plan."""
from pathlib import Path
import os,sys,json,time,runpy,hashlib
from route257 import Route257
key = Route257.key
lab=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(lab/'bench/python'))
sys.path.insert(0,str(lab))
from client import Client as client
from collections import defaultdict
now=time.monotonic_ns


class Client277:
    Route257 = Route257
    Path = Path
    client = client
    defaultdict = defaultdict
    hashlib = hashlib
    json = json
    key = key
    lab = lab
    now = now
    os = os
    runpy = runpy
    sys = sys
    time = time

    @staticmethod
    def run(d,mode,port,plan,*,expected=164):
        meter=None
        if (d.parent/'observe283.json').is_file():
            from observe283 import Observe283
            Recorder = Observe283.Recorder
            meter=Recorder(Client277.client)
            meter.install()
        clock=None
        if (d.parent/'clock281.json').is_file():
            from arrival281 import Arrival281
            capture_client = Arrival281.capture_client
            clock=capture_client()
        check=Client277.client.check_result
        base=Client277.client.Session.query
        control=Client277.client.Session.control
        times=Client277.defaultdict(list);lanes=Client277.defaultdict(list);releases={};pending={};tokens={};transactions={}
        def tick(result,rid,terminal=True):
            t=Client277.now()
            meta=check(result,rid,terminal)
            if not terminal and '|query|' in rid:
                n=len(result['output_ids']);v=times[rid]
                if n==len(v)+1:v.append(t)
                elif n!=len(v):raise ValueError('stream not contiguous')
            return meta
        async def query(self,ids,limit,**kw):
            answer,stats=await base(self,ids,limit,**kw)
            h=Client277.key(answer['meta_info']['id'])
            tokens[h]=answer['output_ids']
            lanes[Client277.key(self.id)].append(h)
            pending[self.id]=(h,Client277.now())
            return answer,stats
        async def call(self,action,**kw):
            if meter is None:
                a=Client277.now();v=await control(self,action,**kw);b=Client277.now()
            else:
                token=meter.start(action,kw)
                try:
                    a=Client277.now();v=await control(self,action,**kw);b=Client277.now()
                finally:meter.stop(token)
            if action=='release' and self.id in pending:
                h,t=pending.pop(self.id);releases[h]=[t,a,b]
            if action in ('begin','publish'):
                h=Client277.key(kw['transaction'])
                transactions.setdefault(h,dict(lane=Client277.key(self.id)))[action]=[a,b]
            return v
        Client277.client.check_result=tick;Client277.client.Session.query=query;Client277.client.Session.control=call
        Client277.sys.argv=[str(Client277.lab/'pipeline.py'),'run','--url','http://127.0.0.1:'+str(port),
            '--trace',str(Client277.lab.parent.parent/'dataset/mixed_trace_15k'),'--plan',str(plan),
            '--out',str(d/mode),'--label','joint-native','--require-joint-planner',
            '--slo-profile','off']
        try:
            try:Client277.runpy.run_path(Client277.sys.argv[0],run_name='__main__')
            except SystemExit as e:
                if e.code not in (None,0):raise
        finally:
            Client277.client.check_result=check;Client277.client.Session.query=base;Client277.client.Session.control=control
            observations=meter.finish() if meter is not None else None
            # Hash only after timing stops. Do not persist tokens, leases or prompts.
            prefix={}
            for h,seq in tokens.items():
                v=Client277.hashlib.sha256()
                chain=[]
                for n in seq:
                    v.update(int(n).to_bytes(8,'little',signed=True));chain.append(v.hexdigest()[:24])
                prefix[h]=chain
            table=dict(times={Client277.key(r):v for r,v in times.items()},lanes=lanes,release=releases,
                       tx=transactions,tokens_digest=prefix)
            if clock is not None:table['clock281']=clock()
            if observations is not None:table['attempt283']=observations
            (d/(mode+'.client.json')).write_text(Client277.json.dumps(table,separators=(',',':')))
        assert not pending and len(tokens)==len(releases)==expected


if __name__=='__main__':
    args=sys.argv[1:]
    assert len(args)==3 or len(args)==4 and args[3]=='--day'
    day=len(args)==4
    if day:
        from evidence277 import Evidence277
        DAY_ROOT = Evidence277.DAY_ROOT
        validate_day = Evidence277.validate_day
        expected=validate_day(DAY_ROOT)['query']
        assert args[1]=='guard1_target' and json.loads((Path(args[0])/'config.json').read_text())['MEMT_LAB_REAL_DAY']=='1'
    from pressure_slice import PressureSlice
    is_pressure = PressureSlice.is_pressure
    validate = PressureSlice.validate
    trial=Path(args[0])
    if is_pressure(trial):
        assert not day and json.loads((trial/'config.json').read_text())['MEMT_LAB_SLOT_TEST']=='1'
        plan=trial.parent/'input'
        expected=validate(plan)['counts']['query']
    else:
        plan=DAY_ROOT if day else lab/'results/pause256/plan'
        if not day:expected=164
    Client277.run(trial,args[1],int(args[2]),plan,expected=expected)
