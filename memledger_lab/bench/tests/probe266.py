"""Isolated correctness fixture. Never mix its synchronous state capture into timing arms."""
import asyncio,sys,hashlib,json
from pathlib import Path
lab=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(lab/'bench/python'))
sys.path.insert(0,str(lab))
from client import Client
Engine = Client.Engine
Session = Client.Session
from pipeline import Versions
from workload import Workload
planned_timeline = Workload.planned_timeline
commit_inputs = Workload.commit_inputs
from runner import Runner
digest = Runner.digest
sizes=(4,7,16,23,32,53,64,89,127,128,256,385,479)
class Probe266:
    Client = Client
    Engine = Engine
    Path = Path
    Runner = Runner
    Session = Session
    Versions = Versions
    Workload = Workload
    asyncio = asyncio
    commit_inputs = commit_inputs
    digest = digest
    hashlib = hashlib
    json = json
    lab = lab
    planned_timeline = planned_timeline
    sizes = sizes
    sys = sys

    @staticmethod
    async def check(port):
        ans=[]
        async with Probe266.Engine.connect('http://127.0.0.1:'+str(port)) as e:
            for j,n in enumerate(Probe266.sizes):
                s=Probe266.Session(e,'tenant-0',True)
                await s.open()
                try:
                    async with s.lease():
                        for k in (0,1):
                            length=n if k==0 else 128
                            payload=[311+((421*i+351*j+217*k)%14381) for i in range(length)]
                            await s.commit([payload])
                            v=(await s.control('status'))['published_version']
                            assert v==k+1
                            out,_=await s.query([210+((17*i+221*j+31*k)%13491) for i in range(13+7*j)],8)
                            assert out['output_ids']
                            ans.append(dict(tokens=length,version=v,out=Probe266.hashlib.sha256(Probe266.json.dumps(out['output_ids']).encode()).hexdigest()))
                finally:await s.close()
        # Reuse the exact write histories and segment boundaries of all planned sessions.
        from types import SimpleNamespace
        args=SimpleNamespace(plan=Probe266.lab/'results/pause256/plan',trace=Probe266.lab.parent.parent/'dataset/mixed_trace_15k')
        manifest=Probe266.Versions.load_trace(args.trace,'corpus.jsonl')
        async with Probe266.Engine.connect('http://127.0.0.1:'+str(port)) as e:
            for p,row in Probe266.planned_timeline(args,manifest):
                todo=[x for x in p['events'] if x['op']=='commit']
                if not todo:continue
                s=Probe266.Session(e,p['tenant'],True)
                await s.open()
                try:
                    async with s.lease():
                        for k,x in enumerate(todo):
                            parts=Probe266.commit_inputs(row,x)
                            await s.commit(parts)
                            v=(await s.control('status'))['published_version']
                            assert v==k+1
                            prompt=row['turns'][x['turn']]['prompt']
                            out,_=await s.query(prompt,8)
                            assert out['output_ids']
                            ans.append(dict(tokens=sum(map(len,parts)),version=v,segments=len(parts),
                                 payload=Probe266.digest([t for part in parts for t in part]),
                                 out=Probe266.hashlib.sha256(Probe266.json.dumps(out['output_ids']).encode()).hexdigest()))
                finally:await s.close()
            # Exercise each exact short-query length, including both sides of kernel shape boundaries.
            s=Probe266.Session(e,'tenant-0',False)
            await s.open()
            try:
                async with s.lease():
                    for n in range(8,129):
                        out,_=await s.query([517+(i*71+n*3001)%13531 for i in range(n)],8)
                        assert out['output_ids']
                        ans.append(dict(tokens=n,version=0,out=Probe266.hashlib.sha256(Probe266.json.dumps(out['output_ids']).encode()).hexdigest()))
            finally:await s.close()
        return ans

if __name__=='__main__':
    Path(sys.argv[2]).write_text(json.dumps(asyncio.run(Probe266.check(int(sys.argv[1])))))
