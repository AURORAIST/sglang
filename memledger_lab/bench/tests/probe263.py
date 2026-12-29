"""Isolated correctness fixture. Never mix its synchronous state capture into timing arms."""
import asyncio,sys,hashlib,json
from pathlib import Path
lab=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(lab/'bench/python'))
from client import Client
Engine = Client.Engine
Session = Client.Session
sizes=(4,7,16,23,32,53,64,89,127,128,256,385,479)
class Probe263:
    Client = Client
    Engine = Engine
    Path = Path
    Session = Session
    asyncio = asyncio
    hashlib = hashlib
    json = json
    lab = lab
    sizes = sizes
    sys = sys

    @staticmethod
    async def check(port):
        ans=[]
        async with Probe263.Engine.connect('http://127.0.0.1:'+str(port)) as e:
            for j,n in enumerate(Probe263.sizes):
                s=Probe263.Session(e,'tenant-0',True)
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
                            ans.append(dict(tokens=length,version=v,out=Probe263.hashlib.sha256(Probe263.json.dumps(out['output_ids']).encode()).hexdigest()))
                finally:await s.close()
        return ans

if __name__=='__main__':
    Path(sys.argv[2]).write_text(json.dumps(asyncio.run(Probe263.check(int(sys.argv[1])))))
