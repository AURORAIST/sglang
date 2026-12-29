"""Aggregate failure review and regressions. Never exports row-level inputs."""
import unittest,csv,math
from collections import Counter,defaultdict
from pressure252 import Pressure252
pressure = Pressure252.pressure
from finish252 import Finish252
Progress = Finish252.Progress
Offer = Finish252.Offer
from evidence252 import Evidence252
ROOT = Evidence252.ROOT
DAY = Evidence252.DAY
save = Evidence252.save
load = Evidence252.load
CUT = Evidence252.CUT
from statistics import median
from bisect import bisect_right

class Pressure(unittest.TestCase):
    def test_demand(self):
        for n,allow in ((0,True),(1,True),(2,False),(3,False),(None,False),(-1,False)):
            v=pressure(0,[Progress(0,True,5)],[Offer(0,None)],100,10,480,
                       candidate_slots=2,open_commits=n)
            self.assertEqual(v.decode,allow)

    def test_mandatory_and_bad_capacity(self):
        for n,legal in ((2,False),(0,True),(None,True)):
            v=pressure(0,[Progress(0,True,5)],[Offer(0,None)],100,10,480,
                       candidate_slots=n,open_commits=1,can_yield=legal)
            self.assertFalse(v.decode)

    def test_measured_receipts(self):
        rows,_=load()
        a=Counter()
        for r in rows:
            if r['op']=='query':
                a[(r['first_token_ms']-r['start_ms']<=120,max(r['gaps_ms'],default=0)<=55)]+=1
        self.assertEqual(dict(a),{(True,True):121,(False,True):78,(True,False):1050,(False,False):2335})

    def test_paired(self):
        root=ROOT/'memledger_lab/results/stream252'
        def read(name):
            with (root/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
        table=read('pair_pressure_480.csv')
        assert len(table)==len({(x['session'],x['turn']) for x in table})==3584
        sums=read('sensitivity.csv')
        for split in ('early','late','all'):
            a=[x for x in table if split=='all' or (float(x['at'])<CUT)==(split=='early')]
            s=next(r for r in sums if r['scenario']=='central' and r['mode']=='pressure' and r['split']==split)
            self.assertEqual([sum(int(r['ok']) for r in a),sum(r['ok']>r['base_ok'] for r in a),sum(r['ok']<r['base_ok'] for r in a)],[int(s[k]) for k in ('ok','won','lost')])
        z=defaultdict(lambda:[0,0,0])
        for x in table:
            d=z[x['tenant']]
            d[0]+=1
            d[1]+=int(x['base_ok'])
            d[2]+=int(x['ok'])
        assert len(z)==40
        print('worst fraction',min((c/n,c,n) for n,b,c in z.values()))
        lost=[r for r in table if r['ok']<r['base_ok']]
        won=[r for r in table if r['ok']>r['base_ok']]
        for key,side,subset in [('lost','',lost),('won','base_',won)]:
            print(key,Counter(('T' if float(x[side+'ttft'])>120 else '')+('G' if float(x[side+'gap'])>55 else '') for x in subset))
        for scene in ('central','slow','width2'):
            s=[r for r in sums if r['scenario']==scene and r['split']=='all']
            self.assertLess(float(s[2]['commit99']),float(s[1]['commit99']))

if __name__=='__main__':unittest.main(verbosity=2)
