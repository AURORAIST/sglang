"""Hold training rows constant, vary only what is known about graph eligibility at dispatch."""
from collections import Counter,defaultdict
import json
from ledger265 import Ledger265
loc = Ledger265.loc
MODES = Ledger265.MODES
from fair265 import Fair265
ARMS = Fair265.ARMS
from windows273 import Windows273
shape = Windows273.shape
collect = Windows273.collect
reconstruct = Windows273.reconstruct
stats = Windows273.stats
G = Windows273.G
from real273 import Real273
require = Real273.require
save = Real273.save
rd = Real273.rd
quant = Real273.quant
from transfer275 import Transfer275
OUT = Transfer275.OUT
TRAIN=('265','266','268')


class Shapes275:
    Fair265 = Fair265
    Ledger265 = Ledger265
    Real273 = Real273
    Transfer275 = Transfer275
    Windows273 = Windows273
    ARMS = ARMS
    Counter = Counter
    G = G
    MODES = MODES
    OUT = OUT
    TRAIN = TRAIN
    collect = collect
    defaultdict = defaultdict
    json = json
    loc = loc
    quant = quant
    rd = rd
    reconstruct = reconstruct
    require = require
    save = save
    shape = shape
    stats = stats

    @staticmethod
    def features(section,arm):
        d,_=Shapes275.loc(section);cfg=Shapes275.rd(d/'config.json')
        gears=set(map(int,cfg['MEMT_PREFILL_GRAPH_BS'].split()))
        Shapes275.require((d/'query.ok').is_file() and (d/'write.ok').is_file() and cfg['MEMT_PREFILL_GRAPH']=='1'
                and cfg['MEMT_EXPERIMENT_COMMIT_PREFILL_GRAPH']=='1','graph proofs missing')
        # Archived treatment assignment in trace263, shape264, shape266, shape267 and shape268.
        # There is no profile.gear read here. Eligibility does not guarantee actual graph execution.
        reference=section=='265' and arm.startswith('A')
        partial=section=='266' and arm.startswith('A')
        def key(b):
            n=b[9];role=b[8]
            ok=not reference and n in gears and ((role=='C' and n==128) or
                         (role=='Q' and not (partial and 65<=n<=127)))
            return Shapes275.shape(b)+('/admissible' if ok else '/eager')
        return key



    @staticmethod
    def run():
        Shapes275.require(__debug__,'assertions required')
        obs=[Shapes275.defaultdict(list),Shapes275.defaultdict(list)]
        for s in Shapes275.TRAIN:
            def sample(batches,delivery):
                for j,lookup in enumerate((Shapes275.shape,Shapes275.features(s,'A1'))):
                    for k,v in Shapes275.collect(batches,delivery,lookup).items():obs[j][k].extend(v)
            Shapes275.reconstruct(Shapes275.MODES[0],'A1',None,None,s,calibration=sample)
        Shapes275.require(sum(map(len,obs[0].values()))==sum(map(len,obs[1].values())),'training sample mismatch')
        models=[{k:(len(v),Shapes275.quant(v,.95)) for k,v in o.items()} for o in obs]
        allrows=[[],[]];arms=[];outcomes=[];reasons=Shapes275.Counter()
        for s in ('265','266','267','268'):
            for m,arm in zip(Shapes275.MODES,Shapes275.ARMS,strict=True):
                if s in Shapes275.TRAIN and arm=='A1':continue
                waves=[]
                for idx,(model,lookup) in enumerate(zip(models,(Shapes275.shape,Shapes275.features(s,arm)),strict=True)):
                    receipt,_,rows,_=Shapes275.reconstruct(m,arm,model,None,s,lookup)
                    waves.append([r for r in rows if r['ext_count']])
                    arms.append(dict(section=s,arm=arm,rule=('blind','eligible')[idx],
                           alerts=receipt['alarm_batches'],batches=receipt['active_ext_batches'],
                           **Shapes275.stats(waves[-1])['rolling']))
                for u,v in zip(*waves,strict=True):
                    Shapes275.require((u['id'],u['token'],u['official_ms'])==(v['id'],v['token'],v['official_ms']),'unpaired intervals')
                    if u['official_ms']<=55 and u['rolling'] is not None and u['rolling']>Shapes275.G:
                        after='unknown' if v['rolling'] is None else 'cleared' if v['rolling']<=Shapes275.G else 'still_false_alarm'
                        reasons[s,u['role'],after]+=1
                    allrows[0].append(u);allrows[1].append(v)
        def compare(left,right):
            ab=[(l,r) for l,r in zip(left,right,strict=True) if l['rolling'] is not None and r['rolling'] is not None]
            return dict(n=len(left),late=sum(v['official_ms']>55 for v in left),blind=Shapes275.stats(left)['rolling'],
                        eligible=Shapes275.stats(right)['rolling'],common=len(ab),common_blind=Shapes275.stats([p[0] for p in ab])['rolling'],
                        common_eligible=Shapes275.stats([p[1] for p in ab])['rolling'])
        summary=dict(train=[s+'/A1' for s in Shapes275.TRAIN],held_out_arms=len(arms)//2,
            same_plan=True,benefit_claim=False,**compare(*allrows),
            action_counts={name:{k:sum(r[k] for r in arms if r['rule']==name) for k in ('alerts','batches')}
                           for name in ('blind','eligible')})
        Shapes275.save(Shapes275.OUT/'graph_cost.json',summary);Shapes275.save(Shapes275.OUT/'graph_arms.csv',arms)
        Shapes275.save(Shapes275.OUT/'graph_false_alarms.csv',[dict(section=s,observed_role=r,status=k,n=n) for (s,r,k),n in sorted(reasons.items())])
        return summary



if __name__=='__main__':print(json.dumps(Shapes275.run(),indent=2))
