"""Size distribution on an older TP2 day. No blending with TP1 outcomes."""
from focus268 import Focus268
attach_rows = Focus268.attach_rows
decompose = Focus268.decompose
interval = Focus268.interval
class Day268:
    Focus268 = Focus268
    attach_rows = attach_rows
    decompose = decompose
    interval = interval

    @staticmethod
    def main():
        _,o=loc('268');raw,_=load()
        rows=[r for r in raw if r['op']=='query']
        assert len(rows)==3584 and sum(valid_length(r)>128 for r in rows)==878
        out=[]
        for lab,part in [('all',rows)]+sorted(group(rows,lambda x:x['tenant']).items()):
            for name,sub in sorted(group(part,lambda v:interval(valid_length(v))).items()):
                scores=Counter(quadrant(tt(r),max(r['gaps_ms'])) for r in sub)
                out.append(dict(tenant=lab,span=name,n=len(sub),**{k:scores[k] for k in ('pass','first_only','gap_only','both')}))
                if lab=='all':print(out[-1])
        save(o/'historic_shapes.csv',out)
        examples=[];active=tab(o,'execution_windows')
        for i in tab(o,'changes_by_time'):
            k=i['id'];arms=('A1','B1') if i['pair']=='AB' else ('A2','B2')
            for a in arms:
                w=next(x for x in tab(o,'constraints_queries') if x['id']==k and x['arm']==a)
                ext=[x for x in active if x['arm']==a and x['peer']==k and x['severe']=='1']
                examples.append(dict(pair=i['pair'],when=i['when'],gain=int(i['new'])-int(i['old']),same=i['same'],**w,
                           peers='|'.join(x['owner_tenant'] for x in ext),peer_tokens='|'.join(x['live'] for x in ext),peer_ms='|'.join(x['intersection'] for x in ext)))
        save(o/'change_examples.csv',examples)
        for k in ('A1','B1','B2','A2'):
            z=[r for r in tab(o,'long_queries') if r['section']=='268' and r['arm']==k and r['only_long']=='1']
            print('budget',k,len(z),round(min(float(r['min_remaining']) for r in z),2),round(median(float(r['min_remaining']) for r in z),2))
        out=[]
        for k in ('A1','B1','B2','A2'):
            for name,l in sorted(group([v for v in tab(o,'execution_batches') if v['arm']==k],lambda r:interval(int(r['live']))).items()):
                out.append(dict(arm=k,span=name,n=len(l),duration_median=median(float(r['run']) for r in l),
                    hits=sum(int(r['blocked'])>0 for r in l),strong=sum(int(r['confirmed'])>0 for r in l)))
        save(o/'by_length.csv',out)

if __name__=='__main__':Day268.main()
